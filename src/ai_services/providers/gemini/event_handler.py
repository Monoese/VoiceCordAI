"""
Gemini Event Handler Adapter.

Processes synthetic turn events from the Gemini Live API stream:
- Starts playback lazily on the first audio chunk of a turn.
- Honors `server_content.interrupted`, `server_content.turn_complete`, and `go_away`.
- Suppresses audio packets from locally or server-interrupted turns without
  blocking future turns.
- Closes each playback stream at most once.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from google.genai import types

from src.audio.playback import AudioPlaybackManager
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class TurnStartEvent:
    """Event fired when the first message of a new response turn arrives."""

    turn_id: str


@dataclass
class TurnMessageEvent:
    """Event fired for each message within a turn."""

    message: types.LiveServerMessage


@dataclass
class TurnEndEvent:
    """Event fired when a response turn iterator finishes."""

    turn_id: str


GeminiRealtimeEvent = TurnStartEvent | TurnMessageEvent | TurnEndEvent


class GeminiEventHandlerAdapter:
    """Handles synthetic turn events synthesized from the Gemini Live API stream."""

    def __init__(
        self,
        audio_playback_manager: AudioPlaybackManager,
        response_audio_format: tuple[int, int],
    ):
        self.audio_playback_manager: AudioPlaybackManager = audio_playback_manager
        self.response_audio_format: tuple[int, int] = response_audio_format

        self._active_turn_id: str | None = None
        # Retains the most recent started stream ID even after TurnEndEvent marks EOS,
        # so cancel or provider switchover while audio is still buffered clears it.
        self._last_playback_turn_id: str | None = None
        self._stream_started_for_turn: bool = False
        self._turn_closed: bool = False
        self._turn_interrupted: bool = False
        self._turn_in_flight: bool = False
        self._suppress_next_unstarted_turn: bool = False

        self.EVENT_HANDLERS: dict[
            type, Callable[[GeminiRealtimeEvent], Awaitable[None]]
        ] = {
            TurnStartEvent: self._handle_turn_start,
            TurnMessageEvent: self._handle_turn_message,
            TurnEndEvent: self._handle_turn_end,
        }

    # --- Interruption & Lifecycle Helpers ---

    def mark_turn_requested(self) -> None:
        """Marks a newly committed `activity_end` and advances past stale pre-start cancels."""
        self._turn_in_flight = True
        self._suppress_next_unstarted_turn = False

    def clear_unstarted_turn_request(self) -> None:
        """Rolls back `_turn_in_flight` if sending `activity_end` failed."""
        if self._active_turn_id is None:
            self._turn_in_flight = False

    async def _clear_turn_playback(self, turn_id: str) -> None:
        """Clears queued/active playback for `turn_id` without stopping future turns."""
        clear_fn = getattr(self.audio_playback_manager, "clear_stream_playback", None)
        if callable(clear_fn):
            await clear_fn(turn_id)
        else:
            await self.audio_playback_manager.end_audio_stream(
                stream_id_override=turn_id
            )

    async def cancel_active_turn(self) -> bool:
        """Suppresses active/unstarted turn locally and clears active or buffered playback."""
        turn_id = self._active_turn_id
        stream_to_clear: str | None = None

        if turn_id is not None:
            self._turn_interrupted = True
            self._turn_in_flight = False
            if self._stream_started_for_turn and not self._turn_closed:
                self._turn_closed = True
                stream_to_clear = turn_id
            elif self._last_playback_turn_id is not None:
                stream_to_clear = self._last_playback_turn_id
            self._last_playback_turn_id = None
        else:
            if self._turn_in_flight:
                self._suppress_next_unstarted_turn = True
                self._turn_in_flight = False
            if self._last_playback_turn_id is not None:
                stream_to_clear = self._last_playback_turn_id
                self._last_playback_turn_id = None

        if stream_to_clear is not None:
            await self._clear_turn_playback(stream_to_clear)
        return True

    async def reset_for_new_socket(self) -> None:
        """Clears per-socket turn state and stops any active or buffered playback stream."""
        stream_to_clear = (
            self._active_turn_id
            if (
                self._active_turn_id
                and self._stream_started_for_turn
                and not self._turn_closed
            )
            else self._last_playback_turn_id
        )
        self._active_turn_id = None
        self._last_playback_turn_id = None
        self._stream_started_for_turn = False
        self._turn_closed = False
        self._turn_interrupted = False
        self._turn_in_flight = False
        self._suppress_next_unstarted_turn = False

        if stream_to_clear is not None:
            await self._clear_turn_playback(stream_to_clear)

    # --- Event Dispatch ---

    async def dispatch_event(self, event: GeminiRealtimeEvent) -> None:
        """Dispatches a synthetic Gemini event to its handler."""
        handler = self.EVENT_HANDLERS.get(type(event))
        if handler:
            try:
                await handler(event)
            except Exception:
                logger.exception(
                    f"Error in handler for Gemini event type {type(event).__name__}"
                )
        else:
            logger.warning(
                f"No handler found for Gemini event type: {type(event).__name__}"
            )

    async def _handle_turn_start(self, event: TurnStartEvent) -> None:
        """Initializes turn tracking, suppressing an orphaned pre-cancelled turn."""
        logger.info(f"GeminiEventHandler: New turn started with ID: {event.turn_id}")
        self._active_turn_id = event.turn_id
        self._stream_started_for_turn = False
        self._turn_closed = False
        self._turn_in_flight = False

        if self._suppress_next_unstarted_turn:
            self._suppress_next_unstarted_turn = False
            self._turn_interrupted = True
            logger.info(
                f"GeminiEventHandler: Suppressing turn '{event.turn_id}' due to prior local interruption."
            )
        else:
            self._turn_interrupted = False

    async def _handle_turn_message(self, event: TurnMessageEvent) -> None:
        """Handles a LiveServerMessage within the active turn."""
        message = event.message
        server_content = getattr(message, "server_content", None)

        if server_content is not None:
            if getattr(server_content, "interrupted", False):
                logger.info(
                    f"GeminiEventHandler: Turn '{self._active_turn_id}' interrupted by server."
                )
                self._turn_interrupted = True
                if (
                    self._active_turn_id
                    and self._stream_started_for_turn
                    and not self._turn_closed
                ):
                    self._turn_closed = True
                    if self._last_playback_turn_id == self._active_turn_id:
                        self._last_playback_turn_id = None
                    await self._clear_turn_playback(self._active_turn_id)
                return

            if not self._turn_interrupted and not self._turn_closed:
                audio_data = getattr(message, "data", None)
                if audio_data:
                    if not self._stream_started_for_turn:
                        turn_id = self._active_turn_id
                        if not turn_id:
                            logger.warning(
                                "Received audio data but no active turn ID is set. Ignoring chunk."
                            )
                            return
                        logger.info(
                            f"GeminiEventHandler: First audio chunk received for turn '{turn_id}'. "
                            "Starting new audio stream."
                        )
                        self._stream_started_for_turn = True
                        self._last_playback_turn_id = turn_id
                        await self.audio_playback_manager.start_new_audio_stream(
                            turn_id, self.response_audio_format
                        )

                    # Re-check after await in case local cancel raced with stream start.
                    if self._turn_interrupted or self._turn_closed:
                        logger.debug(
                            f"Dropping Gemini audio chunk for interrupted turn '{self._active_turn_id}'."
                        )
                        return

                    try:
                        await self.audio_playback_manager.add_audio_chunk(audio_data)
                    except Exception:
                        logger.exception(
                            "Error adding audio chunk to AudioPlaybackManager"
                        )
                else:
                    text_data = getattr(message, "text", None)
                    if text_data:
                        logger.info(f"Gemini text response: {text_data}")
            else:
                logger.debug(
                    f"Suppressing Gemini message for interrupted/closed turn '{self._active_turn_id}'."
                )

            if (
                getattr(server_content, "turn_complete", False)
                and self._active_turn_id
                and self._stream_started_for_turn
                and not self._turn_closed
            ):
                self._turn_closed = True
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=self._active_turn_id
                )

        if getattr(message, "go_away", None) is not None:
            logger.warning(f"Received 'go_away' message from Gemini: {message.go_away}")
        if getattr(message, "usage_metadata", None) is not None:
            logger.debug(
                f"Received 'usage_metadata' from Gemini: {message.usage_metadata}"
            )

    async def _handle_turn_end(self, event: TurnEndEvent) -> None:
        """Closes the turn stream once if not already closed, then clears turn state."""
        if event.turn_id == self._active_turn_id:
            if self._stream_started_for_turn and not self._turn_closed:
                logger.info(
                    f"GeminiEventHandler: Ending audio stream for turn: {event.turn_id}"
                )
                self._turn_closed = True
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=event.turn_id
                )
            self._active_turn_id = None
            self._stream_started_for_turn = False
            self._turn_closed = False
            self._turn_interrupted = False
        else:
            logger.debug(
                f"Received TurnEndEvent for '{event.turn_id}', active turn is '{self._active_turn_id}'."
            )
