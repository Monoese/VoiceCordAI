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

import logging
from dataclasses import dataclass

from google.genai import types

from src.audio.contracts import (
    OutputProfile,
    PlaybackStreamHandle,
    SupportsStreamClear,
    TurnOutput,
    is_sync_output_port,
)
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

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
        audio_playback_manager: TurnOutput,
        response_audio_format: tuple[int, int],
    ):
        self.audio_playback_manager: TurnOutput = audio_playback_manager
        self.response_audio_format: tuple[int, int] = response_audio_format

        self.owner_key: object = None
        self._active_turn_id: str | None = None
        self._active_stream_handle: PlaybackStreamHandle | None = None
        # Retains the most recent started stream ID even after TurnEndEvent marks EOS,
        # so cancel or provider switchover while audio is still buffered clears it.
        self._last_playback_turn_id: str | None = None
        self._last_playback_handle: PlaybackStreamHandle | None = None
        self._pending_clear_handles: dict[str, PlaybackStreamHandle] = {}
        self._stream_started_for_turn: bool = False
        self._turn_closed: bool = False
        self._turn_interrupted: bool = False
        self._turn_in_flight: bool = False
        self._suppress_next_unstarted_turn: bool = False

    # --- Interruption & Lifecycle Helpers ---

    def mark_turn_requested(self, owner_key: object = None) -> None:
        """Marks a newly committed `activity_end` and advances past stale pre-start cancels."""
        self.owner_key = owner_key
        self._turn_in_flight = True
        self._suppress_next_unstarted_turn = False

    def clear_unstarted_turn_request(self) -> None:
        """Rolls back `_turn_in_flight` if sending `activity_end` failed."""
        if self._active_turn_id is None:
            self._turn_in_flight = False

    async def clear_turn_playback(
        self, turn_id: str, handle: PlaybackStreamHandle | None = None
    ) -> None:
        """Clears queued/active playback for `turn_id` without stopping future turns."""
        resolved_handle = handle or self._pending_clear_handles.pop(turn_id, None)
        if is_sync_output_port(self.audio_playback_manager):
            self.audio_playback_manager.flush(resolved_handle)
            return
        if isinstance(self.audio_playback_manager, SupportsStreamClear):
            clear_fn = self.audio_playback_manager.clear_stream_playback
            if resolved_handle is not None:
                await clear_fn(turn_id, handle=resolved_handle)
            else:
                await clear_fn(turn_id)
        else:
            if resolved_handle is not None:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=turn_id, handle=resolved_handle
                )
            else:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=turn_id
                )

    @property
    def awaiting_turn(self) -> bool:
        return self._turn_in_flight

    def suppress_owner(self, owner_key: object = None) -> str | None:
        """Suppresses active/unstarted turn locally and clears active or buffered playback."""
        if owner_key is not None and owner_key != self.owner_key:
            return None
        self.owner_key = None
        turn_id = self._active_turn_id
        stream_to_clear: str | None = None
        handle_to_clear: PlaybackStreamHandle | None = None

        if turn_id is not None:
            self._turn_interrupted = True
            self._turn_in_flight = False
            if self._stream_started_for_turn and not self._turn_closed:
                self._turn_closed = True
                stream_to_clear = turn_id
                handle_to_clear = self._active_stream_handle
            elif self._last_playback_turn_id is not None:
                stream_to_clear = self._last_playback_turn_id
                handle_to_clear = self._last_playback_handle
            self._active_stream_handle = None
            self._last_playback_turn_id = None
            self._last_playback_handle = None
        else:
            if self._turn_in_flight:
                self._suppress_next_unstarted_turn = True
                self._turn_in_flight = False
            if self._last_playback_turn_id is not None:
                stream_to_clear = self._last_playback_turn_id
                handle_to_clear = self._last_playback_handle
                self._last_playback_turn_id = None
                self._last_playback_handle = None

        if stream_to_clear is not None and handle_to_clear is not None:
            self._pending_clear_handles[stream_to_clear] = handle_to_clear
        return stream_to_clear

    async def reset_for_new_socket(self, *, keep_finished: bool = True) -> None:
        """Clears per-socket turn state and stops an unfinished playback stream.

        A reply that was fully received plays on across a socket rotation. It keeps
        its handle and owner, so an interruption or a withdrawal still stops it.
        """
        active_open = bool(
            self._active_turn_id
            and self._stream_started_for_turn
            and not self._turn_closed
        )
        stream_to_clear = (
            self._active_turn_id if active_open else self._last_playback_turn_id
        )
        handle_to_clear = (
            self._active_stream_handle if active_open else self._last_playback_handle
        )
        if keep_finished and not active_open and stream_to_clear is not None:
            stream_to_clear = handle_to_clear = None
        else:
            self.owner_key = None
            self._last_playback_turn_id = None
            self._last_playback_handle = None
        self._active_turn_id = None
        self._active_stream_handle = None
        self._pending_clear_handles.clear()
        self._stream_started_for_turn = False
        self._turn_closed = False
        self._turn_interrupted = False
        self._turn_in_flight = False
        self._suppress_next_unstarted_turn = False

        if stream_to_clear is not None:
            await self.clear_turn_playback(stream_to_clear, handle=handle_to_clear)

    # --- Event Dispatch ---

    async def dispatch_event(self, event: GeminiRealtimeEvent) -> None:
        """Dispatches a synthetic Gemini event to its handler."""
        try:
            if type(event) is TurnStartEvent:
                await self._handle_turn_start(event)
            elif type(event) is TurnMessageEvent:
                await self._handle_turn_message(event)
            elif type(event) is TurnEndEvent:
                await self._handle_turn_end(event)
            else:
                logger.warning(
                    "No handler found for Gemini event type: %s", type(event).__name__
                )
        except Exception as exc:
            log_unexpected(
                logger,
                "Error in handler for Gemini event type %s",
                type(event).__name__,
                exc=exc,
                level=logging.ERROR,
            )

    async def _handle_turn_start(self, event: TurnStartEvent) -> None:
        """Initializes turn tracking, suppressing an orphaned pre-cancelled turn."""
        logger.info("GeminiEventHandler: New turn started with ID: %s", event.turn_id)
        self._active_turn_id = event.turn_id
        self._active_stream_handle = None
        self._stream_started_for_turn = False
        self._turn_closed = False
        self._turn_in_flight = False

        if self._suppress_next_unstarted_turn:
            self._suppress_next_unstarted_turn = False
            self._turn_interrupted = True
            logger.info(
                "GeminiEventHandler: Suppressing turn '%s' due to prior local interruption.",
                event.turn_id,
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
                    "GeminiEventHandler: Turn '%s' interrupted by server.",
                    self._active_turn_id,
                )
                self._turn_interrupted = True
                if (
                    self._active_turn_id
                    and self._stream_started_for_turn
                    and not self._turn_closed
                ):
                    self._turn_closed = True
                    handle_to_clear = self._active_stream_handle
                    self._active_stream_handle = None
                    if self._last_playback_turn_id == self._active_turn_id:
                        self._last_playback_turn_id = None
                        self._last_playback_handle = None
                    await self.clear_turn_playback(
                        self._active_turn_id, handle=handle_to_clear
                    )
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
                            "GeminiEventHandler: First audio chunk received for turn '%s'. Starting new audio stream.",
                            turn_id,
                        )
                        self._stream_started_for_turn = True
                        self._active_stream_handle = None
                        self._last_playback_turn_id = turn_id
                        self._last_playback_handle = None
                        if is_sync_output_port(self.audio_playback_manager):
                            started = self.audio_playback_manager.begin(
                                turn_id,
                                self.response_audio_format,
                                profile=OutputProfile.TURN,
                            )
                        else:
                            started = await self.audio_playback_manager.start_new_audio_stream(
                                turn_id, self.response_audio_format
                            )
                        if (
                            isinstance(started, PlaybackStreamHandle)
                            and self._active_turn_id == turn_id
                            and not self._turn_interrupted
                            and not self._turn_closed
                        ):
                            self._active_stream_handle = started
                            self._last_playback_handle = started

                    # Re-check after await in case local cancel raced with stream start.
                    if self._turn_interrupted or self._turn_closed:
                        logger.debug(
                            "Dropping Gemini audio chunk for interrupted turn '%s'.",
                            self._active_turn_id,
                        )
                        return

                    try:
                        if is_sync_output_port(self.audio_playback_manager):
                            if self._active_stream_handle is not None:
                                self.audio_playback_manager.enqueue(
                                    self._active_stream_handle, audio_data
                                )
                        elif self._active_stream_handle is not None:
                            await self.audio_playback_manager.add_audio_chunk(
                                audio_data, handle=self._active_stream_handle
                            )
                        else:
                            await self.audio_playback_manager.add_audio_chunk(
                                audio_data
                            )
                    except Exception as exc:
                        log_unexpected(
                            logger,
                            "Error adding audio chunk to AudioPlaybackManager",
                            exc=exc,
                            level=logging.ERROR,
                        )
                else:
                    text_data = getattr(message, "text", None)
                    if text_data:
                        logger.debug("Gemini text chars=%d", len(text_data))
                        if Config.LOG_PROVIDER_CONTENT:
                            logger.debug("Gemini text=%s", text_data)
            else:
                logger.debug(
                    "Suppressing Gemini message for interrupted/closed turn '%s'.",
                    self._active_turn_id,
                )

        # The SDK iterator owns the interaction boundary. Intermediate
        # turn_complete messages can still have interaction_status IN_PROGRESS.

    async def _handle_turn_end(self, event: TurnEndEvent) -> None:
        """Closes the turn stream once if not already closed, then clears turn state."""
        if event.turn_id == self._active_turn_id:
            if self._stream_started_for_turn and not self._turn_closed:
                logger.info(
                    "GeminiEventHandler: Ending audio stream for turn: %s",
                    event.turn_id,
                )
                handle_to_end = self._active_stream_handle
                self._turn_closed = True
                if is_sync_output_port(self.audio_playback_manager):
                    if handle_to_end is not None:
                        self.audio_playback_manager.end_stream(handle_to_end)
                elif handle_to_end is not None:
                    await self.audio_playback_manager.end_audio_stream(
                        stream_id_override=event.turn_id, handle=handle_to_end
                    )
                else:
                    await self.audio_playback_manager.end_audio_stream(
                        stream_id_override=event.turn_id
                    )
            self._active_turn_id = None
            self._active_stream_handle = None
            self._stream_started_for_turn = False
            self._turn_closed = False
            self._turn_interrupted = False
        else:
            logger.debug(
                "Received TurnEndEvent for '%s', active turn is '%s'.",
                event.turn_id,
                self._active_turn_id,
            )
