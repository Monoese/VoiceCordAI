"""
OpenAI Event Mapper and Handler (GA Realtime API).

This module provides the OpenAIEventHandlerAdapter class, responsible for:
- Receiving GA RealtimeServerEvent objects from the OpenAI Realtime API.
- Dispatching GA audio and lifecycle events (`response.created`,
  `response.output_audio.delta`, `response.output_audio.done`, `response.done`,
  `session.created`, `session.updated`, `error`).
- Tracking active response identity and suppressing stale audio chunks after
  cancellation or socket resets.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from openai.types.realtime import (
    RealtimeServerEvent,
)

from src.audio.contracts import (
    OutputProfile,
    PlaybackStreamHandle,
    SupportsStreamClear,
    SupportsStreamTiming,
    SupportsPlayedMs,
    TurnOutput,
    is_sync_output_port,
)
from src.audio.processing import decode_base64_to_pcm_async
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

_MAX_SUPPRESSED_RESPONSE_IDS = 64
_BENIGN_ERROR_CODES = frozenset(
    {
        "response_cancel_not_active",
        "invalid_audio_end_ms",
        "conversation_item_truncate_invalid_audio_end",
    }
)

RealtimeEvent = RealtimeServerEvent | Any


@dataclass(frozen=True)
class CancelSnapshot:
    """Snapshot of cancelled/interrupted playback and server generation state."""

    had_in_flight: bool
    response_id: str | None
    item_id: str | None
    content_index: int
    stream_id: str | None
    played_ms: int | None
    received_ms: int
    stream_handle: PlaybackStreamHandle | None = None


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read an attribute or dictionary key from a Pydantic model or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class OpenAIEventHandlerAdapter:
    """
    Handles and processes GA events received from the OpenAI Realtime API.
    """

    def __init__(
        self,
        audio_playback_manager: TurnOutput,
        response_audio_format: tuple[int, int],
    ):
        """Initializes the OpenAIEventHandlerAdapter."""
        self.audio_playback_manager: TurnOutput = audio_playback_manager
        self.response_audio_format: tuple[int, int] = response_audio_format

        self.owner_key: object = None
        self.cancel_late: Callable[[str], None] | None = None
        self.on_turn_error: Callable[[str], None] | None = None
        self._active_response_id: str | None = None
        self._active_item_id: str | None = None
        self._active_content_index: int = 0
        self._active_response_stream_id: str | None = None
        self._active_response_handle: PlaybackStreamHandle | None = None
        self._active_received_bytes: int = 0
        # Tracks the most recent playable item even after response.done finishes,
        # so interrupting buffered local playback can still truncate the unplayed tail.
        self._last_playback_stream_id: str | None = None
        self._last_playback_handle: PlaybackStreamHandle | None = None
        self._last_playback_item_id: str | None = None
        self._last_playback_content_index: int = 0
        self._last_playback_received_bytes: int = 0
        self._response_in_flight: bool = False
        self._pending_turn_id: str | None = None
        self._pending_create_event_id: str | None = None
        self._unmatched_cancelled_without_metadata: bool = False
        self._suppressed_response_order: deque[str] = deque()
        self._suppressed_response_ids: set[str] = set()
        self._suppressed_turn_order: deque[str] = deque()
        self._suppressed_turn_ids: set[str] = set()

        self.EVENT_HANDLERS: dict[str, Callable[[RealtimeEvent], Awaitable[None]]] = {
            "error": self._handle_error,
            "session.created": self._handle_noop_debug,
            "session.updated": self._handle_noop_debug,
            "response.created": self._handle_response_created,
            "response.output_audio.delta": self._handle_response_output_audio_delta,
            "response.output_audio.done": self._handle_response_output_audio_done,
            "response.done": self._handle_response_done,
            # Expected GA lifecycle events that do not require playback action
            "input_audio_buffer.committed": self._handle_noop_debug,
            "input_audio_buffer.cleared": self._handle_noop_debug,
            "conversation.item.added": self._handle_noop_debug,
            "conversation.item.created": self._handle_noop_debug,
            "conversation.item.done": self._handle_noop_debug,
            "conversation.item.truncated": self._handle_noop_debug,
            "response.output_item.added": self._handle_noop_debug,
            "response.output_item.done": self._handle_noop_debug,
            "response.content_part.added": self._handle_noop_debug,
            "response.content_part.done": self._handle_noop_debug,
            "response.output_audio_transcript.delta": self._handle_noop_debug,
            "response.output_audio_transcript.done": self._handle_noop_debug,
            "rate_limits.updated": self._handle_noop_debug,
        }

    # --- Turn & Cancellation State Coordination ---

    def _suppress_response_id(self, response_id: str) -> None:
        """Marks a response ID as cancelled/suppressed so late audio chunks are dropped."""
        if response_id in self._suppressed_response_ids:
            return
        if len(self._suppressed_response_order) >= _MAX_SUPPRESSED_RESPONSE_IDS:
            oldest = self._suppressed_response_order.popleft()
            self._suppressed_response_ids.discard(oldest)
        self._suppressed_response_order.append(response_id)
        self._suppressed_response_ids.add(response_id)

    def _suppress_turn_id(self, turn_id: str) -> None:
        """Marks a client turn metadata ID as cancelled so late `response.created` is dropped."""
        if turn_id in self._suppressed_turn_ids:
            return
        if len(self._suppressed_turn_order) >= _MAX_SUPPRESSED_RESPONSE_IDS:
            oldest = self._suppressed_turn_order.popleft()
            self._suppressed_turn_ids.discard(oldest)
        self._suppressed_turn_order.append(turn_id)
        self._suppressed_turn_ids.add(turn_id)

    def register_pending_turn(
        self,
        turn_id: str,
        create_event_id: str | None = None,
        *,
        owner_key: object = None,
    ) -> None:
        """Records a newly sent `response.create` turn with its correlation IDs."""
        self.owner_key = owner_key
        self._pending_turn_id = turn_id
        self._pending_create_event_id = create_event_id
        self._response_in_flight = True
        # A new committed turn advances past any prior metadata-less cancel so a
        # cancelled request that never emitted `response.created` cannot eat this reply.
        self._unmatched_cancelled_without_metadata = False

    def mark_response_requested(self) -> None:
        """Records that the client sent `response.create` and a response is in flight."""
        self._response_in_flight = True
        self._unmatched_cancelled_without_metadata = False

    def clear_unstarted_response_request(self, turn_id: str | None = None) -> None:
        """Rolls back pending create tracking if `response.create` failed before starting."""
        if turn_id is None or self._pending_turn_id == turn_id:
            self._pending_turn_id = None
            self._pending_create_event_id = None
        if self._active_response_id is None and self._active_response_stream_id is None:
            self._response_in_flight = False

    def has_in_flight_response(self) -> bool:
        """Returns True if an OpenAI response is requested, active, or streaming audio."""
        return bool(
            self._response_in_flight
            or self._active_response_id is not None
            or self._active_response_stream_id is not None
        )

    def get_active_response_id(self) -> str | None:
        """Returns the currently active OpenAI response ID, if known."""
        return self._active_response_id

    def _bytes_to_ms(self, num_bytes: int) -> int:
        """Converts received PCM bytes in `response_audio_format` to milliseconds."""
        sample_rate, channels = self.response_audio_format
        bytes_per_sec = sample_rate * channels * Config.SAMPLE_WIDTH
        if bytes_per_sec <= 0 or num_bytes <= 0:
            return 0
        return int((num_bytes * 1000) // bytes_per_sec)

    async def _stop_stream_and_get_played_ms(
        self, stream_id: str, handle: PlaybackStreamHandle | None = None
    ) -> int | None:
        """Clears queued chunks and stops local playback, returning AudioSource-tracked ms."""
        if is_sync_output_port(self.audio_playback_manager):
            return self.audio_playback_manager.flush(handle)
        if isinstance(self.audio_playback_manager, SupportsStreamClear):
            clear_fn = self.audio_playback_manager.clear_stream_playback
            if handle is not None:
                return await clear_fn(stream_id, handle=handle)
            return await clear_fn(stream_id)
        if handle is not None:
            await self.audio_playback_manager.end_audio_stream(
                stream_id_override=stream_id, handle=handle
            )
        else:
            await self.audio_playback_manager.end_audio_stream(
                stream_id_override=stream_id
            )
        if isinstance(self.audio_playback_manager, SupportsPlayedMs):
            return self.audio_playback_manager.get_played_ms(stream_id)
        if isinstance(self.audio_playback_manager, SupportsStreamTiming):
            return self.audio_playback_manager.get_stream_played_ms(stream_id)
        return None

    def suppress_owner(self, owner_key: object = None) -> CancelSnapshot | None:
        """Suppresses active/in-flight generation, stops local playback, and returns truncate metadata."""
        if owner_key is not None and self.owner_key != owner_key:
            return None
        self.owner_key = None
        had_in_flight = self.has_in_flight_response()
        response_id = self._active_response_id
        stream_id = self._active_response_stream_id or self._last_playback_stream_id
        stream_handle = (
            self._active_response_handle
            if self._active_response_stream_id is not None
            else self._last_playback_handle
        )
        item_id = self._active_item_id or self._last_playback_item_id
        content_index = (
            self._active_content_index
            if self._active_item_id is not None
            else self._last_playback_content_index
        )
        received_bytes = (
            self._active_received_bytes
            if self._active_item_id is not None
            else self._last_playback_received_bytes
        )
        was_in_flight = self._response_in_flight
        pending_turn_id = self._pending_turn_id

        if response_id:
            self._suppress_response_id(response_id)
        if pending_turn_id:
            self._suppress_turn_id(pending_turn_id)
            self._unmatched_cancelled_without_metadata = True
        elif was_in_flight and not response_id:
            self._unmatched_cancelled_without_metadata = True

        self._active_response_id = None
        self._active_item_id = None
        self._active_content_index = 0
        self._active_response_stream_id = None
        self._active_response_handle = None
        self._active_received_bytes = 0
        self._last_playback_stream_id = None
        self._last_playback_handle = None
        self._last_playback_item_id = None
        self._last_playback_content_index = 0
        self._last_playback_received_bytes = 0
        self._pending_turn_id = None
        self._pending_create_event_id = None
        self._response_in_flight = False

        played_ms: int | None = None
        if stream_id:
            if is_sync_output_port(self.audio_playback_manager):
                played_ms = self.audio_playback_manager.get_played_ms(stream_id)
            elif isinstance(self.audio_playback_manager, SupportsStreamTiming):
                played_ms = self.audio_playback_manager.get_stream_played_ms(stream_id)

        return CancelSnapshot(
            had_in_flight=had_in_flight,
            response_id=response_id,
            item_id=item_id,
            content_index=content_index,
            stream_id=stream_id,
            played_ms=played_ms,
            received_ms=self._bytes_to_ms(received_bytes),
            stream_handle=stream_handle,
        )

    async def clear_snapshot(self, snapshot: CancelSnapshot) -> None:
        if snapshot.stream_id:
            await self._stop_stream_and_get_played_ms(
                snapshot.stream_id, snapshot.stream_handle
            )

    async def reset_for_new_socket(self, *, keep_finished: bool = True) -> None:
        """Clears per-socket response tracking and closes an unfinished playback stream.

        Audio that was fully received plays on across a socket rotation. It keeps its
        handle and owner, so an interruption or a withdrawal still stops it, but not
        its item id: the new socket has no such item to truncate.
        """
        active = self._active_response_stream_id is not None
        stream_id = self._active_response_stream_id or self._last_playback_stream_id
        stream_handle = (
            self._active_response_handle if active else self._last_playback_handle
        )
        if keep_finished and not active and stream_id is not None:
            stream_id = stream_handle = None
        else:
            self.owner_key = None
            self._last_playback_stream_id = None
            self._last_playback_handle = None
        self._active_response_id = None
        self._active_item_id = None
        self._active_content_index = 0
        self._active_response_stream_id = None
        self._active_response_handle = None
        self._active_received_bytes = 0
        self._last_playback_item_id = None
        self._last_playback_content_index = 0
        self._last_playback_received_bytes = 0
        self._pending_turn_id = None
        self._pending_create_event_id = None
        self._response_in_flight = False
        self._unmatched_cancelled_without_metadata = False
        self._suppressed_response_order.clear()
        self._suppressed_response_ids.clear()
        self._suppressed_turn_order.clear()
        self._suppressed_turn_ids.clear()

        if stream_id:
            await self._stop_stream_and_get_played_ms(stream_id, stream_handle)

    # --- Event Dispatch ---

    async def dispatch_event(self, event: RealtimeEvent) -> None:
        """Dispatches an incoming GA OpenAI RealtimeServerEvent to its handler."""
        event_type = _get_field(event, "type", None)
        logger.debug("Dispatching OpenAI event: %s", event_type)

        handler = self.EVENT_HANDLERS.get(event_type)

        try:
            if handler:
                await handler(event)
            else:
                logger.debug("Unhandled OpenAI event type=%s", event_type)
        except Exception:
            logger.error("Error handling OpenAI event type=%s", event_type)

    async def _handle_noop_debug(self, event: RealtimeEvent) -> None:
        logger.debug("OpenAI lifecycle event type=%s", _get_field(event, "type"))

    def _emit_turn_error(self, code: str) -> None:
        if self.on_turn_error is None:
            return
        try:
            self.on_turn_error(code)
        except Exception as exc:
            log_unexpected(
                logger,
                "Error in OpenAI on_turn_error callback",
                exc=exc,
                level=logging.ERROR,
            )

    async def _handle_error(self, event: RealtimeEvent) -> None:
        details = _get_field(event, "error")
        code = _get_field(details, "code")
        event_id = _get_field(details, "event_id")
        had_pending = self._pending_turn_id is not None or self._response_in_flight
        if event_id and event_id == self._pending_create_event_id:
            self.clear_unstarted_response_request(self._pending_turn_id)
        log = logger.info if code in _BENIGN_ERROR_CODES else logger.error
        log("OpenAI error code=%s event_id=%s", code, event_id)
        if Config.LOG_PROVIDER_CONTENT:
            logger.debug("OpenAI error message=%s", _get_field(details, "message"))
        if code not in _BENIGN_ERROR_CODES and had_pending:
            self._emit_turn_error(code if isinstance(code, str) and code else "error")

    def _reject_late_response(self, response_id: str) -> None:
        self._suppress_response_id(response_id)
        if self.cancel_late:
            self.cancel_late(response_id)

    async def _handle_response_created(self, event: RealtimeEvent) -> None:
        """Handles GA `response.created` events with client turn metadata correlation."""
        response = _get_field(event, "response", None)
        response_id = _get_field(response, "id", None) if response is not None else None
        if not response_id:
            logger.warning("response.created event missing response.id")
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                "Ignoring response.created for already suppressed response '%s'.",
                response_id,
            )
            return

        metadata = _get_field(response, "metadata", None)
        turn_id = (
            metadata.get("voicecord_turn_id") if isinstance(metadata, dict) else None
        )

        if turn_id is not None:
            if turn_id in self._suppressed_turn_ids:
                self._reject_late_response(response_id)
                logger.info(
                    "Suppressing response '%s' matching cancelled turn '%s'.",
                    response_id,
                    turn_id,
                )
                return
            if self._pending_turn_id == turn_id:
                self._pending_turn_id = None
                self._pending_create_event_id = None
        elif self._unmatched_cancelled_without_metadata:
            self._unmatched_cancelled_without_metadata = False
            self._reject_late_response(response_id)
            logger.info(
                "Suppressing metadata-less response '%s' due to prior cancellation.",
                response_id,
            )
            return

        if turn_id is None:
            self._pending_turn_id = None
            self._pending_create_event_id = None
        self._active_response_id = response_id
        self._response_in_flight = True
        logger.debug("OpenAI response created: response_id='%s'", response_id)

    async def _handle_response_output_audio_delta(self, event: RealtimeEvent) -> None:
        """Handles GA `response.output_audio.delta` events containing PCM audio chunks."""
        base64_audio_chunk: str | None = _get_field(event, "delta", None)
        item_id: str | None = _get_field(event, "item_id", None)
        response_id: str | None = _get_field(event, "response_id", None)
        content_index_raw = _get_field(event, "content_index", 0)
        content_index: int = (
            content_index_raw if isinstance(content_index_raw, int) else 0
        )

        if not (base64_audio_chunk and item_id is not None and response_id is not None):
            logger.warning(
                "response.output_audio.delta event with missing fields "
                "(delta, item_id, or response_id)"
            )
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                "Dropping stale audio delta for suppressed response '%s'.", response_id
            )
            return

        if (
            self._unmatched_cancelled_without_metadata
            and self._active_response_id != response_id
        ):
            self._unmatched_cancelled_without_metadata = False
            self._reject_late_response(response_id)
            logger.info(
                "Dropping stale audio delta for unassigned cancelled response '%s'.",
                response_id,
            )
            return

        # Record active response identity before awaiting decode so a concurrent
        # cancel_active_response() knows the exact response_id to suppress and cancel.
        self._active_response_id = response_id
        self._active_item_id = item_id
        self._active_content_index = content_index
        self._response_in_flight = True

        try:
            decoded_audio = await decode_base64_to_pcm_async(base64_audio_chunk)
        except (ValueError, TypeError):
            logger.error("Invalid base64 audio data for response '%s'", response_id)
            return
        except Exception as exc:
            log_unexpected(
                logger,
                "Error decoding audio chunk for response '%s'",
                response_id,
                exc=exc,
                level=logging.ERROR,
            )
            return

        # Re-check after awaiting executor decode in case cancellation happened concurrently.
        if response_id in self._suppressed_response_ids:
            logger.debug(
                "Dropping decoded audio delta for suppressed response '%s'.",
                response_id,
            )
            return

        current_event_stream_id = f"{response_id}-{item_id}"

        if self._active_response_stream_id != current_event_stream_id:
            self._active_response_stream_id = current_event_stream_id
            self._active_response_handle = None
            self._active_received_bytes = 0
            self._last_playback_stream_id = current_event_stream_id
            self._last_playback_handle = None
            self._last_playback_item_id = item_id
            self._last_playback_content_index = content_index
            self._last_playback_received_bytes = 0
            logger.info(
                "OpenAIEventHandlerAdapter: Starting new audio stream '%s' for response.output_audio.delta.",
                self._active_response_stream_id,
            )
            if is_sync_output_port(self.audio_playback_manager):
                started = self.audio_playback_manager.begin(
                    self._active_response_stream_id,
                    self.response_audio_format,
                    profile=OutputProfile.TURN,
                )
            else:
                started = await self.audio_playback_manager.start_new_audio_stream(
                    self._active_response_stream_id, self.response_audio_format
                )
            if (
                isinstance(started, PlaybackStreamHandle)
                and self._active_response_stream_id == current_event_stream_id
                and response_id not in self._suppressed_response_ids
            ):
                self._active_response_handle = started
                self._last_playback_handle = started

        # Re-check after start_new_audio_stream in case cancellation occurred during await.
        if (
            response_id in self._suppressed_response_ids
            or self._active_response_stream_id != current_event_stream_id
        ):
            logger.debug(
                "Skipping audio chunk enqueue after concurrent stream change/cancel for response '%s'.",
                response_id,
            )
            return

        self._active_received_bytes += len(decoded_audio)
        self._last_playback_received_bytes = self._active_received_bytes

        try:
            if is_sync_output_port(self.audio_playback_manager):
                if self._active_response_handle is not None:
                    self.audio_playback_manager.enqueue(
                        self._active_response_handle, decoded_audio
                    )
            elif self._active_response_handle is not None:
                await self.audio_playback_manager.add_audio_chunk(
                    decoded_audio, handle=self._active_response_handle
                )
            else:
                await self.audio_playback_manager.add_audio_chunk(decoded_audio)
        except Exception as exc:
            log_unexpected(
                logger,
                "Error adding audio chunk for stream '%s'",
                current_event_stream_id,
                exc=exc,
                level=logging.ERROR,
            )

    async def _handle_response_output_audio_done(self, event: RealtimeEvent) -> None:
        """Handles GA `response.output_audio.done` events."""
        item_id: str | None = _get_field(event, "item_id", None)
        response_id: str | None = _get_field(event, "response_id", None)

        if item_id is None or response_id is None:
            logger.warning(
                "response.output_audio.done event with missing fields "
                "(item_id or response_id)"
            )
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                "Ignoring response.output_audio.done for suppressed response '%s'.",
                response_id,
            )
            return

        event_stream_id = f"{response_id}-{item_id}"
        logger.info(
            "OpenAIEventHandlerAdapter: Received output_audio.done for stream '%s' (Current active: '%s')",
            event_stream_id,
            self._active_response_stream_id,
        )

        if self._active_response_stream_id == event_stream_id:
            handle = self._active_response_handle
            self._active_response_stream_id = None
            self._active_response_handle = None
            if is_sync_output_port(self.audio_playback_manager):
                if handle is not None:
                    self.audio_playback_manager.end_stream(handle)
            elif handle is not None:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=event_stream_id, handle=handle
                )
            else:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=event_stream_id
                )
        else:
            logger.debug(
                "OpenAIEventHandlerAdapter: Received output_audio.done for stream '%s', but current active stream is '%s'. Ignoring.",
                event_stream_id,
                self._active_response_stream_id,
            )

    async def _handle_response_done(self, event: RealtimeEvent) -> None:
        """Handles GA `response.done` events (completed, cancelled, failed, incomplete)."""
        response = _get_field(event, "response", None)
        response_id: str | None = (
            _get_field(response, "id", None) if response is not None else None
        )
        status: str | None = (
            _get_field(response, "status", None) if response is not None else None
        )
        logger.debug("OpenAI response_id=%s status=%s", response_id, status)

        if status == "cancelled" and response_id:
            self._suppress_response_id(response_id)

        if (
            status in ("failed", "incomplete")
            and response_id not in self._suppressed_response_ids
        ):
            details = _get_field(response, "status_details")
            err = _get_field(details, "error") if details is not None else None
            code = (
                (_get_field(err, "code") if err is not None else None)
                or (_get_field(details, "reason") if details is not None else None)
                or status
            )
            self._emit_turn_error(str(code))

        stream_to_end: str | None = None
        handle_to_end: PlaybackStreamHandle | None = None
        if self._active_response_stream_id and (
            response_id is None
            or self._active_response_id == response_id
            or self._active_response_stream_id.startswith(f"{response_id}-")
        ):
            stream_to_end = self._active_response_stream_id
            handle_to_end = self._active_response_handle
            self._active_response_stream_id = None
            self._active_response_handle = None

        if response_id is None or self._active_response_id == response_id:
            self._active_response_id = None
            self._active_item_id = None
            self._active_content_index = 0
            self._active_received_bytes = 0
            self._response_in_flight = False
        elif (
            self._active_response_id is None
            and response_id in self._suppressed_response_ids
        ):
            # Terminal event for a previously suppressed response.
            pass

        if stream_to_end:
            if is_sync_output_port(self.audio_playback_manager):
                if handle_to_end is not None:
                    self.audio_playback_manager.end_stream(handle_to_end)
            elif handle_to_end is not None:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=stream_to_end, handle=handle_to_end
                )
            else:
                await self.audio_playback_manager.end_audio_stream(
                    stream_id_override=stream_to_end
                )
