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

from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from openai.types.realtime import (
    RealtimeError,
    RealtimeServerEvent,
    RealtimeSessionCreateRequest,
)

from src.audio.playback import AudioPlaybackManager
from src.audio.processing import decode_base64_to_pcm_async
from src.config.config import Config
from src.utils.logger import get_logger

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


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely read an attribute or dictionary key from a Pydantic model or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _serialize_event(event: Any) -> str:
    """Best-effort serialization of a Realtime event for diagnostic logs."""
    if hasattr(event, "model_dump_json"):
        return event.model_dump_json(indent=2)
    return str(event)


class OpenAIEventHandlerAdapter:
    """
    Handles and processes GA events received from the OpenAI Realtime API.
    """

    def __init__(
        self,
        audio_playback_manager: AudioPlaybackManager,
        response_audio_format: tuple[int, int],
    ):
        """Initializes the OpenAIEventHandlerAdapter."""
        self.audio_playback_manager: AudioPlaybackManager = audio_playback_manager
        self.response_audio_format: tuple[int, int] = response_audio_format

        self._active_response_id: str | None = None
        self._active_item_id: str | None = None
        self._active_content_index: int = 0
        self._active_response_stream_id: str | None = None
        self._active_received_bytes: int = 0
        # Tracks the most recent playable item even after response.done finishes,
        # so interrupting buffered local playback can still truncate the unplayed tail.
        self._last_playback_stream_id: str | None = None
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
            "session.created": self._handle_session_created,
            "session.updated": self._handle_session_updated,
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
        self, turn_id: str, create_event_id: str | None = None
    ) -> None:
        """Records a newly sent `response.create` turn with its correlation IDs."""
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

    async def _stop_stream_and_get_played_ms(self, stream_id: str) -> int | None:
        """Clears queued chunks and stops local playback, returning AudioSource-tracked ms."""
        clear_fn = getattr(self.audio_playback_manager, "clear_stream_playback", None)
        if callable(clear_fn):
            return await clear_fn(stream_id)
        await self.audio_playback_manager.end_audio_stream(stream_id_override=stream_id)
        get_ms = getattr(self.audio_playback_manager, "get_stream_played_ms", None)
        if callable(get_ms):
            return get_ms(stream_id)
        return None

    async def cancel_active_response(self) -> CancelSnapshot:
        """Suppresses active/in-flight generation, stops local playback, and returns truncate metadata."""
        had_in_flight = self.has_in_flight_response()
        response_id = self._active_response_id
        stream_id = self._active_response_stream_id or self._last_playback_stream_id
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
        self._active_received_bytes = 0
        self._last_playback_stream_id = None
        self._last_playback_item_id = None
        self._last_playback_content_index = 0
        self._last_playback_received_bytes = 0
        self._pending_turn_id = None
        self._pending_create_event_id = None
        self._response_in_flight = False

        played_ms: int | None = None
        if stream_id:
            played_ms = await self._stop_stream_and_get_played_ms(stream_id)

        return CancelSnapshot(
            had_in_flight=had_in_flight,
            response_id=response_id,
            item_id=item_id,
            content_index=content_index,
            stream_id=stream_id,
            played_ms=played_ms,
            received_ms=self._bytes_to_ms(received_bytes),
        )

    async def reset_for_new_socket(self) -> None:
        """Clears per-socket response tracking and closes any orphaned playback stream."""
        stream_id = self._active_response_stream_id or self._last_playback_stream_id
        self._active_response_id = None
        self._active_item_id = None
        self._active_content_index = 0
        self._active_response_stream_id = None
        self._active_received_bytes = 0
        self._last_playback_stream_id = None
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
            await self._stop_stream_and_get_played_ms(stream_id)

    # --- Event Dispatch ---

    async def dispatch_event(self, event: RealtimeEvent) -> None:
        """Dispatches an incoming GA OpenAI RealtimeServerEvent to its handler."""
        event_type = _get_field(event, "type", None)
        logger.debug(f"Dispatching OpenAI event: {event_type}")

        handler = self.EVENT_HANDLERS.get(event_type)

        try:
            if handler:
                await handler(event)
            else:
                logger.warning(
                    f"No handler found for OpenAI event type: {event_type}. "
                    f"Event data: {_serialize_event(event)}"
                )
        except Exception:
            logger.exception(f"Error in handler for OpenAI event type {event_type}")

    async def _handle_noop_debug(self, event: RealtimeEvent) -> None:
        """Logs expected non-playback GA lifecycle events at debug level."""
        logger.debug(f"OpenAI lifecycle event: {_get_field(event, 'type', None)}")

    async def _handle_error(self, event: RealtimeEvent) -> None:
        """Handles GA `error` events from the OpenAI Realtime API."""
        error_details = _get_field(event, "error", None)
        if error_details is not None and (
            isinstance(error_details, RealtimeError)
            or _get_field(error_details, "message", None) is not None
        ):
            err_type = _get_field(error_details, "type", None)
            err_code = _get_field(error_details, "code", None)
            err_message = _get_field(error_details, "message", None)
            err_param = _get_field(error_details, "param", None)
            err_event_id = _get_field(error_details, "event_id", None)
            if (
                err_event_id is not None
                and self._pending_create_event_id is not None
                and err_event_id == self._pending_create_event_id
            ):
                self.clear_unstarted_response_request(self._pending_turn_id)

            if err_code in _BENIGN_ERROR_CODES:
                logger.info(
                    f"Expected OpenAI Realtime control notice: Code='{err_code}', "
                    f"Message='{err_message}', EventID='{err_event_id}'"
                )
            else:
                logger.error(
                    f"OpenAI Realtime API Error: Type='{err_type}', Code='{err_code}', "
                    f"Message='{err_message}', Param='{err_param}', EventID='{err_event_id}'"
                )
        else:
            logger.error(
                f"OpenAI Realtime API Error event received with unexpected structure: "
                f"{_serialize_event(event)}"
            )

    async def _handle_session_created(self, event: RealtimeEvent) -> None:
        """Handles GA `session.created` events."""
        session_details = _get_field(event, "session", None)
        if session_details is not None and (
            isinstance(session_details, RealtimeSessionCreateRequest)
            or _get_field(session_details, "type", None) is not None
        ):
            session_id = _get_field(session_details, "id", None)
            session_type = _get_field(session_details, "type", None)
            model = _get_field(session_details, "model", None)
            logger.info(
                f"OpenAI Session Created: Type='{session_type}', Model='{model}', ID='{session_id}'"
            )
        else:
            logger.warning(
                f"session.created event with unexpected structure: {_serialize_event(event)}"
            )

    async def _handle_session_updated(self, event: RealtimeEvent) -> None:
        """Handles GA `session.updated` events."""
        session_details = _get_field(event, "session", None)
        if session_details is not None and (
            isinstance(session_details, RealtimeSessionCreateRequest)
            or _get_field(session_details, "type", None) is not None
        ):
            session_id = _get_field(session_details, "id", None)
            session_type = _get_field(session_details, "type", None)
            modalities = _get_field(session_details, "output_modalities", None)
            logger.info(
                f"OpenAI Session Updated: Type='{session_type}', "
                f"OutputModalities={modalities}, ID='{session_id}'"
            )
        else:
            logger.warning(
                f"session.updated event with unexpected structure: {_serialize_event(event)}"
            )

    async def _handle_response_created(self, event: RealtimeEvent) -> None:
        """Handles GA `response.created` events with client turn metadata correlation."""
        response = _get_field(event, "response", None)
        response_id = _get_field(response, "id", None) if response is not None else None
        if not response_id:
            logger.warning(
                f"response.created event missing response.id: {_serialize_event(event)}"
            )
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                f"Ignoring response.created for already suppressed response '{response_id}'."
            )
            return

        metadata = _get_field(response, "metadata", None)
        turn_id = (
            metadata.get("voicecord_turn_id") if isinstance(metadata, dict) else None
        )

        if turn_id is not None:
            if turn_id in self._suppressed_turn_ids:
                self._suppress_response_id(response_id)
                logger.info(
                    f"Suppressing response '{response_id}' matching cancelled turn '{turn_id}'."
                )
                return
            if self._pending_turn_id == turn_id:
                self._pending_turn_id = None
                self._pending_create_event_id = None
        elif self._unmatched_cancelled_without_metadata:
            self._unmatched_cancelled_without_metadata = False
            self._suppress_response_id(response_id)
            logger.info(
                f"Suppressing metadata-less response '{response_id}' due to prior cancellation."
            )
            return

        self._active_response_id = response_id
        self._response_in_flight = True
        logger.debug(f"OpenAI response created: response_id='{response_id}'")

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
                f"response.output_audio.delta event with missing fields "
                f"(delta, item_id, or response_id): {_serialize_event(event)}"
            )
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                f"Dropping stale audio delta for suppressed response '{response_id}'."
            )
            return

        if (
            self._unmatched_cancelled_without_metadata
            and self._active_response_id != response_id
        ):
            self._unmatched_cancelled_without_metadata = False
            self._suppress_response_id(response_id)
            logger.info(
                f"Dropping stale audio delta for unassigned cancelled response '{response_id}'."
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
        except (ValueError, TypeError) as e:
            logger.error(
                f"Invalid base64 audio data for response '{response_id}': {e}"
            )
            return
        except Exception:
            logger.exception(f"Error decoding audio chunk for response '{response_id}'")
            return

        # Re-check after awaiting executor decode in case cancellation happened concurrently.
        if response_id in self._suppressed_response_ids:
            logger.debug(
                f"Dropping decoded audio delta for suppressed response '{response_id}'."
            )
            return

        current_event_stream_id = f"{response_id}-{item_id}"

        if self._active_response_stream_id != current_event_stream_id:
            self._active_response_stream_id = current_event_stream_id
            self._active_received_bytes = 0
            self._last_playback_stream_id = current_event_stream_id
            self._last_playback_item_id = item_id
            self._last_playback_content_index = content_index
            self._last_playback_received_bytes = 0
            logger.info(
                f"OpenAIEventHandlerAdapter: Starting new audio stream "
                f"'{self._active_response_stream_id}' for response.output_audio.delta."
            )
            await self.audio_playback_manager.start_new_audio_stream(
                self._active_response_stream_id, self.response_audio_format
            )

        # Re-check after start_new_audio_stream in case cancellation occurred during await.
        if (
            response_id in self._suppressed_response_ids
            or self._active_response_stream_id != current_event_stream_id
        ):
            logger.debug(
                f"Skipping audio chunk enqueue after concurrent stream change/cancel "
                f"for response '{response_id}'."
            )
            return

        self._active_received_bytes += len(decoded_audio)
        self._last_playback_received_bytes = self._active_received_bytes

        try:
            await self.audio_playback_manager.add_audio_chunk(decoded_audio)
        except Exception:
            logger.exception(
                f"Error adding audio chunk for stream '{current_event_stream_id}'"
            )

    async def _handle_response_output_audio_done(self, event: RealtimeEvent) -> None:
        """Handles GA `response.output_audio.done` events."""
        item_id: str | None = _get_field(event, "item_id", None)
        response_id: str | None = _get_field(event, "response_id", None)

        if item_id is None or response_id is None:
            logger.warning(
                f"response.output_audio.done event with missing fields "
                f"(item_id or response_id): {_serialize_event(event)}"
            )
            return

        if response_id in self._suppressed_response_ids:
            logger.debug(
                f"Ignoring response.output_audio.done for suppressed response '{response_id}'."
            )
            return

        event_stream_id = f"{response_id}-{item_id}"
        logger.info(
            f"OpenAIEventHandlerAdapter: Received output_audio.done for stream "
            f"'{event_stream_id}' (Current active: '{self._active_response_stream_id}')"
        )

        if self._active_response_stream_id == event_stream_id:
            self._active_response_stream_id = None
            await self.audio_playback_manager.end_audio_stream(
                stream_id_override=event_stream_id
            )
        else:
            logger.debug(
                f"OpenAIEventHandlerAdapter: Received output_audio.done for stream "
                f"'{event_stream_id}', but current active stream is "
                f"'{self._active_response_stream_id}'. Ignoring."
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
        status_details = (
            _get_field(response, "status_details", None)
            if response is not None
            else None
        )

        if status == "failed":
            logger.error(
                f"OpenAI response '{response_id}' failed: status_details={status_details}"
            )
        elif status == "incomplete":
            logger.warning(
                f"OpenAI response '{response_id}' incomplete: status_details={status_details}"
            )
        else:
            logger.info(
                f"OpenAI response '{response_id}' finished with status='{status}'."
            )

        if status == "cancelled" and response_id:
            self._suppress_response_id(response_id)

        stream_to_end: str | None = None
        if self._active_response_stream_id and (
            response_id is None
            or self._active_response_id == response_id
            or self._active_response_stream_id.startswith(f"{response_id}-")
        ):
            stream_to_end = self._active_response_stream_id
            self._active_response_stream_id = None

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
            await self.audio_playback_manager.end_audio_stream(
                stream_id_override=stream_to_end
            )
