"""
OpenAI Realtime API Manager (GA).

Coordinates connection management, single-socket manual push-to-talk audio
submission (`append` -> `commit` -> `response.create` with turn correlation
metadata and input-buffer residue cleanup), cancellation with AudioSource-tracked
conversation item truncation, and GA event handling.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection

from src.ai_services.base_manager import BaseRealtimeManager
from src.ai_services.interface import ShouldAbort, TurnSendResult
from src.audio.playback import AudioPlaybackManager
from src.audio.processing import encode_pcm_to_base64_async
from src.exceptions import AIServiceError
from src.utils.logger import get_logger

from .config import (
    OPENAI_MAX_AUDIO_CHUNK_BYTES,
    OPENAI_REQUEST_TIMEOUT,
    OPENAI_SERVICE_INITIAL_SESSION_DATA,
    OPENAI_SERVICE_RESPONSE_CREATION_DATA,
    OPENAI_SESSION_SETUP_TIMEOUT,
)
from .connection import OpenAIRealtimeConnection
from .event_mapper import OpenAIEventHandlerAdapter

logger = get_logger(__name__)


def _never_abort() -> bool:
    return False


class OpenAIRealtimeManager(BaseRealtimeManager):
    """Manages interactions with the OpenAI GA Realtime API."""

    def __init__(
        self,
        audio_playback_manager: AudioPlaybackManager,
        service_config: dict[str, Any],
    ):
        super().__init__(audio_playback_manager, service_config)

        self._openai_client: AsyncOpenAI = AsyncOpenAI(api_key=self._api_key)
        self._turn_lock = asyncio.Lock()
        self._input_buffer_dirty: bool = False
        self._staged_input_conn: AsyncRealtimeConnection | None = None

        connection_timeout = float(self._service_config.get("connection_timeout", 30.0))
        configured_setup_timeout = float(
            self._service_config.get(
                "session_setup_timeout", OPENAI_SESSION_SETUP_TIMEOUT
            )
        )
        setup_timeout = min(configured_setup_timeout, connection_timeout)
        self._request_timeout: float = float(
            self._service_config.get("request_timeout", OPENAI_REQUEST_TIMEOUT)
        )
        initial_session_data: dict[str, Any] = self._service_config.get(
            "initial_session_data", OPENAI_SERVICE_INITIAL_SESSION_DATA
        )

        self._event_handler_adapter: OpenAIEventHandlerAdapter = (
            OpenAIEventHandlerAdapter(
                audio_playback_manager=self._audio_playback_manager,
                response_audio_format=self.response_audio_format,
            )
        )
        self._connection_handler_inst: OpenAIRealtimeConnection = (
            OpenAIRealtimeConnection(
                client=self._openai_client,
                model_name=self._model_name,
                initial_session_data=initial_session_data,
                setup_timeout=setup_timeout,
                on_socket_reset=self._handle_socket_reset,
            )
        )

    @property
    def _connection_handler(self) -> OpenAIRealtimeConnection:
        return self._connection_handler_inst

    @property
    def _event_callback(self) -> Callable[[Any], Awaitable[None]]:
        return self._event_handler_adapter.dispatch_event

    async def _handle_socket_reset(self) -> None:
        """Clears per-socket buffer state and resets adapter playback/turn state."""
        self._input_buffer_dirty = False
        self._staged_input_conn = None
        await self._event_handler_adapter.reset_for_new_socket()

    async def _post_connect_hook(self) -> bool:
        """No-op: per-socket `session.update` and `session.updated` validation run
        inside `OpenAIRealtimeConnection._connection_logic()` prior to readiness."""
        return True

    async def _get_active_conn(self) -> AsyncRealtimeConnection | None:
        """Helper to get the active validated connection object if connected."""
        if self.is_connected():
            conn = self._connection_handler.get_active_connection()
            if conn:
                return conn
            logger.warning(
                "_get_active_conn: is_connected() is True, but get_active_connection() returned None."
            )
        return None

    async def _clear_input_buffer(self, conn: AsyncRealtimeConnection) -> bool:
        """Clears any uncommitted audio residue on `conn` if it is still active."""
        if self._connection_handler.get_active_connection() is not conn:
            self._input_buffer_dirty = False
            self._staged_input_conn = None
            return False

        try:
            await asyncio.wait_for(
                conn.input_audio_buffer.clear(),
                timeout=self._request_timeout,
            )
            self._input_buffer_dirty = False
            self._staged_input_conn = None
            logger.debug("Cleared OpenAI input_audio_buffer residue.")
            return True
        except TimeoutError:
            logger.warning(
                f"Timed out clearing OpenAI input_audio_buffer after {self._request_timeout:.1f}s."
            )
            return False
        except Exception:
            logger.exception("Error clearing OpenAI input_audio_buffer")
            return False

    async def _append_pcm_on_conn(
        self,
        conn: AsyncRealtimeConnection,
        audio_data: bytes,
        should_abort: Callable[[], bool] = _never_abort,
    ) -> TurnSendResult:
        """Sends sample-aligned base64 PCM chunks over a single pinned socket.

        Returns ABORTED as soon as `should_abort()` turns true; the caller then
        quarantines the socket if any chunk already reached it.
        """
        if not audio_data:
            logger.warning("Cannot send empty audio chunk to OpenAI.")
            return TurnSendResult.FAILED

        appended_any = False
        try:
            for offset in range(0, len(audio_data), OPENAI_MAX_AUDIO_CHUNK_BYTES):
                if should_abort():
                    return TurnSendResult.ABORTED
                if self._connection_handler.get_active_connection() is not conn:
                    logger.warning(
                        "Aborting OpenAI audio append: active socket changed mid-turn."
                    )
                    return TurnSendResult.FAILED
                chunk = audio_data[offset : offset + OPENAI_MAX_AUDIO_CHUNK_BYTES]
                audio_b64 = await encode_pcm_to_base64_async(chunk)
                if should_abort():
                    return TurnSendResult.ABORTED
                await asyncio.wait_for(
                    conn.input_audio_buffer.append(audio=audio_b64),
                    timeout=self._request_timeout,
                )
                appended_any = True
                self._input_buffer_dirty = True
                self._staged_input_conn = conn
            return TurnSendResult.SENT
        except TimeoutError:
            logger.error(
                f"Timed out sending input_audio_buffer.append after {self._request_timeout:.1f}s."
            )
            if appended_any:
                await self._clear_input_buffer(conn)
            return TurnSendResult.FAILED
        except AIServiceError:
            logger.exception("AI service error sending input_audio_buffer.append")
            if appended_any:
                await self._clear_input_buffer(conn)
            return TurnSendResult.FAILED
        except Exception:
            logger.exception("Unexpected error sending input_audio_buffer.append")
            if appended_any:
                await self._clear_input_buffer(conn)
            return TurnSendResult.FAILED

    async def _finalize_on_conn(
        self,
        conn: AsyncRealtimeConnection,
        should_abort: Callable[[], bool] = _never_abort,
    ) -> TurnSendResult:
        """Commits audio and requests an audio reply with turn correlation metadata.

        ABORTED here always means revoked input is staged or committed on
        `conn`, so the caller must quarantine the socket.
        """
        if should_abort():
            return TurnSendResult.ABORTED
        if self._connection_handler.get_active_connection() is not conn:
            logger.warning(
                "Aborting OpenAI finalize: active socket changed before commit."
            )
            return TurnSendResult.FAILED

        turn_id: str | None = None
        committed = False
        try:
            await asyncio.wait_for(
                conn.input_audio_buffer.commit(),
                timeout=self._request_timeout,
            )
            committed = True
            self._input_buffer_dirty = False
            self._staged_input_conn = None

            if should_abort():
                return TurnSendResult.ABORTED
            if self._connection_handler.get_active_connection() is not conn:
                logger.warning(
                    "Aborting OpenAI response.create: active socket changed after commit."
                )
                return TurnSendResult.FAILED

            base_response_data = self._service_config.get(
                "response_creation_data", OPENAI_SERVICE_RESPONSE_CREATION_DATA
            )
            turn_id = uuid.uuid4().hex
            create_event_id = f"resp-create-{turn_id}"
            merged_metadata = dict(base_response_data.get("metadata") or {})
            merged_metadata["voicecord_turn_id"] = turn_id
            response_payload = {**base_response_data, "metadata": merged_metadata}

            self._event_handler_adapter.register_pending_turn(turn_id, create_event_id)
            await asyncio.wait_for(
                conn.response.create(
                    response=response_payload,
                    event_id=create_event_id,
                ),
                timeout=self._request_timeout,
            )
            logger.info(
                f"Sent commit + response.create (turn_id={turn_id}, data={base_response_data})"
            )
            return TurnSendResult.SENT
        except TimeoutError:
            if turn_id is not None:
                self._event_handler_adapter.clear_unstarted_response_request(turn_id)
            if not committed and self._input_buffer_dirty:
                await self._clear_input_buffer(conn)
            logger.error(
                f"Timed out finalizing OpenAI input/response after {self._request_timeout:.1f}s."
            )
            return TurnSendResult.FAILED
        except Exception:
            if turn_id is not None:
                self._event_handler_adapter.clear_unstarted_response_request(turn_id)
            if not committed and self._input_buffer_dirty:
                await self._clear_input_buffer(conn)
            logger.exception("Error in finalize_input_and_request_response")
            return TurnSendResult.FAILED

    async def send_audio_turn(
        self, audio_data: bytes, should_abort: ShouldAbort = None
    ) -> TurnSendResult:
        """Atomically clears residue if needed, then runs `append` -> `commit` -> `response.create` on one socket.

        `should_abort` is polled before the lock, after it, after each base64
        encode and before every wire write. An abort before any audio reaches
        the socket leaves it healthy; an abort after partial input quarantines
        the socket (forced reconnect) so revoked audio is never committed or
        answered.
        """
        aborted = should_abort or _never_abort
        if aborted():
            return TurnSendResult.ABORTED
        if not self.is_connected():
            await self.wait_for_quarantine_reconnect()
            if aborted():
                return TurnSendResult.ABORTED
        quarantine: AsyncRealtimeConnection | None = None
        async with self._turn_lock:
            if aborted():
                return TurnSendResult.ABORTED
            conn = await self._get_active_conn()
            if not conn and await self.wait_for_quarantine_reconnect():
                if aborted():
                    return TurnSendResult.ABORTED
                conn = await self._get_active_conn()
            if not conn:
                logger.error("Cannot send audio turn: Not connected.")
                return TurnSendResult.FAILED
            if self._input_buffer_dirty and not await self._clear_input_buffer(conn):
                logger.error(
                    "Aborting OpenAI audio turn: failed to clear prior input buffer residue."
                )
                return TurnSendResult.FAILED
            result = await self._append_pcm_on_conn(conn, audio_data, aborted)
            if result is TurnSendResult.ABORTED:
                if self._input_buffer_dirty:
                    quarantine = conn
            elif result is TurnSendResult.SENT:
                result = await self._finalize_on_conn(conn, aborted)
                if result is TurnSendResult.ABORTED:
                    quarantine = conn
            if quarantine is not None:
                self._quarantine_socket(quarantine)
        return result

    def _quarantine_socket(self, conn: AsyncRealtimeConnection) -> None:
        """Forces a reconnect so partially submitted input on `conn` is discarded."""
        logger.warning("OpenAI audio turn aborted after partial upload; resetting socket.")
        self._input_buffer_dirty = False
        self._staged_input_conn = None
        if self._connection_handler.get_active_connection() is conn:
            self._connection_handler.request_reconnect()

    async def send_audio_chunk(self, audio_data: bytes) -> bool:
        """Sends raw 24 kHz mono PCM audio to OpenAI via `input_audio_buffer.append`."""
        async with self._turn_lock:
            conn = await self._get_active_conn()
            if not conn:
                logger.error("Cannot send audio chunk: Not connected.")
                return False
            return bool(await self._append_pcm_on_conn(conn, audio_data))

    async def finalize_input_and_request_response(self) -> bool:
        """Commits the buffered audio and requests an audio response on the same socket."""
        async with self._turn_lock:
            conn = await self._get_active_conn()
            if not conn:
                logger.error("Cannot finalize input and request response: Not connected.")
                return False
            if self._staged_input_conn is not None and self._staged_input_conn is not conn:
                logger.warning(
                    "Aborting OpenAI finalize: socket changed after staged audio append."
                )
                self._staged_input_conn = None
                self._input_buffer_dirty = False
                return False
            return bool(await self._finalize_on_conn(conn))

    async def aclose(self) -> None:
        """Closes the underlying AsyncOpenAI HTTP client after final teardown."""
        close = getattr(self._openai_client, "close", None)
        if close is None:
            return
        try:
            await close()
        except Exception:
            logger.exception("Error closing AsyncOpenAI client")

    async def cancel_ongoing_response(self) -> bool:
        """Stops playback, suppresses stale deltas, cancels active generation, and truncates."""
        snapshot = await self._event_handler_adapter.cancel_active_response()

        should_truncate = (
            snapshot.item_id is not None
            and snapshot.played_ms is not None
            and (
                snapshot.had_in_flight
                or (
                    snapshot.received_ms > 0
                    and snapshot.played_ms < snapshot.received_ms
                )
            )
        )

        if not snapshot.had_in_flight and not should_truncate:
            logger.debug("No in-flight OpenAI response or unplayed item to cancel.")
            return True

        conn = await self._get_active_conn()
        if not conn:
            logger.warning(
                "Stopped local OpenAI playback, but not connected to send cancel/truncate."
            )
            return False

        ok = True
        if snapshot.had_in_flight:
            try:
                if snapshot.response_id:
                    await asyncio.wait_for(
                        conn.response.cancel(response_id=snapshot.response_id),
                        timeout=self._request_timeout,
                    )
                    logger.info(
                        f"Sent response.cancel (response_id={snapshot.response_id})"
                    )
                else:
                    await asyncio.wait_for(
                        conn.response.cancel(),
                        timeout=self._request_timeout,
                    )
                    logger.info("Sent response.cancel for unassigned in-flight response")
            except TimeoutError:
                logger.error(
                    f"Timed out sending response.cancel after {self._request_timeout:.1f}s."
                )
                ok = False
            except Exception:
                logger.exception("Error sending response.cancel")
                ok = False

        if should_truncate and snapshot.item_id is not None and snapshot.played_ms is not None:
            audio_end_ms = (
                min(snapshot.played_ms, snapshot.received_ms)
                if snapshot.received_ms > 0
                else snapshot.played_ms
            )
            try:
                await asyncio.wait_for(
                    conn.conversation.item.truncate(
                        item_id=snapshot.item_id,
                        content_index=snapshot.content_index,
                        audio_end_ms=audio_end_ms,
                    ),
                    timeout=self._request_timeout,
                )
                logger.info(
                    f"Sent conversation.item.truncate (item_id={snapshot.item_id}, "
                    f"content_index={snapshot.content_index}, audio_end_ms={audio_end_ms})"
                )
            except TimeoutError:
                logger.error(
                    f"Timed out sending conversation.item.truncate after {self._request_timeout:.1f}s."
                )
                ok = False
            except Exception:
                logger.exception("Error sending conversation.item.truncate")
                ok = False

        return ok
