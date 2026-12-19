"""
OpenAI Realtime API Manager (GA).

Coordinates connection management, single-socket manual push-to-talk audio
submission (`append` -> `commit` -> `response.create` with turn correlation
metadata and input-buffer residue cleanup), cancellation with AudioSource-tracked
conversation item truncation, and GA event handling.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection

from src.ai_services.base_manager import BaseRealtimeManager
from src.ai_services.interface import ShouldAbort, TurnSendResult
from src.audio.contracts import OutputPort
from src.audio.processing import encode_pcm_to_base64_async
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

from .config import (
    OPENAI_MAX_AUDIO_CHUNK_BYTES,
    OPENAI_REQUEST_TIMEOUT,
    OPENAI_SERVICE_INITIAL_SESSION_DATA,
    OPENAI_SERVICE_RESPONSE_CREATION_DATA,
    OPENAI_SESSION_SETUP_TIMEOUT,
)
from .connection import OpenAIRealtimeConnection
from .event_mapper import CancelSnapshot, OpenAIEventHandlerAdapter, _get_field

logger = get_logger(__name__)


def _never_abort() -> bool:
    return False


class OpenAIRealtimeManager(BaseRealtimeManager):
    """Manages interactions with the OpenAI GA Realtime API."""

    def __init__(
        self,
        audio_playback_manager: OutputPort,
        service_config: dict[str, Any],
    ):
        super().__init__(audio_playback_manager, service_config)

        self._openai_client: AsyncOpenAI = AsyncOpenAI(api_key=self._api_key)
        self._turn_lock = asyncio.Lock()
        self._commit: tuple[str, asyncio.Future[bool]] | None = None
        self._writing_owner: object = None
        self._controls: set[asyncio.Task[bool]] = set()
        self._control_lock = asyncio.Lock()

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
        self._event_handler_adapter.cancel_late = self._cancel_late
        self._connection_handler_inst: OpenAIRealtimeConnection = (
            OpenAIRealtimeConnection(
                client=self._openai_client,
                model_name=self._model_name,
                initial_session_data=initial_session_data,
                setup_timeout=setup_timeout,
                on_socket_reset=self._handle_socket_reset,
            )
        )

    def set_turn_error_listener(
        self, callback: Callable[[str], None] | None
    ) -> None:
        """Register a listener invoked with safe error codes on failed turns."""
        self._event_handler_adapter.on_turn_error = callback

    @property
    def _connection_handler(self) -> OpenAIRealtimeConnection:
        return self._connection_handler_inst

    @property
    def _event_callback(self) -> Callable[[Any], Awaitable[None]]:
        return self._dispatch

    def _resolve_commit(self, accepted: bool) -> None:
        if self._commit and not self._commit[1].done():
            self._commit[1].set_result(accepted)

    async def _dispatch(self, event: Any) -> None:
        if self._commit:
            kind = _get_field(event, "type")
            if kind == "input_audio_buffer.committed":
                self._resolve_commit(True)
            elif (
                kind == "error"
                and _get_field(_get_field(event, "error"), "event_id")
                == self._commit[0]
            ):
                self._resolve_commit(False)
        await self._event_handler_adapter.dispatch_event(event)

    async def _handle_socket_reset(self) -> None:
        self._resolve_commit(False)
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

    async def send_audio_turn(
        self,
        audio_data: bytes,
        should_abort: ShouldAbort = None,
        *,
        owner_key: object = None,
    ) -> TurnSendResult:
        """Serialize turns. A commit acknowledgement has no client correlation ID."""
        aborted = should_abort or _never_abort
        if aborted():
            return TurnSendResult.ABORTED
        if not audio_data:
            return TurnSendResult.FAILED
        async with self._turn_lock:
            await self._drain_controls()
            if not self.is_connected():
                await self.wait_for_quarantine_reconnect()
            if aborted():
                return TurnSendResult.ABORTED
            conn = await self._get_active_conn()
            if conn is None:
                return TurnSendResult.FAILED
            self._writing_owner = owner_key
            try:
                return await self._write_turn(conn, audio_data, aborted, owner_key)
            finally:
                self._writing_owner = None

    async def _write_turn(self, conn, audio, aborted, owner_key) -> TurnSendResult:
        turn_id = uuid.uuid4().hex
        started = sent = registered = False
        adapter = self._event_handler_adapter

        def current() -> bool:
            return (
                self.is_connected()
                and self._connection_handler.get_active_connection() is conn
            )

        try:
            for offset in range(0, len(audio), OPENAI_MAX_AUDIO_CHUNK_BYTES):
                if aborted():
                    return TurnSendResult.ABORTED
                data = await encode_pcm_to_base64_async(
                    audio[offset : offset + OPENAI_MAX_AUDIO_CHUNK_BYTES]
                )
                if not started:
                    await self._drain_controls()
                if aborted():
                    return TurnSendResult.ABORTED
                if not current():
                    return TurnSendResult.FAILED
                # A failed first write may already have reached the server.
                started = True
                async with asyncio.timeout(self._request_timeout):
                    await conn.input_audio_buffer.append(audio=data)

            if aborted():
                return TurnSendResult.ABORTED
            if not current():
                return TurnSendResult.FAILED
            commit_id = f"commit-{turn_id}"
            waiter = asyncio.get_running_loop().create_future()
            self._commit = commit_id, waiter
            try:
                async with asyncio.timeout(self._request_timeout):
                    await conn.input_audio_buffer.commit(event_id=commit_id)
                    if aborted():
                        return TurnSendResult.ABORTED
                    if not current():
                        return TurnSendResult.FAILED
                    accepted = await waiter
            finally:
                waiter.cancel()
                self._commit = None
            if aborted():
                return TurnSendResult.ABORTED
            if not accepted or not current():
                return TurnSendResult.FAILED

            base = self._service_config.get(
                "response_creation_data", OPENAI_SERVICE_RESPONSE_CREATION_DATA
            )
            metadata = {**(base.get("metadata") or {}), "voicecord_turn_id": turn_id}
            event_id = f"resp-create-{turn_id}"
            adapter.register_pending_turn(turn_id, event_id, owner_key=owner_key)
            registered = True
            async with asyncio.timeout(self._request_timeout):
                await conn.response.create(
                    response={**base, "metadata": metadata}, event_id=event_id
                )
            if aborted():
                return TurnSendResult.ABORTED
            if not current():
                return TurnSendResult.FAILED
            sent = True
            return TurnSendResult.SENT
        except Exception as exc:
            logger.error("OpenAI turn_id=%s failed (%s)", turn_id, type(exc).__name__)
            return TurnSendResult.FAILED
        finally:
            if (
                started
                and not sent
                and self._connection_handler.get_active_connection() is conn
            ):
                if registered:
                    snapshot = adapter.suppress_owner(owner_key)
                    if snapshot and snapshot.stream_id:
                        self._queue_control(conn, snapshot)
                self._connection_handler.request_reconnect()

    async def aclose(self) -> None:
        """Closes the underlying AsyncOpenAI HTTP client after final teardown."""
        close = getattr(self._openai_client, "close", None)
        if close is None:
            return
        try:
            await close()
        except Exception as exc:
            log_unexpected(logger, "Error closing AsyncOpenAI client", exc=exc, level=logging.ERROR)

    async def _drain_controls(self) -> None:
        while self._controls:
            await asyncio.wait(tuple(self._controls))

    def _queue_control(self, conn, snapshot: CancelSnapshot) -> asyncio.Task[bool]:
        task = asyncio.create_task(self._finish_cancel(conn, snapshot))
        self._controls.add(task)
        task.add_done_callback(self._controls.discard)
        return task

    def _cancel_late(self, response_id: str) -> None:
        conn = self._connection_handler.get_active_connection()
        if conn and self.is_connected():
            self._queue_control(
                conn, CancelSnapshot(True, response_id, None, 0, None, None, 0)
            )

    def suppress_owner(self, owner_key: object = None) -> asyncio.Task[bool] | None:
        """Fence event delivery now and publish a control barrier before returning."""
        if owner_key is not None and owner_key == self._writing_owner:
            self._resolve_commit(False)
        snapshot = self._event_handler_adapter.suppress_owner(owner_key)
        if snapshot and (snapshot.had_in_flight or snapshot.stream_id):
            return self._queue_control(
                self._connection_handler.get_active_connection(), snapshot
            )
        return None

    async def cancel_ongoing_response(self) -> bool:
        task = self.suppress_owner()
        return await asyncio.shield(task) if task else True

    async def _finish_cancel(self, conn, snapshot: CancelSnapshot) -> bool:
        def current() -> bool:
            return (
                conn is not None
                and self.is_connected()
                and self._connection_handler.get_active_connection() is conn
            )

        async with self._control_lock:
            try:
                await self._event_handler_adapter.clear_snapshot(snapshot)
                if not current():
                    return False
                async with asyncio.timeout(self._request_timeout):
                    if snapshot.had_in_flight:
                        if snapshot.response_id:
                            await conn.response.cancel(response_id=snapshot.response_id)
                        else:
                            await conn.response.cancel()
                    played = snapshot.played_ms
                    if (
                        current()
                        and snapshot.item_id
                        and played is not None
                        and (snapshot.had_in_flight or played < snapshot.received_ms)
                    ):
                        await conn.conversation.item.truncate(
                            item_id=snapshot.item_id,
                            content_index=snapshot.content_index,
                            audio_end_ms=min(played, snapshot.received_ms or played),
                        )
                return True
            except (Exception, asyncio.CancelledError) as exc:
                if current():
                    self._connection_handler.request_reconnect()
                if isinstance(exc, asyncio.CancelledError):
                    raise
                logger.warning("OpenAI interruption failed (%s)", type(exc).__name__)
                return False

    async def disconnect(self) -> None:
        for task in tuple(self._controls):
            task.cancel()
        await super().disconnect()
        await self._drain_controls()
        await self._handle_socket_reset()
