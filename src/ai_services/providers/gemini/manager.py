"""
Gemini Realtime API Manager.

Coordinates interactions with the Google Gemini Live API (`v1beta`):
- Explicit `http_options=types.HttpOptions(api_version="v1beta")`.
- Manual VAD push-to-talk turn sequence on a single pinned session:
  `activity_start` -> bounded 16 kHz PCM `audio=types.Blob(...)` -> `activity_end`.
- Local interruption suppression and queued playback clearing without blocking new turns.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from google import genai
from google.genai import live as genai_live
from google.genai import types

from src.ai_services.base_manager import BaseRealtimeManager
from src.ai_services.interface import ShouldAbort, TurnSendResult
from src.audio.contracts import OutputPort
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

from .config import (
    GEMINI_DEFAULT_LIVE_CONNECT_CONFIG,
    GEMINI_LIVE_API_VERSION,
    GEMINI_MAX_AUDIO_CHUNK_BYTES,
    GEMINI_REQUEST_TIMEOUT,
    GEMINI_SESSION_SETUP_TIMEOUT,
)
from .connection import GeminiRealtimeConnection
from .event_handler import GeminiEventHandlerAdapter

logger = get_logger(__name__)


def _never_abort() -> bool:
    return False


class GeminiRealtimeManager(BaseRealtimeManager):
    """Manages interactions with the Google Gemini Live API."""

    def __init__(
        self,
        audio_playback_manager: OutputPort,
        service_config: dict[str, Any],
    ):
        super().__init__(audio_playback_manager, service_config)

        self._turn_lock = asyncio.Lock()
        self._controls: set[asyncio.Task[bool]] = set()

        self._live_connect_config_params: dict[str, Any] = self._service_config.get(
            "live_connect_config", GEMINI_DEFAULT_LIVE_CONNECT_CONFIG
        )
        api_version: str = self._service_config.get(
            "api_version", GEMINI_LIVE_API_VERSION
        )
        connection_timeout = float(self._service_config.get("connection_timeout", 30.0))
        configured_setup_timeout = float(
            self._service_config.get(
                "session_setup_timeout", GEMINI_SESSION_SETUP_TIMEOUT
            )
        )
        setup_timeout = min(configured_setup_timeout, connection_timeout)
        self._request_timeout: float = float(
            self._service_config.get("request_timeout", GEMINI_REQUEST_TIMEOUT)
        )

        self._gemini_client: genai.Client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(api_version=api_version),
        )
        logger.info(
            "Gemini client initialized with API version '%s' and model '%s'.", api_version, self._model_name
        )

        self._event_handler_adapter: GeminiEventHandlerAdapter = (
            GeminiEventHandlerAdapter(
                self._audio_playback_manager, self.response_audio_format
            )
        )

        self._connection_handler_inst: GeminiRealtimeConnection = (
            GeminiRealtimeConnection(
                gemini_client=self._gemini_client,
                model_name=self._model_name,
                live_connect_config_params=self._live_connect_config_params,
                setup_timeout=setup_timeout,
                on_socket_reset=self._handle_socket_reset,
            )
        )

    @property
    def _connection_handler(self) -> GeminiRealtimeConnection:
        return self._connection_handler_inst

    @property
    def _event_callback(self) -> Callable[[Any], Awaitable[None]]:
        return self._event_handler_adapter.dispatch_event

    async def _handle_socket_reset(self) -> None:
        """Clears partial input-session tracking and resets event handler turn state."""
        await self._event_handler_adapter.reset_for_new_socket()

    async def _post_connect_hook(self) -> bool:
        return True

    async def _get_active_session(self) -> genai_live.AsyncSession | None:
        """Helper to get the active session object from the connection handler."""
        if self.is_connected():
            session = self._connection_handler.get_active_session()
            if session:
                return session
            logger.warning(
                "_get_active_session: is_connected() is True, but get_active_session() returned None."
            )
        return None

    async def _send_bounded_audio_on_session(
        self,
        session: genai_live.AsyncSession,
        audio_data: bytes,
        should_abort: Callable[[], bool] = _never_abort,
    ) -> TurnSendResult:
        """Sends bounded 16 kHz mono PCM chunks via `send_realtime_input(audio=...)`."""
        frame_rate, _ = self.processing_audio_format
        mime_type = f"audio/pcm;rate={frame_rate}"

        for offset in range(0, len(audio_data), GEMINI_MAX_AUDIO_CHUNK_BYTES):
            if should_abort():
                return TurnSendResult.ABORTED
            if (
                not self.is_connected()
                or self._connection_handler.get_active_session() is not session
            ):
                logger.warning(
                    "Aborting Gemini audio upload: active Live session changed mid-turn."
                )
                return TurnSendResult.FAILED
            chunk = audio_data[offset : offset + GEMINI_MAX_AUDIO_CHUNK_BYTES]
            audio_blob = types.Blob(data=chunk, mime_type=mime_type)
            await asyncio.wait_for(
                session.send_realtime_input(audio=audio_blob),
                timeout=self._request_timeout,
            )
        return TurnSendResult.SENT

    async def send_audio_turn(
        self,
        audio_data: bytes,
        should_abort: ShouldAbort = None,
        *,
        owner_key: object = None,
    ) -> TurnSendResult:
        """A partially submitted manual activity may never be reused."""
        aborted = should_abort or _never_abort
        if aborted():
            return TurnSendResult.ABORTED
        if not audio_data:
            return TurnSendResult.FAILED
        async with self._turn_lock:
            if not self.is_connected():
                await self.wait_for_quarantine_reconnect()
            if aborted():
                return TurnSendResult.ABORTED
            session = await self._get_active_session()
            if not session:
                return TurnSendResult.FAILED

            sent = False
            try:
                # Quarantine even if the start write itself is ambiguous.
                async with asyncio.timeout(self._request_timeout):
                    await session.send_realtime_input(
                        activity_start=types.ActivityStart()
                    )
                result = await self._send_bounded_audio_on_session(
                    session, audio_data, aborted
                )
                if result is not TurnSendResult.SENT:
                    return result
                if aborted():
                    return TurnSendResult.ABORTED
                if (
                    not self.is_connected()
                    or self._connection_handler.get_active_session() is not session
                ):
                    return TurnSendResult.FAILED
                self._event_handler_adapter.mark_turn_requested(owner_key)
                async with asyncio.timeout(self._request_timeout):
                    await session.send_realtime_input(activity_end=types.ActivityEnd())
                if aborted():
                    return TurnSendResult.ABORTED
                if (
                    not self.is_connected()
                    or self._connection_handler.get_active_session() is not session
                ):
                    return TurnSendResult.FAILED
                sent = True
                return TurnSendResult.SENT
            except Exception as exc:
                logger.error("Gemini audio turn failed (%s)", type(exc).__name__)
                return TurnSendResult.FAILED
            finally:
                if (
                    not sent
                    and self._connection_handler.get_active_session() is session
                ):
                    self.suppress_owner(owner_key)
                    if (
                        self.is_connected()
                        or self._connection_handler.planned_rotation
                    ):
                        self._connection_handler.request_reconnect()

    async def _clear_playback(self, stream_id: str) -> bool:
        try:
            await self._event_handler_adapter.clear_turn_playback(stream_id)
            return True
        except Exception:
            logger.warning("Could not clear Gemini playback")
            return False

    def suppress_owner(self, owner_key: object = None) -> asyncio.Task[bool] | None:
        adapter = self._event_handler_adapter
        if owner_key is not None and adapter.owner_key != owner_key:
            return None
        pending = adapter.awaiting_turn
        stream = adapter.suppress_owner(owner_key)
        if pending and self.is_connected():
            # There is no server turn ID to disambiguate a delayed first packet.
            self._connection_handler.request_reconnect()
        if not stream:
            return None
        task = asyncio.create_task(self._clear_playback(stream))
        self._controls.add(task)
        task.add_done_callback(self._controls.discard)
        return task

    async def cancel_ongoing_response(self) -> bool:
        task = self.suppress_owner()
        return await asyncio.shield(task) if task else True

    async def disconnect(self) -> None:
        for task in tuple(self._controls):
            task.cancel()
        await super().disconnect()
        if self._controls:
            await asyncio.wait(tuple(self._controls))
        await self._handle_socket_reset()

    async def aclose(self) -> None:
        """Closes the google-genai client's async transport after final teardown."""
        aio = getattr(self._gemini_client, "aio", None)
        close = getattr(aio, "aclose", None)
        if close is None:
            return
        try:
            await close()
        except Exception as exc:
            log_unexpected(
                logger,
                "GeminiRealtimeManager: Error closing genai client",
                exc=exc,
                level=logging.ERROR,
            )
