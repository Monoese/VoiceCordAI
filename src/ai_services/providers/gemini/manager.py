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
from collections.abc import Awaitable, Callable
from typing import Any

from google import genai
from google.genai import live as genai_live
from google.genai import types

from src.ai_services.base_manager import BaseRealtimeManager
from src.ai_services.interface import ShouldAbort, TurnSendResult
from src.audio.playback import AudioPlaybackManager
from src.exceptions import AIServiceError
from src.utils.logger import get_logger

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
        audio_playback_manager: AudioPlaybackManager,
        service_config: dict[str, Any],
    ):
        super().__init__(audio_playback_manager, service_config)

        self._turn_lock = asyncio.Lock()
        self._active_input_session: genai_live.AsyncSession | None = None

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
            f"Gemini client initialized with API version '{api_version}' and model '{self._model_name}'."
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
        self._active_input_session = None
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
            if self._connection_handler.get_active_session() is not session:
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
        self, audio_data: bytes, should_abort: ShouldAbort = None
    ) -> TurnSendResult:
        """Atomically sends `activity_start` -> bounded `audio=Blob` -> `activity_end` on one session.

        `should_abort` is polled before the lock, after it and before every
        wire write. Once `activity_start` is on the wire, an abort never sends
        `activity_end` (that would ask the model to answer revoked audio);
        the Live session is quarantined via a forced reconnect instead.
        """
        if not audio_data:
            logger.warning("GeminiRealtimeManager: Refusing to send empty audio turn.")
            return TurnSendResult.FAILED

        aborted = should_abort or _never_abort
        if aborted():
            return TurnSendResult.ABORTED
        if not self.is_connected():
            await self.wait_for_quarantine_reconnect()
            if aborted():
                return TurnSendResult.ABORTED
        async with self._turn_lock:
            result, quarantine = await self._send_turn_locked(audio_data, aborted)
            if quarantine is not None:
                logger.warning(
                    "GeminiRealtimeManager: Turn aborted after activity_start; resetting session."
                )
                if self._connection_handler.get_active_session() is quarantine:
                    self._connection_handler.request_reconnect()
        return result

    async def _send_turn_locked(
        self, audio_data: bytes, aborted: Callable[[], bool]
    ) -> tuple[TurnSendResult, genai_live.AsyncSession | None]:
        """Runs one manual-VAD turn. Caller holds `_turn_lock`.

        Returns the result plus the session to quarantine, if any.
        """
        if aborted():
            return TurnSendResult.ABORTED, None
        session = await self._get_active_session()
        if not session and await self.wait_for_quarantine_reconnect():
            if aborted():
                return TurnSendResult.ABORTED, None
            session = await self._get_active_session()
        if not session:
            logger.error("GeminiRealtimeManager: Cannot send audio turn, not connected.")
            return TurnSendResult.FAILED, None

        turn_requested = False
        try:
            await asyncio.wait_for(
                session.send_realtime_input(activity_start=types.ActivityStart()),
                timeout=self._request_timeout,
            )
            result = await self._send_bounded_audio_on_session(
                session, audio_data, aborted
            )
            if result is TurnSendResult.SENT and aborted():
                result = TurnSendResult.ABORTED
            if result is TurnSendResult.ABORTED:
                return result, session
            if result is not TurnSendResult.SENT:
                return result, None

            if self._connection_handler.get_active_session() is not session:
                logger.warning(
                    "Aborting Gemini activity_end: active Live session changed before finalize."
                )
                return TurnSendResult.FAILED, None

            self._event_handler_adapter.mark_turn_requested()
            turn_requested = True
            await asyncio.wait_for(
                session.send_realtime_input(activity_end=types.ActivityEnd()),
                timeout=self._request_timeout,
            )
            logger.info(
                f"GeminiRealtimeManager: Sent manual VAD turn ({len(audio_data)} PCM bytes)."
            )
            return TurnSendResult.SENT, None
        except TimeoutError:
            logger.error(
                f"GeminiRealtimeManager: Timed out sending audio turn after {self._request_timeout:.1f}s."
            )
        except AIServiceError:
            logger.exception("GeminiRealtimeManager: AI service error sending turn")
        except Exception:
            logger.exception("GeminiRealtimeManager: Unexpected error sending turn")
        if turn_requested:
            self._event_handler_adapter.clear_unstarted_turn_request()
        return TurnSendResult.FAILED, None

    async def send_audio_chunk(self, audio_data: bytes) -> bool:
        """Starts manual activity if needed and sends bounded `audio=Blob` chunks."""
        if not audio_data:
            logger.warning("GeminiRealtimeManager: Cannot send empty audio chunk.")
            return False

        async with self._turn_lock:
            session = await self._get_active_session()
            if not session:
                logger.error(
                    "GeminiRealtimeManager: Cannot send audio chunk, not connected."
                )
                return False

            try:
                if self._active_input_session is not session:
                    await asyncio.wait_for(
                        session.send_realtime_input(
                            activity_start=types.ActivityStart()
                        ),
                        timeout=self._request_timeout,
                    )
                    self._active_input_session = session

                return bool(
                    await self._send_bounded_audio_on_session(session, audio_data)
                )
            except TimeoutError:
                logger.error(
                    f"GeminiRealtimeManager: Timed out sending audio chunk after {self._request_timeout:.1f}s."
                )
                return False
            except Exception:
                logger.exception("GeminiRealtimeManager: Error sending audio chunk")
                return False

    async def finalize_input_and_request_response(self) -> bool:
        """Finalizes manual activity via `activity_end` on the same session."""
        async with self._turn_lock:
            session = await self._get_active_session()
            if not session:
                logger.error(
                    "GeminiRealtimeManager: Cannot finalize input, not connected."
                )
                return False

            if (
                self._active_input_session is not None
                and self._active_input_session is not session
            ):
                logger.warning(
                    "GeminiRealtimeManager: Aborting finalize because session changed mid-turn."
                )
                self._active_input_session = None
                return False

            turn_requested = False
            try:
                self._event_handler_adapter.mark_turn_requested()
                turn_requested = True
                await asyncio.wait_for(
                    session.send_realtime_input(activity_end=types.ActivityEnd()),
                    timeout=self._request_timeout,
                )
                self._active_input_session = None
                logger.info(
                    "GeminiRealtimeManager: Sent activity_end to finalize manual turn."
                )
                return True
            except TimeoutError:
                if turn_requested:
                    self._event_handler_adapter.clear_unstarted_turn_request()
                logger.error(
                    f"GeminiRealtimeManager: Timed out sending activity_end after {self._request_timeout:.1f}s."
                )
                return False
            except Exception:
                if turn_requested:
                    self._event_handler_adapter.clear_unstarted_turn_request()
                logger.exception("GeminiRealtimeManager: Error sending activity_end")
                return False

    async def cancel_ongoing_response(self) -> bool:
        """Suppresses packets from any active local turn and clears its queued playback."""
        logger.info(
            "GeminiRealtimeManager: Cancelling ongoing response (suppressing active turn and clearing queued playback)."
        )
        try:
            return await self._event_handler_adapter.cancel_active_turn()
        except Exception:
            logger.exception("GeminiRealtimeManager: Error during local cancellation")
            return False

    async def aclose(self) -> None:
        """Closes the google-genai client's async transport after final teardown."""
        aio = getattr(self._gemini_client, "aio", None)
        close = getattr(aio, "aclose", None)
        if close is None:
            return
        try:
            await close()
        except Exception:
            logger.exception("GeminiRealtimeManager: Error closing genai client")
