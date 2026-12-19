"""
Gemini Realtime Connection Management.

Manages a Gemini Live API session on top of BaseConnectionHandler:
- Bounds session open with `asyncio.timeout`, then disarms for normal streaming.
- Marks readiness via `_mark_ready()` only once the Live session is established.
- Closes each turn cleanly, triggers clean reconnect on `go_away` without replay,
  and resets adapter turn state on socket teardown.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from google import genai
from google.genai import live as genai_live
from google.genai import types

from src.ai_services.base_connection import BaseConnectionHandler
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

from .config import GEMINI_SESSION_SETUP_TIMEOUT
from .event_handler import TurnEndEvent, TurnMessageEvent, TurnStartEvent

logger = get_logger(__name__)


class GeminiRealtimeConnection(BaseConnectionHandler):
    """Manages a connection to the Gemini Live API on top of BaseConnectionHandler."""

    def __init__(
        self,
        gemini_client: genai.Client,
        model_name: str,
        live_connect_config_params: dict[str, Any],
        setup_timeout: float = GEMINI_SESSION_SETUP_TIMEOUT,
        on_socket_reset: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__()
        self.gemini_client: genai.Client = gemini_client
        self.model_name: str = model_name
        self.live_connect_config_params: dict[str, Any] = live_connect_config_params
        self._setup_timeout: float = setup_timeout
        self._on_socket_reset = on_socket_reset
        self._session_object: genai_live.AsyncSession | None = None

    async def _connection_logic(self) -> None:
        """Establishes and processes the Gemini Live API connection."""
        live_connect_config_obj = types.LiveConnectConfig(
            **self.live_connect_config_params
        )
        logger.info(
            "Attempting to connect to Gemini Live API with model: %s...", self.model_name
        )
        was_ready = False

        try:
            async with asyncio.timeout(self._setup_timeout) as setup_timeout:
                async with self.gemini_client.aio.live.connect(
                    model=self.model_name, config=live_connect_config_obj
                ) as session:
                    if self._shutdown_signal.is_set():
                        return
                    setup_timeout.reschedule(None)

                    if self._on_socket_reset:
                        await self._on_socket_reset()

                    self._session_object = session
                    was_ready = True
                    await self._mark_ready()
                    logger.info("Successfully connected to Gemini Live API.")

                    while self.is_connected() and not self._shutdown_signal.is_set():
                        turn_id: str | None = None
                        go_away_received = False
                        received_any = False

                        async for message in session.receive():
                            received_any = True
                            if self._shutdown_signal.is_set():
                                break
                            if (
                                turn_id is None
                                and getattr(message, "server_content", None) is not None
                            ):
                                turn_id = str(uuid.uuid4())
                                await self._dispatch_event(
                                    TurnStartEvent(turn_id=turn_id)
                                )
                            await self._dispatch_event(
                                TurnMessageEvent(message=message)
                            )
                            if getattr(message, "go_away", None) is not None:
                                if not go_away_received:
                                    self.request_planned_rotation()
                                    go_away_received = True
                                    # Finish the current SDK turn within the advertised
                                    # grace period. Idle sockets rotate immediately.
                                    remaining = getattr(
                                        message.go_away, "time_left", None
                                    )
                                    try:
                                        seconds = float(
                                            str(remaining).removesuffix("s")
                                        )
                                    except ValueError:
                                        seconds = 0.0
                                    if not turn_id or not 0 < seconds < float("inf"):
                                        break
                                    setup_timeout.reschedule(
                                        asyncio.get_running_loop().time() + seconds
                                    )

                        if turn_id is not None:
                            await self._dispatch_event(TurnEndEvent(turn_id=turn_id))

                        if (
                            go_away_received
                            or not received_any
                            or self._shutdown_signal.is_set()
                        ):
                            if go_away_received:
                                logger.info(
                                    "Gemini Live received go_away; closing socket for clean reconnect."
                                )
                            break
        except TimeoutError as exc:
            if self._planned_rotation:
                return
            raise AIConnectionError(
                f"Timed out connecting to Gemini Live API after {self._setup_timeout:.1f}s."
            ) from exc
        finally:
            self._session_object = None
            if was_ready and self._on_socket_reset:
                try:
                    await self._on_socket_reset()
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Error resetting Gemini adapter state on socket close",
                        exc=exc,
                        level=logging.ERROR,
                    )

    def get_active_session(self) -> genai_live.AsyncSession | None:
        """Returns the active Gemini AsyncSession object if connected."""
        return self._session_object
