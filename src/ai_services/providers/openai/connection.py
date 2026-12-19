"""
OpenAI Realtime Connection Management (GA).

Uses the SDK `async with client.realtime.connect(...)` context manager with a
bounded `asyncio.timeout` over socket open and `session.update` -> `session.updated`
validation, then iterates normally with `async for` after readiness.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from openai import AsyncOpenAI
from openai.types.realtime import RealtimeSessionCreateRequestParam
from openai.resources.realtime.realtime import (
    AsyncRealtimeConnection as OpenAIConnectionObject,
)

from src.ai_services.base_connection import BaseConnectionHandler
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

from .config import OPENAI_SERVICE_INITIAL_SESSION_DATA

logger = get_logger(__name__)

_MISSING = object()


def _get_field(obj: Any, key: str, default: Any = _MISSING) -> Any:
    """Safely read an attribute or dictionary key from a typed model or dict."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _format_error(event: Any) -> str:
    """Build a concise summary from a Realtime `error` event."""
    err = _get_field(event, "error", None)
    if err is None:
        return "missing error details"
    return (
        f"type={_get_field(err, 'type', None)!r}, "
        f"code={_get_field(err, 'code', None)!r}, "
        f"event_id={_get_field(err, 'event_id', None)!r}"
    )


def validate_session_updated(
    session_obj: Any, expected_session_data: Mapping[str, Any]
) -> None:
    """Validate required GA manual push-to-talk semantics in `session.updated`.

    Requires a session payload with disabled VAD (`audio.input.turn_detection is None`)
    and rejects explicit mismatches on `type` or echoed `output_modalities` without
    failing if optional audio format fields are omitted by the server echo.
    """
    if session_obj is None:
        raise AIConnectionError("OpenAI session.updated missing session payload.")

    expected_type = expected_session_data.get("type")
    actual_type = _get_field(session_obj, "type", None)
    if (
        expected_type is not None
        and actual_type is not None
        and actual_type != expected_type
    ):
        raise AIConnectionError(
            f"OpenAI session.updated type mismatch: expected {expected_type!r}, got {actual_type!r}."
        )

    expected_modalities = expected_session_data.get("output_modalities")
    actual_modalities = _get_field(session_obj, "output_modalities", None)
    if (
        expected_modalities is not None
        and actual_modalities is not None
        and (
            not isinstance(actual_modalities, (list, tuple, set))
            or not set(expected_modalities).issubset(set(actual_modalities))
        )
    ):
        raise AIConnectionError(
            "OpenAI session.updated output_modalities mismatch: "
            f"expected {list(expected_modalities)!r}, got {actual_modalities!r}."
        )

    expected_input = (expected_session_data.get("audio") or {}).get("input") or {}
    if "turn_detection" in expected_input and expected_input["turn_detection"] is None:
        actual_audio = _get_field(session_obj, "audio", None)
        actual_input = (
            _get_field(actual_audio, "input", None)
            if actual_audio is not None
            else None
        )
        if actual_input is None:
            raise AIConnectionError(
                "OpenAI session.updated missing 'audio.input' to confirm disabled turn_detection."
            )
        actual_td = _get_field(actual_input, "turn_detection", _MISSING)
        fields = getattr(actual_input, "model_fields_set", None)
        if fields is not None and "turn_detection" not in fields:
            raise AIConnectionError("OpenAI session.updated omitted turn_detection.")
        if actual_td is not None:
            raise AIConnectionError(
                f"OpenAI session.updated left turn_detection enabled: {actual_td!r}."
            )

    for side in ("input", "output"):
        expected = (
            (expected_session_data.get("audio") or {}).get(side, {}).get("format")
        )
        actual = _get_field(_get_field(session_obj, "audio", None), side, None)
        fmt = _get_field(actual, "format", None)
        if not expected or fmt is None:
            continue
        codec = fmt if isinstance(fmt, str) else _get_field(fmt, "type", None)
        if codec is not None and codec != expected.get("type"):
            raise AIConnectionError(f"OpenAI audio.{side} format mismatch.")
        if _get_field(fmt, "rate", None) not in (None, expected.get("rate")):
            raise AIConnectionError(f"OpenAI audio.{side} rate mismatch.")
        if _get_field(fmt, "codec", None) not in (None, "pcm", "audio/pcm", "pcm16"):
            raise AIConnectionError(f"OpenAI audio.{side} codec mismatch.")


class OpenAIRealtimeConnection(BaseConnectionHandler):
    """Manages a GA OpenAI Realtime WebSocket connection on top of BaseConnectionHandler."""

    def __init__(
        self,
        client: AsyncOpenAI,
        model_name: str,
        initial_session_data: RealtimeSessionCreateRequestParam | None = None,
        *,
        setup_timeout: float,
        on_socket_reset: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__()
        self.client: AsyncOpenAI = client
        self.model_name: str = model_name
        self._initial_session_data: RealtimeSessionCreateRequestParam = (
            OPENAI_SERVICE_INITIAL_SESSION_DATA
            if initial_session_data is None
            else initial_session_data
        )
        self._setup_timeout: float = setup_timeout
        self._on_socket_reset = on_socket_reset
        self._connection_object: OpenAIConnectionObject | None = None

    async def _setup_session(self, conn: OpenAIConnectionObject) -> None:
        """Sends `session.update` and reads until a validated `session.updated` arrives."""
        if not self._initial_session_data:
            raise AIConnectionError(
                "OpenAI Realtime initial_session_data must be provided."
            )

        setup_event_id = f"session-setup-{uuid.uuid4().hex}"
        await conn.session.update(
            session=self._initial_session_data,
            event_id=setup_event_id,
        )
        logger.info("Sent OpenAI GA session.update (event_id=%s).", setup_event_id)

        while not self._shutdown_signal.is_set():
            event = await conn.recv()
            event_type = _get_field(event, "type", None)

            if event_type == "session.created":
                await self._dispatch_event(event)
                continue

            if event_type == "error":
                await self._dispatch_event(event)
                raise AIConnectionError(
                    f"OpenAI Realtime rejected session setup: {_format_error(event)}"
                )

            if event_type == "session.updated":
                validate_session_updated(
                    _get_field(event, "session", None),
                    self._initial_session_data,
                )
                await self._dispatch_event(event)
                logger.info("Validated OpenAI GA session.updated; socket is ready.")
                return

            logger.debug(
                "Ignoring pre-readiness OpenAI event '%s' while awaiting session.updated.",
                event_type,
            )

    async def _connection_logic(self) -> None:
        """Opens a GA Realtime socket, validates session setup, then streams events."""
        logger.info(
            "Attempting to connect to OpenAI GA Realtime API with model: %s...",
            self.model_name,
        )
        was_ready = False
        try:
            async with asyncio.timeout(self._setup_timeout) as setup_timeout:
                async with self.client.realtime.connect(
                    model=self.model_name,
                    max_retries=0,
                ) as conn:
                    await self._setup_session(conn)
                    if self._shutdown_signal.is_set():
                        return
                    # Setup is complete; disarm timeout for normal long-lived streaming.
                    setup_timeout.reschedule(None)

                    if self._on_socket_reset:
                        await self._on_socket_reset()

                    self._connection_object = conn
                    was_ready = True
                    await self._mark_ready()
                    logger.info(
                        "Successfully connected and validated OpenAI Realtime API session."
                    )

                    async for event in conn:
                        if self._shutdown_signal.is_set():
                            break
                        await self._dispatch_event(event)
        except TimeoutError as exc:
            raise AIConnectionError(
                f"Timed out completing OpenAI Realtime session setup after {self._setup_timeout:.1f}s."
            ) from exc
        finally:
            self._connection_object = None
            if was_ready and self._on_socket_reset:
                try:
                    await self._on_socket_reset()
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Error resetting OpenAI adapter state on socket close",
                        exc=exc,
                        level=logging.ERROR,
                    )

    def get_active_connection(self) -> OpenAIConnectionObject | None:
        """Returns the active validated GA Realtime connection, or None if not ready."""
        return self._connection_object
