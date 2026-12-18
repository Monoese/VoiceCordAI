"""A single Live window, with a synchronous privacy gate and one close result."""

from __future__ import annotations

import asyncio
import base64
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from openai.resources.live.forks import AsyncForksConnection, AsyncForksConnectionManager
from openai.resources.live.live import AsyncLiveConnection, AsyncLiveConnectionManager
from websockets.exceptions import ConnectionClosed

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ControlEventSink,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    ToolCallRequestedEvent,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import OPENAI_LIVE_CAPABILITIES

logger = get_logger(__name__)


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _number(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value < math.inf


def _summary(response: dict[str, Any]) -> str | None:
    for key in ("summary_text", "output_text", "summary"):
        if isinstance(response.get(key), str):
            return response[key]
    parts = []
    items = response.get("output")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            content = item.get("content") or item.get("summary")
            if isinstance(content, list):
                parts.extend(
                    part["text"]
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
    return "\n".join(parts) or None


class OpenAILiveWindowSession:
    response_audio_format = OPENAI_LIVE_CAPABILITIES.output_format

    def __init__(
        self,
        *,
        window_epoch: int,
        socket_epoch: int,
        output: OutputPort,
        events: ControlEventSink,
        on_settled: Callable[[OpenAILiveWindowSession], None],
        config: dict[str, Any],
        stored: bool,
        delegated: bool,
    ) -> None:
        self.window_epoch = window_epoch
        self.socket_epoch = socket_epoch
        self.session_id: str | None = None
        self._epochs = window_epoch, socket_epoch
        self._events = events
        self._on_settled = on_settled
        self._output = output
        self._output_handle: PlaybackStreamHandle | None = None
        self._close_timeout = config.get("close_timeout_s", 3)
        self._model = config["model"]
        self._log_content = config.get("log_provider_content", False)
        self._stored = stored
        self._delegated = delegated
        self._pending: dict[str, str | None] = {}
        self._conn: AsyncLiveConnection | AsyncForksConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None
        self._settlement: asyncio.Task[WindowCloseResult] | None = None
        self._gate_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._audio: deque[bytes] = deque()
        self._steady_audio_max = 64
        preroll_ms = int(config.get("preroll_max_ms", 10000))
        # Reserve enough opening burst headroom for the maximum supported 10 s
        # pre-roll (250 x 40 ms chunks) on top of steady-state capacity, then
        # tighten back to steady-state once the writer drains below 64.
        self._burst_allowance = max(math.ceil(max(0, preroll_ms) / 40), 250)
        self._audio_ready = asyncio.Event()
        self._started = False
        self._gate_open = False
        self._quarantined = False
        self._server_reason: str | None = None
        self._seconds: float | None = None
        self._error: str | None = None
        self._started_at: float | None = None
        self._first_audio_sent = False
        self._first_audio_recv = False

    async def start(
        self,
        manager: AsyncLiveConnectionManager | AsyncForksConnectionManager,
        params: dict[str, Any],
        signal: AttemptCancelSignal,
    ) -> None:
        async def connect() -> None:
            self._conn = await manager.enter()

        # Only the upgrade may be interrupted. Once start is in flight, keep
        # reading until started (or the provider's bounded opening deadline).
        upgrade = asyncio.create_task(connect())
        cancelled = asyncio.create_task(signal.wait())
        try:
            await asyncio.wait((upgrade, cancelled), return_when=asyncio.FIRST_COMPLETED)
        finally:
            upgrade.cancel()
            cancelled.cancel()
            await asyncio.gather(upgrade, cancelled, return_exceptions=True)
        if signal.cancelled:
            return
        upgrade.result()
        assert self._conn is not None
        await self._conn.session.start(session=params)
        while not self._started:
            event = await self._receive()
            kind = getattr(event, "type", None)
            if kind == "session.started":
                session = getattr(event, "session", None)
                session_id = getattr(session, "id", None)
                expires = getattr(session, "expires_at", None)
                model = getattr(session, "model", None)
                if (
                    _identifier(session_id)
                    and (model is None or _identifier(model))
                    and (expires is None or (_number(expires) and expires < 2**63))
                ):
                    self.session_id = session_id
                    self._started = True
                    self._started_at = time.monotonic()
                    if isinstance(getattr(session, "store", None), bool):
                        self._stored = session.store
                    logger.info(
                        "OpenAI Live window=%s.%s started session=%s model=%s store=%s.",
                        self.window_epoch,
                        self.socket_epoch,
                        self.session_id,
                        model or self._model,
                        self._stored,
                    )
                    expires_mono = (
                        time.monotonic() + (expires - time.time()) if expires is not None else None
                    )
                    self._events(
                        WindowStartedEvent(
                            *self._epochs,
                            session_id,
                            expires_mono,
                            self._stored,
                            model or self._model,
                        )
                    )
                    return
            elif kind == "error" and self._report_error(event):
                raise AIConnectionError("Live session.start rejected")
            self._unknown(kind)

    def _wake_writer_locked(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            if asyncio.get_running_loop() is loop:
                self._audio_ready.set()
                return
        except RuntimeError:
            pass
        try:
            loop.call_soon_threadsafe(self._audio_ready.set)
        except RuntimeError:
            pass

    def activate(self) -> None:
        if self._settlement is not None:
            return
        self._loop = asyncio.get_running_loop()
        with self._gate_lock:
            self._gate_open = True
        self._reader = asyncio.create_task(self._read())
        self._writer = asyncio.create_task(self._write())

    def push(self, pcm: bytes) -> bool:
        with self._gate_lock:
            cap = self._steady_audio_max + self._burst_allowance
            if (
                not self._gate_open
                or not self._started
                or self._settlement is not None
                or len(self._audio) >= cap
            ):
                return False
            self._audio.append(pcm)
            self._wake_writer_locked()
            return True

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        with self._gate_lock:
            self._gate_open = False
            self._quarantined |= quarantine
            self._audio.clear()
            handle = self._output_handle
            self._output_handle = None
            loop = self._loop
            self._wake_writer_locked()
        if handle is not None:
            if loop is not None and not loop.is_closed():
                try:
                    if asyncio.get_running_loop() is loop:
                        self._output.flush(handle)
                        return
                except RuntimeError:
                    pass
                try:
                    loop.call_soon_threadsafe(self._output.flush, handle)
                    return
                except RuntimeError:
                    return
            self._output.flush(handle)

    async def _write(self) -> None:
        assert self._conn is not None
        try:
            while True:
                pcm: bytes | None = None
                with self._gate_lock:
                    if not self._gate_open:
                        return
                    if self._audio:
                        pcm = self._audio.popleft()
                        if self._burst_allowance and len(self._audio) <= self._steady_audio_max:
                            self._burst_allowance = 0
                    else:
                        if self._burst_allowance:
                            self._burst_allowance = 0
                        self._audio_ready.clear()
                if pcm is None:
                    await self._audio_ready.wait()
                    continue
                if self._gate_open:
                    await self._conn.session.input_audio.append(
                        audio=base64.b64encode(pcm).decode()
                    )
                    if not self._first_audio_sent:
                        self._first_audio_sent = True
                        logger.debug(
                            "OpenAI Live window=%s.%s first outbound audio chunk sent bytes=%d.",
                            self.window_epoch,
                            self.socket_epoch,
                            len(pcm),
                        )
        except Exception as exc:
            self._error = type(exc).__name__
            self._events(WindowHealthEvent(*self._epochs, "error", self._error))
            self._request_close("error")

    async def inject_context(self, text: str) -> None:
        if self._gate_open and self._conn is not None:
            await self._conn.session.instructions.append(content=text, delegation_id=None)

    async def submit_tool_output(self, call_id: str, output: str) -> None:
        if self._gate_open and self._conn is not None:
            await self._conn.response.item.create(
                item={"type": "function_call_output", "call_id": call_id, "output": output}
            )
            if self._gate_open:
                await self._conn.response.create()

    async def _receive(self) -> Any:
        assert self._conn is not None
        try:
            return await self._conn.recv()
        except (ValueError, TypeError, AttributeError):
            # Unparseable JSON or malformed discriminator in the unchecked SDK union.
            return None

    def _unknown(self, kind: Any) -> None:
        detail = kind if isinstance(kind, str) else "malformed event"
        logger.debug(
            "OpenAI Live window=%s.%s unknown event type=%s.",
            self.window_epoch,
            self.socket_epoch,
            detail,
        )
        self._events(WindowHealthEvent(*self._epochs, "unknown_event", detail))

    def _report_error(self, event: Any) -> bool:
        error = getattr(event, "error", None)
        code = getattr(error, "code", None)
        message = getattr(error, "message", None)
        if not _identifier(code) and not _identifier(message):
            return False
        detail = message if self._log_content and _identifier(message) else code
        safe_detail = detail if _identifier(detail) else "error"
        logger.warning(
            "OpenAI Live window=%s.%s server error detail=%s.",
            self.window_epoch,
            self.socket_epoch,
            safe_detail,
        )
        self._events(WindowHealthEvent(*self._epochs, "error", safe_detail))
        return True

    async def _read(self) -> None:
        try:
            while self._server_reason is None:
                await self._dispatch(await self._receive())
        except ConnectionClosed:
            self._events(WindowHealthEvent(*self._epochs, "eof_without_closed"))
        except Exception as exc:
            self._error = type(exc).__name__
            self._events(WindowHealthEvent(*self._epochs, "error", self._error))
        finally:
            if self._settlement is None:
                if self._output_handle is not None:
                    self._output.end_stream(self._output_handle)
                    self._output_handle = None
                reason: CloseReason = "disconnect"
                if self._server_reason in ("expired", "content"):
                    reason = self._server_reason
                self._request_close(reason)

    async def _dispatch(self, event: Any) -> None:
        # construct_type_unchecked can give an unknown event the Python class
        # SessionStartedEvent. Discriminate exclusively by literal and payload.
        kind = getattr(event, "type", None)
        match kind:
            case "session.closed" | "session.usage.updated":
                seconds = getattr(getattr(event, "usage", None), "seconds", None)
                if kind == "session.closed":
                    reason = getattr(event, "reason", None)
                    session_id = getattr(getattr(event, "session", None), "id", None)
                    if (
                        not _identifier(reason)
                        or session_id != self.session_id
                        or not _number(seconds)
                    ):
                        return self._unknown(kind)
                    self._server_reason = reason
                    self._seconds = seconds
                    return
                if _number(seconds):
                    self._seconds = seconds
                    self._events(UsageUpdatedEvent(*self._epochs, seconds))
                    return
            case "session.output_audio.delta":
                delta = getattr(event, "delta", None)
                if isinstance(delta, str) and delta:
                    try:
                        pcm = base64.b64decode(delta, validate=True)
                    except ValueError:
                        return self._unknown(kind)
                    with self._gate_lock:
                        if not self._gate_open:
                            return
                        if self._output_handle is None:
                            self._output_handle = self._output.begin(
                                f"live-{self.window_epoch}-{self.socket_epoch}",
                                self.response_audio_format,
                                profile=OutputProfile.LIVE,
                            )
                        handle = self._output_handle
                    if not self._first_audio_recv:
                        self._first_audio_recv = True
                        ttfa_ms = (
                            int((time.monotonic() - self._started_at) * 1000)
                            if self._started_at is not None
                            else -1
                        )
                        logger.info(
                            "OpenAI Live window=%s.%s first audio output received ttfa_ms=%d bytes=%d.",
                            self.window_epoch,
                            self.socket_epoch,
                            ttfa_ms,
                            len(pcm),
                        )
                    self._output.enqueue(handle, pcm)
                    return
            case "session.input_transcript.delta" | "session.output_transcript.delta":
                delta = getattr(event, "delta", None)
                start = getattr(event, "start_ms", None)
                end = getattr(event, "end_ms", None)
                if isinstance(delta, str) and all(
                    t is None or type(t) is int for t in (start, end)
                ):
                    role = "user" if kind == "session.input_transcript.delta" else "assistant"
                    self._events(TranscriptDeltaEvent(*self._epochs, role, delta, start, end))
                    return
            case "session.delegation.created":
                if await self._delegation(event):
                    return
            case "response.event":
                if self._response(event):
                    return
            case "error":
                if self._report_error(event):
                    return
            case "session.instructions.appended" | "session.commentary.appended":
                return
        self._unknown(kind)

    async def _delegation(self, event: Any) -> bool:
        delegation = getattr(event, "delegation", None)
        identifier = getattr(delegation, "id", None)
        target = getattr(delegation, "target", None)
        response = getattr(delegation, "response_id", None)
        offset = getattr(event, "offset_ms", None)
        if (
            not _identifier(identifier)
            or target not in ("responses", "client", "decisions")
            or (response is not None and not _identifier(response))
            or (offset is not None and type(offset) is not int)
        ):
            return False
        self._pending[identifier] = response
        logger.info(
            "OpenAI Live window=%s.%s delegation started id=%s target=%s.",
            self.window_epoch,
            self.socket_epoch,
            identifier,
            target,
        )
        self._events(DelegationStartedEvent(*self._epochs, identifier, response, target, offset))
        if target == "client" and not self._delegated and self._gate_open:
            assert self._conn is not None
            await self._conn.session.commentary.append(
                delegation_id=identifier,
                content="Web search and external tools are unavailable in this mode.",
            )
            self._pending.pop(identifier, None)
            self._events(
                DelegationFinishedEvent(
                    *self._epochs, identifier, response, "unsupported_client_target"
                )
            )
        return True

    def _response(self, event: Any) -> bool:
        payload = getattr(event, "event", None)
        delegation = getattr(event, "delegation_id", None)
        if not isinstance(payload, dict) or (
            delegation is not None and not _identifier(delegation)
        ):
            return False
        kind = payload.get("type")
        response = payload.get("response", {})
        if not _identifier(kind) or not isinstance(response, dict):
            return False
        response_id = (
            response.get("id") or payload.get("response_id") or self._pending.get(delegation)
        )
        if response_id is not None and not _identifier(response_id):
            return False
        if delegation is None and response_id:
            delegation = next(
                (key for key, val in self._pending.items() if val == response_id), None
            )
        if kind in ("response.completed", "response.failed", "response.incomplete", "error"):
            self._pending.pop(delegation, None)
            status = kind.removeprefix("response.")
            logger.info(
                "OpenAI Live window=%s.%s delegation finished id=%s status=%s.",
                self.window_epoch,
                self.socket_epoch,
                delegation,
                status,
            )
            self._events(
                DelegationFinishedEvent(
                    *self._epochs,
                    delegation,
                    response_id,
                    status,
                    _summary(response) or _summary(payload),
                )
            )
        elif kind == "response.output_item.done":
            item = payload.get("item")
            if not isinstance(item, dict) or not _identifier(item.get("type")):
                return False
            if item["type"] == "function_call":
                if not all(_identifier(item.get(k)) for k in ("call_id", "name", "arguments")):
                    return False
                self._events(
                    ToolCallRequestedEvent(
                        *self._epochs,
                        delegation,
                        response_id,
                        item["call_id"],
                        item["name"],
                        item["arguments"],
                    )
                )
        return True

    def _request_close(self, reason: CloseReason) -> asyncio.Task[WindowCloseResult]:
        if self._settlement is None:
            self.gate_close_sync()
            self._settlement = asyncio.create_task(self._settle(reason))
        return self._settlement

    async def close(self, reason: CloseReason, *, quarantine: bool = False) -> WindowCloseResult:
        self._quarantined |= quarantine
        return await asyncio.shield(self._request_close(reason))

    async def discard_transport(self) -> None:
        if self._conn is not None:
            try:
                await self._conn.close()
            except Exception as exc:
                self._error = type(exc).__name__
            finally:
                self._conn = None

    async def _settle(self, reason: CloseReason) -> WindowCloseResult:
        if self._writer is not None:
            self._writer.cancel()
            await asyncio.gather(self._writer, return_exceptions=True)
        if self._started and self._reader is None:
            # Revoked after session.start. Read the final acknowledgement with
            # both audio gates still closed and without ever starting a writer.
            self._reader = asyncio.create_task(self._read())
        if self._reader is not None and not self._reader.done():
            assert self._conn is not None
            try:
                async with asyncio.timeout(self._close_timeout):
                    await self._conn.session.close()
                    await self._reader
            except Exception as exc:
                self._error = type(exc).__name__
            finally:
                self._reader.cancel()
                await asyncio.gather(self._reader, return_exceptions=True)
        await self.discard_transport()
        result = WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason=self._server_reason,
            finalized=self._server_reason is not None,
            stored=self._started and self._stored,
            quarantined=self._quarantined,
            usage_seconds=self._seconds,
            error=self._error,
        )
        self._on_settled(self)
        self._events(WindowClosedEvent(*self._epochs, result))
        return result
