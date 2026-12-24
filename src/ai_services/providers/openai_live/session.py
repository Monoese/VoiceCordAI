"""A single Live window, with a synchronous privacy gate and one close result."""

from __future__ import annotations

import asyncio
import base64
import math
import re
import time
from collections.abc import Callable
from typing import Any, TypeGuard, cast, Literal

from openai.resources.live.forks import (
    AsyncForksConnection,
    AsyncForksConnectionManager,
)
from openai.resources.live.live import AsyncLiveConnection, AsyncLiveConnectionManager
from openai.types.live import ForkSessionConfigParam, SessionConfigParam
from websockets.exceptions import ConnectionClosed

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ControlEventSink,
    DelegationStartedEvent,
    ToolOutput,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.live_uplink import GatedPcmUplink
from src.ai_services.interface import PublishCheck
from .response_steps import ResponseSteps
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import OPENAI_LIVE_CAPABILITIES, OpenAILiveSettings

logger = get_logger(__name__)


_SAFE_IDENTIFIER = re.compile(r"[a-z][a-z0-9_.]{0,63}")


def _identifier(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _number(value: Any) -> TypeGuard[int | float]:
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
        config: OpenAILiveSettings,
        stored: bool,
        routing_mode: Literal["client", "responses", "disabled"],
    ) -> None:
        self.window_epoch = window_epoch
        self.socket_epoch = socket_epoch
        self.session_id: str | None = None
        self._epochs = window_epoch, socket_epoch
        self._events = events
        self._on_settled = on_settled
        self._output = output
        self._output_handle: PlaybackStreamHandle | None = None
        self._close_timeout = config.close_timeout_s
        self._model = config.model
        self._stored = stored
        self._routing = routing_mode
        self._steps = ResponseSteps(self._epochs, events)
        self._client_ids: set[str] = set()
        self._seen_clients: set[str] = set()
        self._submit = asyncio.Lock()
        self._conn: AsyncLiveConnection | AsyncForksConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None
        self._settlement: asyncio.Task[WindowCloseResult] | None = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        self._uplink = GatedPcmUplink(loop, preroll_max_ms=config.preroll_max_ms)
        self._started = False
        self._server_reason: str | None = None
        self._seconds: float | None = None
        self._error: str | None = None
        self._started_at: float | None = None
        self._first_audio_sent = False
        self._first_audio_recv = False
        # Local task content is never logged, not even when the operator opted in.
        self._log_content = config.log_provider_content and routing_mode != "client"

    async def start(
        self,
        manager: AsyncLiveConnectionManager | AsyncForksConnectionManager,
        params: dict[str, Any],
        signal: AttemptCancelSignal,
    ) -> None:
        async def connect() -> None:
            self._conn = await manager.enter()

        began = time.monotonic()
        # Only the upgrade may be interrupted. Once start is in flight, keep
        # reading until started (or the provider's bounded opening deadline).
        upgrade = asyncio.create_task(connect())
        cancelled = asyncio.create_task(signal.wait())
        try:
            await asyncio.wait(
                (upgrade, cancelled), return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            upgrade.cancel()
            cancelled.cancel()
            await asyncio.gather(upgrade, cancelled, return_exceptions=True)
        if signal.cancelled:
            return
        upgrade.result()
        assert self._conn is not None
        connected = time.monotonic()
        logger.info(
            "OpenAI Live window=%s.%s socket open connect_ms=%d.",
            self.window_epoch,
            self.socket_epoch,
            (connected - began) * 1000,
        )
        # The provider builds the matching payload when it selects the socket.
        if isinstance(self._conn, AsyncForksConnection):
            await self._conn.session.start(session=cast(ForkSessionConfigParam, params))
        else:
            await self._conn.session.start(session=cast(SessionConfigParam, params))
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
                    stored = getattr(session, "store", None)
                    if stored is True and not self._stored:
                        # A remote id is enough to settle billing, never to activate.
                        logger.warning(
                            "OpenAI Live contradicted storage OFF; refusing activation."
                        )
                        # The quarantine close cancels the opening signal, so report
                        # the refusal before settlement suppresses open-failure notices.
                        self._events(
                            WindowHealthEvent(*self._epochs, "open_failed", "storage")
                        )
                        raise AIConnectionError("Live storage setting contradicted")
                    if isinstance(stored, bool):
                        self._stored = stored
                    else:
                        logger.info(
                            "OpenAI Live omitted store; using requested setting."
                        )
                    self._started = True
                    self._uplink.mark_started()
                    self._started_at = time.monotonic()
                    logger.info(
                        "OpenAI Live window=%s.%s started store=%s start_ms=%d.",
                        self.window_epoch,
                        self.socket_epoch,
                        self._stored,
                        (self._started_at - connected) * 1000,
                    )
                    expires_mono = (
                        time.monotonic() + (expires - time.time())
                        if expires is not None
                        else None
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

    def activate(self) -> None:
        self._uplink.bind_loop(asyncio.get_running_loop())
        if not self._uplink.activate():
            return
        self._reader = asyncio.create_task(self._read())
        self._writer = asyncio.create_task(self._write())

    def push(self, pcm: bytes) -> bool:
        return self._uplink.push(pcm)

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        handle: PlaybackStreamHandle | None = None

        def detach() -> None:
            nonlocal handle
            handle, self._output_handle = self._output_handle, None

        self._uplink.close_sync(quarantine=quarantine, under_lock=detach)
        if handle is not None:
            self._uplink.call_on_loop(self._output.flush, handle)

    async def _write(self) -> None:
        assert self._conn is not None
        try:
            while (pcm := await self._uplink.next_chunk()) is not None:
                data = base64.b64encode(pcm).decode()
                with self._uplink.lock:
                    if not self._uplink.is_open or self._conn is None:
                        return
                    conn = self._conn
                await conn.session.input_audio.append(audio=data)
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
        if self._uplink.is_open and self._conn is not None:
            await self._conn.session.instructions.append(
                content=text, delegation_id=None
            )

    async def submit_tool_output(self, call_id: str, output: str) -> None:
        if self._uplink.is_open and self._conn is not None:
            await self._conn.response.item.create(
                item={
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": output,
                }
            )
            if self._uplink.is_open:
                await self._conn.response.create()

    async def submit_tool_outputs(
        self,
        batch_id: str,
        outputs: tuple[ToolOutput, ...],
        *,
        can_publish: PublishCheck,
    ) -> bool:
        async with self._submit:
            conn = self._conn
            if conn is None or not can_publish() or not self._uplink.is_open:
                return False
            key = self._steps.claim(batch_id, outputs)
            if not key:
                return False
            try:
                for output in outputs:
                    if (
                        not can_publish()
                        or not self._uplink.is_open
                        or key not in self._steps.active
                    ):
                        return False
                    await conn.response.item.create(
                        item={
                            "type": "function_call_output",
                            "call_id": output.call_id,
                            "output": output.output,
                        }
                    )
                if (
                    not can_publish()
                    or not self._uplink.is_open
                    or not self._steps.continue_step(key, batch_id)
                ):
                    return False
                await conn.response.create()
                return True
            except (Exception, asyncio.CancelledError) as exc:
                self._error = type(exc).__name__
                self._request_close("error", quarantine=True)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return False

    def finish_client_delegation(self, delegation_id: str) -> None:
        self._client_ids.discard(delegation_id)

    async def append_commentary(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool:
        return await self._append(content, delegation_id, can_publish, thinking=False)

    async def append_thinking(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool:
        return await self._append(content, delegation_id, can_publish, thinking=True)

    async def _append(
        self,
        content: str,
        key: str | None,
        can_publish: PublishCheck,
        *,
        thinking: bool,
    ) -> bool:
        text = " ".join(re.sub(r"[^\w\s.,!?。！？、，：;:'%-]", " ", content).split())
        if len(text.encode()) > 480:
            text = text.encode()[:480].decode(errors="ignore")
            ends = list(re.finditer(r"[.!?。！？]", text))
            if ends:
                text = text[: ends[-1].end()]
        async with self._submit:
            if self._routing == "responses":
                key = None
            elif self._routing != "client" or key not in self._client_ids:
                return False
            if (
                not text
                or self._conn is None
                or not can_publish()
                or not self._uplink.is_open
            ):
                return False
            session = self._conn.session
            resource = session.thinking if thinking else session.commentary
            await resource.append(content=text, delegation_id=key)
            return True

    async def _receive(self) -> Any:
        assert self._conn is not None
        try:
            return await self._conn.recv()
        except (ValueError, TypeError, AttributeError):
            # Unparseable JSON or malformed discriminator in the unchecked SDK union.
            return None

    def _unknown(self, kind: Any) -> None:
        detail = "unrecognized event" if isinstance(kind, str) else "malformed event"
        logger.debug(
            "OpenAI Live window=%s.%s unknown event type=%s.",
            self.window_epoch,
            self.socket_epoch,
            detail,
        )
        self._events(WindowHealthEvent(*self._epochs, "unknown_event", detail))

    def _report_error(self, event: Any) -> bool:
        error = getattr(event, "error", None)
        message = getattr(error, "message", None)
        fields = [getattr(error, name, None) for name in ("code", "type", "param")]
        if not any(map(_identifier, (*fields, message))):
            return False
        # Identifiers only. The message may quote the conversation.
        code, category, param = (
            value
            if isinstance(value, str) and _SAFE_IDENTIFIER.fullmatch(value)
            else None
            for value in fields
        )
        safe_detail = code or category or "error"
        logger.warning(
            "OpenAI Live window=%s.%s server error code=%s type=%s param=%s.",
            self.window_epoch,
            self.socket_epoch,
            code,
            category,
            param,
        )
        if self._log_content:
            logger.warning("OpenAI Live server error message: %s", message)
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
                with self._uplink.lock:
                    handle, self._output_handle = self._output_handle, None
                if handle is not None:
                    self._output.end_stream(handle)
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
                    with self._uplink.lock:
                        if not self._uplink.is_open:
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
                    role = (
                        "user"
                        if kind == "session.input_transcript.delta"
                        else "assistant"
                    )
                    self._events(
                        TranscriptDeltaEvent(
                            *self._epochs,
                            role,
                            delta,
                            start,
                            end,
                            event_id
                            if _identifier(event_id := getattr(event, "event_id", None))
                            else None,
                        )
                    )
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
            case (
                "session.instructions.appended"
                | "session.commentary.appended"
                | "session.thinking.appended"
            ):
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
        if target != self._routing:
            # A Responses socket can only issue unbound commentary. Never
            # register a mismatched client id, even for a refusal.
            if target == "client" and self._routing == "responses":
                await self.append_commentary(
                    "Web search and external tools are unavailable in this mode.",
                    delegation_id=None,
                    can_publish=lambda: True,
                )
            return False
        if target == "client":
            if (
                identifier in self._seen_clients
                or len(self._seen_clients) >= 512
                or len(self._client_ids) >= 16
            ):
                return False
            self._seen_clients.add(identifier)
            self._client_ids.add(identifier)
        elif self._routing != "responses" or not self._steps.start(
            identifier, response
        ):
            return False
        logger.info(
            "OpenAI Live window=%s.%s delegation started target=%s.",
            self.window_epoch,
            self.socket_epoch,
            target,
        )
        self._events(
            DelegationStartedEvent(
                *self._epochs,
                identifier,
                response,
                target,
                offset,
                background=target == "client" and self._routing == "client",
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
        return self._steps.receive(
            delegation, payload, _summary(response) or _summary(payload)
        )

    def _request_close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> asyncio.Task[WindowCloseResult]:
        self.gate_close_sync(quarantine=quarantine)
        if self._settlement is None:
            self._uplink.mark_settling()
            self._settlement = asyncio.create_task(self._settle(reason))
        return self._settlement

    async def close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> WindowCloseResult:
        return await asyncio.shield(self._request_close(reason, quarantine=quarantine))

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
        if self.session_id is not None and self._reader is None:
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
            quarantined=self._uplink.quarantined,
            usage_seconds=self._seconds,
            error=self._error,
        )
        self._on_settled(self)
        self._events(WindowClosedEvent(*self._epochs, result))
        return result
