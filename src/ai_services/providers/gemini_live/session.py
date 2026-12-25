"""One Gemini Live interaction, from HTTP creation to server settlement."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any, Literal

from google import genai
from google.genai.interactions import APIWebSocketError, InteractionWebSocketConnection

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ControlEventSink,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.interface import PublishCheck
from src.ai_services.live_uplink import GatedPcmUplink
from src.ai_services.local_tools import NO_RESULT
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import GEMINI_LIVE_CAPABILITIES, GeminiLiveSettings

logger = get_logger(__name__)

# Left waiting for more than about 20 s, the duplex model fills the silence or
# invents a result.
TOOL_WAIT_S = 15.0


def _field(obj: Any, name: str) -> Any:
    # The SDK preserves nested dictionaries for unknown union variants.
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


class GeminiLiveWindowSession:
    response_audio_format = GEMINI_LIVE_CAPABILITIES.output_format

    def __init__(
        self,
        *,
        client: genai.Client,
        window_epoch: int,
        socket_epoch: int,
        output: OutputPort,
        events: ControlEventSink,
        on_settled: Callable[[GeminiLiveWindowSession], None],
        on_orphaned_create: Callable[[asyncio.Task[Any], float], None] | None = None,
        config: GeminiLiveSettings,
        stored: bool,
    ) -> None:
        self.window_epoch = window_epoch
        self.socket_epoch = socket_epoch
        self.session_id: str | None = None
        self.started = False
        self._epochs = window_epoch, socket_epoch
        self._events = events
        self._on_settled = on_settled
        self._on_orphaned_create = on_orphaned_create
        self._output = output
        self._close_timeout = config.close_timeout_s
        self._model = config.model
        self._api_version = config.api_version
        self._log_content = config.log_provider_content
        self._stored = stored
        self._interactions = client.aio.interactions
        self._transport = AsyncExitStack()
        self._conn: InteractionWebSocketConnection | None = None
        self._reader: asyncio.Task[None] | None = None
        self._writer: asyncio.Task[None] | None = None
        self._settlement: asyncio.Task[WindowCloseResult] | None = None
        self._uplink = GatedPcmUplink(
            asyncio.get_running_loop(), preroll_max_ms=config.preroll_max_ms
        )
        self._abort_requested = asyncio.Event()
        self._output_handle: PlaybackStreamHandle | None = None
        self._stream_id: str | None = None
        self._interrupted_stream: str | None = None
        self._roles: dict[str, Literal["user", "assistant"]] = {}
        self._steps: dict[int, str] = {}
        self._calls: dict[str, str] = {}  # Names of the calls without a result yet.
        self._call_timers: dict[str, asyncio.TimerHandle] = {}
        self._sends: set[asyncio.Task[bool]] = set()
        self._server_reason: str | None = None
        self._eof = False
        self._eof_expected = False
        self._seconds: float | None = None
        self._error: str | None = None
        self._started_at: float | None = None
        self._first_audio_sent = False
        self._first_audio_recv = False

    async def start(
        self,
        params: dict[str, Any],
        connect_timeout: float,
        signal: AttemptCancelSignal,
    ) -> None:
        if signal.cancelled:
            return
        began = time.monotonic()

        async def create() -> Any:
            # The task starts later, and its arguments hold the history: a
            # withdrawal in between must still keep it here.
            if signal.cancelled:
                return None
            return await self._interactions.create(
                **params, api_version=self._api_version
            )

        create_task = asyncio.create_task(create())
        try:
            interaction = await asyncio.shield(create_task)
        except asyncio.CancelledError:
            if self._on_orphaned_create is not None:
                self._on_orphaned_create(create_task, self._close_timeout)
            raise
        except Exception as exc:
            # The runtime logs opening exceptions. SDK errors may echo input.
            if self._log_content:
                raise
            failure = AIConnectionError(
                f"Gemini Live create failed ({type(exc).__name__})"
            )
            for name in ("status_code", "code"):
                if type(status := getattr(exc, name, None)) is int:
                    failure.status_code = status
            raise failure from None
        if interaction is None:
            return
        interaction_id = _field(interaction, "id")
        if not isinstance(interaction_id, str) or not interaction_id:
            raise AIConnectionError("Gemini Live create returned no interaction ID")
        self.session_id = interaction_id
        logger.info(
            "Gemini Live window=%s.%s created create_ms=%d.",
            self.window_epoch,
            self.socket_epoch,
            (time.monotonic() - began) * 1000,
        )
        if signal.cancelled:
            return

        # Once the ID is known we can interrupt both upgrade and acknowledgement.
        connect = asyncio.create_task(self._connect(connect_timeout))
        cancelled = asyncio.create_task(signal.wait())
        try:
            await asyncio.wait(
                (connect, cancelled), return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            connect.cancel()
            cancelled.cancel()
            await asyncio.gather(connect, cancelled, return_exceptions=True)
        if not signal.cancelled:
            connect.result()

    async def _connect(self, connect_timeout: float) -> None:
        assert self.session_id is not None
        began = time.monotonic()
        context = self._interactions.connect(
            self.session_id, api_version=self._api_version, timeout=connect_timeout
        )
        self._conn = await self._transport.enter_async_context(context)
        connected = time.monotonic()
        logger.info(
            "Gemini Live window=%s.%s socket open connect_ms=%d.",
            self.window_epoch,
            self.socket_epoch,
            (connected - began) * 1000,
        )
        async for event in self._conn.receive():
            if event.event_type in ("interaction.connected", "interaction.created"):
                self.started = True
                self._uplink.mark_started()
                self._started_at = time.monotonic()
                logger.info(
                    "Gemini Live window=%s.%s connected interaction=%s model=%s store=%s ack_ms=%d.",
                    self.window_epoch,
                    self.socket_epoch,
                    self.session_id,
                    self._model,
                    self._stored,
                    (self._started_at - connected) * 1000,
                )
                self._events(
                    WindowStartedEvent(
                        *self._epochs, self.session_id, None, self._stored, self._model
                    )
                )
                return
            if event.event_type in (
                "error",
                "interaction.cancelled",
                "interaction.canceled",
            ):
                raise AIConnectionError("Gemini Live connection rejected")
            if event.event_type in (
                "interaction.completed",
                "interaction.requires_reconnection",
            ):
                raise AIConnectionError("Gemini Live interaction ended during startup")
        raise AIConnectionError("Gemini Live connection ended before acknowledgement")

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
        if quarantine:
            self._uplink.call_on_loop(self._abort_requested.set)
        if handle is not None:
            self._uplink.call_on_loop(self._output.flush, handle)

    async def _write(self) -> None:
        assert self._conn is not None
        try:
            while (pcm := await self._uplink.next_chunk()) is not None:
                for frame in self._frames(pcm):
                    await self._send_if_open(frame)
                if not self._first_audio_sent:
                    self._first_audio_sent = True
                    logger.debug(
                        "Gemini Live window=%s.%s first outbound audio chunk sent bytes=%d.",
                        self.window_epoch,
                        self.socket_epoch,
                        len(pcm),
                    )
        except Exception as exc:
            self._on_write_error(type(exc).__name__)

    def _on_write_error(self, detail: str) -> None:
        self._error = detail
        self._events(WindowHealthEvent(*self._epochs, "error", detail))
        self._request_close("error")

    def _frames(self, pcm: bytes) -> list[dict[str, Any]]:
        data = base64.b64encode(pcm).decode("ascii")
        return [{"event_type": "input.audio.append", "data": data}]

    async def _send_if_open(self, event: dict[str, Any]) -> bool:
        with self._uplink.lock:
            if not self._uplink.is_open or self._conn is None:
                return False
            conn = self._conn
        await conn.send(event)
        return True

    async def submit_tool_outputs(
        self,
        batch_id: str,
        outputs: tuple[ToolOutput, ...],
        *,
        can_publish: PublishCheck,
    ) -> bool:
        for output in outputs:
            if not can_publish():
                return False
            name = self._take_call(output.call_id)
            if name is None:
                return False
            spoken = False
            try:
                sent = await self._send_result(output.call_id, name, output.output)
                spoken = sent and can_publish()  # The task may be cancelled by now.
            finally:
                if not spoken:
                    self._give_up()
            if not spoken:
                return False
        return True

    async def append_commentary(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool:
        return False

    async def append_thinking(
        self, content: str, *, delegation_id: str | None, can_publish: PublishCheck
    ) -> bool:
        return False

    def finish_client_delegation(self, delegation_id: str) -> None:
        if not self._uplink.is_open or (name := self._take_call(delegation_id)) is None:
            return
        task = asyncio.create_task(self._send_result(delegation_id, name, NO_RESULT))
        self._sends.add(task)
        task.add_done_callback(self._sends.discard)

    def _give_up(self) -> None:
        """The model will not speak about a result."""

    async def _send_result(self, call_id: str, name: str, result: str) -> bool:
        try:
            return await self._send_if_open(
                {
                    "event_type": "function_result",
                    "call_id": call_id,
                    "name": name,
                    "is_error": False,
                    "result": result,
                }
            )
        except Exception as exc:
            self._on_write_error(type(exc).__name__)
            return False

    def _take_call(self, call_id: str) -> str | None:
        if timer := self._call_timers.pop(call_id, None):
            timer.cancel()
        return self._calls.pop(call_id, None)

    def _wait_for_result(self, call_id: str) -> None:
        self._call_timers[call_id] = asyncio.get_running_loop().call_later(
            TOOL_WAIT_S, self._stop_waiting, call_id
        )

    def _stop_waiting(self, call_id: str) -> None:
        if not self._uplink.is_open:
            return
        self._events(DelegationFinishedEvent(*self._epochs, call_id, None, "expired"))
        self.finish_client_delegation(call_id)

    def _tool_call(self, event: Any) -> None:
        if not event.call_id or not event.name:
            return
        self._calls[event.call_id] = event.name
        self._wait_for_result(event.call_id)
        arguments = json.dumps(event.arguments or {}, ensure_ascii=False)
        self._events(
            ToolBatchRequestedEvent(
                *self._epochs,
                event.call_id,
                None,
                None,
                (ToolCall(event.call_id, event.name, arguments),),
            )
        )

    async def _read(self) -> None:
        assert self._conn is not None
        try:
            async for event in self._conn.receive():
                self._dispatch(event)
                if self._server_reason is not None:
                    return
        except APIWebSocketError:
            pass
        except Exception as exc:
            self._error = type(exc).__name__
            self._events(WindowHealthEvent(*self._epochs, "error", self._error))
            return
        finally:
            if self._settlement is None:
                self._on_stream_end()
        # The SDK treats a normal reconnect EOF as terminal, so cancel() on
        # that socket would silently do nothing. Use the HTTP endpoint.
        self._eof = True
        if not self._eof_expected:
            self._events(WindowHealthEvent(*self._epochs, "eof_without_closed"))

    def _on_stream_end(self) -> None:
        self._request_close("disconnect")

    def _usage(self, event: Any) -> None:
        for key in ("usage", "step_usage"):
            seconds = _field(getattr(event, key, None), "total_audio_seconds")
            if type(seconds) in (float, int) and 0 <= seconds < math.inf:
                self._seconds = seconds
                self._events(UsageUpdatedEvent(*self._epochs, seconds))
                return

    def _decode_pcm(self, event: Any) -> bytes:
        try:
            return base64.b64decode(_field(event, "data"), validate=True)
        except (TypeError, ValueError):
            kind = "output.audio.append"
            self._events(WindowHealthEvent(*self._epochs, "unknown_event", kind))
            return b""

    def _audio_event(self, kind: str, event: Any) -> None:
        stream = _field(event, "stream_id")
        pcm = None
        if kind == "output.audio.append":
            pcm = self._decode_pcm(event)
            if not pcm:
                return
        flush_handle: PlaybackStreamHandle | None = None
        end_handle: PlaybackStreamHandle | None = None
        need_begin_name: str | None = None
        enqueue_handle: PlaybackStreamHandle | None = None
        with self._uplink.lock:
            if not self._uplink.is_open:
                return
            handle = self._output_handle
            if kind == "output.interrupted":
                if handle is not None:
                    self._interrupted_stream = self._stream_id
                    flush_handle = handle
                self._output_handle = None
                self._stream_id = None
            elif kind == "output.audio.stop":
                if stream and (
                    stream == self._interrupted_stream
                    or (self._stream_id and stream != self._stream_id)
                ):
                    return
                if handle is not None:
                    end_handle = handle
                self._output_handle = None
                self._stream_id = None
            else:
                if kind == "output.audio.start":
                    if stream == self._interrupted_stream:
                        self._interrupted_stream = None
                    if handle is not None and self._stream_id != stream:
                        end_handle = handle
                        self._output_handle = None
                        handle = None
                    self._stream_id = stream
                elif stream and (
                    stream == self._interrupted_stream
                    or (self._stream_id and stream != self._stream_id)
                ):
                    return  # A late frame from a superseded stream.
                if handle is None:
                    self._stream_id = stream
                    need_begin_name = (
                        stream or f"gemini-{self.window_epoch}-{self.socket_epoch}"
                    )
                else:
                    enqueue_handle = handle

        if flush_handle is not None:
            logger.info(
                "Gemini Live window=%s.%s server interrupted active audio stream.",
                self.window_epoch,
                self.socket_epoch,
            )
            self._output.flush(flush_handle)
            return
        if end_handle is not None:
            self._output.end_stream(end_handle)
            if kind == "output.audio.stop":
                return
        if need_begin_name is not None:
            new_handle = self._output.begin(
                need_begin_name,
                self.response_audio_format,
                profile=OutputProfile.LIVE,
            )
            orphan_flush = False
            with self._uplink.lock:
                if not self._uplink.is_open:
                    orphan_flush = True
                else:
                    self._output_handle = new_handle
                    enqueue_handle = new_handle
            if orphan_flush:
                self._output.flush(new_handle)
                return
        if pcm is not None and enqueue_handle is not None:
            self._log_first_audio(self._started_at, len(pcm))
            self._output.enqueue(enqueue_handle, pcm)

    def _log_first_audio(self, since: float | None, size: int) -> None:
        if self._first_audio_recv:
            return
        self._first_audio_recv = True
        logger.info(
            "Gemini Live window=%s.%s first audio output received ttfa_ms=%d bytes=%d.",
            self.window_epoch,
            self.socket_epoch,
            -1 if since is None else (time.monotonic() - since) * 1000,
            size,
        )

    def _dispatch(self, event: Any) -> None:
        kind = event.event_type
        match kind:
            case (
                "output.audio.start"
                | "output.audio.append"
                | "output.audio.stop"
                | "output.interrupted"
            ):
                self._audio_event(kind, event)
            case "output.transcript.start":
                self._roles[event.transcript_id] = (
                    "user" if event.source == "user" else "assistant"
                )
            case "output.transcript.delta":
                if event.transcription_type in (None, "final") and isinstance(
                    event.text, str
                ):
                    role = self._roles.get(event.transcript_id, "assistant")
                    self._events(
                        TranscriptDeltaEvent(
                            *self._epochs, role, event.text, None, None
                        )
                    )
            case "output.transcript.stop":
                self._roles.pop(event.transcript_id, None)
            case "step.start":
                target = _field(event.step, "type")
                if (
                    isinstance(target, str)
                    and target.endswith("_call")
                    and target != "function_call"  # Reported with its arguments.
                ):
                    identifier = _field(event.step, "id") or f"step-{event.index}"
                    self._steps[event.index] = identifier
                    logger.info(
                        "Gemini Live window=%s.%s tool step started id=%s type=%s.",
                        self.window_epoch,
                        self.socket_epoch,
                        identifier,
                        target,
                    )
                    self._events(
                        DelegationStartedEvent(
                            *self._epochs, identifier, None, target, None
                        )
                    )
            case "step.stop":
                if identifier := self._steps.pop(event.index, None):
                    logger.info(
                        "Gemini Live window=%s.%s tool step finished id=%s.",
                        self.window_epoch,
                        self.socket_epoch,
                        identifier,
                    )
                    self._events(
                        DelegationFinishedEvent(
                            *self._epochs, identifier, None, "completed"
                        )
                    )
                self._usage(event)
            case "step.delta":
                if _field(event.delta, "type") == "audio" and _field(
                    event.delta, "data"
                ):
                    self._audio_event("output.audio.append", event.delta)
            case "function_call":
                self._tool_call(event)
            case "media.standby" | "media.active" | "interaction.status_update":
                pass
            case "interaction.connected" | "interaction.created":
                pass  # The first acknowledgement already started the window.
            case "interaction.requires_reconnection":
                self._events(
                    WindowHealthEvent(*self._epochs, "error", "requires_reconnection")
                )
                self._request_close("expired")
            case "interaction.completed":
                self._server_reason = "close_requested"
                self._usage(event)
            case "interaction.cancelled" | "interaction.canceled":
                self._server_reason = "cancelled"
                self._usage(event)
            case "error":
                error = getattr(event, "error", None)
                safe_detail = _field(error, "code") or "error"
                logger.warning(
                    "Gemini Live window=%s.%s server error detail=%s.",
                    self.window_epoch,
                    self.socket_epoch,
                    safe_detail,
                )
                if self._log_content:
                    logger.debug(
                        "Gemini Live server error message: %s", _field(error, "message")
                    )
                self._events(WindowHealthEvent(*self._epochs, "error", safe_detail))
            case _:
                logger.debug(
                    "Gemini Live window=%s.%s unknown event type=%s.",
                    self.window_epoch,
                    self.socket_epoch,
                    kind,
                )
                self._events(WindowHealthEvent(*self._epochs, "unknown_event", kind))

    def _request_close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> asyncio.Task[WindowCloseResult]:
        self.gate_close_sync(quarantine=quarantine)
        if self._settlement is None:
            self._uplink.mark_settling()
            self._settlement = asyncio.create_task(self._settle(reason))
        return self._settlement

    async def cancel_open(self, signal: AttemptCancelSignal) -> WindowCloseResult:
        # Revocation before activation always aborts billing, but only the
        # caller knows whether the attempt also requires quarantine.
        return await asyncio.shield(
            self._request_close(
                signal.reason or "open_cancelled", quarantine=signal.quarantine
            )
        )

    async def close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> WindowCloseResult:
        return await asyncio.shield(
            self._request_close(
                reason, quarantine=quarantine or reason == "open_cancelled"
            )
        )

    async def _abort(self) -> None:
        if not self.session_id:
            return
        if self._conn is not None and not self._eof:
            try:
                async with asyncio.timeout(self._close_timeout):
                    await self._conn.cancel()
                return
            except Exception as exc:
                self._error = self._error or type(exc).__name__
        # No upgrade, or the peer dropped the connection before cancellation.
        try:
            async with asyncio.timeout(self._close_timeout):
                await self._interactions.cancel(
                    self.session_id, api_version=self._api_version
                )
        except Exception as exc:
            self._error = self._error or type(exc).__name__

    async def _exit_transport(self) -> None:
        try:
            await self._transport.aclose()
        except Exception as exc:
            self._error = self._error or type(exc).__name__
        self._conn = None

    async def discard_attempt(self) -> None:
        await self._abort()
        await self._exit_transport()

    async def _settle(self, reason: CloseReason) -> WindowCloseResult:
        for timer in self._call_timers.values():
            timer.cancel()
        senders = [*self._sends, *([self._writer] if self._writer else ())]
        for sender in senders:
            sender.cancel()
        await asyncio.gather(*senders, return_exceptions=True)
        reader = self._reader
        quarantined = self._uplink.quarantined
        abandoned = quarantined or self._abort_requested.is_set()
        if reader is not None and not reader.done() and not abandoned:
            assert self._conn is not None
            # Consent can be revoked even while waiting for completion.
            abort = asyncio.create_task(self._abort_requested.wait())
            try:
                async with asyncio.timeout(self._close_timeout):
                    await self._conn.complete()
                    await asyncio.wait(
                        (reader, abort), return_when=asyncio.FIRST_COMPLETED
                    )
            except Exception as exc:
                self._error = type(exc).__name__
            finally:
                abort.cancel()
                await asyncio.gather(abort, return_exceptions=True)
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        if self._server_reason is None:
            await self._abort()
        await self._exit_transport()
        quarantined = self._uplink.quarantined
        result = WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason=self._server_reason,
            finalized=self._server_reason == "close_requested",
            stored=self.started and self._stored,
            quarantined=quarantined,
            usage_seconds=self._seconds,
            error=self._error,
        )
        self._on_settled(self)
        self._events(WindowClosedEvent(*self._epochs, result))
        return result
