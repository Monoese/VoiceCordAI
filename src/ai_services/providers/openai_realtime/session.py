"""A single Realtime conversation. Only the PCM writer can request a manual answer."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, cast

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import RealtimeClientEventParam
from openai.types.websocket_connection_options import WebSocketConnectionOptions
from websockets.exceptions import ConnectionClosed

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ContinuityMessage,
    ContinuityPlan,
    ControlEvent,
    ControlEventSink,
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.live_uplink import GatedPcmUplink
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import (
    OPENAI_REALTIME_CAPABILITIES,
    OpenAIRealtimeSettings,
    create_message,
    validate_session_updated,
)

logger = get_logger(__name__)

_TRANSCRIPT_WAIT_S = 2.0
_PLAYBACK_TICK_S = 0.25
_PCM_BYTES_PER_MS = 48


def _safe_identifier(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,63}", value):
        return value
    return None


@dataclass(slots=True, repr=False)
class _Turn:
    user_id: str
    requested_at: float
    response_id: str | None = None
    item_id: str | None = None
    handle: PlaybackStreamHandle | None = None
    audio_bytes: int = 0
    audio_done: bool = False
    user: str | None = None
    assistant: str = ""
    reported: int = 0
    done: bool = False
    deadline: float = 0

    def heard(self, played_ms: int | None) -> bool:
        return bool(
            self.audio_bytes
            and played_ms
            and played_ms >= self.audio_bytes // _PCM_BYTES_PER_MS
        )

    def end_audio(self, output: OutputPort) -> None:
        if self.handle and not self.audio_done:
            output.end_stream(self.handle)
        self.audio_done = True

    def take_played(self, played_ms: int | None) -> str:
        if not self.assistant or not self.audio_bytes or not played_ms:
            return ""
        end = len(self.assistant)
        if not self.heard(played_ms):
            # Without word timings, estimate the heard prefix from PCM duration.
            end = end * played_ms * _PCM_BYTES_PER_MS // self.audio_bytes
            if re.search(r"\s", self.assistant.strip()):
                while end > self.reported and not self.assistant[end].isspace():
                    end -= 1
        if end <= self.reported:
            return ""
        delta = self.assistant[self.reported : end]
        self.reported = end
        return delta


class OpenAIRealtimeWindowSession:
    response_audio_format = OPENAI_REALTIME_CAPABILITIES.output_format

    def __init__(
        self,
        *,
        window_epoch: int,
        socket_epoch: int,
        manual: bool,
        config: OpenAIRealtimeSettings,
        output: OutputPort,
        events: ControlEventSink,
        on_settled: Callable[[OpenAIRealtimeWindowSession], None],
    ) -> None:
        self.window_epoch = window_epoch
        self.socket_epoch = socket_epoch
        self.session_id: str | None = None
        self._epochs = window_epoch, socket_epoch
        self._events = events
        self._on_settled = on_settled
        self._output = output
        self._manual = manual
        self._config = config
        self._loop = asyncio.get_running_loop()
        self._uplink = GatedPcmUplink(self._loop, preroll_max_ms=config.preroll_max_ms)
        self._conn: AsyncRealtimeConnection | None = None
        self._expires: float | None = None
        self._workers: list[asyncio.Task[None]] = []
        self._settlement: asyncio.Task[WindowCloseResult] | None = None
        self._send_lock = asyncio.Lock()
        self._phase: Literal[
            "held", "sealed", "committing", "requested", "finished"
        ] = "held"
        self._committed = asyncio.Event()
        self._turn: _Turn | None = None
        self._seen: set[str] = set()
        self._history: dict[str, _Turn] = {}
        self._timer: asyncio.TimerHandle | None = None
        self._terminal_error: str | None = None

    def _error_detail(self, error: dict[str, Any], fallback: str) -> str:
        code, category, param = (
            _safe_identifier(error.get(key)) for key in ("code", "type", "param")
        )
        logger.warning(
            "OpenAI Realtime window=%s.%s server error code=%s type=%s param=%s.",
            *self._epochs,
            code,
            category,
            param,
        )
        return code or category or fallback

    async def start(
        self, client: AsyncOpenAI, plan: ContinuityPlan, signal: AttemptCancelSignal
    ) -> None:
        options = cast(WebSocketConnectionOptions, {"close_timeout": 1})
        began = self._loop.time()
        self._conn = await client.realtime.connect(
            model=self._config.model,
            max_retries=0,
            on_reconnecting=None,
            websocket_connection_options=options,
        ).enter()
        if signal.cancelled:
            return
        connected = self._loop.time()
        logger.info(
            "OpenAI Realtime window=%s.%s socket open connect_ms=%d.",
            *self._epochs,
            (connected - began) * 1000,
        )
        await self._conn.session.update(
            session=self._config.session_params(self._manual)
        )
        while not signal.cancelled:
            event = json.loads(await self._conn.recv_bytes())
            if event["type"] == "error":
                detail = self._error_detail(event["error"], "realtime_error")
                self._events(WindowHealthEvent(*self._epochs, "error", detail))
                raise AIConnectionError("Realtime setup rejected.")
            if event["type"] not in ("session.created", "session.updated"):
                continue
            session = event["session"]
            self.session_id = session.get("id", self.session_id)
            if expires := session.get("expires_at"):
                self._expires = time.monotonic() + expires - time.time()
            if event["type"] == "session.updated":
                validate_session_updated(session, self._manual)
                if not isinstance(self.session_id, str) or not self.session_id:
                    raise AIConnectionError("Missing Realtime session ID.")
                break

        for message in plan.initial_input:
            payload = json.dumps(create_message(message))
            if signal.cancelled:
                return
            await self._conn.send_raw(payload)
        if not signal.cancelled:
            logger.info(
                "OpenAI Realtime window=%s.%s session ready start_ms=%d.",
                *self._epochs,
                (self._loop.time() - connected) * 1000,
            )

    def activate(self) -> None:
        assert self.session_id is not None
        self._uplink.mark_started()
        if not self._uplink.activate():
            raise AIConnectionError("Realtime activation refused.")
        self._workers = [
            asyncio.create_task(self._read()),
            asyncio.create_task(self._write()),
        ]
        self._events(
            WindowStartedEvent(
                *self._epochs, self.session_id, self._expires, False, self._config.model
            )
        )

    def push(self, pcm: bytes) -> bool:
        return bool(pcm) and self._uplink.push(pcm)

    def end_utterance(self) -> bool:
        if not self._manual or not self._uplink.finish():
            return False
        self._phase = "sealed"
        return True

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        def detach() -> None:
            turn, self._turn = self._turn, None
            self._history.clear()
            if turn and turn.handle:
                self._output.flush(turn.handle)

        self._uplink.close_sync(quarantine=quarantine, under_lock=detach)
        self._uplink.call_on_loop(self._committed.set)

    async def inject_context(self, text: str) -> None:
        await self._send(create_message(ContinuityMessage("developer", text)))

    async def submit_tool_output(self, call_id: str, output: str) -> None:
        raise NotImplementedError("Realtime function calls are disabled.")

    async def _send(self, event: RealtimeClientEventParam) -> bool:
        # Encode before the gate check. Never replay uncertain writes on another socket.
        payload = json.dumps(event)
        async with self._send_lock:
            if event["type"] == "response.create" and (turn := self._turn):
                turn.requested_at = self._loop.time()
            if not self._uplink.is_open or self._conn is None:
                return False
            await self._conn.send_raw(payload)
            return True

    async def _write(self) -> None:
        try:
            while (pcm := await self._uplink.next_chunk()) is not None:
                if pcm:
                    await self._send(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm).decode(),
                        }
                    )
                    continue
                self._phase = "committing"
                async with asyncio.timeout(self._config.request_timeout_s):
                    await self._send(
                        {"type": "input_audio_buffer.commit", "event_id": "commit"}
                    )
                    await self._committed.wait()
                    self._phase = "requested"
                    if not await self._send({"type": "response.create"}):
                        self._request_close("open_cancelled")
                return
        except TimeoutError:
            self._fail("commit_timeout")
        except Exception as exc:
            self._fail(type(exc).__name__)

    async def _read(self) -> None:
        assert self._conn is not None
        try:
            while self._uplink.is_open:
                event = json.loads(await self._conn.recv_bytes())
                if not self._uplink.is_open:
                    return
                if event["type"] == "error":
                    fallback = (
                        "commit_rejected"
                        if event["error"].get("event_id") == "commit"
                        else "realtime_error"
                    )
                    self._fail(self._error_detail(event["error"], fallback))
                    return
                outgoing: list[ControlEvent] = []
                with self._uplink.lock:
                    if not self._uplink.is_open:
                        return
                    control = self._dispatch(event, outgoing)
                self._emit(outgoing)
                if control:
                    await self._send(control)
        except ConnectionClosed:
            self._fail("socket_closed", eof=True)
        except Exception as exc:
            self._fail(type(exc).__name__)

    def _dispatch(
        self, event: dict[str, Any], outgoing: list[ControlEvent]
    ) -> RealtimeClientEventParam | None:
        kind = event["type"]
        turn = self._turn
        if kind == "input_audio_buffer.speech_started" and not self._manual:
            return self._interrupt()
        if kind == "input_audio_buffer.committed":
            if self._manual and (
                self._phase != "committing" or self._committed.is_set()
            ):
                return None
            # VAD has no user item ID on response.created. Only the next response
            # after a commit is eligible, until speech_started revokes that turn.
            control = self._interrupt() if turn else None
            self._turn = _Turn(event["item_id"], self._loop.time())
            self._history[self._turn.user_id] = self._turn
            self._committed.set()
            return control
        if kind in (
            "conversation.item.input_audio_transcription.completed",
            "conversation.item.input_audio_transcription.failed",
        ):
            target = self._history.get(event["item_id"])
            if target and target.user is None:
                if not target.deadline or self._loop.time() < target.deadline:
                    target.user = event.get("transcript", "")
                self._publish(outgoing)
        elif kind == "response.created":
            response_id = event["response"]["id"]
            if response_id and response_id not in self._seen:
                self._seen.add(response_id)
                if (
                    turn
                    and turn.response_id is None
                    and (not self._manual or self._phase == "requested")
                ):
                    turn.response_id = response_id
        elif turn and turn.response_id and not turn.done:
            if kind == "response.done":
                response = event["response"]
                if response["id"] == turn.response_id:
                    self._done(turn, response, outgoing)
            elif event.get("response_id") == turn.response_id:
                self._response_event(turn, event)
                if turn.audio_done and turn.assistant:
                    self._publish(outgoing)
        return None

    def _response_event(self, turn: _Turn, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "response.output_item.added":
            item = event["item"]
            if (
                item["type"] == "message"
                and item.get("role") == "assistant"
                and not turn.item_id
            ):
                turn.item_id = item["id"]
            return
        if kind not in (
            "response.output_audio.delta",
            "response.output_audio.done",
            "response.output_audio_transcript.done",
        ):
            return
        item_id = event["item_id"]
        if (
            not item_id
            or event["content_index"] != 0
            or turn.item_id not in (None, item_id)
        ):
            return
        turn.item_id = item_id
        if kind == "response.output_audio_transcript.done":
            turn.assistant = event["transcript"]
            turn.deadline = self._loop.time() + _TRANSCRIPT_WAIT_S
            return
        if kind == "response.output_audio.done":
            turn.end_audio(self._output)
            return
        if turn.audio_done:
            return
        pcm = base64.b64decode(event["delta"], validate=True)
        if not pcm:
            return
        if turn.handle is None:
            logger.info(
                "OpenAI Realtime window=%s.%s first audio output received ttfa_ms=%d bytes=%d.",
                *self._epochs,
                (self._loop.time() - turn.requested_at) * 1000,
                len(pcm),
            )
            turn.handle = self._output.begin(
                f"realtime-{self.socket_epoch}-{turn.response_id}",
                self.response_audio_format,
                profile=OutputProfile.TURN,
            )
        self._output.enqueue(turn.handle, pcm)
        turn.audio_bytes += len(pcm)

    def _interrupt(self) -> RealtimeClientEventParam | None:
        turn, self._turn = self._turn, None
        if not turn:
            return None
        played = self._output.flush(turn.handle) if turn.handle else None
        if turn.done and turn.heard(played):
            return None
        self._history.pop(turn.user_id, None)
        if not turn.item_id:
            return None
        # Zero is not specified as a valid truncation point. Remove unheard items.
        cutoff = min(played or 0, turn.audio_bytes // _PCM_BYTES_PER_MS)
        if cutoff <= 0:
            return {"type": "conversation.item.delete", "item_id": turn.item_id}
        return {
            "type": "conversation.item.truncate",
            "item_id": turn.item_id,
            "content_index": 0,
            "audio_end_ms": cutoff,
        }

    def _done(
        self, turn: _Turn, response: dict[str, Any], outgoing: list[ControlEvent]
    ) -> None:
        turn.done = True
        turn.end_audio(self._output)
        status = response["status"]
        if status != "completed":
            details = response.get("status_details") or {}
            if status == "incomplete":
                detail = (
                    _safe_identifier(details.get("reason")) or "response_incomplete"
                )
            elif status == "cancelled":
                detail = "response_cancelled"
            else:
                detail = self._error_detail(
                    details.get("error") or {}, "response_failed"
                )
            outgoing.append(WindowHealthEvent(*self._epochs, "error", detail))
        self._publish(outgoing)

    def _publish(self, outgoing: list[ControlEvent]) -> None:
        if self._timer:
            self._timer.cancel()
            self._timer = None
        while self._history:
            turn = next(iter(self._history.values()))
            if turn.user:
                outgoing.append(
                    TranscriptDeltaEvent(*self._epochs, "user", turn.user, None, None)
                )
                turn.user = ""
            if not turn.audio_done or not (turn.assistant or turn.done):
                return
            if turn.handle:
                if turn.assistant and turn.user is None:
                    if turn.deadline > self._loop.time():
                        self._timer = self._loop.call_at(turn.deadline, self._tick)
                        return
                    turn.user = ""  # Never append a delayed question after its answer.
                stream_id = turn.handle.stream_id
                played = self._output.get_played_ms(stream_id)
                if delta := turn.take_played(played):
                    outgoing.append(
                        TranscriptDeltaEvent(
                            *self._epochs, "assistant", delta, None, None
                        )
                    )
                if (
                    not turn.heard(played)
                    and not self._output.stream_overflowed(stream_id)
                    and self._output.snapshot().active_handle == turn.handle
                ):
                    self._timer = self._loop.call_later(_PLAYBACK_TICK_S, self._tick)
                    return
            if not turn.done:
                return
            self._history.pop(turn.user_id)
        if self._turn and self._turn.done:
            self._finish(outgoing)

    def _tick(self) -> None:
        outgoing: list[ControlEvent] = []
        with self._uplink.lock:
            if not self._uplink.is_open:
                return
            self._publish(outgoing)
        self._emit(outgoing)
        if self._terminal_error and self._phase == "finished":
            self._request_close("error", error=self._terminal_error)

    def _finish(self, outgoing: list[ControlEvent]) -> None:
        if self._manual and self._phase not in ("held", "finished"):
            self._phase = "finished"
            outgoing.append(ReplyFinishedEvent(*self._epochs))

    def _emit(self, outgoing: list[ControlEvent]) -> None:
        # The sink can synchronously revoke the window. Never call it under the gate.
        for event in outgoing:
            if self._uplink.is_open:
                self._events(event)

    def _fail(self, detail: str, *, eof: bool = False) -> None:
        outgoing: list[ControlEvent] = []
        with self._uplink.lock:
            if not self._uplink.is_open:
                return
            if eof:
                outgoing.append(WindowHealthEvent(*self._epochs, "eof_without_closed"))
            if self._phase != "finished":
                outgoing.append(WindowHealthEvent(*self._epochs, "error", detail))
            if self._turn:
                if not self._turn.audio_done:
                    self._turn.assistant = ""
                self._turn.end_audio(self._output)
                self._turn.done = True
            if self._manual and self._turn:
                self._terminal_error = detail
                self._publish(outgoing)
            else:
                self._finish(outgoing)
        self._emit(outgoing)
        if not self._terminal_error or self._phase == "finished":
            self._request_close("error", error=detail)

    def _request_close(
        self, reason: CloseReason, *, error: str | None = None
    ) -> asyncio.Task[WindowCloseResult]:
        if self._settlement is None:
            self._uplink.mark_settling()
            self._uplink.close_sync(quarantine=False, under_lock=self._history.clear)
            if self._timer:
                self._timer.cancel()
            self._settlement = asyncio.create_task(self._settle(reason, error))
        return self._settlement

    async def close(
        self, reason: CloseReason, *, quarantine: bool = False
    ) -> WindowCloseResult:
        self.gate_close_sync(quarantine=quarantine)
        return await asyncio.shield(self._request_close(reason))

    async def _settle(
        self, reason: CloseReason, error: str | None
    ) -> WindowCloseResult:
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        if self._conn is not None:
            try:
                await self._conn.close()
            except Exception as exc:
                error = type(exc).__name__
            self._conn = None
        result = WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason=None,
            finalized=error is None,
            stored=False,
            quarantined=self._uplink.quarantined,
            usage_seconds=None,
            error=error,
        )
        self._on_settled(self)
        if self._workers:
            # On remote EOF the controller adopts the sealed, still-revocable tail.
            with self._uplink.lock:
                self._turn = None
            self._events(WindowClosedEvent(*self._epochs, result))
        return result
