"""A single Realtime conversation. Only the PCM writer can request a manual answer."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from openai import AsyncOpenAI
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from openai.types.realtime import RealtimeClientEventParam
from openai.types.websocket_connection_options import WebSocketConnectionOptions
from websockets.exceptions import ConnectionClosed

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ContinuityPlan,
    ControlEvent,
    ControlEventSink,
    ReplyFinishedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.heard_reply import (
    BYTES_PER_MS,
    PLAYBACK_TICK_S,
    TRANSCRIPT_WAIT_S,
    HeardReply,
)
from src.ai_services.interface import PublishCheck
from src.ai_services.live_uplink import GatedPcmUplink
from src.ai_services.local_tools import NO_RESULT
from src.audio.contracts import OutputPort, OutputProfile
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import (
    OPENAI_REALTIME_CAPABILITIES,
    OpenAIRealtimeSettings,
    create_message,
    validate_session_updated,
)

logger = get_logger(__name__)

# Answers to these must not end the call: the item may be gone already, or the
# server may have started an answer of its own.
_INTERRUPT_ID = "interrupt"
_FOLLOW_UP_ID = "follow_up"


def _safe_identifier(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,63}", value):
        return value
    return None


def _tool_output(call_id: str, output: str) -> RealtimeClientEventParam:
    return {
        "type": "conversation.item.create",
        "item": {"type": "function_call_output", "call_id": call_id, "output": output},
    }


@dataclass(slots=True, repr=False)
class _Message:
    audio_bytes: int = 0
    text: str = ""


@dataclass(slots=True, repr=False, kw_only=True)
class _Turn(HeardReply):
    user_id: str
    requested_at: float
    response_id: str | None = None
    messages: dict[str, _Message] = field(default_factory=dict)
    audio_done: bool = False
    called: bool = False  # It asked for a tool.
    user: str | None = None
    interrupted: bool = False

    def end_audio(self, output: OutputPort) -> None:
        if self.handle and not self.audio_done:
            output.end_stream(self.handle)
        self.audio_done = True

    def heard_messages(self, played_ms: int) -> str:
        """The messages heard to their end. Only the last one can still grow."""
        texts = []
        for message in list(self.messages.values())[:-1]:
            played_ms -= message.audio_bytes // BYTES_PER_MS
            if played_ms < 0:
                break
            texts.append(message.text)
        return " ".join(filter(None, texts))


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
        if manual:
            self._uplink.hold_question(lambda: self._request_close("incomplete"))
        self._conn: AsyncRealtimeConnection | None = None
        self._expires: float | None = None
        self._workers: list[asyncio.Task[None]] = []
        self._settlement: asyncio.Task[WindowCloseResult] | None = None
        self._send_lock = asyncio.Lock()
        self._phase: Literal[
            "held", "sealed", "committing", "requested", "finished"
        ] = "held"
        self._released_at: float | None = None
        self._committed = asyncio.Event()
        self._turn: _Turn | None = None
        self._seen: set[str] = set()
        self._history: dict[str, _Turn] = {}
        self._timer: asyncio.TimerHandle | None = None
        self._terminal_error: str | None = None
        self._sends: set[asyncio.Task[None]] = set()
        self._active: str | None = None  # The response the server is generating.
        self._user_speaking = False
        self._calls: set[str] = set()  # Tool calls still waiting for their output.
        self._answering = 0  # Outputs being sent.
        self._owed = False  # An output was sent that no response covers yet.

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
        self._released_at = self._loop.time()
        return True

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        turn: _Turn | None = None

        def detach() -> None:
            nonlocal turn
            turn, self._turn = self._turn, None
            self._history.clear()

        self._uplink.close_sync(quarantine=quarantine, under_lock=detach)
        if turn and turn.handle:
            self._uplink.call_on_loop(self._output.flush, turn.handle)
        self._uplink.call_on_loop(self._committed.set)

    async def submit_tool_outputs(
        self,
        batch_id: str,
        outputs: tuple[ToolOutput, ...],
        *,
        can_publish: PublishCheck,
    ) -> bool:
        left = [output.call_id for output in outputs]
        with self._uplink.lock:
            if not self._calls.issuperset(left):
                return False
            self._calls.difference_update(left)
            self._answering += 1

        def begin() -> bool:
            if not can_publish():
                return False
            left.pop(0)  # From here on it may have arrived.
            return True

        spoken = False
        try:
            for output in outputs:
                if not await self._send(
                    _tool_output(output.call_id, output.output), begin
                ):
                    break
            else:
                spoken = can_publish()  # The task may be cancelled by now.
        except ConnectionClosed:
            pass  # The reader reports it.
        finally:
            self._answered(spoken, left)
        return spoken

    def _answered(self, spoken: bool, left: list[str]) -> None:
        outgoing: list[ControlEvent] = []
        with self._uplink.lock:
            self._answering -= 1
            if not self._uplink.is_open:
                return
            if spoken:
                self._owed = True
                self._follow_up()
            else:
                self._give_up(left, outgoing)
        self._emit(outgoing)

    def finish_client_delegation(self, delegation_id: str) -> None:
        outgoing: list[ControlEvent] = []
        with self._uplink.lock:
            if delegation_id not in self._calls or not self._uplink.is_open:
                return
            self._calls.remove(delegation_id)
            self._give_up([delegation_id], outgoing)
        self._emit(outgoing)

    def _give_up(self, call_ids: list[str], outgoing: list[ControlEvent]) -> None:
        """These calls get no result."""
        if self._manual:
            self._publish(outgoing)  # Nothing more to wait for.
            return
        for call_id in call_ids:  # The model must not say later that they still run.
            self._send_soon(_tool_output(call_id, NO_RESULT))

    def _follow_up(self) -> None:
        """Ask for the answer to a tool output once everyone is silent."""
        if (
            not self._owed
            or self._user_speaking
            or self._history
            or not self._uplink.is_open
        ):
            return
        self._owed = False
        key = f"{_FOLLOW_UP_ID}_{len(self._seen)}"
        turn = _Turn(user_id=key, user="", requested_at=self._loop.time())
        self._turn = self._history[key] = turn
        self._send_soon(
            {
                "type": "response.create",
                "event_id": _FOLLOW_UP_ID,
                # Nobody asked for another task. Repeating this one could do harm.
                "response": {"metadata": {"turn": key}, "tool_choice": "none"},
            },
            lambda: self._turn is turn,  # Until the user speaks again.
        )

    def _send_soon(
        self, event: RealtimeClientEventParam, check: PublishCheck = lambda: True
    ) -> None:
        async def send() -> None:
            try:
                await self._send(event, check)
            except ConnectionClosed:
                pass  # The reader reports it.
            except Exception as exc:
                self._fail(type(exc).__name__)

        task = self._loop.create_task(send())
        self._sends.add(task)
        task.add_done_callback(self._sends.discard)

    async def _send(
        self, event: RealtimeClientEventParam, check: PublishCheck = lambda: True
    ) -> bool:
        # Encode before the gate check. Never replay uncertain writes on another socket.
        payload = json.dumps(event)
        async with self._send_lock:
            if event["type"] == "response.create" and (turn := self._turn):
                # The caller waits from the release on, not from this request.
                turn.requested_at = self._released_at or self._loop.time()
                self._released_at = None
            if not self._uplink.is_open or self._conn is None or not check():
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
                    if not await self._send(
                        {"type": "input_audio_buffer.commit", "event_id": "commit"}
                    ):
                        return  # Whoever closed the gate also closes the session.
                    await self._committed.wait()
                    self._phase = "requested"
                    await self._send({"type": "response.create"})
                return
        except TimeoutError:
            self._fail("commit_timeout")
        except ConnectionClosed:
            self._fail("socket_closed", eof=True)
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
                    cause = event["error"].get("event_id")
                    fallback = (
                        "commit_rejected" if cause == "commit" else "realtime_error"
                    )
                    detail = self._error_detail(event["error"], fallback)
                    if cause == _FOLLOW_UP_ID:
                        self._drop_follow_up(detail)
                    elif cause != _INTERRUPT_ID:
                        self._fail(detail)
                        return
                    continue
                outgoing: list[ControlEvent] = []
                with self._uplink.lock:
                    if not self._uplink.is_open:
                        return
                    controls = self._dispatch(event, outgoing)
                    self._follow_up()
                self._emit(outgoing)
                for control in controls:
                    await self._send(control)
        except ConnectionClosed:
            self._fail("socket_closed", eof=True)
        except Exception as exc:
            self._fail(type(exc).__name__)

    def _dispatch(
        self, event: dict[str, Any], outgoing: list[ControlEvent]
    ) -> list[RealtimeClientEventParam]:
        kind = event["type"]
        turn = self._turn
        if kind == "input_audio_buffer.speech_started" and not self._manual:
            self._user_speaking = True
            return self._interrupt(outgoing)
        if kind == "input_audio_buffer.committed":
            self._user_speaking = False
            if self._manual and (
                self._phase != "committing" or self._committed.is_set()
            ):
                return []
            self._owed = False  # The answer to this question covers it.
            # VAD has no user item ID on response.created. Only the next response
            # after a commit is eligible, until speech_started revokes that turn.
            controls = self._interrupt(outgoing)
            self._turn = _Turn(user_id=event["item_id"], requested_at=self._loop.time())
            self._history[self._turn.user_id] = self._turn
            self._committed.set()
            return controls
        if kind in (
            "conversation.item.input_audio_transcription.completed",
            "conversation.item.input_audio_transcription.failed",
        ):
            target = self._history.get(event["item_id"])
            if target and target.user is None:
                target.user = event.get("transcript", "")
                self._publish(outgoing)
        elif kind == "response.created":
            response = event["response"]
            response_id = response["id"]
            if response_id and response_id not in self._seen:
                self._seen.add(response_id)
                self._active = response_id
                asked_for = (response.get("metadata") or {}).get("turn")
                if (
                    turn
                    and turn.response_id is None
                    and asked_for in (None, turn.user_id)
                    and (not self._manual or self._phase == "requested")
                ):
                    turn.response_id = response_id
        elif kind == "response.done":
            response = event["response"]
            if response["id"] != self._active:
                return []
            self._active = None
            batch = self._tool_calls(response)
            if turn and turn.response_id == response["id"] and not turn.done:
                turn.called = batch is not None
                self._done(turn, response, outgoing)
            if batch:
                outgoing.append(batch)
        elif (
            turn
            and turn.response_id
            and not turn.done
            and event.get("response_id") == turn.response_id
        ):
            self._response_event(turn, event)
        return []

    def _tool_calls(self, response: dict[str, Any]) -> ToolBatchRequestedEvent | None:
        """The calls of a complete response, even if its speech was cut off."""
        if response["status"] != "completed" or self._phase == "finished":
            return None
        calls = tuple(
            ToolCall(item["call_id"], item["name"], item.get("arguments") or "")
            for item in response.get("output") or ()
            if item["type"] == "function_call"
        )
        if not calls:
            return None
        self._calls.update(call.call_id for call in calls)
        response_id = response["id"]
        return ToolBatchRequestedEvent(
            *self._epochs, response_id, None, response_id, calls
        )

    def _drop_follow_up(self, detail: str) -> None:
        """The server refused to answer a tool output. Its card still has the result."""
        outgoing: list[ControlEvent] = []
        with self._uplink.lock:
            turn = self._turn
            if (
                not self._uplink.is_open
                or not turn
                or not turn.user_id.startswith(_FOLLOW_UP_ID)
                or turn.done
            ):
                return
            if self._manual:
                outgoing.append(WindowHealthEvent(*self._epochs, "error", detail))
            turn.done = turn.audio_done = True
            self._publish(outgoing)
        self._emit(outgoing)

    def _response_event(self, turn: _Turn, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "response.output_item.added":
            # A tool call can follow a message, and an answer can have two.
            item = event["item"]
            if item["type"] == "message" and item.get("role") == "assistant":
                turn.messages.setdefault(item["id"], _Message())
            return
        if kind not in (
            "response.output_audio.delta",
            "response.output_audio_transcript.done",
        ):
            return
        item_id = event["item_id"]
        if not item_id or event["content_index"] != 0:
            return
        message = turn.messages.setdefault(item_id, _Message())
        if kind == "response.output_audio_transcript.done":
            message.text = event["transcript"]
            turn.text = " ".join(m.text for m in turn.messages.values() if m.text)
            turn.deadline = self._loop.time() + TRANSCRIPT_WAIT_S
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
        message.audio_bytes += len(pcm)

    def _interrupt(
        self, outgoing: list[ControlEvent]
    ) -> list[RealtimeClientEventParam]:
        turn, self._turn = self._turn, None
        if not turn:
            return []
        played = self._output.flush(turn.handle) if turn.handle else None
        if turn.done and turn.heard(played):
            return []
        # The question stays, even if its transcript is still to come.
        # Without all of its audio there is no telling how much of it was heard.
        turn.text = (
            turn.take_played(played)
            if turn.audio_done
            else turn.heard_messages(played or 0)
        )
        turn.handle = None
        turn.interrupted = turn.audio_done = turn.done = True
        turn.deadline = self._loop.time() + TRANSCRIPT_WAIT_S
        self._publish(outgoing)
        controls: list[RealtimeClientEventParam] = []
        left = played or 0
        for position, (item_id, message) in enumerate(turn.messages.items(), 1):
            cutoff = min(left, message.audio_bytes // BYTES_PER_MS)
            left -= cutoff
            # The last one can be longer on the server than what has arrived.
            if left and cutoff and position < len(turn.messages):
                continue
            # Zero is not specified as a valid truncation point. Remove unheard items.
            controls.append(
                {
                    "type": "conversation.item.truncate",
                    "event_id": _INTERRUPT_ID,
                    "item_id": item_id,
                    "content_index": 0,
                    "audio_end_ms": cutoff,
                }
                if cutoff > 0
                else {
                    "type": "conversation.item.delete",
                    "event_id": _INTERRUPT_ID,
                    "item_id": item_id,
                }
            )
        return controls

    def _done(
        self, turn: _Turn, response: dict[str, Any], outgoing: list[ControlEvent]
    ) -> None:
        turn.done = True
        turn.end_audio(self._output)
        if turn.called:
            turn.deadline = self._loop.time() + TRANSCRIPT_WAIT_S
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
            if not turn.audio_done or not (turn.text or turn.done):
                return
            if turn.user is None and (
                turn.interrupted or turn.called or turn.handle and turn.text
            ):
                if turn.deadline > self._loop.time():
                    self._timer = self._loop.call_at(turn.deadline, self._tick)
                    return
                turn.user = ""  # Never append a delayed question after its answer.
            heard, playing = turn.advance(self._output)
            if turn.interrupted:
                heard = turn.text
            if heard:
                outgoing.append(
                    TranscriptDeltaEvent(*self._epochs, "assistant", heard, None, None)
                )
            if playing:
                self._timer = self._loop.call_later(PLAYBACK_TICK_S, self._tick)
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
            self._follow_up()
        self._emit(outgoing)
        if self._terminal_error and self._phase == "finished":
            self._request_close("error", error=self._terminal_error)

    def _finish(self, outgoing: list[ControlEvent]) -> None:
        if self._calls or self._answering or self._owed:
            return  # The answer to a tool output is still to come.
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
            answered = self._phase == "finished"
            self._calls.clear()
            self._owed = False
            if not answered:
                if eof:
                    outgoing.append(
                        WindowHealthEvent(*self._epochs, "eof_without_closed")
                    )
                outgoing.append(WindowHealthEvent(*self._epochs, "error", detail))
            if self._turn:
                if not self._turn.audio_done:
                    self._turn.text = ""
                self._turn.end_audio(self._output)
                self._turn.done = True
            if self._manual and self._turn:
                self._terminal_error = detail
                self._publish(outgoing)
            else:
                self._finish(outgoing)
        self._emit(outgoing)
        if answered:
            self._request_close("answered")
        elif not self._terminal_error or self._phase == "finished":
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
        workers = [*self._workers, *self._sends]
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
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
