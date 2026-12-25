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
    ReplyFinishedEvent,
    ToolCallRequestedEvent,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.live_uplink import GatedPcmUplink
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

from .config import GEMINI_LIVE_CAPABILITIES, GeminiLiveSettings

logger = get_logger(__name__)

# Maximum time to hold a turn's assistant transcript while waiting for its late
# user transcript so local history keeps user-before-assistant order.
USER_TRANSCRIPT_HOLD_S = 2.0

_BENIGN_CLOSE_REASONS = frozenset(
    {
        "idle",
        "user_hangup",
        "ptt_released",
        "handoff",
        "window_cap",
        "expired",
        "answered",
        "no_speech",
    }
)


def _field(obj: Any, name: str) -> Any:
    # The SDK preserves nested dictionaries for unknown union variants.
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _parse_duration_seconds(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.endswith("s"):
        return None
    try:
        seconds = float(raw[:-1])
    except ValueError:
        return None
    return seconds if 0 < seconds < math.inf else None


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
        manual: bool = False,
    ) -> None:
        self.window_epoch = window_epoch
        self.socket_epoch = socket_epoch
        self.session_id: str | None = None
        self.started = False
        self.response_audio_format = config.capabilities.output_format
        self._epochs = window_epoch, socket_epoch
        self._events = events
        self._on_settled = on_settled
        self._on_orphaned_create = on_orphaned_create
        self._output = output
        self._output_profile = (
            OutputProfile.TURN
            if config.capabilities.output_pacing == "burst"
            else OutputProfile.LIVE
        )
        self._turn_based = config.capabilities.turn_boundaries
        self._manual = manual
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
        self._enqueued_bytes = 0
        self._activity_started = False
        self._awaiting_reply = False
        self._reply_finished_emitted = False
        self._reply_in_progress = False
        self._reconnection_requested = False
        self._reconnect_timer: asyncio.TimerHandle | None = None
        self._roles: dict[str, Literal["user", "assistant"]] = {}
        self._open_user_transcripts: set[str] = set()
        self._open_assistant_transcripts: set[str] = set()
        self._interrupted_transcripts: set[str] = set()
        self._user_transcript_ready = False
        self._pending_assistant: list[str] = []
        self._held_assistant: list[str] = []
        self._assistant_started_at: float | None = None
        self._transcript_hold_timer: asyncio.TimerHandle | None = None
        self._steps: dict[int, str] = {}
        self._calls: dict[str, str] = {}
        self._server_reason: str | None = None
        self._eof = False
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
        create_task = asyncio.create_task(
            self._interactions.create(**params, api_version=self._api_version)
        )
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
            raise AIConnectionError(
                f"Gemini Live create failed ({type(exc).__name__})"
            ) from None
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

    def end_utterance(self) -> bool:
        if not self._manual:
            return False
        return self._uplink.finish()

    def _cancel_timers(self) -> None:
        if self._transcript_hold_timer is not None:
            self._transcript_hold_timer.cancel()
            self._transcript_hold_timer = None
        if self._reconnect_timer is not None:
            self._reconnect_timer.cancel()
            self._reconnect_timer = None

    def _cancel_transcript_hold(self) -> None:
        if self._transcript_hold_timer is not None:
            self._transcript_hold_timer.cancel()
            self._transcript_hold_timer = None

    def _cancel_reconnect_timer(self) -> None:
        if self._reconnect_timer is not None:
            self._reconnect_timer.cancel()
            self._reconnect_timer = None

    def _arm_transcript_hold(self, delay: float) -> None:
        self._cancel_transcript_hold()
        loop = asyncio.get_running_loop()
        self._transcript_hold_timer = loop.call_later(delay, self._flush_held_assistant)

    def _flush_held_assistant(self) -> None:
        self._cancel_transcript_hold()
        with self._uplink.lock:
            if not self._uplink.is_open or not self._held_assistant:
                self._held_assistant.clear()
                return
            chunks = list(self._held_assistant)
            self._held_assistant.clear()
        for text in chunks:
            self._events(
                TranscriptDeltaEvent(*self._epochs, "assistant", text, None, None)
            )

    def _end_output_stream(self) -> None:
        handle: PlaybackStreamHandle | None = None
        with self._uplink.lock:
            handle, self._output_handle = self._output_handle, None
            self._stream_id = None
            self._enqueued_bytes = 0
        if handle is not None:
            self._output.end_stream(handle)

    def _emit_manual_reply_finished(self) -> None:
        if not self._manual:
            return
        with self._uplink.lock:
            if not self._awaiting_reply or self._reply_finished_emitted:
                return
            if not self._uplink.is_open:
                self._awaiting_reply = False
                return
            self._awaiting_reply = False
            self._reply_finished_emitted = True
        self._events(ReplyFinishedEvent(*self._epochs))

    def _settle_reply_transcripts(self, *, drop: bool = False) -> None:
        to_emit: list[str] = []
        arm_delay: float | None = None
        with self._uplink.lock:
            pending = list(self._pending_assistant)
            self._pending_assistant.clear()
            started_at, self._assistant_started_at = self._assistant_started_at, None
            self._reply_in_progress = False
            if drop or not pending or not self._uplink.is_open:
                self._user_transcript_ready = False
                return
            if self._user_transcript_ready and not self._open_user_transcripts:
                to_emit = pending
                self._user_transcript_ready = False
            else:
                self._held_assistant.extend(pending)
                elapsed = (
                    time.monotonic() - started_at if started_at is not None else 0.0
                )
                arm_delay = max(0.0, USER_TRANSCRIPT_HOLD_S - elapsed)
        if to_emit:
            for text in to_emit:
                self._events(
                    TranscriptDeltaEvent(*self._epochs, "assistant", text, None, None)
                )
        elif arm_delay is not None:
            if arm_delay <= 0.0:
                self._flush_held_assistant()
            else:
                self._arm_transcript_hold(arm_delay)

    def _complete_reply(self, *, drop_transcripts: bool = False) -> None:
        self._end_output_stream()
        self._settle_reply_transcripts(drop=drop_transcripts)
        self._emit_manual_reply_finished()

    def _begin_turn_reply(self) -> None:
        if not self._reply_in_progress:
            # Flush any prior turn's held assistant text before starting a new reply.
            if self._held_assistant:
                self._flush_held_assistant()
            self._reply_in_progress = True

    def _on_reconnect_grace_expired(self) -> None:
        self._reconnect_timer = None
        if not self._uplink.is_open:
            return
        if self._reply_in_progress or self._awaiting_reply:
            self._complete_reply()
        self._request_close("expired")

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        handle: PlaybackStreamHandle | None = None

        def detach() -> None:
            nonlocal handle
            handle, self._output_handle = self._output_handle, None
            self._stream_id = None
            self._enqueued_bytes = 0
            self._awaiting_reply = False
            self._reply_in_progress = False
            self._pending_assistant.clear()
            self._held_assistant.clear()
            self._assistant_started_at = None

        self._uplink.close_sync(quarantine=quarantine, under_lock=detach)
        self._uplink.call_on_loop(self._cancel_timers)
        if quarantine:
            self._uplink.call_on_loop(self._abort_requested.set)
        if handle is not None:
            self._uplink.call_on_loop(self._output.flush, handle)

    async def _send_activity_end(self) -> bool:
        with self._uplink.lock:
            if not self._uplink.is_open or self._conn is None:
                return False
            # Arm reply tracking before yielding so an immediate server response cannot race.
            self._awaiting_reply = True
            self._reply_in_progress = True
            conn = self._conn
        await conn.send({"event_type": "input.audio.activity_end"})
        return True

    async def _write(self) -> None:
        assert self._conn is not None
        try:
            while (pcm := await self._uplink.next_chunk()) is not None:
                if pcm == b"":
                    if not self._manual:
                        continue
                    if not self._activity_started:
                        # No audio was sent; close cleanly instead of lingering.
                        self._request_close("no_speech")
                        return
                    await self._send_activity_end()
                    return
                if self._manual and not self._activity_started:
                    if not await self._send_if_open(
                        {"event_type": "input.audio.activity_start"}
                    ):
                        return
                    self._activity_started = True
                data = base64.b64encode(pcm).decode("ascii")
                if not await self._send_if_open(
                    {"event_type": "input.audio.append", "data": data}
                ):
                    return
                if not self._first_audio_sent:
                    self._first_audio_sent = True
                    logger.debug(
                        "Gemini Live window=%s.%s first outbound audio chunk sent bytes=%d.",
                        self.window_epoch,
                        self.socket_epoch,
                        len(pcm),
                    )
        except Exception as exc:
            if self._turn_based and self._reconnection_requested:
                return
            self._error = type(exc).__name__
            if not self._turn_based or self._uplink.is_open:
                self._events(WindowHealthEvent(*self._epochs, "error", self._error))
                if self._manual and self._awaiting_reply:
                    self._complete_reply()
            self._request_close("error")

    async def _send_if_open(self, event: dict[str, Any]) -> bool:
        with self._uplink.lock:
            if not self._uplink.is_open or self._conn is None:
                return False
            conn = self._conn
        await conn.send(event)
        return True

    async def inject_context(self, text: str) -> None:
        await self._send_if_open(
            {"event_type": "input", "content": [{"type": "text", "text": text}]}
        )

    async def submit_tool_output(self, call_id: str, output: str) -> None:
        name = self._calls.pop(call_id, None)
        if name:
            await self._send_if_open(
                {
                    "event_type": "function_result",
                    "call_id": call_id,
                    "name": name,
                    "result": output,
                }
            )

    async def _read(self) -> None:
        assert self._conn is not None
        close_reason: CloseReason = "disconnect"
        try:
            try:
                async for event in self._conn.receive():
                    self._dispatch(event)
                    if self._server_reason is not None:
                        return
            except APIWebSocketError:
                pass
            except Exception as exc:
                self._error = type(exc).__name__
                if not self._turn_based or self._uplink.is_open:
                    self._events(WindowHealthEvent(*self._epochs, "error", self._error))
                    if self._manual and self._awaiting_reply:
                        self._complete_reply()
                return
            # The SDK treats a normal reconnect EOF as terminal, so cancel() on
            # that socket would silently do nothing. Use the HTTP endpoint.
            self._eof = True
            if self._turn_based and self._reconnection_requested:
                self._cancel_reconnect_timer()
                if self._reply_in_progress or self._awaiting_reply:
                    self._complete_reply()
                self._server_reason = "expired"
                close_reason = "expired"
                return
            if not self._turn_based or self._uplink.is_open:
                self._events(WindowHealthEvent(*self._epochs, "eof_without_closed"))
                if self._manual and self._awaiting_reply:
                    self._events(WindowHealthEvent(*self._epochs, "error", "eof"))
                    self._complete_reply()
        finally:
            if self._settlement is None:
                self._request_close(close_reason)

    def _usage(self, event: Any) -> None:
        for key in ("usage", "step_usage"):
            seconds = _field(getattr(event, key, None), "total_audio_seconds")
            if type(seconds) in (float, int) and 0 <= seconds < math.inf:
                self._seconds = seconds
                self._events(UsageUpdatedEvent(*self._epochs, seconds))
                return

    def _audio_event(self, kind: str, event: Any) -> None:
        stream = _field(event, "stream_id")
        pcm = None
        if kind == "output.audio.append":
            try:
                pcm = base64.b64decode(_field(event, "data"), validate=True)
            except (TypeError, ValueError):
                self._events(WindowHealthEvent(*self._epochs, "unknown_event", kind))
                return
            if not pcm:
                return
        if self._turn_based and kind in ("output.audio.start", "output.audio.append"):
            self._begin_turn_reply()
        flush_handle: PlaybackStreamHandle | None = None
        end_handle: PlaybackStreamHandle | None = None
        need_begin_name: str | None = None
        enqueue_handle: PlaybackStreamHandle | None = None
        interrupted_pending: list[str] = []
        interrupted_bytes = 0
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
                interrupted_bytes = self._enqueued_bytes
                self._enqueued_bytes = 0
                if self._turn_based:
                    self._interrupted_transcripts.update(
                        self._open_assistant_transcripts
                    )
                    interrupted_pending = list(self._pending_assistant)
                    self._pending_assistant.clear()
                    self._held_assistant.clear()
                    self._assistant_started_at = None
                    self._reply_in_progress = False
                    self._user_transcript_ready = False
            elif kind == "output.audio.stop":
                if stream and (
                    stream == self._interrupted_stream
                    or (self._stream_id and stream != self._stream_id)
                ):
                    return
                if self._turn_based:
                    # Keep the OutputPort handle open across multi-segment replies
                    # until status="idle" so segment 2 does not flush segment 1.
                    self._stream_id = None
                    return
                if handle is not None:
                    end_handle = handle
                self._output_handle = None
                self._stream_id = None
            else:
                if kind == "output.audio.start":
                    if stream == self._interrupted_stream:
                        self._interrupted_stream = None
                    if (
                        not self._turn_based
                        and handle is not None
                        and self._stream_id != stream
                    ):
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
                    self._enqueued_bytes = 0
                    need_begin_name = (
                        stream or f"gemini-{self.window_epoch}-{self.socket_epoch}"
                    )
                else:
                    enqueue_handle = handle

        if kind == "output.interrupted":
            if self._turn_based:
                self._cancel_transcript_hold()
            played_ms: int | None = None
            if flush_handle is not None:
                logger.info(
                    "Gemini Live window=%s.%s server interrupted active audio stream.",
                    self.window_epoch,
                    self.socket_epoch,
                )
                played_ms = self._output.flush(flush_handle)
            if self._turn_based and interrupted_pending:
                rate, channels = self.response_audio_format
                enqueued_ms = interrupted_bytes * 1000 // (rate * channels * 2)
                if (
                    type(played_ms) is int
                    and enqueued_ms > 0
                    and played_ms >= enqueued_ms
                ):
                    for text in interrupted_pending:
                        self._events(
                            TranscriptDeltaEvent(
                                *self._epochs, "assistant", text, None, None
                            )
                        )
            return
        if end_handle is not None:
            self._output.end_stream(end_handle)
            if kind == "output.audio.stop":
                return
        if need_begin_name is not None:
            new_handle = self._output.begin(
                need_begin_name,
                self.response_audio_format,
                profile=self._output_profile,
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
            if self._turn_based:
                with self._uplink.lock:
                    if not self._uplink.is_open:
                        return
                    self._enqueued_bytes += len(pcm)
            if not self._first_audio_recv:
                self._first_audio_recv = True
                ttfa_ms = (
                    int((time.monotonic() - self._started_at) * 1000)
                    if self._started_at is not None
                    else -1
                )
                logger.info(
                    "Gemini Live window=%s.%s first audio output received ttfa_ms=%d bytes=%d.",
                    self.window_epoch,
                    self.socket_epoch,
                    ttfa_ms,
                    len(pcm),
                )
            self._output.enqueue(enqueue_handle, pcm)

    def _transcript_event(self, kind: str, event: Any) -> None:
        tid = event.transcript_id
        if kind == "output.transcript.start":
            role: Literal["user", "assistant"] = (
                "user" if event.source == "user" else "assistant"
            )
            if tid is not None:
                self._roles[tid] = role
            if self._turn_based:
                if role == "user":
                    if tid is not None:
                        self._open_user_transcripts.add(tid)
                else:
                    self._begin_turn_reply()
                    if tid is not None:
                        self._open_assistant_transcripts.add(tid)
                        self._interrupted_transcripts.discard(tid)
            return

        if kind == "output.transcript.delta":
            if event.transcription_type not in (None, "final") or not isinstance(
                event.text, str
            ):
                return
            role = self._roles.get(tid, "assistant") if tid is not None else "assistant"
            if not self._turn_based:
                self._events(
                    TranscriptDeltaEvent(*self._epochs, role, event.text, None, None)
                )
                return
            if not event.text:
                return
            if tid is not None and tid in self._interrupted_transcripts:
                return
            if role == "user":
                self._events(
                    TranscriptDeltaEvent(*self._epochs, "user", event.text, None, None)
                )
                if tid is None:
                    if self._held_assistant:
                        self._flush_held_assistant()
                    else:
                        self._user_transcript_ready = True
                return
            # Assistant transcript: buffer during active reply; hold after reply if user transcript is late.
            emit_now = False
            need_timer = False
            with self._uplink.lock:
                if not self._uplink.is_open:
                    return
                if self._reply_in_progress:
                    if (
                        self._assistant_started_at is None
                        and not self._user_transcript_ready
                    ):
                        self._assistant_started_at = time.monotonic()
                    self._pending_assistant.append(event.text)
                elif self._held_assistant or self._open_user_transcripts:
                    self._held_assistant.append(event.text)
                    need_timer = self._transcript_hold_timer is None
                else:
                    emit_now = True
            if emit_now:
                self._events(
                    TranscriptDeltaEvent(
                        *self._epochs, "assistant", event.text, None, None
                    )
                )
            elif need_timer:
                self._arm_transcript_hold(USER_TRANSCRIPT_HOLD_S)
            return

        # output.transcript.stop
        role_stopped = self._roles.pop(tid, None) if tid is not None else None
        if not self._turn_based:
            return
        if tid is not None:
            self._open_assistant_transcripts.discard(tid)
            self._interrupted_transcripts.discard(tid)
        if role_stopped == "user" or (
            tid is not None and tid in self._open_user_transcripts
        ):
            if tid is not None:
                self._open_user_transcripts.discard(tid)
            if not self._open_user_transcripts:
                if self._held_assistant:
                    self._flush_held_assistant()
                else:
                    self._user_transcript_ready = True

    def _status_update(self, event: Any) -> None:
        self._usage(event)
        if not self._turn_based:
            return
        status = _field(event, "status")
        if status == "in_progress":
            self._begin_turn_reply()
            return
        if status == "idle":
            self._complete_reply()
            if self._reconnection_requested:
                self._cancel_reconnect_timer()
                self._request_close("expired")
            return
        if status in ("failed", "budget_exceeded"):
            self._events(WindowHealthEvent(*self._epochs, "error", status))
            self._complete_reply()
            if self._reconnection_requested:
                self._cancel_reconnect_timer()
                self._request_close("expired")
            return
        if status == "incomplete":
            self._complete_reply()
            if self._reconnection_requested:
                self._cancel_reconnect_timer()
                self._request_close("expired")
            return
        if status == "cancelled":
            if self._manual and self._awaiting_reply:
                self._events(WindowHealthEvent(*self._epochs, "error", "cancelled"))
                self._complete_reply()
            return

    def _dispatch(self, event: Any) -> None:
        kind = event.event_type
        if kind == "interaction.completed":
            if self._turn_based and self._uplink.is_open:
                if self._reply_in_progress or self._awaiting_reply:
                    self._complete_reply()
            self._server_reason = "close_requested"
            self._usage(event)
            return
        if kind in ("interaction.cancelled", "interaction.canceled"):
            if self._turn_based and self._uplink.is_open:
                if self._manual and self._awaiting_reply:
                    self._events(WindowHealthEvent(*self._epochs, "error", "cancelled"))
                    self._complete_reply()
                elif self._reply_in_progress:
                    self._end_output_stream()
            self._server_reason = "cancelled"
            self._usage(event)
            return
        if self._turn_based and not self._uplink.is_open:
            return
        match kind:
            case (
                "output.audio.start"
                | "output.audio.append"
                | "output.audio.stop"
                | "output.interrupted"
            ):
                self._audio_event(kind, event)
            case (
                "output.transcript.start"
                | "output.transcript.delta"
                | "output.transcript.stop"
            ):
                self._transcript_event(kind, event)
            case "step.start":
                target = _field(event.step, "type")
                if isinstance(target, str) and target.endswith("_call"):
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
                if event.call_id and event.name:
                    self._calls[event.call_id] = event.name
                    self._events(
                        ToolCallRequestedEvent(
                            *self._epochs,
                            None,
                            None,
                            event.call_id,
                            event.name,
                            json.dumps(event.arguments or {}),
                        )
                    )
            case "interaction.status_update":
                self._status_update(event)
            case "usage_update":
                self._usage(event)
            case "media.standby" | "media.active":
                pass
            case "interaction.connected" | "interaction.created":
                pass  # The first acknowledgement already started the window.
            case "interaction.requires_reconnection":
                if not self._turn_based:
                    self._events(
                        WindowHealthEvent(
                            *self._epochs, "error", "requires_reconnection"
                        )
                    )
                    self._request_close("expired")
                    return
                self._reconnection_requested = True
                if self._reply_in_progress or self._awaiting_reply:
                    grace_s = _parse_duration_seconds(_field(event, "time_left"))
                    if grace_s is not None and self._reconnect_timer is None:
                        self._reconnect_timer = asyncio.get_running_loop().call_later(
                            grace_s, self._on_reconnect_grace_expired
                        )
                else:
                    self._request_close("expired")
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
                if self._manual and self._awaiting_reply:
                    self._complete_reply()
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
        if (
            self._turn_based
            and not quarantine
            and reason in _BENIGN_CLOSE_REASONS
            and self._uplink.is_open
            and self._held_assistant
        ):
            self._flush_held_assistant()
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
        self._cancel_timers()
        await self._abort()
        await self._exit_transport()

    async def _settle(self, reason: CloseReason) -> WindowCloseResult:
        self._cancel_timers()
        if self._writer is not None:
            self._writer.cancel()
            await asyncio.gather(self._writer, return_exceptions=True)
        reader = self._reader
        quarantined = self._uplink.quarantined
        if reader is not None and not reader.done() and not quarantined:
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
        if self._server_reason is None or (self._reconnection_requested and self._eof):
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
