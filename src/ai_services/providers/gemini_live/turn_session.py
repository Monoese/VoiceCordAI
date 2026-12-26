"""A Gemini Live interaction whose model answers in turns, faster than it plays."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from src.ai_services.events import (
    CloseReason,
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowHealthEvent,
)
from src.ai_services.heard_reply import (
    PLAYBACK_TICK_S,
    TRANSCRIPT_WAIT_S,
    HeardReply,
)
from src.audio.contracts import OutputProfile

from .session import GeminiLiveWindowSession, _field


class _Reply(HeardReply):
    begun = False  # The model has reacted, so an idle status ends this reply.
    question_known = False


class GeminiTurnSession(GeminiLiveWindowSession):
    """With `manual`, only the caller decides when an utterance starts and ends.

    One answer may contain several audio segments. It ends with a status, and it
    is finished once it was played.
    """

    def __init__(self, *, manual: bool, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._manual = manual
        if manual:
            self._uplink.hold_question(
                lambda: self._request_close("incomplete", quarantine=True)
            )
        self._interrupted_stream: str | None = None
        self._loop = asyncio.get_running_loop()
        self._speaking = False
        self._asked_at: float | None = None
        self._finished = False
        self._reply: _Reply | None = None
        self._open_questions: set[str | None] = set()
        self._question_known = False
        self._dropped: set[str | None] = set()
        self._timer: asyncio.TimerHandle | None = None
        self._close_after: CloseReason | None = None
        self._owed = False  # A tool result was sent that no reply covers yet.
        self._muted = False  # The caller waits for no more output.

    def end_utterance(self) -> bool:
        return self._manual and self._uplink.finish()

    def _frames(self, pcm: bytes) -> list[dict[str, Any]]:
        if self._close_after is not None:
            return []  # The connection only finishes its last answer.
        if not self._manual:
            return super()._frames(pcm)
        if pcm:
            start = [] if self._speaking else [self._activity("start")]
            self._speaking = True
            return start + super()._frames(pcm)
        if not self._speaking:
            self._request_close("no_speech")
            return []
        # Before the send yields, so an immediate answer finds it.
        self._asked_at = time.monotonic()
        self._begin_reply()
        return [self._activity("end")]

    @staticmethod
    def _activity(edge: str) -> dict[str, Any]:
        return {"event_type": f"input.audio.activity_{edge}"}

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        super().gate_close_sync(quarantine=quarantine)
        self._uplink.call_on_loop(self._drop_reply)

    def _tool_call(self, event: Any) -> None:
        if self._muted:
            return  # Its result would never be spoken, and it may repeat a stopped task.
        if self._reply is not None:
            self._reply.begun = True
        super()._tool_call(event)

    def _wait_for_result(self, call_id: str) -> None:
        pass  # We answer immediately; Google does not promise silence meanwhile.

    async def _send_result(self, call_id: str, name: str, result: str) -> bool:
        self._owed = True  # The reply can come before the send returns.
        return await super()._send_result(call_id, name, result)

    def finish_client_delegation(self, delegation_id: str) -> None:
        if not self._manual:
            super().finish_client_delegation(delegation_id)
        elif self._take_call(delegation_id):
            self._give_up()

    def _give_up(self) -> None:
        self._owed = False
        if self._manual and not self._calls:
            self._muted = True
            self._end_reply()

    def _drop_reply(self) -> None:
        reply, self._reply = self._reply, None
        if reply is not None and not reply.done:
            self._abort_requested.set()  # Do not pay for the rest of the answer.
        self._cancel_timer()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _say(self, role: Any, text: str) -> None:
        if text and self._uplink.is_open:
            self._events(TranscriptDeltaEvent(*self._epochs, role, text, None, None))

    def _begin_reply(self) -> _Reply:
        """The reply being generated. A new one replaces one that still plays."""
        reply = self._reply
        if reply is None or reply.done:
            if reply is not None:
                self._cut_reply()
            reply = self._reply = _Reply()
            # The question of a reply to a tool result was reported long ago.
            reply.question_known = self._question_known or self._owed
            self._question_known = False
        return reply

    def _reacting(self) -> _Reply:
        """The model has begun to answer, also what it was last sent."""
        reply = self._begin_reply()
        reply.begun = True
        self._owed = False
        return reply

    def _cut_reply(self) -> None:
        """Stop the reply now. Only its heard part was said."""
        reply, self._reply = self._reply, None
        self._cancel_timer()
        if reply is None or reply.handle is None:
            return
        with self._uplink.lock:
            self._output_handle = None
        self._say("assistant", reply.take_played(self._output.flush(reply.handle)))

    def _end_reply(self) -> None:
        """The model has finished generating. The audio may play much longer."""
        reply = self._reply
        if reply is None:
            self._settle_reply()
        elif not reply.done:
            reply.done = True
            reply.deadline = self._loop.time() + TRANSCRIPT_WAIT_S
            if reply.handle is not None:
                self._output.end_stream(reply.handle)
            self._report()

    def _report(self) -> None:
        """Pass on what was heard, and settle the reply after its last word."""
        self._cancel_timer()
        reply = self._reply
        if reply is None or not reply.done or not self._uplink.is_open:
            return
        if (
            (reply.text or self._open_questions)
            and not reply.question_known
            and self._loop.time() < reply.deadline
        ):
            self._timer = self._loop.call_at(reply.deadline, self._report)
            return
        text, playing = reply.advance(self._output)
        self._say("assistant", text)
        if self._reply is not reply:
            return  # The event sink closed the window.
        if playing:
            self._timer = self._loop.call_later(PLAYBACK_TICK_S, self._report)
            return
        with self._uplink.lock:
            self._reply = self._output_handle = None
        self._settle_reply()

    def _settle_reply(self) -> None:
        if not self._uplink.is_open:
            return
        waiting = bool(self._calls) or self._owed  # For the reply to a tool result.
        if self._asked_at is not None and not waiting:
            if not self._finished:
                self._finished = True
                self._events(ReplyFinishedEvent(*self._epochs))
        elif self._close_after is not None:
            self._request_close(self._close_after)

    def _close_after_reply(self, reason: CloseReason) -> None:
        if self._settlement is not None:
            return
        self._close_after = self._close_after or reason
        if self._reply is not None:
            self._end_reply()
        elif self._finished:
            self._request_close("answered")
        else:
            self._request_close(self._close_after)

    def _fail(self, detail: str) -> None:
        self._events(WindowHealthEvent(*self._epochs, "error", detail))
        self._owed = False
        if self._asked_at is not None:
            self._end_reply()

    def _on_stream_end(self) -> None:
        reply = self._reply
        replying = reply is not None and not reply.done
        if self._asked_at is not None and (replying or self._owed):
            whole = (
                self._server_reason == "close_requested"
                and reply is not None
                and reply.handle
            )
            if not whole and self._error is None:
                self._fail(self._server_reason or "eof")
        self._close_after_reply("disconnect")

    def _on_write_error(self, detail: str) -> None:
        if self._reply is None:
            super()._on_write_error(detail)
            return
        # What has arrived still plays. The reader reports how the connection ended.
        self._close_after = self._close_after or "error"

    def _audio_event(self, kind: str, event: Any) -> None:
        if self._muted:
            return
        stream = _field(event, "stream_id")
        if kind == "output.interrupted":
            self._cut_reply()
            self._interrupted_stream, self._stream_id = self._stream_id, None
            self._dropped.update(t for t, r in self._roles.items() if r == "assistant")
            if self._asked_at is not None:
                self._end_reply()
            return
        if kind == "output.audio.stop":
            return  # Only the end of a segment.
        if stream and stream == self._interrupted_stream:
            if kind == "output.audio.append":
                return
            self._interrupted_stream = None
        if kind == "output.audio.start":
            self._reacting()
            return
        pcm = self._decode_pcm(event)
        if not pcm:
            return
        reply = self._reacting()
        self._stream_id = stream
        if reply.handle is None:
            handle = self._output.begin(
                stream or f"gemini-{self.window_epoch}-{self.socket_epoch}",
                self.response_audio_format,
                profile=OutputProfile.TURN,
            )
            with self._uplink.lock:
                if not self._uplink.is_open:
                    self._output.flush(handle)
                    return
                reply.handle = self._output_handle = handle
        self._log_first_audio(self._asked_at or self._started_at, len(pcm))
        reply.audio_bytes += len(pcm)
        self._output.enqueue(reply.handle, pcm)

    def _transcript_event(self, kind: str, event: Any) -> None:
        tid = event.transcript_id
        if kind == "output.transcript.start":
            super()._dispatch(event)
            if event.source == "user":
                self._open_questions.add(tid)
            return
        if kind == "output.transcript.stop":
            super()._dispatch(event)
            self._dropped.discard(tid)
            if tid in self._open_questions:
                self._open_questions.remove(tid)
                self._question_ended()
            return
        if event.transcription_type not in (None, "final") or not event.text:
            return
        if self._roles.get(tid, "assistant") == "user":
            self._report()  # What was heard of the last answer came first.
            self._say("user", event.text)
        elif tid not in self._dropped and not self._muted:
            # Text can trail its audio, so it never replaces a playing reply.
            reply = self._reply or self._begin_reply()
            reply.begun = True
            self._owed = self._owed and reply.done
            reply.text += event.text

    def _question_ended(self) -> None:
        if self._open_questions:
            return
        reply = self._reply
        if reply is None or reply.question_known:
            self._question_known = True
        else:
            reply.question_known = True
            self._report()

    def _status(self, event: Any) -> None:
        self._usage(event)
        status = _field(event, "status")
        reply = self._reply
        if self._muted:
            return
        if status == "requires_action" and self._asked_at is not None:
            # The call itself may still be on its way.
            self._owed = True
        if status == "in_progress":
            self._reacting()
        elif status in ("failed", "budget_exceeded"):
            self._fail(status)
            self._end_reply()
        elif status == "cancelled" and self._asked_at is not None:
            self._fail(status)
        elif status in ("idle", "incomplete", "cancelled", "requires_action"):
            # An idle from before the question must not end its answer.
            if reply is not None and (reply.begun or status != "idle"):
                self._end_reply()

    def _dispatch(self, event: Any) -> None:
        kind = event.event_type
        if not self._uplink.is_open:
            if kind.startswith("interaction.c"):  # completed or cancelled
                super()._dispatch(event)
            return
        match kind:
            case (
                "output.transcript.start"
                | "output.transcript.delta"
                | "output.transcript.stop"
            ):
                self._transcript_event(kind, event)
            case "interaction.status_update":
                self._status(event)
            case "usage_update" | "step.delta":
                pass  # Token counts, and content that output.* events repeat.
            case "interaction.requires_reconnection":
                self._eof_expected = True
                if self._reply is None:
                    self._close_after_reply("expired")
                    return
                self._close_after = "expired"
            case "error":
                super()._dispatch(event)
                self._owed = False
                if self._asked_at is not None:
                    self._end_reply()
            case _:
                super()._dispatch(event)
