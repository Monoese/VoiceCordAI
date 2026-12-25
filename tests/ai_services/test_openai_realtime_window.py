"""Exercise Realtime wire ordering, local playback and privacy against loopback."""

import asyncio
import base64
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest
import pytest_asyncio

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityMessage,
    ContinuityPlan,
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.interface import ManualTurnSession
from src.ai_services.providers.openai_realtime import (
    OpenAIRealtimeProvider,
    OpenAIRealtimeSettings,
)
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.config.config import Config
from src.exceptions import AIConnectionError, ConfigurationError
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.live_windows import FRESH_PLAN, OWNER

pytestmark = pytest.mark.asyncio
PCM = b"\x01\x02" * 960
FORMAT = {"type": "audio/pcm", "rate": 24000}
UPDATE = "session.update"
APPEND = "input_audio_buffer.append"
COMMIT = "input_audio_buffer.commit"
CREATE = "response.create"


class Window:
    def __init__(self, server):
        self.server = server
        self.config = replace(
            OpenAIRealtimeSettings.from_config(), websocket_base_url=server.url
        )
        self.provider = None
        self.signal = AttemptCancelSignal()
        self.events = []
        self.changed = asyncio.Event()
        self.output = Mock(spec=OutputPort)
        self.output.stream_overflowed.return_value = False
        self.output.get_played_ms.return_value = 40
        self.output.flush.side_effect = lambda handle: self.output.get_played_ms(
            handle.stream_id
        )
        self.output.begin.side_effect = self.begin
        self.output.enqueue.side_effect = self.record
        self.output.end_stream.side_effect = self.record

    def begin(self, stream, fmt, *, profile):
        handle = PlaybackStreamHandle(
            stream, self.output.begin.call_count, fmt, profile
        )
        self.output.snapshot.return_value.active_handle = handle
        return handle

    def record(self, event, *args):
        self.events.append(event)
        self.changed.set()

    def of(self, kind):
        return [event for event in self.events if isinstance(event, kind)]

    async def wait(self, kind, count=1):
        async with asyncio.timeout(3):
            while len(self.of(kind)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of(kind)[count - 1]

    @property
    def history(self):
        return [(event.role, event.delta) for event in self.of(TranscriptDeltaEvent)]

    async def open(self, *, manual=True, plan=FRESH_PLAN, ready=None):
        self.provider = OpenAIRealtimeProvider(self.output, self.config)
        return await self.provider.open_window(
            window_epoch=17,
            continuity=plan,
            output=self.output,
            events=self.record,
            owner=OWNER if manual else replace(OWNER, consent_source="wake_word"),
            cancel_signal=self.signal,
            on_ready_check=ready,
        )

    async def commit(self):
        session = await self.open()
        for _ in range(3):
            assert session.push(PCM)
        assert session.end_utterance()
        await self.server.wait_frames(5)
        assert self.server.types == [UPDATE, APPEND, APPEND, APPEND, COMMIT]
        return session

    async def answering(self):
        session = await self.commit()
        await self.server.committed()
        await self.server.wait_frames(6)
        assert self.server.types[-1] == CREATE
        await self.server.created()
        return session


@pytest_asyncio.fixture
async def window(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "offline-key")
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-2.1-mini")
    monkeypatch.setattr(Config, "LIVE_VOICE", "cedar")
    monkeypatch.setattr(Config, "SYSTEM_INSTRUCTION", "Speak briefly")
    async with RealtimeServer() as server:
        window = Window(server)
        try:
            yield window
        finally:
            if window.provider:
                await window.provider.aclose()


async def test_manual_wire_history_and_one_answer(window):
    plan = ContinuityPlan(
        "fork",
        fork_session_id="unused",
        store=True,
        initial_input=(
            ContinuityMessage("developer", "context"),
            ContinuityMessage("user", "prior"),
            ContinuityMessage("assistant", "earlier"),
        ),
    )
    session = await window.open(plan=plan)
    assert isinstance(session, ManualTurnSession)
    caps = window.provider.capabilities
    assert caps.manual_turns and caps.input_format == caps.output_format == (24000, 1)
    assert (
        caps.billing,
        caps.output_pacing,
        caps.continuity,
        caps.interruption_signal,
    ) == ("per_token", "burst", "none", "server_event")
    assert window.of(WindowStartedEvent) == [
        WindowStartedEvent(17, 1, "sess_test", None, False, "gpt-realtime-2.1-mini")
    ]
    server = window.server
    assert server.path == "/v1/realtime?model=gpt-realtime-2.1-mini"
    assert server.auth == "Bearer offline-key"
    chunks = [bytes([i]) * 1920 for i in range(10)]
    for chunk in chunks:
        assert session.push(chunk)
    assert session.end_utterance()
    assert not session.end_utterance() and not session.push(PCM)
    await server.wait_frames(15)
    assert server.types == [UPDATE] + ["conversation.item.create"] * 3 + [
        APPEND
    ] * 10 + [COMMIT]
    assert server.frames[0]["session"] == {
        "type": "realtime",
        "output_modalities": ["audio"],
        "instructions": "Speak briefly",
        "audio": {
            "input": {
                "format": FORMAT,
                "turn_detection": None,
                "transcription": {"model": "gpt-transcribe"},
            },
            "output": {"format": FORMAT, "voice": "cedar"},
        },
    }
    assert [frame["item"] for frame in server.frames[1:4]] == [
        {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}
        for role, kind, text in [
            ("system", "input_text", "context"),
            ("user", "input_text", "prior"),
            ("assistant", "output_text", "earlier"),
        ]
    ]
    assert [base64.b64decode(f["audio"]) for f in server.frames[4:-1]] == chunks
    await server.committed()
    await server.wait_frames(16)
    await server.committed()
    await server.created()
    await server.user()
    await server.audio(PCM)
    await server.assistant()
    await server.done()
    finished = await window.wait(ReplyFinishedEvent)
    assert finished == ReplyFinishedEvent(17, 1)
    handle = window.output.enqueue.call_args.args[0]
    assert handle.profile == OutputProfile.TURN and handle.response_format == (24000, 1)
    window.output.enqueue.assert_called_once_with(handle, PCM)
    window.output.end_stream.assert_called_once_with(handle)
    assert window.events.index(finished) > max(
        i for i, event in enumerate(window.events) if event == handle
    )
    assert window.history == [("user", "question 1"), ("assistant", "answer 1")]
    await server.audio(PCM)
    await server.done()
    await server.conn.close()
    closed = await window.wait(WindowClosedEvent)
    assert window.of(ReplyFinishedEvent) == [finished]
    assert window.output.enqueue.call_count == 1 and server.types[15:] == [CREATE]
    assert not closed.result.stored


async def test_late_user_transcript_waits_for_matching_item_and_playback(window):
    server = window.server
    window.output.get_played_ms.return_value = 0
    await window.answering()
    await server.audio(PCM)
    await server.assistant()
    await server.user("other")
    await server.done()
    await window.wait(PlaybackStreamHandle, 2)
    assert not window.history and not window.of(ReplyFinishedEvent)
    await server.user()
    await window.wait(ReplyFinishedEvent)
    assert not window.history
    window.output.get_played_ms.return_value = 40
    await window.wait(TranscriptDeltaEvent, 2)
    assert window.history == [("user", "question 1"), ("assistant", "answer 1")]


async def test_audio_done_seals_only_its_own_item_before_response_done(window):
    await window.answering()
    server = window.server
    await server.user()
    await server.audio(PCM)
    for item in ("stale", "item_1"):
        await server.send(
            "response.output_audio.done",
            response_id="resp_1",
            item_id=item,
            content_index=0,
            output_index=0,
        )
        await server.audio(PCM)
    await window.wait(PlaybackStreamHandle, 3)
    assert not window.of(ReplyFinishedEvent)
    window.output.get_played_ms.return_value = 80
    await server.assistant()
    await server.done()
    await window.wait(ReplyFinishedEvent)
    assert window.output.enqueue.call_count == 2
    window.output.end_stream.assert_called_once()
    assert window.history == [("user", "question 1"), ("assistant", "answer 1")]


async def test_missing_user_transcript_bounded_and_no_orphan_answer(window):
    await window.answering()
    await window.server.audio(PCM)
    await window.server.assistant()
    start = asyncio.get_running_loop().time()
    await window.server.done()
    await window.wait(ReplyFinishedEvent)
    assert 1.95 <= asyncio.get_running_loop().time() - start < 2.5
    await window.server.user()
    await window.server.conn.close()
    await window.wait(WindowClosedEvent)
    assert not window.history


async def test_server_vad_two_turns_and_late_transcripts_in_commit_order(window):
    session = await window.open(manual=False)
    server = window.server
    assert not session.end_utterance()
    assert server.frames[0]["session"]["audio"]["input"]["turn_detection"] == {
        "type": "server_vad",
        "create_response": True,
        "interrupt_response": True,
    }
    for key in ("1", "2"):
        assert session.push(PCM)
        await server.speech(key)
        await server.committed(key)
        await server.created(key)
        await server.audio(PCM, key)
        await server.assistant(key)
        await server.done(key)
    await server.user("2")
    await window.wait(PlaybackStreamHandle, 4)
    assert not window.history
    await server.user("1")
    await window.wait(TranscriptDeltaEvent, 4)
    await session.close("idle")
    assert window.history == [
        ("user", "question 1"),
        ("assistant", "answer 1"),
        ("user", "question 2"),
        ("assistant", "answer 2"),
    ]
    assert server.types == [UPDATE, APPEND, APPEND]
    assert not window.of(ReplyFinishedEvent)
    assert window.output.begin.call_count == window.output.end_stream.call_count == 2


@pytest.mark.parametrize(
    "played,done", [(0, False), (None, False), (20, False), (20, True)]
)
async def test_barge_in_flushes_before_server_cancel_and_rejects_stale_audio(
    window, played, done
):
    session = await window.open(manual=False)
    window.output.get_played_ms.return_value = played
    server = window.server
    await server.committed()
    await server.created()
    await server.user()
    await server.audio(PCM)
    await server.assistant()
    if done:
        await server.done()
    await server.speech("2")
    await server.wait_frames(2)
    first = window.output.enqueue.call_args.args[0]
    window.output.flush.assert_called_once_with(first)
    if played:
        assert server.frames[1] == {
            "type": "conversation.item.truncate",
            "item_id": "item_1",
            "content_index": 0,
            "audio_end_ms": played,
        }
    else:
        assert server.frames[1] == {
            "type": "conversation.item.delete",
            "item_id": "item_1",
        }
    assert not window.history
    window.output.get_played_ms.return_value = 40
    await server.audio(PCM)
    await server.committed("2")
    await server.created()
    await server.created("2")
    await server.audio(PCM)
    await server.done(status="cancelled")
    await server.user("2")
    await server.audio(PCM, "2")
    await server.assistant("2")
    await server.done("2")
    await window.wait(TranscriptDeltaEvent, 2)
    assert window.history == [("user", "question 2"), ("assistant", "answer 2")]
    assert window.output.enqueue.call_count == 2
    assert window.output.enqueue.call_args.args[0] != first
    assert not window.of(ReplyFinishedEvent) and not window.of(WindowHealthEvent)
    assert session.push(PCM)


async def test_gate_closes_before_writer_runs(window):
    session = await window.open()
    assert session.push(PCM) and session.end_utterance()
    session.gate_close_sync()
    assert not session.push(PCM)
    await asyncio.sleep(0)  # Give the queued writer a turn before close cancels it.
    await session.close("disconnect")
    await asyncio.wait_for(window.server.closed.wait(), 1)
    assert window.server.types == [UPDATE]
    assert not window.of(ReplyFinishedEvent)


async def test_interrupt_before_first_audio_deletes_announced_item(window):
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.send(
        "response.output_item.added",
        response_id="resp_1",
        output_index=0,
        item={"id": "item_1", "type": "message", "role": "assistant", "content": []},
    )
    await server.speech("2")
    await server.wait_frames(2)
    assert server.frames[-1] == {
        "type": "conversation.item.delete",
        "item_id": "item_1",
    }
    await server.audio(PCM)
    await server.done(status="cancelled")
    await server.conn.close()
    await window.wait(WindowClosedEvent)
    window.output.begin.assert_not_called()
    window.output.flush.assert_not_called()


async def test_cancelling_close_waiter_does_not_cancel_settlement(window):
    session = await window.open()
    waiter = asyncio.create_task(session.close("idle"))
    asyncio.get_running_loop().call_soon(waiter.cancel)
    with pytest.raises(asyncio.CancelledError):
        await waiter
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.finalized and closed.result.local_reason == "idle"
    assert await session.close("disconnect") is closed.result
    assert window.of(WindowClosedEvent) == [closed]


async def test_gate_while_awaiting_commit_closes_without_request(window):
    session = await window.commit()
    await window.server.committed()
    session.gate_close_sync(quarantine=True)
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.quarantined
    assert window.server.types[-1] == COMMIT
    assert not window.of(ReplyFinishedEvent)


async def test_off_thread_quarantine_drops_late_events_and_settles_once(window):
    session = await window.answering()
    server = window.server
    await server.user()
    await server.audio(PCM)
    handle = await window.wait(PlaybackStreamHandle)

    def withdraw():
        session.gate_close_sync(quarantine=True)
        window.output.flush.assert_called_once_with(handle)

    await asyncio.to_thread(withdraw)
    await server.audio(PCM)
    await server.assistant()
    await server.done()
    await server.conn.close()
    a, b = await asyncio.gather(session.close("consent_revoked"), session.close("idle"))
    assert a is b and a.quarantined
    assert window.of(WindowClosedEvent) == [WindowClosedEvent(17, 1, a)]
    assert not session.push(PCM) and not session.end_utterance()
    assert not window.of(ReplyFinishedEvent) and not window.history
    window.output.enqueue.assert_called_once_with(handle, PCM)
    window.output.end_stream.assert_not_called()


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled", "completed"])
async def test_terminal_status_including_empty_reply(window, status):
    await window.answering()
    if status == "incomplete":
        await window.server.audio(PCM)
    await window.server.done(status=status)
    finished = await window.wait(ReplyFinishedEvent)
    if status == "completed":
        assert not window.of(WindowHealthEvent)
    else:
        assert window.events[-2:] == [
            WindowHealthEvent(17, 1, "error", "response_" + status),
            finished,
        ]
    assert window.output.end_stream.call_count == (1 if status == "incomplete" else 0)


@pytest.mark.parametrize("missing_ack", [False, True])
async def test_commit_error_or_missing_ack_settles_without_answer(
    window, missing_ack, caplog
):
    if missing_ack:
        window.config = replace(window.config, request_timeout_s=0.05)
    await window.commit()
    if not missing_ack:
        await window.server.send(
            "error",
            error={
                "type": "invalid_request_error",
                "event_id": window.server.frames[-1]["event_id"],
                "code": "private detail",
                "message": "private content",
            },
        )
    closed = await window.wait(WindowClosedEvent)
    detail = "commit_timeout" if missing_ack else "commit_rejected"
    assert window.events[-3:] == [
        WindowHealthEvent(17, 1, "error", detail),
        ReplyFinishedEvent(17, 1),
        closed,
    ]
    assert closed.result.error == detail
    assert "private" not in caplog.text and "private" not in repr(window.events)
    assert CREATE not in window.server.types


async def test_server_closing_mid_answer_seals_output_and_settles_once(window):
    session = await window.answering()
    await window.server.audio(PCM)
    handle = await window.wait(PlaybackStreamHandle)
    await window.server.conn.close()
    closed = await window.wait(WindowClosedEvent)
    assert not session.push(PCM)
    assert not closed.result.finalized and closed.result.local_reason == "error"
    window.output.end_stream.assert_called_once_with(handle)
    assert window.of(ReplyFinishedEvent) == [ReplyFinishedEvent(17, 1)]
    assert window.of(WindowHealthEvent)[-1].kind == "error"
    assert await session.close("idle") is closed.result
    assert len(window.of(WindowClosedEvent)) == 1


@pytest.mark.parametrize(
    "bad", ["omitted", "vad", "auto", "format", "transcription", "modality", "error"]
)
async def test_reject_setup_before_history_or_audio(window, bad):
    server = window.server
    server.auto_update = False
    opening = asyncio.create_task(
        window.open(
            manual=bad != "auto",
            plan=ContinuityPlan(
                "input", initial_input=(ContinuityMessage("user", "private"),)
            ),
        )
    )
    await server.wait_frames(1)
    session = server.frames[0]["session"]
    source = session["audio"]["input"]
    match bad:
        case "omitted":
            del source["turn_detection"]
        case "auto":
            source["turn_detection"]["interrupt_response"] = False
        case "vad":
            source["turn_detection"] = {"type": "server_vad"}
        case "format":
            session["audio"]["output"]["format"]["rate"] = 16000
        case "transcription":
            del source["transcription"]
        case "modality":
            session["output_modalities"] = ["text"]
    if bad == "error":
        await server.send(
            "error", error={"type": "invalid_request_error", "message": "private"}
        )
    else:
        await server.conn.send(
            json.dumps({"type": "session.updated", "session": session})
        )
    with pytest.raises(AIConnectionError) as caught:
        await opening
    assert "private" not in str(caught.value)
    await asyncio.wait_for(server.closed.wait(), 1)
    assert server.types == [UPDATE] and not window.of(WindowStartedEvent)


@pytest.mark.parametrize("method", ["signal", "task", "ready", "shutdown"])
async def test_cancelled_setup_settles_without_activation(window, method):
    server = window.server
    server.auto_update = False
    opening = asyncio.create_task(window.open(ready=lambda: method != "ready"))
    await server.wait_frames(1)
    match method:
        case "signal":
            await asyncio.to_thread(
                window.signal.cancel, "consent_revoked", quarantine=True
            )
        case "task":
            opening.cancel()
        case "ready":
            await server.send("session.updated", session=server.frames[0]["session"])
        case "shutdown":
            await window.provider.aclose()
    with pytest.raises(
        asyncio.CancelledError if method == "task" else AIConnectionError
    ):
        await asyncio.wait_for(opening, 1)
    await asyncio.wait_for(server.closed.wait(), 1)
    assert window.signal.cancelled and not window.of(WindowStartedEvent)
    assert server.types == [UPDATE]


async def test_invalid_credentials_before_connect(window):
    window.config = replace(window.config, api_key=None)
    with pytest.raises(ConfigurationError):
        await window.open()
    assert not window.server.frames
