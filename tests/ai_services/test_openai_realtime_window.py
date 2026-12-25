"""Exercise Realtime wire ordering, local playback and privacy against loopback."""

import asyncio
import base64
import json
import logging
import re
import threading
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from openai.resources.realtime.realtime import AsyncRealtimeConnection
from websockets.exceptions import ConnectionClosedError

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
from src.ai_services.providers.openai_realtime import provider as realtime_provider
from src.ai_services.providers.openai_realtime import session as realtime_session
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from src.config.config import Config
from src.exceptions import AIConnectionError, ConfigurationError
from tests.support.realtime_windows import (
    APPEND,
    COMMIT,
    CREATE,
    FORMAT,
    PCM,
    UPDATE,
    realtime_window,
)

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def window(monkeypatch):
    async with realtime_window(monkeypatch) as window:
        yield window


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
    assert (caps.continuity, caps.interruption_signal) == ("none", "server_event")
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
    await window.wait(TranscriptDeltaEvent)
    assert window.history == [("user", "question 1")]
    assert not window.of(ReplyFinishedEvent)
    window.output.get_played_ms.return_value = 40
    finished = await window.wait(ReplyFinishedEvent)
    assert window.events[-1] is finished
    assert window.history == [("user", "question 1"), ("assistant", "answer 1")]


async def test_an_answer_can_have_two_messages(window):
    await window.answering()
    server = window.server
    await server.user()
    window.output.get_played_ms.return_value = 80
    for item, text in (("m1", "One moment."), ("m2", "It is noon.")):
        await server.audio(PCM, item=item)
        await server.assistant(text=text, item=item)
    await server.done()
    await window.wait(ReplyFinishedEvent)
    assert window.output.enqueue.call_count == 2
    window.output.begin.assert_called_once()
    window.output.end_stream.assert_called_once()
    assert window.history == [
        ("user", "question 1"),
        ("assistant", "One moment. It is noon."),
    ]


@pytest.mark.parametrize(
    "played,expected",
    [
        (30, [("m1", 30), ("m2", None), ("m3", None)]),
        (40, [("m1", 40), ("m2", None), ("m3", None)]),
        (50, [("m2", 10), ("m3", None)]),
        (115, [("m3", 35)]),
        (999, [("m3", 40)]),
    ],
)
async def test_interruption_cuts_the_message_being_heard(window, played, expected):
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    for item in ("m1", "m2", "m3"):
        await server.audio(PCM, item=item)
    await window.wait(PlaybackStreamHandle, 3)
    window.output.get_played_ms.return_value = played
    await server.speech("2")
    await server.wait_frames(1 + len(expected))
    assert [
        (frame["item_id"], frame.get("audio_end_ms")) for frame in server.frames[1:]
    ] == expected
    assert server.types[1:] == [
        "conversation.item.delete" if ms is None else "conversation.item.truncate"
        for _, ms in expected
    ]


@pytest.mark.parametrize("manual", [True, False])
async def test_interruption_preserves_question_and_played_words_only(window, manual):
    server = window.server
    if manual:
        session = await window.answering()
    else:
        session = await window.open(manual=False)
        await server.committed()
        await server.created()
    await server.user()
    await window.wait(TranscriptDeltaEvent)
    assert window.history == [("user", "question 1")]
    window.output.get_played_ms.return_value = 0
    await server.audio(PCM * 25)
    await server.assistant(text="one two three four")
    await server.done()
    await window.wait(PlaybackStreamHandle, 2)
    assert not window.of(ReplyFinishedEvent)
    window.output.get_played_ms.return_value = 550
    await window.wait(TranscriptDeltaEvent, 2)
    assert not window.of(ReplyFinishedEvent)
    if manual:
        session.gate_close_sync()
    else:
        await server.speech("2")
        await server.wait_frames(2)
        assert server.frames[-1]["audio_end_ms"] == 550
    window.output.get_played_ms.return_value = 1000
    await asyncio.sleep(0.3)  # Cross the next playback tick with the old stream fenced.
    assert window.history == [("user", "question 1"), ("assistant", "one two")]
    assert not window.of(ReplyFinishedEvent)


@pytest.mark.parametrize(
    "text,first,second",
    [
        ("one two three four", "one", " two"),
        ("一二三四五六七八", "一二", "三四"),
    ],
)
async def test_estimate_needs_complete_audio_then_advances_to_last_text_before_finish(
    window, text, first, second
):
    await window.answering()
    server = window.server
    await server.user()
    window.output.get_played_ms.return_value = 250
    await server.audio(PCM * 10)
    await server.assistant(text=text)
    await server.audio(PCM * 15)
    await window.wait(PlaybackStreamHandle, 2)
    await asyncio.sleep(0.3)
    assert window.history == [("user", "question 1")]
    await server.done()
    await window.wait(TranscriptDeltaEvent, 2)
    assert window.history[-1] == ("assistant", first)
    window.output.get_played_ms.return_value = 550
    await window.wait(TranscriptDeltaEvent, 3)
    assert window.history[-1] == ("assistant", second)
    assert not window.of(ReplyFinishedEvent)
    window.output.get_played_ms.return_value = 1000
    finished = await window.wait(ReplyFinishedEvent)
    assert window.events[-1] is finished
    assert len(window.history) == 4
    assert "".join(part for role, part in window.history if role == "assistant") == text


@pytest.mark.parametrize("outcome", ["inactive", "overflow"])
async def test_stopped_or_overflowed_stream_finishes_without_claiming_unplayed_audio(
    window, outcome
):
    await window.answering()
    server = window.server
    await server.user()
    window.output.get_played_ms.return_value = 0
    await server.audio(PCM)
    await server.assistant()
    await server.done()
    await window.wait(PlaybackStreamHandle, 2)
    assert not window.of(ReplyFinishedEvent)
    if outcome == "inactive":
        window.output.snapshot.return_value.active_handle = None
    else:
        window.output.stream_overflowed.return_value = True
    await window.wait(ReplyFinishedEvent)
    assert window.history == [("user", "question 1")]


async def test_missing_user_transcript_releases_answer_then_drops_late_question(
    window, monkeypatch
):
    monkeypatch.setattr(realtime_session, "TRANSCRIPT_WAIT_S", 0.1)
    await window.answering()
    await window.server.audio(PCM)
    await window.server.assistant()
    start = asyncio.get_running_loop().time()
    await window.server.done()
    await window.wait(ReplyFinishedEvent)
    assert asyncio.get_running_loop().time() - start >= 0.09
    await window.server.user()
    await window.server.conn.close()
    await window.wait(WindowClosedEvent)
    assert window.history == [("assistant", "answer 1")]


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
            "event_id": "interrupt",
            "item_id": "item_1",
            "content_index": 0,
            "audio_end_ms": played,
        }
    else:
        assert server.frames[1] == {
            "type": "conversation.item.delete",
            "event_id": "interrupt",
            "item_id": "item_1",
        }
    assert window.history == [("user", "question 1")]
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
    await window.wait(TranscriptDeltaEvent, 3)
    assert window.history == [
        ("user", "question 1"),
        ("user", "question 2"),
        ("assistant", "answer 2"),
    ]
    assert window.output.enqueue.call_count == 2
    assert window.output.enqueue.call_args.args[0] != first
    assert not window.of(ReplyFinishedEvent) and not window.of(WindowHealthEvent)
    assert session.push(PCM)


@pytest.mark.parametrize(
    "played,heard",
    [(39, []), (40, ["First."]), (79, ["First."]), (80, ["First. Second."])],
)
async def test_whole_messages_heard_before_an_interruption_are_kept(
    window, played, heard
):
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.user()
    await server.created()
    for item, text in (("m1", "First."), ("m2", "Second."), ("m3", "Third.")):
        await server.audio(PCM, item=item)
        await server.assistant(text=text, item=item)
    await window.wait(PlaybackStreamHandle, 3)
    window.output.get_played_ms.return_value = played
    await server.speech("2")
    await server.committed("2")
    await server.user("2")
    await window.wait(TranscriptDeltaEvent, 2 + len(heard))
    assert window.history == [
        ("user", "question 1"),
        *(("assistant", text) for text in heard),
        ("user", "question 2"),
    ]


@pytest.mark.parametrize("answer", ["one two three four", None])
async def test_interrupted_question_is_kept_when_its_transcript_comes_late(
    window, answer
):
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    window.output.get_played_ms.return_value = 550
    await server.audio(PCM * 25)
    if answer:
        await server.assistant(text=answer)
        await server.done()
    await window.wait(PlaybackStreamHandle)
    await server.speech("2")
    await server.wait_frames(2)
    await server.committed("2")
    await server.user("2")
    await server.user()
    heard = [("assistant", "one two")] if answer else []
    await window.wait(TranscriptDeltaEvent, 2 + len(heard))
    assert window.history == [
        ("user", "question 1"),
        *heard,
        ("user", "question 2"),
    ]


async def test_refused_interruption_does_not_end_the_call(window, monkeypatch):
    monkeypatch.setattr(realtime_session, "TRANSCRIPT_WAIT_S", 0.1)
    session = await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.audio(PCM)
    await server.speech("2")
    await server.wait_frames(2)
    await server.send(
        "error",
        error={
            "type": "invalid_request_error",
            "code": "item_not_found",
            "message": "gone",
            "event_id": server.frames[-1]["event_id"],
        },
    )
    await server.committed("2")
    await server.user("2")
    await window.wait(TranscriptDeltaEvent)
    assert not window.of(WindowHealthEvent) and session.push(PCM)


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
        "event_id": "interrupt",
        "item_id": "item_1",
    }
    await server.audio(PCM)
    await server.done(status="cancelled")
    await server.conn.close()
    await window.wait(WindowClosedEvent)
    window.output.begin.assert_not_called()
    window.output.flush.assert_not_called()


async def test_interruption_before_all_audio_arrived_claims_nothing(window):
    """The text comes whole, and its share of the audio is still unknown."""
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.user()
    window.output.get_played_ms.return_value = 400
    await server.audio(PCM * 10)
    await server.assistant(text="one two three four")
    await server.speech("2")
    await server.wait_frames(2)
    assert server.frames[-1]["audio_end_ms"] == 400
    assert window.history == [("user", "question 1")]


async def test_connection_lost_after_the_answer_is_not_an_error(window):
    await window.answering()
    await window.server.user()
    await window.server.audio(PCM)
    await window.server.assistant()
    await window.server.done()
    await window.wait(ReplyFinishedEvent)
    await window.server.conn.close()
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.local_reason == "answered" and closed.result.finalized
    assert not window.of(WindowHealthEvent)


async def test_connection_lost_while_sending_is_reported_as_such(window, monkeypatch):
    session = await window.open()
    lost = AsyncMock(side_effect=ConnectionClosedError(None, None))
    monkeypatch.setattr(AsyncRealtimeConnection, "send_raw", lost)
    assert session.push(PCM)
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.local_reason == "error"
    assert [(e.kind, e.detail) for e in window.of(WindowHealthEvent)] == [
        ("eof_without_closed", ""),
        ("error", "socket_closed"),
    ]


async def test_question_arriving_before_any_answer_text_is_kept(window, monkeypatch):
    monkeypatch.setattr(realtime_session, "TRANSCRIPT_WAIT_S", 0.0)
    await window.answering()
    await window.server.assistant()
    await window.server.user()
    await window.server.audio(PCM)
    await window.server.done()
    await window.wait(ReplyFinishedEvent)
    assert window.history == [("user", "question 1"), ("assistant", "answer 1")]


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
    await asyncio.sleep(0.05)  # The writer wakes before the runtime closes.
    await session.close("consent_revoked", quarantine=True)
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.quarantined
    assert closed.result.local_reason == "consent_revoked"
    assert window.server.types[-1] == COMMIT
    assert not window.of(ReplyFinishedEvent)


async def test_off_thread_quarantine_drops_late_events_and_settles_once(window):
    session = await window.answering()
    server = window.server
    await server.user()
    await server.audio(PCM)
    handle = await window.wait(PlaybackStreamHandle)

    threads = []
    window.output.flush.side_effect = lambda _: threads.append(threading.get_ident())
    await asyncio.to_thread(session.gate_close_sync, quarantine=True)
    await asyncio.sleep(0)
    window.output.flush.assert_called_once_with(handle)
    assert threads == [threading.get_ident()]  # It belongs to the event loop.
    await server.audio(PCM)
    await server.assistant()
    await server.done()
    await server.conn.close()
    a, b = await asyncio.gather(session.close("consent_revoked"), session.close("idle"))
    assert a is b and a.quarantined
    assert window.of(WindowClosedEvent) == [WindowClosedEvent(17, 1, a)]
    assert not session.push(PCM) and not session.end_utterance()
    assert not window.of(ReplyFinishedEvent)
    assert window.history == [("user", "question 1")]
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
    detail = "commit_timeout" if missing_ack else "invalid_request_error"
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


@pytest.mark.parametrize("complete", [True, False])
async def test_eof_during_playback_does_not_race_finish_or_guess_missing_duration(
    window, complete
):
    await window.answering()
    server = window.server
    window.output.get_played_ms.return_value = 0
    await server.user()
    await server.audio(PCM)
    await server.assistant()
    if complete:
        await server.done()
    await server.conn.close()
    await window.wait(WindowHealthEvent)
    assert not window.of(ReplyFinishedEvent)
    window.output.get_played_ms.return_value = 40
    closed = await window.wait(WindowClosedEvent)
    assert window.events[-2:] == [ReplyFinishedEvent(17, 1), closed]
    assert window.history == [("user", "question 1")] + (
        [("assistant", "answer 1")] if complete else []
    )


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


@pytest.mark.parametrize(
    "status,details,expected",
    [
        (
            "failed",
            {
                "error": {
                    "code": "insufficient_quota",
                    "type": "server_error",
                    "message": "private content",
                }
            },
            "insufficient_quota",
        ),
        (
            "failed",
            {"error": {"code": "private detail", "type": "rate_limit_exceeded"}},
            "rate_limit_exceeded",
        ),
        (
            "failed",
            {"error": {"code": "private detail", "type": "private type"}},
            "response_failed",
        ),
        ("incomplete", {"reason": "max_output_tokens"}, "max_output_tokens"),
    ],
)
async def test_response_health_uses_only_safe_status_details(
    window, status, details, expected, caplog
):
    await window.answering()
    await window.server.done(status=status, status_details=details)
    finished = await window.wait(ReplyFinishedEvent)
    assert window.events[-2:] == [WindowHealthEvent(17, 1, "error", expected), finished]
    assert "private" not in caplog.text and "private" not in repr(window.events)


@pytest.mark.parametrize("opening", [True, False])
async def test_server_error_logs_only_safe_identifiers_and_reports_code(
    window, caplog, opening
):
    server = window.server
    if opening:
        server.auto_update = False
        attempt = asyncio.create_task(window.open())
        await server.wait_frames(1)
    else:
        await window.answering()
    await server.send(
        "error",
        error={
            "code": "rate_limit_exceeded",
            "type": "server_error",
            "param": "audio.input.format",
            "message": "private transcript",
        },
    )
    if opening:
        with pytest.raises(AIConnectionError):
            await attempt
    else:
        await window.wait(WindowClosedEvent)
    assert window.of(WindowHealthEvent) == [
        WindowHealthEvent(17, 1, "error", "rate_limit_exceeded")
    ]
    assert (
        "code=rate_limit_exceeded type=server_error param=audio.input.format"
        in caplog.text
    )
    assert "private" not in caplog.text and "private" not in repr(window.events)


async def test_invalid_server_error_identifiers_use_fallback(window, caplog):
    await window.commit()
    await window.server.send(
        "error",
        error={
            "event_id": "commit",
            "code": "private detail",
            "type": "private type",
            "param": "private param",
            "message": "private content",
        },
    )
    closed = await window.wait(WindowClosedEvent)
    assert closed.result.error == "commit_rejected"
    assert "code=None type=None param=None" in caplog.text
    assert "private" not in caplog.text and "private" not in repr(window.events)


async def test_logs_connection_setup_and_the_wait_since_the_release(window, caplog):
    caplog.set_level(
        logging.INFO, logger="src.ai_services.providers.openai_realtime.session"
    )
    await window.commit()
    await asyncio.sleep(0.025)  # The server is slow to confirm the question.
    await window.server.committed()
    await window.server.wait_frames(6)
    await window.server.created()
    await window.server.user()
    await window.server.audio(PCM)
    await window.server.audio(PCM)
    await window.wait(PlaybackStreamHandle, 2)
    assert re.search(r"window=17\.1 socket open connect_ms=\d+", caplog.text)
    assert re.search(r"window=17\.1 session ready start_ms=\d+", caplog.text)
    (latency,) = re.findall(
        r"window=17\.1 first audio output received ttfa_ms=(\d+) bytes=1920",
        caplog.text,
    )
    assert int(latency) >= 20
    assert "question 1" not in caplog.text and "offline-key" not in caplog.text


async def test_shutdown_waits_for_a_socket_whose_opening_was_cancelled_twice(
    monkeypatch,
):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "offline-key")
    ready, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def receive():
        ready.set()
        await asyncio.Event().wait()

    async def close():
        closing.set()
        await release.wait()

    connection = SimpleNamespace(
        session=SimpleNamespace(update=AsyncMock()), recv_bytes=receive, close=close
    )
    client = MagicMock(close=AsyncMock())
    client.realtime.connect.return_value.enter = AsyncMock(return_value=connection)
    monkeypatch.setattr(realtime_provider, "AsyncOpenAI", lambda **_: client)
    manager = realtime_provider.OpenAIRealtimeProvider(
        OpenAIRealtimeSettings.from_config()
    )
    opening = asyncio.create_task(
        manager.open_window(
            window_epoch=1,
            owner=SimpleNamespace(consent_source="ptt"),
            continuity=ContinuityPlan("fresh"),
            output=MagicMock(),
            events=MagicMock(),
            cancel_signal=AttemptCancelSignal(),
        )
    )
    await ready.wait()
    opening.cancel()
    await closing.wait()
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    shutdown = asyncio.create_task(manager.aclose())
    await asyncio.sleep(0.01)
    assert not shutdown.done() and not client.close.await_count
    release.set()
    await shutdown
    client.close.assert_awaited_once()
