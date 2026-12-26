"""Function calls over the Realtime wire: a task starts, and its result is spoken."""

import asyncio
import json
from dataclasses import replace

import pytest
import pytest_asyncio
from openai.resources.realtime.realtime import AsyncRealtimeConnection

from src.ai_services.events import (
    ReplyFinishedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
    TranscriptDeltaEvent,
    WindowHealthEvent,
)
from src.ai_services.interface import TaskWindowSession
from src.ai_services.local_tools import NO_RESULT, RUN_LOCAL_TASK, SHOW_TEXT, parse_task
from src.audio.contracts import PlaybackStreamHandle
from tests.support.realtime_windows import CREATE, PCM, UPDATE, realtime_window

pytestmark = pytest.mark.asyncio
ITEM = "conversation.item.create"


@pytest_asyncio.fixture
async def window(monkeypatch):
    async with realtime_window(monkeypatch) as window:
        window.config = replace(window.config, delegation_mode="local")
        yield window


def result(text="Done", call="call_1_1"):
    return (ToolOutput(call, text),)


def yes():
    return True


async def calling(window, *, spoken=False):
    """A manual question whose answer is a tool call."""
    session = await window.answering()
    await window.server.user()
    if spoken:
        await window.server.audio(PCM)
        await window.server.assistant(text="On it.")
    await window.server.calls("1", "tidy up")
    await window.wait(ToolBatchRequestedEvent)
    return session


async def test_a_task_is_offered_only_in_local_mode(window):
    session = await window.open()
    assert isinstance(session, TaskWindowSession)
    display, tool = window.server.frames[0]["session"]["tools"]
    assert display == SHOW_TEXT
    assert tool == RUN_LOCAL_TASK and "strict" not in tool
    params = replace(window.config, delegation_mode="cloud").session_params(True)
    assert params["tools"] == [SHOW_TEXT]


async def test_a_manual_answer_ends_after_the_result_was_spoken(window):
    session = await calling(window)
    server = window.server
    assert window.of(ToolBatchRequestedEvent) == [
        ToolBatchRequestedEvent(
            17,
            1,
            "resp_1",
            None,
            "resp_1",
            (ToolCall("call_1_1", "run_task", '{"text": "tidy up"}'),),
        )
    ]
    before = len(server.frames)
    await server.calls("1", "tidy up")  # Repeated: must not ask for the task again.
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    assert not await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await server.wait_frames(before + 2)
    item, create = server.frames[before:]
    assert item["type"] == ITEM and item["item"] == {
        "type": "function_call_output",
        "call_id": "call_1_1",
        "output": "Done",
    }
    assert create["type"] == CREATE
    assert create["response"]["tool_choice"] == "none"
    assert not window.of(ReplyFinishedEvent)
    await server.created("2", metadata=create["response"]["metadata"])
    await server.audio(PCM, "2")
    await server.assistant("2", text="It is done.")
    await server.done("2")
    await window.wait(ReplyFinishedEvent)
    assert window.history == [("user", "question 1"), ("assistant", "It is done.")]
    assert len(window.of(ReplyFinishedEvent)) == 1
    assert len(window.of(ToolBatchRequestedEvent)) == 1
    assert len(server.frames) == before + 2


async def test_the_result_waits_until_the_first_words_were_heard(window):
    window.output.get_played_ms.return_value = 0
    session = await calling(window, spoken=True)
    server = window.server
    before = len(server.frames)
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await asyncio.sleep(0.3)
    assert server.types[before:] == [ITEM]
    window.output.get_played_ms.return_value = 40
    await server.wait_frames(before + 2)
    assert server.types[before:] == [ITEM, CREATE]
    assert window.history[-1] == ("assistant", "On it.")
    assert not window.of(ReplyFinishedEvent)


async def test_a_question_transcribed_after_its_call_is_kept(window):
    session = await window.answering()
    server = window.server
    await server.calls("1", "tidy up")
    await window.wait(ToolBatchRequestedEvent)
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await server.user()
    await server.wait_frames(8)
    await server.created("2", metadata=server.frames[-1]["response"]["metadata"])
    await server.audio(PCM, "2")
    await server.assistant("2")
    await server.done("2")
    await window.wait(ReplyFinishedEvent)
    assert window.history == [("user", "question 1"), ("assistant", "answer 2")]


@pytest.fixture
def held_writes(monkeypatch):
    """Let an output reach the server, but hold back the end of its write."""
    written, release = asyncio.Event(), asyncio.Event()
    send_raw = AsyncRealtimeConnection.send_raw

    async def hold(self, payload):
        await send_raw(self, payload)
        if "function_call_output" in payload and not release.is_set():
            written.set()
            await release.wait()

    monkeypatch.setattr(AsyncRealtimeConnection, "send_raw", hold)
    return written, release


@pytest.mark.parametrize("manual", [True, False])
async def test_a_task_cancelled_during_the_write_is_not_spoken(
    window, held_writes, manual
):
    written, release = held_writes
    session = await (calling if manual else conversation)(window)
    before = len(window.server.frames)
    allowed = True
    submit = asyncio.create_task(
        session.submit_tool_outputs("resp_1", result(), can_publish=lambda: allowed)
    )
    await written.wait()
    allowed = False
    session.finish_client_delegation("call_1_1")
    assert not window.of(ReplyFinishedEvent)
    release.set()
    assert not await submit
    await asyncio.sleep(0.05)
    assert window.server.types[before:] == [ITEM]  # One output, and no answer to it.
    assert len(window.of(ReplyFinishedEvent)) == manual


async def test_a_write_given_up_before_it_began_settles_the_call(window, held_writes):
    _, release = held_writes
    session = await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.user()
    await server.user()
    await server.calls("1", "one", "two")
    await window.wait(ToolBatchRequestedEvent)
    outputs = result() + result("No", "call_1_2")
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await session.submit_tool_outputs("resp_1", outputs, can_publish=yes)
    release.set()
    await server.wait_frames(3)
    assert [f["item"]["output"] for f in server.frames[1:]] == ["Done", NO_RESULT]


async def test_a_result_answer_still_queued_when_the_user_speaks_is_not_asked_for(
    window, held_writes
):
    written, release = held_writes
    session = await conversation(window)
    server = window.server
    await server.committed("2")
    await server.created("2")
    await server.calls("2", "another")
    await window.wait(ToolBatchRequestedEvent, 2)
    first = asyncio.create_task(
        session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    )
    await written.wait()
    second = asyncio.create_task(
        session.submit_tool_outputs("resp_2", result("No", "call_2_1"), can_publish=yes)
    )
    await server.speech("3")
    await server.user("2")
    await window.wait(TranscriptDeltaEvent, 2)
    release.set()
    assert await first and await second
    await asyncio.sleep(0.05)
    assert server.types == [UPDATE, ITEM, ITEM]


@pytest.mark.parametrize("refused", [True, False])
async def test_a_task_without_a_result_ends_the_manual_answer(window, refused):
    session = await calling(window)
    before = len(window.server.frames)
    session.finish_client_delegation("other")
    assert not window.of(ReplyFinishedEvent)
    if refused:
        assert not await session.submit_tool_outputs(
            "resp_1", result(), can_publish=lambda: False
        )
    session.finish_client_delegation("call_1_1")
    session.finish_client_delegation("call_1_1")
    assert len(window.of(ReplyFinishedEvent)) == 1
    await asyncio.sleep(0.05)
    assert len(window.server.frames) == before


async def test_a_closed_gate_sends_no_result(window):
    session = await calling(window)
    before = len(window.server.frames)
    session.gate_close_sync()
    assert not await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    session.finish_client_delegation("call_1_1")
    await asyncio.sleep(0.05)
    assert len(window.server.frames) == before and not window.of(ReplyFinishedEvent)


async def test_every_call_of_a_batch_gets_its_output(window):
    session = await window.answering()
    server = window.server
    await server.user()
    await server.calls("1", "one", "two")
    batch = await window.wait(ToolBatchRequestedEvent)
    assert [call.call_id for call in batch.calls] == ["call_1_1", "call_1_2"]
    before = len(server.frames)
    outputs = result() + result("No", "call_1_2")
    assert await session.submit_tool_outputs("resp_1", outputs, can_publish=yes)
    await server.wait_frames(before + 3)
    assert server.types[before:] == [ITEM, ITEM, CREATE]


async def test_only_a_complete_response_can_call(window):
    session = await window.answering()
    await window.server.calls("1", "tidy up", status="incomplete")
    await window.wait(ReplyFinishedEvent)
    assert not window.of(ToolBatchRequestedEvent)
    assert not await session.submit_tool_outputs("resp_1", result(), can_publish=yes)


async def conversation(window):
    """A wake-word call that has asked for a task."""
    session = await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.user()
    await server.calls("1", "tidy up")
    await window.wait(ToolBatchRequestedEvent)
    assert server.types == [UPDATE]
    return session


async def test_a_result_during_speech_is_answered_with_the_question(window):
    session = await conversation(window)
    server = window.server
    await server.speech("2")
    await server.user("early")
    await asyncio.sleep(0.05)
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await server.committed("2")
    await server.created("2")
    await server.user("2")
    await server.audio(PCM, "2")
    await server.assistant("2")
    await server.done("2")
    await window.wait(TranscriptDeltaEvent, 3)
    await asyncio.sleep(0.05)
    assert server.types == [UPDATE, ITEM]  # The server answers by itself.
    assert window.history[1:] == [("user", "question 2"), ("assistant", "answer 2")]


async def test_a_result_during_an_answer_is_spoken_after_it(window):
    session = await conversation(window)
    server = window.server
    await server.committed("2")
    await server.created("2")
    await server.audio(PCM, "2")
    await window.wait(PlaybackStreamHandle)
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await asyncio.sleep(0.05)
    assert server.types == [UPDATE, ITEM]
    await server.done("2")
    await server.wait_frames(3)
    assert server.types == [UPDATE, ITEM, CREATE]


async def test_speech_right_after_a_call_does_not_lose_the_task(window):
    await window.open(manual=False)
    server = window.server
    await server.committed()
    await server.created()
    await server.speech("2")
    await server.calls("1", "tidy up")
    batch = await window.wait(ToolBatchRequestedEvent)
    assert batch.batch_id == "resp_1"


async def test_the_result_answer_is_told_from_the_answer_to_a_question(window):
    session = await conversation(window)
    server = window.server
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await server.wait_frames(3)
    tag = server.frames[-1]["response"]["metadata"]
    # The user spoke while the request was on its way.
    await server.speech("2")
    await server.committed("2")
    await server.created("result", metadata=tag)
    await server.audio(PCM, "result")
    await server.done("result", "cancelled")
    await server.created("2")
    await server.audio(PCM, "2")
    await window.wait(PlaybackStreamHandle)
    assert window.output.enqueue.call_count == 1
    assert window.output.begin.call_args.args[0].endswith("resp_2")
    assert not window.of(WindowHealthEvent)


@pytest.mark.parametrize("owner", ["manual", "wake", "wake, already speaking"])
async def test_a_refused_result_answer_does_not_end_the_call(window, owner):
    manual = owner == "manual"
    session = await (calling if manual else conversation)(window)
    server = window.server
    before = len(server.frames)
    assert await session.submit_tool_outputs("resp_1", result(), can_publish=yes)
    await server.wait_frames(before + 2)
    if "speaking" in owner:
        await server.speech("2")
        await server.committed("2")
    await server.send(
        "error",
        error={
            "type": "invalid_request_error",
            "code": "conversation_already_has_active_response",
            "message": "busy",
            "event_id": server.frames[-1]["event_id"],
        },
    )
    if manual:
        await window.wait(ReplyFinishedEvent)
        assert len(window.of(WindowHealthEvent)) == 1
        return
    if "speaking" not in owner:
        await server.committed("2")
    await server.created("2")
    await server.user("2")
    await server.audio(PCM, "2")
    await server.assistant("2")
    await server.done("2")
    await window.wait(TranscriptDeltaEvent, 3)
    assert window.history[-1] == ("assistant", "answer 2")
    assert not window.of(WindowHealthEvent)


async def test_a_stopped_task_is_mentioned_but_not_answered(window):
    session = await conversation(window)
    server = window.server
    session.finish_client_delegation("call_1_1")
    await server.wait_frames(2)
    assert server.frames[1]["item"]["output"] == NO_RESULT
    await asyncio.sleep(0.05)
    assert server.types == [UPDATE, ITEM]


async def test_a_lost_connection_ends_the_wait(window):
    session = await calling(window)
    await window.server.conn.close()
    await window.wait(ReplyFinishedEvent)
    assert [e.kind for e in window.of(WindowHealthEvent)] == [
        "eof_without_closed",
        "error",
    ]
    assert not await session.submit_tool_outputs("resp_1", result(), can_publish=yes)


async def test_the_arguments_fit_a_card(window):
    text = "Rename a.txt\nthen tell me 完成"
    assert parse_task(json.dumps({"text": text})) == text
    for bad in ("", " ", "a\x00b", "x" * 1901):
        with pytest.raises(ValueError):
            parse_task(json.dumps({"text": bad}))
