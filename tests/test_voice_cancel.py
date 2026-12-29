"""A voice cancellation is one stop against one already visible round."""

import json

import pytest
import pytest_asyncio

from src.ai_services.events import (
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
)
from tests.support.inputs import ALICE, BOB, Server, task_click
from tests.support.sessions import wait_until
from tests.support.settings import Scenario

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def s(monkeypatch):
    s = await Server.open(monkeypatch)
    try:
        s.board = s.session.board
        await s.room.click(ALICE)
        s.call = s.room.vendor.sessions[-1]
        yield s
    finally:
        await s.close()


def start(s, key):
    c = s.call
    c.events(
        DelegationStartedEvent(c.window_epoch, c.socket_epoch, key, key, "responses", 0)
    )


def stop(key, n=1):
    return ToolCall(key, "cancel_task", json.dumps({"number": n}))


def send(s, key, *tools):
    c = s.call
    c.events(
        ToolBatchRequestedEvent(
            c.window_epoch, c.socket_epoch, key, key, key, (stop(key), *tools)
        )
    )


@pytest.mark.parametrize("typed", [True, False])
async def test_one_stop_even_across_simultaneous_delegations(s, typed):
    await s.task()
    first = await s.board.runner.started()
    await s.task("Second")
    second = await s.board.runner.started()
    s.room.clock.advance(4)
    if typed:
        assert "Sent" in await s.room.call.say(BOB, "Stop the first")
    else:
        await s.room.talk(ALICE, frames=40)
    for key in ("one", "two", "three"):
        start(s, key)
    send(s, "one", ToolCall("read", "read_task", "{}"))
    s.call.events(
        ToolBatchRequestedEvent(
            s.call.window_epoch,
            s.call.socket_epoch,
            "two",
            "two",
            "two",
            (stop("other", 2),),
        )
    )
    s.call.request("three", "Unwanted", batch="three")
    await s.settle()
    assert first.abort and not second.abort and len(s.board.runner.jobs) == 2
    assert any("Stopping task 1" in reply for reply in s.call.replies)


@pytest.mark.parametrize(
    "other",
    [
        stop("two", 2),
        ToolCall("bye", "leave_call", "{}"),
        ToolCall("change", "tell_task", '{"number":1,"text":"New"}'),
        ToolCall("run", "run_task", '{"text":"Another"}'),
        ToolCall("post", "show_text", '{"title":"A","text":"B"}'),
    ],
)
async def test_mixed_batch_refuses_every_write(s, other):
    await s.task()
    job = await s.board.runner.started()
    s.room.clock.advance(4)
    await s.room.say_alexa(ALICE)
    await s.room.talk(ALICE, frames=40)
    start(s, "mixed")
    send(s, "mixed", other)
    await s.settle()
    assert ALICE in s.room.inside and not job.abort and not job.changes
    assert len(s.call.replies) == 2 and all("ask" in r.lower() for r in s.call.replies)
    start(s, "stop")
    send(s, "stop")
    assert job.abort


async def test_owner_approval_can_be_stopped_and_guard_is_at_start(s, monkeypatch):
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    await s.task()
    assert "Sent" in await s.room.call.say(BOB, "Stop")
    start(s, "early")
    s.room.clock.advance(4)
    send(s, "early")
    await s.settle()
    assert "three seconds" in s.call.replies[-1]
    start(s, "ok")
    send(s, "ok")
    await s.settle()
    assert "Stopping task 1" in s.call.replies[-1] and not s.board.runner.jobs


async def test_end_settle_sleep_and_new_round_cannot_spend_an_old_stop(s):
    await s.task()
    job = await s.board.runner.started()
    s.room.clock.advance(4)
    await s.room.talk(ALICE, frames=40)
    for key in ("end", "settle", "sleep", "new"):
        start(s, key)
    job.close_allowed.clear()
    try:
        job.finish()
        send(s, "end")
        await wait_until(job.closing.is_set)
        send(s, "settle")
    finally:
        job.close_allowed.set()
    await s.board.wait_settled()
    s.room.clock.advance(4)
    send(s, "sleep")
    assert s.board.sleeping() == (1,) and not job.abort
    await s.command("tell", "1 Another")
    other = await s.board.runner.started()
    s.room.clock.advance(4)
    send(s, "new")
    assert not other.abort
    start(s, "now")
    send(s, "now")
    assert other.abort


async def test_old_question_and_just_closed_guard(s):
    await s.task()
    job = await s.board.runner.started()
    s.room.clock.advance(4)
    pending = job.tool(question="Which?")
    await wait_until(lambda: s.board.targets()[1].question)
    await s.room.talk(ALICE, frames=40)
    start(s, "first")
    await task_click(s).press(s.room.tasks[-1], "Skip")
    await pending
    job.tool(question="How many?")
    await wait_until(lambda: s.board.targets()[1].question)
    start(s, "early")
    s.room.clock.advance(4)
    send(s, "first")
    send(s, "early")
    assert not job.abort
    start(s, "last")
    send(s, "last")
    assert job.abort


async def test_invalid_numbers_and_call_replay(s):
    await s.task()
    job = await s.board.runner.started()
    s.room.clock.advance(4)
    for i, raw in enumerate(
        (
            "{}",
            '{"number":true}',
            '{"number":1.0}',
            '{"number":"all"}',
            '{"number":1,"x":1}',
            '{"number":1,"number":1}',
        )
    ):
        result = s.board.submit_tool(
            ToolCall(str(i), "cancel_task", raw),
            link=s.session.deps.news,
            admission=s.board.admission,
            targets=s.board.targets(),
            fresh_speech=True,
        )
        assert not result.accepted
    start(s, "old")
    send(s, "old")
    await s.room.talk(ALICE, frames=40)
    start(s, "old")
    send(s, "old")
    assert not job.abort
    start(s, "fresh")
    send(s, "fresh")
    assert job.abort
