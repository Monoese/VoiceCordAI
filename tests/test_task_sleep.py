"""Continuation races at the public board, Discord and Pi RPC boundaries."""

import asyncio
import fcntl
import json
import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest
import pytest_asyncio

from src.ai_services.events import (
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    WindowCloseResult,
)
from src.ai_services.harness import PiLaunch, PiSupervisor
from src.ai_services.harness.pi_workspace import PiWorkspace
from src.bot.cogs.voice_cog import CancelPicker
from src.bot.tasks import task_board, task_sleep
from src.config.config import Config
from src.core.tasks import OUTCOME_UNKNOWN, TaskResult
from tests.support.commands import text_command
from tests.support.fake_runner import FakeRunner
from tests.support.inputs import ALICE, BOB, Server, task_click, task_reply
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def server(monkeypatch):
    s = await Server.open(monkeypatch)
    try:
        yield s
    finally:
        await s.close()


def tell(s, key=101, *, number=1, text="Mountains"):
    return s.session.board.tell(
        number, text, by=s.room.people[BOB], source_id=key, channel=s.room.text
    )


def voice(s, targets, key="voice", *, fresh=True):
    call = ToolCall(key, "tell_task", json.dumps({"number": 1, "text": "Mountains"}))
    return s.session.board.submit_tool(
        call,
        link=s.session.deps.news,
        admission=s.session.board.admission,
        targets=targets,
        fresh_speech=fresh,
    )


def read(s):
    call = ToolCall("look", "read_task", '{"number":1}')
    return s.session.board.submit_tool(
        call,
        link=s.session.deps.news,
        admission=s.session.board.admission,
        targets={},
        fresh_speech=False,
    ).text


async def finish(s, *, wait=3):
    board = s.session.board
    job = await board.runner.started()
    job.finish()
    await board.wait_settled()
    s.room.clock.advance(wait)
    assert job.closed
    return job.request.workspace


async def sleep(s, *, wait=3):
    await s.task("Sea")
    return await finish(s, wait=wait)


async def modal(s, message, uid=ALICE):
    click = task_click(s, uid=uid)
    await click.press(message, "Continue")
    return click.response.send_modal.await_args.args[0]


async def submit(s, form, key, uid=ALICE):
    click = task_click(s, key, uid=uid)
    with patch.object(type(form.text), "value", "Mountains"):
        await form.on_submit(click)
    return click.answer


async def test_slash_at_the_start_is_refused_for_new_prompts_including_wakes(server):
    board = server.session.board
    accepted, reason = board.submit(700, "/tmp", fresh_speech=True)
    assert not accepted and "slash command" in reason and not board.jobs()
    await sleep(server)
    decision = tell(server, text="/tmp")
    assert not decision.accepted and "slash command" in decision.text
    assert board.sleeping() == (1,) and not board.jobs()


async def test_turning_pi_off_invalidates_open_forms_and_restores_pending_sleeper(
    server, monkeypatch
):
    board = server.session.board
    workspace = await sleep(server)
    result = server.room.tasks[-1]
    form = await modal(server, result)
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    assert tell(server).accepted
    await wait_until(lambda: len(server.room.tasks) == 3)
    board.use(None)
    await board.wait_settled()
    assert board.sleeping() == (1,) and not workspace.deleted
    assert "Not started" in server.room.tasks[-1].content
    assert "Pi was turned off" in server.room.tasks[-1].content
    server.room.clock.advance(3)
    click = task_click(server)
    await click.press(result, "Continue")
    assert "Turn on Pi" in click.answer
    board.use(object())
    assert "posting" not in await submit(server, form, 102)
    assert not board.jobs()
    board.close_sync()
    board.use(object())
    assert not tell(server, 103).accepted


async def test_continue_uses_one_new_slot_card_and_result_per_round(
    server, monkeypatch
):
    s = server
    board = s.session.board
    monkeypatch.setattr(Config, "PI_MAX_JOBS_PER_GUILD", 1)
    workspace = await sleep(s)
    card, result = s.room.tasks
    assert (
        not board.jobs()
        and not board.running_count
        and not s.session.ui_manager.has_work()
    )
    await asyncio.wait_for(board.wait_settled(), 1)
    assert not board.cancel(1, s.room.people[ALICE])
    assert "can continue" in read(s) and "Sea" in read(s)
    settings = await text_command(s.bot, s.guild, s.room.people[ALICE], "settings")
    assert (
        "Can continue: 1" in settings.await_args.args[0]
        and "Sea" not in settings.await_args.args[0]
    )
    for message in (card, result):
        thanks = task_reply(s, message.id)
        thanks.content = "Thanks!"
        await s.event("on_message", thanks)
        assert "Continue" in thanks.reply.await_args.args[0]
        assert thanks.reply.await_args.kwargs["delete_after"] == 60
        assert not board.jobs()
    first, second = await modal(s, result), await modal(s, result, BOB)
    assert "Follow-up 1" in await submit(s, first, 101)
    assert "already running" in await submit(s, second, 102, BOB)
    assert not board.sleeping() and len(board.jobs()) == 1
    assert not board.submit("full", "Different", fresh_speech=True)[0]
    job = await board.runner.started()
    assert job.request.workspace is workspace
    assert job.request.text == "Mountains"
    assert "Task 1 · Follow-up 1" in read(s) and "can continue" not in read(s)
    assert "Task 1 · Follow-up 1" in s.room.tasks[-1].content
    assert tell(s, 103, text="Snow").accepted
    await wait_until(lambda: job.changes)
    assert "Follow-up 1 · Change" in s.room.tasks[-1].content
    await finish(s)
    assert "Task 1 · Follow-up 1 · Result" in s.room.tasks[-1].content
    assert "Follow-up 1" in s.session.conversation_memory.current.lines[-1].text
    assert "can continue" in read(s) and not result.view
    assert "task changed" in await submit(s, second, 104, BOB)
    assert not tell(s, 101).accepted
    assert not voice(s, board.targets(), "spent", fresh=False).accepted
    assert not voice(s, board.targets(), "spent").accepted
    assert voice(s, board.targets()).accepted  # The exact same words in the next round.
    assert (await board.runner.started()).request.text == "Mountains"
    assert "Follow-up 2" in read(s)
    assert len(board.runner.jobs) == 3


@pytest.mark.parametrize("question", [False, True])
@pytest.mark.parametrize("first", ["tell", "finish"])
async def test_a_change_or_answer_never_wakes_a_task(server, question, first):
    s = server
    board = s.session.board
    await s.task()
    job = await board.runner.started()
    if question:
        pending = job.tool(question="Where?")
        await wait_until(lambda: board.targets()[1].question)
    snapshot = board.targets()
    if first == "tell":
        assert voice(s, snapshot).accepted
        if question:
            assert await pending == "Mountains"
        else:
            await wait_until(lambda: job.changes)
    await finish(s)
    assert "task changed" in voice(s, snapshot, "late").text
    assert board.sleeping() == (1,) and len(board.runner.jobs) == 1
    if question:
        question_id = snapshot[1].question
        reply = board.reply_to(question_id, task_reply(s, question_id))
        assert not reply.accepted and "closed" in reply.text


async def test_three_seconds_from_the_action_not_the_late_tool_call(server):
    s = server
    board = s.session.board
    await sleep(s, wait=2.9)
    snapshot = board.targets()
    assert "three seconds" in tell(s).text
    click = task_click(s)
    await click.press(s.room.tasks[-1], "Continue")
    assert "three seconds" in click.answer
    s.room.clock.advance(8)
    assert "three seconds" in voice(s, snapshot).text
    assert not tell(s).accepted  # Replayed command.
    assert voice(s, board.targets(), "again").accepted


@pytest.mark.parametrize(
    "via", ["reject", "approval_timeout", "access", "card", "cancel", "not_started"]
)
async def test_a_follow_up_that_never_started_restores_the_original(
    server, monkeypatch, via
):
    s = server
    board = s.session.board
    workspace = await sleep(s)
    original = s.room.tasks[-1]
    before = board.targets()
    if via == "card":
        s.room.text.send.side_effect = OSError
    elif via in ("reject", "approval_timeout", "access"):
        monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
        if via == "approval_timeout":
            monkeypatch.setattr(task_board, "APPROVAL_SECONDS", 0)
    assert tell(s).accepted
    if via in ("reject", "access"):
        await wait_until(lambda: len(s.room.tasks) == 3)
        if via == "access":
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {ALICE})
        await task_click(s).press(
            s.room.tasks[-1], "Reject" if via == "reject" else "Run"
        )
    if via == "cancel":
        assert board.cancel(1, s.room.people[ALICE])
    if via == "not_started":
        board.runner.configure = lambda job: job.abort_sync()
    await board.wait_settled()
    assert not workspace.deleted and board.sleeping() == (1,) and original.view
    assert "Sea" in read(s) and "can continue" in read(s)
    assert "three seconds" in tell(s, 102).text
    s.room.clock.advance(4)
    assert "task changed" in voice(s, before).text
    assert len(board.runner.jobs) == (2 if via == "not_started" else 1)


async def test_voice_follow_up_needs_new_owner_approval_and_a_verified_card(
    server, monkeypatch
):
    s = server
    board = s.session.board
    await sleep(s)
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    assert "approval" in voice(s, board.targets()).text
    await wait_until(lambda: len(s.room.tasks) == 3)
    approval = s.room.tasks[-1]
    assert "Mountains" in approval.content and "Needs approval" in approval.content
    assert len(board.runner.jobs) == 1 and "Mountains" not in read(s)
    await task_click(s).press(approval, "Run")
    assert (await board.runner.started()).request.text == "Mountains"
    assert "Only the bot owner" in tell(s, 201).text


@pytest.mark.parametrize("when", ["before", "posted", "approved", "running"])
@pytest.mark.parametrize("ending", ["clear", "close", "content", "move"])
async def test_only_board_close_fences_both_sides_of_the_wake(
    server, monkeypatch, when, ending
):
    s = server
    board = s.session.board
    workspace = await sleep(s)
    result = s.room.tasks[-1]
    snapshot = board.targets()
    if when in {"posted", "approved"}:
        monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    if when != "before":
        assert tell(s).accepted
        if when in {"posted", "approved"}:
            await wait_until(lambda: len(s.room.tasks) == 3)
            approval = s.room.tasks[-1]
            if when == "approved":
                await task_click(s).press(approval, "Run")
        else:
            job = await board.runner.started()
    if ending == "clear":
        s.session.conversation_memory.forget()
    elif ending == "content":
        s.session.conversation_memory.current.settle(
            WindowCloseResult(None, "content", None, False, False, None)
        )
    elif ending == "move":
        s.room.call.on_channel_moved()
    else:
        board.close_sync()
    if ending != "close":
        assert not workspace.deleted
        if when == "before":
            assert voice(s, snapshot).accepted
        elif when == "posted":
            await task_click(s).press(approval, "Run")
        job = await board.runner.started()
        assert not job.abort
        job.finish()
        await board.wait_settled()
        assert not workspace.deleted and board.sleeping() == (1,)
        assert "Follow-up 1 · Result" in s.room.tasks[-1].content
        return
    assert not board.sleeping() and not voice(s, snapshot).accepted
    if when == "running":
        assert job.abort
        job.finish()
    await asyncio.wait_for(board.wait_settled(), 2)
    assert workspace.deleted and not result.view
    assert len(board.runner.jobs) == (2 if when == "running" else 1)


@pytest.mark.parametrize("first", ["evict", "wake"])
async def test_eviction_never_takes_a_reserved_workspace(server, monkeypatch, first):
    s = server
    board = s.session.board
    monkeypatch.setattr(task_sleep, "MAX_SLEEPERS", 1)
    old = await sleep(s)
    previous = s.room.tasks[-1]
    snapshot = board.targets()
    assert board.submit("two", "Ocean", fresh_speech=True)[0]
    second = await board.runner.started()
    if first == "wake":
        assert voice(s, snapshot).accepted
    second.finish()
    await wait_until(lambda: board.sleeping() == (2,))
    if first == "evict":
        assert not voice(s, snapshot).accepted
        await board.wait_settled()
        assert (
            old.deleted
            and not previous.view
            and "can’t be continued" in previous.content
        )
    else:
        assert not old.deleted
        assert await finish(s) is old
        assert second.request.workspace.deleted and board.sleeping() == (1,)


async def test_disk_and_round_caps_and_an_oversized_task(server, monkeypatch):
    s = server
    board = s.session.board
    monkeypatch.setattr(task_sleep, "MAX_BYTES", 150)
    monkeypatch.setattr(task_sleep, "MAX_FOLLOW_UPS", 1)
    old = await sleep(s)
    assert board.submit("two", "Ocean", fresh_speech=True)[0]
    kept = await finish(s)
    assert old.deleted and board.sleeping() == (2,)
    assert board.submit("three", "Sand", fresh_speech=True)[0]
    (await board.runner.started()).request.workspace.size = 151
    assert (await finish(s)).deleted and not kept.deleted
    assert tell(s, number=2).accepted
    assert (await finish(s)).deleted and not board.sleeping()
    assert "can’t be continued" in s.room.tasks[-1].content


async def test_mode_switch_keeps_a_sleeper_but_never_starts_pi_in_cloud(server):
    s = server
    board = s.session.board
    old = await sleep(s)
    assert board.runner
    await s.command("set", "gemini-live cloud")
    assert not board.runner
    assert "/set local" in tell(s).text
    click = task_click(s)
    await click.press(s.room.tasks[-1], "Continue")
    assert "/set local" in click.answer and not old.deleted
    board.preflight = AsyncMock(return_value=object())
    await s.command("set", "openai-live local")
    assert tell(s, 102).accepted and await finish(s) is old


@pytest.mark.parametrize("timing", ["before", "after", "guard"])
async def test_shared_call_targets_the_round_at_delegation(server, timing):
    s = server
    board = s.session.board
    await s.task("Sea")
    job = await board.runner.started()
    if timing != "after":
        await finish(s, wait=1 if timing == "guard" else 3)
    await s.room.click(BOB)
    await s.room.talk(BOB, frames=40)
    call = s.room.vendor.sessions[-1]
    epochs = call.window_epoch, call.socket_epoch
    call.events(DelegationStartedEvent(*epochs, "d", "d", "responses", 0))
    if timing == "after":
        await finish(s)
    s.room.clock.advance(4)
    request = ToolCall("again", "tell_task", '{"number":1,"text":"Mountains"}')
    call.events(ToolBatchRequestedEvent(*epochs, "batch", "d", "d", (request,)))
    await s.settle()
    if timing == "before":
        assert "Follow-up 1" in call.replies[-1]
        assert (await board.runner.started()).request.workspace is job.request.workspace
    else:
        assert (
            "task changed" if timing == "after" else "three seconds"
        ) in call.replies[-1]
        assert len(board.runner.jobs) == 1


@pytest.mark.parametrize("action", ["new", "wake", "change", "answer"])
@pytest.mark.parametrize("on_post", ["revoke", "unrestricted", "leave"])
async def test_voice_writes_recheck_every_original_participant(
    server, monkeypatch, action, on_post
):
    s = server
    board = s.session.board
    if action != "new":
        await sleep(s)
    if action in ("change", "answer"):
        assert tell(s).accepted
        job = await board.runner.started()
        if action == "answer":
            answer = job.tool(question="Where?")
            await wait_until(lambda: board.targets()[1].question)
        post = s.room.tasks[-1].reply
    else:
        post = s.room.text.send
    await s.room.click(ALICE)
    await s.room.click(BOB)
    await s.room.talk(ALICE, frames=40)
    call = s.room.vendor.sessions[-1]
    epochs = call.window_epoch, call.socket_epoch
    call.events(DelegationStartedEvent(*epochs, "d", "d", "responses", 0))
    posted = asyncio.Event()

    async def change_access(*args, **kwargs):
        message = await s.room.post(*args, **kwargs)
        if not posted.is_set():
            if on_post == "leave":
                await s.room.click(BOB, "Leave")
            else:
                ids = {ALICE} if on_post == "revoke" else set()
                monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset(ids))
            posted.set()
        return message

    post.side_effect = change_access
    request = (
        ToolCall("req", "run_task", '{"text":"Canada"}')
        if action == "new"
        else ToolCall("req", "tell_task", '{"number":1,"text":"Canada"}')
    )
    call.events(ToolBatchRequestedEvent(*epochs, "batch", "d", "d", (request,)))
    await wait_until(posted.is_set)
    await s.settle()
    sent = on_post == "leave"
    if action == "answer":
        assert answer.done() == sent
        if sent:
            assert answer.result() == "Canada"
        else:
            assert board.targets()[1].question
    elif action == "change":
        assert job.changes == (["Change 1 to this task:\nCanada"] if sent else [])
    else:
        assert (
            any(j.prompted and j.request.text == "Canada" for j in board.runner.jobs)
            == sent
        )


@pytest.mark.parametrize("selection", ["1", "all"])
async def test_cancel_picker_cannot_stop_a_later_round(server, selection):
    s = server
    board = s.session.board
    await s.task()
    picker = CancelPicker(s.session.board)
    await finish(s)
    assert tell(s).accepted
    job = await board.runner.started()
    click = task_click(s)
    with patch.object(type(picker.choose), "values", [selection]):
        await picker.choose.callback(click)
    assert not job.abort and "Stopping" not in click.answer


async def test_only_the_obsolete_unsent_result_retires(server):
    s = server
    board, news = s.session.board, s.session.deps.news
    await s.room.click(ALICE)
    await sleep(s)
    old = news.peek()
    assert old and news.take(old)
    assert board.submit("two", "Desert", fresh_speech=True)[0]
    await finish(s)
    other = news.peek()
    assert other and news.valid(old)
    assert tell(s).accepted
    assert not news.valid(old) and news.valid(other)
    assert old.line in s.session.conversation_memory.current.lines
    await finish(s)
    assert "Result of task 1" not in board.submit("old", "Sea", fresh_speech=True)[1]
    assert "Result of task 2" in board.submit("other", "Desert", fresh_speech=True)[1]


async def test_repeat_hidden_only_during_reservation_without_replaying_audio(
    server, monkeypatch
):
    s = server
    board, news = s.session.board, s.session.deps.news
    monkeypatch.setattr(task_board, "monotonic", s.room.clock)
    await s.room.click(ALICE)
    await sleep(s)
    old = news.peek()
    assert old and news.valid(old)

    def repeat(key):
        return board.submit(key, "Sea", fresh_speech=True)[1]

    assert old.line.text in repeat("before")
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    assert tell(s).accepted and not news.valid(old)
    assert old.line.text not in repeat("pending")
    await wait_until(lambda: len(s.room.tasks) == 3)
    s.room.clock.advance(50)
    await task_click(s).press(s.room.tasks[-1], "Reject")
    await board.wait_settled()
    assert old.line.text in repeat("restored") and not news.valid(old)
    assert news.peek() and "Rejected" in news.peek().line.text
    s.room.clock.advance(8)
    assert "approval" in repeat("expired")


async def test_repeat_of_a_newer_same_key_survives_another_tasks_restoration(
    server, monkeypatch
):
    s = server
    board = s.session.board
    await sleep(s)
    assert board.submit("two", "Desert", fresh_speech=True)[0]
    await finish(s)
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    assert tell(s).accepted
    monkeypatch.setattr(Config, "TASK_APPROVAL", "off")
    assert tell(s, 102, number=2, text="Sea").accepted
    job = await board.runner.started()
    job.finish()
    await wait_until(lambda: 2 in board.sleeping())
    assert board.cancel(1, s.room.people[ALICE])
    await board.wait_settled()
    reply = board.submit("again", "Sea", fresh_speech=True)[1]
    assert "Result of task 2 · Follow-up 1" in reply and "Result of task 1" not in reply


def runner(path, scenario="remember"):
    peer = Path(__file__).with_name("support") / "fake_pi.py"
    cmd = (sys.executable, str(peer), scenario, str(path / "trace"))
    return PiSupervisor(PiLaunch(cmd, path, {}, "vendor/model", 6))


async def on_disk(s, path, scenario="remember"):
    board = s.session.board
    board.runner = runner(path, scenario)
    assert board.submit("start", "Sea", fresh_speech=True)[0]
    await board.wait_settled()
    assert board.sleeping() == (1,) and not board.runner.jobs
    s.room.clock.advance(3)
    (root,) = (
        entry for entry in (path / "jobs").iterdir() if (entry / "session").is_dir()
    )
    return root


@pytest.mark.parametrize("scenario", ["state_eof", "state_crash", "state_failed"])
async def test_get_state_transport_failure_is_not_memory_loss(
    server, tmp_path, scenario
):
    s = server
    board = s.session.board
    root = await on_disk(s, tmp_path)
    board.runner = runner(tmp_path, scenario)
    assert tell(s).accepted
    await board.wait_settled()
    assert "Not started" in s.room.tasks[-1].content
    assert root.exists() and board.sleeping() == (1,)
    trace = (tmp_path / "trace").read_text().splitlines()
    assert trace.count("get_state") == trace.count("prompt") == 1
    s.room.clock.advance(4)
    board.runner = runner(tmp_path)
    assert tell(s, 102).accepted
    await board.wait_settled()
    assert "remembered" in (tmp_path / "trace").read_text()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "missing",
        "empty",
        "linked",
        "hardlink",
        "wrong_id",
        "wrong_file",
        "empty_state",
    ],
)
async def test_pi_must_reopen_the_same_file_with_messages_before_the_prompt(
    server, tmp_path, bad
):
    s = server
    board = s.session.board
    state = bad in {"wrong_id", "wrong_file", "empty_state"}
    root = await on_disk(s, tmp_path, bad if state else "remember")
    (file,) = (root / "session").iterdir()
    outside = tmp_path / "outside"
    if bad == "missing":
        file.unlink()
    elif bad == "empty":
        file.write_bytes(b"")
    elif bad == "linked":
        file.rename(outside)
        file.symlink_to(outside)
    elif bad == "hardlink":
        outside.hardlink_to(file)
    assert tell(s).accepted
    await board.wait_settled()
    trace = (tmp_path / "trace").read_text().splitlines()
    if bad:
        assert (
            "Result of task 1"
            not in board.submit("repeat", "Sea", fresh_speech=True)[1]
        )
        assert trace.count("prompt") == 1 and trace.count("get_state") == int(state)
        assert (
            "Pi no longer has this task's memory. Start a new task."
            in s.room.tasks[-1].content
        )
        assert not board.sleeping() and not root.exists()
        if bad in {"linked", "hardlink"}:
            assert outside.exists()
    else:
        assert trace == ["prompt", "EOF", "get_state", "prompt", "remembered", "EOF"]
        assert board.sleeping() == (1,) and not board.runner.jobs
        assert [json.loads(line) for line in file.read_text().splitlines()] == [
            "Sea",
            "Mountains",
        ]
        s.session.conversation_memory.forget()
        assert board.sleeping() == (1,) and root.exists()
        await board.aclose()
        assert not root.exists()


@pytest.mark.parametrize(
    "ending", ["spawn", "access", "cancel", "unknown", "exception", "closed"]
)
async def test_workspace_has_one_owner_on_each_exit(
    server, tmp_path, monkeypatch, ending
):
    s = server
    board = s.session.board
    root = await on_disk(s, tmp_path)
    if ending == "spawn":
        board.runner = PiSupervisor(PiLaunch((str(tmp_path / "absent"),), tmp_path, {}))
    elif ending == "access":
        loop = asyncio.get_running_loop()
        spawn = loop.subprocess_exec

        async def change(*args, **kwargs):
            result = await spawn(*args, **kwargs)
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {ALICE})
            return result

        monkeypatch.setattr(loop, "subprocess_exec", change)
    elif ending in {"cancel", "unknown", "exception"}:
        board.runner = FakeRunner()
    assert tell(s).accepted
    if ending == "closed":
        board.close_sync()
    if ending in {"cancel", "unknown", "exception"}:
        job = await board.runner.started()
        if ending == "cancel":
            assert board.cancel(1, s.room.people[BOB])
        elif ending == "unknown":
            job.result = TaskResult(job.job_id, "Unknown", OUTCOME_UNKNOWN)
        else:
            monkeypatch.setattr(PiWorkspace, "measure", lambda _: 1 / 0)
        job.finish()
    await board.wait_settled()
    assert root.exists() == (ending in {"access", "spawn"})
    assert bool(board.sleeping()) == root.exists()
    assert (tmp_path / "trace").read_text().count("prompt") == 1
    await board.aclose()
    assert not root.exists()


@pytest.mark.parametrize("ending", ["clear", "move", "content", "disconnect"])
async def test_only_board_close_during_measurement_prevents_sleep(
    server, tmp_path, monkeypatch, ending
):
    s = server
    board = s.session.board
    entered, release = threading.Event(), threading.Event()
    measure = PiWorkspace.measure

    def slow(workspace):
        entered.set()
        assert release.wait(5)
        return measure(workspace)

    monkeypatch.setattr(PiWorkspace, "measure", slow)
    board.runner = runner(tmp_path)
    assert board.submit("start", "Sea", fresh_speech=True)[0]
    try:
        await wait_until(entered.is_set)
        assert not board.runner.jobs and not board.sleeping()
        if ending == "clear":
            s.room.call.forget()
        elif ending == "move":
            s.room.call.on_channel_moved()
        elif ending == "content":
            s.session.conversation_memory.current.settle(
                WindowCloseResult(None, None, "content", False, False, None)
            )
        else:
            s.session.board.close_sync()
    finally:
        release.set()
    await board.wait_settled()
    kept = ending != "disconnect"
    assert bool(board.sleeping()) == bool(list((tmp_path / "jobs").iterdir())) == kept
    assert "好了" in s.room.tasks[-1].content and bool(s.room.tasks[-1].view) == kept


@pytest.mark.parametrize(
    "point", ["before_start", "posting", "prepare", "measure", "reply"]
)
async def test_direct_worker_cancellation_never_abandons_a_round(
    server, tmp_path, monkeypatch, point
):
    s = server
    board = s.session.board
    root = await on_disk(s, tmp_path)
    entered, release = threading.Event(), threading.Event()
    news = s.session.deps.news
    closed = Mock(wraps=news.close)
    monkeypatch.setattr(news, "close", closed)
    reply = asyncio.Event()
    if point == "reply":

        async def delay_result(*args, **kwargs):
            entered.set()
            await reply.wait()
            return await s.room.post(*args, **kwargs)

        async def post(*args, **kwargs):
            message = await s.room.post(*args, **kwargs)
            message.reply.side_effect = delay_result
            return message

        s.room.text.send.side_effect = post
    elif point == "posting":

        async def stall(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        s.room.text.send.side_effect = stall
    if point in ("prepare", "measure"):
        operation = PiWorkspace.prepare if point == "prepare" else PiWorkspace.measure

        def block(workspace):
            entered.set()
            assert release.wait(5)
            assert root.exists()
            return operation(workspace)

        monkeypatch.setattr(PiWorkspace, point, block)
    before = asyncio.all_tasks()
    assert tell(s).accepted
    (worker,) = asyncio.all_tasks() - before
    try:
        if point != "before_start":
            await wait_until(entered.is_set)
        worker.cancel()
        if point in ("measure", "reply"):
            closing = asyncio.create_task(board.aclose())
            await s.room.settle()
            assert not closing.done()
            if point == "measure":
                assert root.exists()
    finally:
        release.set()
        reply.set()
    if point in ("measure", "reply"):
        await closing
    else:
        await board.wait_settled()
        assert root.exists() and board.sleeping() == (1,)
        assert (tmp_path / "trace").read_text().count("prompt") == 1
        await board.aclose()
    assert not board.jobs() and not board.runner.jobs and not root.exists()
    closed.assert_called_once()


async def test_cancelling_worker_during_reap_keeps_files_until_peer_exits(
    server, tmp_path
):
    board = server.session.board
    board.runner = runner(tmp_path, "board_slow_eof")
    before = asyncio.all_tasks()
    assert board.submit("x", "Count the files\n*literally*", fresh_speech=True)[0]
    (worker,) = asyncio.all_tasks() - before
    trace = tmp_path / "trace"
    await wait_until(lambda: trace.exists() and "EOF" in trace.read_text())
    worker.cancel()
    await board.wait_settled()
    assert not board.runner.jobs and "cleanup finished" in trace.read_text()
    assert board.sleeping() == (1,)


async def test_off_loop_forget_keeps_a_sleeper_until_board_close(server, tmp_path):
    s = server
    root = await on_disk(s, tmp_path)
    board = s.session.board
    conversation = s.session.conversation_memory.current
    # No loop turn between the thread returning and the attempt to wake.
    thread = threading.Thread(target=conversation.forget)
    thread.start()
    thread.join(timeout=2)
    assert conversation.forgotten and not thread.is_alive()
    assert board.sleeping() == (1,) and tell(s).accepted
    await board.aclose()
    assert not root.exists()


async def test_slow_retirement_edit_cannot_hold_session_end(server, tmp_path):
    s = server
    board = s.session.board
    root = await on_disk(s, tmp_path)
    entered, release = asyncio.Event(), asyncio.Event()

    async def stall(**kwargs):
        entered.set()
        await release.wait()

    result = s.room.tasks[-1]
    result.edit.side_effect = stall
    try:
        closing = asyncio.create_task(board.aclose())
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.wait_for(s.session.cleanup(), 1)
        assert result.view.is_finished() and not closing.done()
    finally:
        release.set()
    await closing
    assert not root.exists() and result.edit.await_count == 1


async def test_cancelled_close_still_joins_deletion(server, tmp_path, monkeypatch):
    s = server
    board = s.session.board
    root = await on_disk(s, tmp_path)
    delete = PiWorkspace.delete
    entered, release = threading.Event(), threading.Event()

    def slow(workspace):
        entered.set()
        assert release.wait(4)
        delete(workspace)

    monkeypatch.setattr(PiWorkspace, "delete", slow)
    closing = asyncio.create_task(board.aclose())
    try:
        await wait_until(entered.is_set)
        closing.cancel()
        await asyncio.sleep(0)
        assert root.exists() and not closing.done() and not board.sleeping()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert not root.exists()


async def test_one_sweep_preserves_locked_recent_unrelated_and_linked_directories(
    server, tmp_path
):
    jobs = tmp_path / "jobs"
    jobs.mkdir(mode=0o700)
    old, locked, recent, link, other = [
        jobs / name for name in ("a" * 12, "b" * 12, "c" * 12, "d" * 12, "unrelated")
    ]
    for path in (old, locked, recent, other):
        path.mkdir()
        if path != recent:
            past = time.time() - 90
            os.utime(path, (past, past))
    link.symlink_to(other)
    fd = os.open(locked, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        root = await on_disk(server, tmp_path)
        assert (
            not old.exists()
            and locked.exists()
            and recent.exists()
            and link.is_symlink()
            and other.exists()
        )
        check = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(check)
    finally:
        os.close(fd)
    board = server.session.board
    assert board.submit("second", "Sea again", fresh_speech=True)[0]
    await board.wait_settled()
    assert locked.exists()

    # A fresh process sweeps again. Its cleanup must respect the sleeping lease,
    # not just our in-process "already swept" set.
    os.utime(root, (past, past))
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import tests.conftest, sys; from pathlib import Path; "
        "from src.ai_services.harness.pi_workspace import PiWorkspace; "
        "ws = PiWorkspace(Path(sys.argv[1]), '000000000000'); ws.prepare(); ws.delete()",
        str(tmp_path),
    )
    assert await child.wait() == 0
    assert root.exists() and not locked.exists()
    assert tell(server).accepted
    await board.wait_settled()
    assert "remembered" in (tmp_path / "trace").read_text()
    await board.aclose()
    assert not root.exists()
