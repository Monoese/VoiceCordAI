"""Question, change and attachment races through the public board."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import discord
import pytest
import pytest_asyncio
from discord.ui.view import ViewStore

from src.ai_services.events import (
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
)
from src.ai_services.harness import PiLaunch, PiSupervisor
from src.bot.tasks import task_cards, task_question
from tests.support.settings import Scenario
from tests.support.commands import Menu
from tests.support.inputs import ALICE, BOB, Server, task_click, task_reply
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def server(monkeypatch):
    server = await Server.open(monkeypatch)
    server.guild.filesize_limit = 100
    try:
        yield server
    finally:
        await server.close()


async def ask(server, job, text="Which file?"):
    count = len(server.room.tasks)
    pending = job.tool(question=text)
    await wait_until(lambda: len(server.room.tasks) > count)
    return pending, server.room.tasks[-1]


def tool(server, name="read_task", key="one", **args):
    call = ToolCall(key, name, json.dumps(dict(number=1, **args)))
    board = server.session.board
    return board.submit_tool(
        call,
        link=server.session.deps.news,
        admission=board.admission,
        fresh_speech=True,
        targets=board.targets(),
    )


@pytest.mark.parametrize("restored", [False, True])
async def test_approval_rechecks_a_non_listener_who_used_say(
    server, monkeypatch, restored
):
    room = server.room
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    await room.click(ALICE)
    assert "Sent" in await room.call.say(BOB, "Take notes")
    await server.calls_a_tool("run_task", text="Notes")
    card = room.tasks[-1]
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    server.session.live.recheck_access()
    if restored:
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE, BOB})
    await task_click(server).press(card, "Run")
    await server.settle()
    board = server.session.board
    if restored:
        (await board.runner.started()).finish()
    else:
        assert not board.runner.jobs
    await board.wait_settled()
    assert ("Access changed" in room.tasks[-1].content) is not restored


async def test_gemini_local_allows_text_but_no_forged_pi_tools(server, monkeypatch):
    from src.ai_services.local_tools import NOT_AVAILABLE

    s = server.session
    monkeypatch.setattr(s.board, "preflight", AsyncMock(return_value=object()))
    await s.set_provider(server.room.ctx, "gemini-live", "local")
    await server.command("task", "Compare")
    job = await s.board.runner.started()
    await server.room.click(ALICE)
    await server.room.talk(ALICE, frames=24)
    call = server.room.vendor.sessions[-1]
    await server.calls_a_tool("read_task", number=1)
    await server.calls_a_tool("tell_task", number=1, text="More")
    await server.calls_a_tool("run_task", text="Another")
    assert call.replies == [NOT_AVAILABLE] * 3 and not job.changes
    assert not call.notes


@pytest.mark.parametrize("skip", [False, True])
async def test_turning_off_still_allows_answers_and_cancel(server, skip):
    board = server.session.board
    await server.task()
    job = await board.runner.started()
    board.use(None)
    pending, question = await ask(server, job)
    if skip:
        await task_click(server).press(question, "Skip")
    else:
        await server.command("tell", "1 Use blue")
    assert await asyncio.wait_for(pending, 1) == (
        task_question.SKIP if skip else "Use blue"
    )
    assert board.cancel(1, server.room.people[ALICE])


@pytest.mark.parametrize(
    "answer", ["/Users/me/notes", "/tmp", "/cancelled", "/ cancel", "/"]
)
async def test_only_registered_commands_win_over_question_replies(server, answer):
    await server.task()
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job)
    for mid, command in enumerate(("/brain cloud", "/cancel 1", "/help"), 800):
        ignored = task_reply(server, question.id, mid)
        ignored.content = command
        await server.event("on_message", ignored)
    await server.settle()
    assert not pending.done() and not question.reply.called
    msg = task_reply(server, question.id)
    msg.content = answer
    await server.event("on_message", msg)
    await server.settle()
    assert pending.done() and await pending == answer


async def test_slash_in_a_change_is_literal_and_always_prefixed_for_pi(server):
    card = await server.task()
    job = await server.session.board.runner.started()
    msg = task_reply(server, card.id)
    msg.content = "/tmp"
    await server.event("on_message", msg)
    await server.settle()
    assert job.changes == ["Change 1 to this task:\n/tmp"]
    assert not job.changes[0].startswith("/")


@pytest.mark.parametrize("change", ["tell", "reply"])
@pytest.mark.parametrize("answer", ["tell", "reply", "modal", "skip"])
async def test_each_public_text_action_reaches_the_open_call_once(
    server, change, answer
):
    room = server.room
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    card = await server.task()
    job = await server.session.board.runner.started()
    if change == "tell":
        await server.command("tell", "1 Use blue")
    else:
        await server.event("on_message", task_reply(server, card.id))
    await wait_until(lambda: job.changes)
    pending, question = await ask(server, job)
    if answer == "tell":
        await server.command("tell", "1 Use blue")
    elif answer == "reply":
        await server.event("on_message", task_reply(server, question.id, 901))
    elif answer == "modal":
        click = task_click(server)
        await click.press(question, "Answer publicly")
        modal = click.response.send_modal.await_args.args[0]
        with patch.object(type(modal.answer), "value", "Use blue"):
            await modal.on_submit(task_click(server, 951))
    else:
        await task_click(server).press(question, "Skip")
    assert await asyncio.wait_for(pending, 1) == (
        task_question.SKIP if answer == "skip" else "Use blue"
    )
    await server.settle()
    expected = [
        'Change for task 1: "Use blue"',
        "Question for task 1 skipped."
        if answer == "skip"
        else 'Answer for task 1: "Use blue"',
    ]
    assert call.notes == ["Background, not a request. " + line for line in expected]
    history = [line.text for line in server.session.conversation_memory.current.lines]
    assert all(history.count(line) == 1 for line in expected)
    assert not call.announcements and not call.messages


@pytest.mark.parametrize("event", ["clear", "replace", "cloud"])
async def test_silent_note_rechecks_the_connection_without_retrying(server, event):
    room, session = server.room, server.session
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    card = await server.task()
    job = await session.board.runner.started()
    ready, release = asyncio.Event(), asyncio.Event()
    send = call.background

    async def blocked(text, *, can_publish):
        ready.set()
        await release.wait()
        await send(text, can_publish=can_publish)

    call.background = blocked
    await server.event("on_message", task_reply(server, card.id))
    await asyncio.wait_for(ready.wait(), 1)
    assert job.changes
    if event == "clear":
        room.call.forget()
    elif event == "replace":
        call.hang_up("disconnect")
    else:
        session.board.use(None)
    release.set()
    await room.let(2)
    await server.settle()
    assert not any(c.notes for c in room.vendor.sessions)
    if event == "cloud":
        assert call.open
        await server.command("tell", "1 Use yellow")
        await server.settle()
        assert not call.notes and len(job.changes) == 1
    else:
        new = room.vendor.sessions[-1]
        assert new is not call
        assert ("Use blue" in str(new.history)) == (event == "replace")


async def test_silent_change_is_bounded_quoted_and_does_not_delay_a_result(server):
    room = server.room
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    await server.task()
    board = server.session.board
    job = await board.runner.started()
    await room.let(5)
    assert board.tell(
        1, 'token=private "data" ' + "山" * 1500, by=room.people[ALICE], source_id=1
    ).accepted
    await wait_until(lambda: call.notes)
    (note,) = call.notes
    assert note.startswith(
        'Background, not a request. Change for task 1: "[redacted] \\"data\\" '
    )
    assert note.endswith('…"') and len(note.encode()) <= 1200
    job.finish()
    await board.wait_settled()
    await room.let(1)
    assert len(call.announcements) == 1 and "Done" in call.announcements[0]


@pytest.mark.parametrize("via", ["command", "button"])
async def test_cancel_reports_one_outcome_not_a_second_silent_note(server, via):
    room = server.room
    await room.click(ALICE)
    card = await server.task()
    await server.session.board.runner.started()
    if via == "command":
        await server.command("cancel", "1")
    else:
        await task_click(server).press(card, "Cancel")
    await server.session.board.wait_settled()
    await room.let(16)
    call = room.vendor.sessions[-1]
    assert not call.notes
    (outcome,) = call.announcements
    assert "Cancelled" in outcome
    assert [m.text for m in server.session.conversation_memory.current.lines].count(
        outcome
    ) == 1


async def test_model_tool_replies_are_not_echoed_as_background(server):
    room = server.room
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    await room.talk(ALICE, frames=40)
    await server.calls_a_tool("run_task", text="Book dinner")
    job = await server.session.board.runner.started()
    await room.talk(ALICE, frames=40)
    await server.calls_a_tool("tell_task", number=1, text="Outside")
    await wait_until(lambda: job.changes)
    answer, _ = await ask(server, job)
    await room.talk(ALICE, frames=40)
    await server.calls_a_tool("tell_task", number=1, text="Four")
    assert await asyncio.wait_for(answer, 1) == "Four"
    await server.settle()
    assert not call.notes and len(call.replies) == 3
    assert (
        server.session.conversation_memory.current.lines[-1].text
        == 'Answer for task 1: "Four"'
    )


@pytest.mark.parametrize("via", ["ask", "files"])
async def test_tools_through_rpc_even_while_a_change_waits_for_its_echo(
    server, via, tmp_path, caplog
):
    trace = tmp_path / "trace"
    command = (
        sys.executable,
        str(Path(__file__).parent / "support/fake_pi.py"),
        "board_" + via,
        str(trace),
    )
    board = server.session.board
    board.runner = runner = PiSupervisor(
        PiLaunch(command, tmp_path, {}, "vendor/model", 8)
    )
    uploads = []
    five_uploads = asyncio.Event()
    post = server.room.post

    async def upload(content, **kwargs):
        if file := kwargs.get("file"):
            uploads.append((content, file.filename, file.fp.read()))
            if len(uploads) == 5:
                five_uploads.set()
            await five_uploads.wait()
            return
        return await post(content, **kwargs)

    async def publish(*args, **kwargs):
        card = await post(*args, **kwargs)
        card.reply.side_effect = upload
        return card

    server.room.text.send.side_effect = publish
    assert board.submit("rpc", "Count the files\n*literally*", fresh_speech=True)[0]
    await wait_until(lambda: server.room.tasks)

    if via == "ask":
        assert board.tell(
            1, "MARKER ", by=server.room.people[ALICE], source_id=1
        ).accepted
        await wait_until(lambda: len(server.room.tasks) == 3)
        assert "Open question: Which file?" in tool(server).text
        assert board.tell(1, "Notes", by=server.room.people[BOB], source_id=2).accepted
    await asyncio.wait_for(board.wait_settled(), 5)
    assert not runner.jobs and "好了" in server.room.tasks[-1].content
    assert trace.read_text().count("extension_ui_response") == (
        1 if via == "ask" else 6
    )
    if via == "ask":
        _, change, question, answer, _ = server.room.tasks
        assert "Pi read this" in change.content
        assert "Notes" in answer.content and "Bob" in answer.content
        assert not question.view and "closed" in question.content
        assert trace.read_text().count("steer") == 1
    else:
        assert sorted(uploads) == [
            ("**Pi · Task 1 · File**\nHere [redacted]", f"notes-{n}", b"actual file")
            for n in range(5)
        ]
    assert "MARKER" not in caplog.text and "Which file" not in caplog.text


@pytest.mark.parametrize("via", ["card", "tell", "voice", "note"])
async def test_only_a_posted_question_routes_an_unbound_answer(server, via):
    card = await server.task()
    job = await server.session.board.runner.started()
    posting = asyncio.Event()
    release = asyncio.Event()

    async def held(*args, **kwargs):
        if "view" in kwargs:
            posting.set()
            await release.wait()
        return await server.room.post(*args, **kwargs)

    card.reply.side_effect = held
    request = job.tool(question="What color?")
    await posting.wait()
    assert "pending" in await job.tool(question="Another?")
    assert "What color" not in tool(server).text
    await server.command("tell", "1 First")
    await wait_until(lambda: job.changes)
    change = server.room.tasks[1]
    release.set()
    await wait_until(lambda: len(server.room.tasks) == 3)
    assert "Open question: What color?" in tool(server).text
    if via == "voice":
        decision = tool(server, "tell_task", text="Use blue")
        assert decision.accepted and decision.spends_speech
    elif via == "tell":
        await server.command("tell", "1 Use blue")
    else:
        target = card if via == "card" else change
        await server.event("on_message", task_reply(server, target.id))
    assert await asyncio.wait_for(request, 1) == "Use blue"
    assert "What color" not in tool(server).text
    assert job.changes == ["Change 1 to this task:\nFirst"]


@pytest.mark.parametrize("change", ["answered", "closed", "replaced", "opened", "none"])
async def test_voice_target_is_bound_at_delegation(server, change):
    await server.task()
    job = await server.session.board.runner.started()
    room = server.room
    if change != "opened":
        pending, question = await ask(server, job, "Which color?")
        click = task_click(server)
        await click.press(question, "Answer publicly")
        modal = click.response.send_modal.await_args.args[0]

    await room.click(BOB)
    await room.talk(BOB, frames=40)
    call = room.vendor.sessions[-1]
    epoch = call.window_epoch, call.socket_epoch
    call.events(DelegationStartedEvent(*epoch, "d", "d", "responses", 0))
    if change == "closed":
        question.view.close()
        assert await pending == task_question.SKIP
    if change in ("answered", "replaced"):
        with patch.object(type(modal.answer), "value", "red"):
            await modal.on_submit(task_click(server, 951))
        assert await pending == "red"
    if change in ("replaced", "opened"):
        pending, question = await ask(server, job, "How many?")

    tell = ToolCall("voice", "tell_task", '{"number":1,"text":"blue"}')
    call.events(ToolBatchRequestedEvent(*epoch, "batch", "d", "d", (tell,)))
    call.answered("d")
    await server.settle()
    assert not job.changes
    if change == "none":
        assert "Answer queued" in call.replies[-1] and await pending == "blue"
    else:
        assert "ask the person" in call.replies[-1]
        assert not any("blue" in post.content for post in room.tasks)
        if change in ("opened", "replaced"):
            assert not pending.done() and not question.reply.called


@pytest.mark.parametrize("rejected", [False, True])
async def test_private_task_request_needs_a_public_card_before_voice(
    server, monkeypatch, rejected
):
    session, room = server.session, server.room
    assert session.board.runner
    await room.click(BOB)
    await room.leave_voice(ALICE)
    if rejected:
        monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    else:
        room.text.send.side_effect = PermissionError
    await Menu(room.people[ALICE]).invoke(
        server.bot, server.guild, "task", request="Review April figures"
    )
    if rejected:
        await wait_until(lambda: room.tasks)
        await task_click(server).press(room.tasks[0], "Reject")
    await session.board.wait_settled()
    talk = session.conversation_memory.current
    assert not session.board.runner.jobs and not session.board.records
    await room.let(6)
    expected = (
        'Result of task 1 ("Review April figures"): Rejected. The owner declined.'
        if rejected
        else "Task 1 did not start."
    )
    assert room.vendor.sessions[-1].announcements == [expected]
    assert not room.vendor.sessions[-1].notes
    assert [line.text for line in talk.lines] == [expected]


@pytest.mark.parametrize("first", ["answer", "skip"])
async def test_only_one_claim_and_stale_targets_never_retarget(server, first):
    await server.task()
    job = await server.session.board.runner.started()
    board = server.session.board
    pending, question = await ask(server, job)
    click = task_click(server)
    await click.press(question, "Answer publicly")
    modal = click.response.send_modal.await_args.args[0]
    skip = task_click(server, 51)
    who = server.room.people[BOB]
    if first == "skip":
        await skip.press(question, "Skip")
        assert "already answering" in board.tell(1, "Wrong", by=who, source_id=12).text
    else:
        assert board.tell(1, "First", by=who, source_id=12).accepted
        await skip.press(question, "Skip")
        assert "already answering" in skip.answer
    assert await pending == ("First" if first == "answer" else task_question.SKIP)
    assert question.reply.await_count == 1
    again, current = await ask(server, job, "Second?")
    stale = task_click(server, 52)
    with patch.object(type(modal.answer), "value", "Stale"):
        await modal.on_submit(stale)
    assert stale.answer == "That question is closed."
    reply = task_reply(server, question.id)
    await server.event("on_message", reply)
    assert reply.reply.await_args.args[0] == stale.answer
    assert not job.changes and not current.reply.called and not again.done()
    assert not board.tell(1, "Duplicate", by=who, source_id=12).accepted
    assert board.tell(1, "Second", by=who, source_id=13).accepted
    assert await again == "Second"
    job.finish()
    await board.wait_settled()
    late = task_reply(server, current.id, 1001)
    await server.event("on_message", late)
    assert late.reply.await_args.args[0] == stale.answer
    assert not job.changes


@pytest.mark.parametrize("when", ["answer", "skip", "settled", "failed"])
async def test_question_still_needed_at_the_voice_write(server, when):
    room = server.room
    await room.click(ALICE)
    await room.talk(frames=40)
    await room.let(6)
    await server.task()
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job)
    voice = room.vendor.sessions[-1]
    voice.may_announce.clear()
    await room.let(1)
    assert question.view.item.claimed and not voice.announcements
    release = asyncio.Event()

    async def delayed(*args, **kwargs):
        await release.wait()
        if when == "failed":
            question.reply.side_effect = room.post
            raise TimeoutError
        return await room.post(*args, **kwargs)

    question.reply.side_effect = delayed
    if when == "settled":
        voice.may_announce.set()
        job.finish()  # Vendor wakes before the dialog's cancellation handler.
    else:
        if when in ("skip", "failed"):
            click = task_click(server)
            await click.press(question, "Skip")
            assert "queued" in click.answer
        else:
            await server.event("on_message", task_reply(server, question.id))
        await room.settle()
        assert question.reply.called and not pending.done()
        if when == "failed":
            release.set()
            await room.settle()
            assert question.view.open and not question.view.note
            assert (
                room.tasks[-1].content
                == "The answer did not reach Pi. The question is still open."
            )
        voice.may_announce.set()
    await room.settle()
    release.set()
    if when in ("answer", "skip"):
        assert await pending == ("Use blue" if when == "answer" else task_question.SKIP)
    await room.let(5)
    assert not any("Which file?" in line for line in voice.announcements)


@pytest.mark.parametrize("fails", [False, True])
async def test_visible_buttons_answer_closed_until_the_edit_finishes(server, fails):
    await server.task()
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job)
    view = question.view
    store = ViewStore(None)
    store.add_view(view, question.id)
    question.flags = discord.MessageFlags()
    question.components = [
        discord.components.ActionRow(row) for row in view.to_components()
    ]
    release = asyncio.Event()

    async def delayed(**kwargs):
        await release.wait()
        if fails:
            raise TimeoutError

    question.edit.side_effect = delayed
    try:
        for n, button in enumerate((view.answer, view.skip)):
            click = task_click(server, 900 + n)
            click.message, click.data, click.client = question, {}, server.bot
            store.dispatch_view(2, button.custom_id, click)
            await server.settle()
            if n == 0:
                assert click.response.send_modal.called
                assert tool(server, "tell_task", text="blue").accepted
                assert await pending == "blue"
                await wait_until(lambda: question.edit.called)
            else:
                assert click.answer == "That question is closed."
    finally:
        release.set()
    await wait_until(view.is_finished)


@pytest.mark.parametrize("case", ["unposted", "answer", "skip"])
async def test_repeat_only_withholds_the_result_after_an_answer(server, case):
    card = await server.task()
    board = server.session.board
    job = await board.runner.started()
    if case == "unposted":
        card.reply.side_effect = OSError
        assert "Could not post" in await job.tool(question="Which?")
    else:
        pending, question = await ask(server, job)
        if case == "skip":
            await task_click(server).press(question, "Skip")
        else:
            assert tool(server, "tell_task", text="blue").accepted
        await pending
    job.finish()
    await board.wait_settled()
    _, line = board.submit("repeat", job.request.text, fresh_speech=True)
    assert ("Done" in line) is (case == "unposted")


@pytest.mark.parametrize("failure", ["post", "changed", "access", "clear", "before"])
async def test_unverified_or_revoked_answer_reopens_the_same_question(
    server, failure, monkeypatch, caplog
):
    await server.room.click(BOB)
    await server.task()
    job = await server.session.board.runner.started()
    board = server.session.board
    pending, question = await ask(server, job)
    release = asyncio.Event()

    async def blocked(*args, **kwargs):
        await release.wait()
        question.reply.side_effect = server.room.post
        if failure == "post":
            raise OSError("MARKER")
        msg = await server.room.post(*args, **kwargs)
        if failure == "changed":
            msg.content += "!"
        return msg

    question.reply.side_effect = blocked
    if failure == "clear":
        assert tool(server, "tell_task", text="MARKER").accepted
    else:
        assert board.tell(1, "MARKER", by=server.room.people[BOB], source_id=3).accepted
    if failure == "before":
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    await wait_until(lambda: question.reply.called)
    assert not pending.done()
    if failure == "clear":
        await server.command("clear")
    elif failure == "access":
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    release.set()
    await server.settle()
    if failure == "clear":
        assert await pending == "MARKER" and question.view is None
        assert "MARKER" not in caplog.text and not job.changes
        assert "MARKER" in server.session.conversation_memory.current.lines[-1].text
        return
    assert not pending.done() and question.view.open
    assert not any(call.notes for call in server.room.vendor.sessions)
    assert (
        server.room.tasks[-1].content
        == "The answer did not reach Pi. The question is still open."
    )
    if failure == "before":
        assert question.reply.await_count == 1
    assert board.tell(1, "Green", by=server.room.people[ALICE], source_id=4).accepted
    assert await pending == "Green"
    assert "MARKER" not in caplog.text and not job.changes


@pytest.mark.parametrize("why", ["cancel", "close", "settle", "deadline"])
@pytest.mark.parametrize("stage", ["question", "answer"])
async def test_a_late_discord_post_cannot_revive_a_question(
    server, monkeypatch, stage, why
):
    if why == "deadline":
        monkeypatch.setattr(task_question, "WAIT_S", 0.08)
    card = await server.task()
    job = await server.session.board.runner.started()
    board = server.session.board
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()  # Already on the wire.
        return await server.room.post(*args, **kwargs)

    if stage == "question":
        card.reply.side_effect = delayed
        pending = job.tool(question="Late?")
    else:
        pending, question = await ask(server, job)
        question.reply.side_effect = delayed
        assert tool(server, "tell_task", text="Too late").accepted
    await asyncio.wait_for(entered.wait(), 1)
    if why == "deadline":
        await asyncio.sleep(0.1)
    elif why == "cancel":
        assert board.cancel(1, server.room.people[ALICE])
    elif why == "close":
        board.close_sync()
    else:
        job.finish()
    await server.settle()
    release.set()
    await server.settle()
    if not pending.cancelled():
        assert await asyncio.wait_for(pending, 1) != "Too late"
    job.finish()
    await asyncio.wait_for(board.wait_settled(), 2)
    assert not server.room.tasks[1].view
    assert not job.changes and card.view.children[0].label == "View result"
    assert "closed" in server.room.tasks[1].content
    if why in {"settle", "deadline"}:
        assert "Done" in server.room.tasks[-1].content
    if stage == "answer":
        assert (
            server.room.tasks[-2].content
            == "The answer did not reach Pi. The question is closed."
        )
    else:
        assert not any(
            "asks:" in m.text for m in server.session.conversation_memory.current.lines
        )


@pytest.mark.parametrize(
    "options",
    [
        None,
        [],
        ["Only"],
        ["a"] * 5,
        ["X", "x "],
        ["Other…", "blue"],
        ["skip", "ok"],
        ["one", "🐈" * 41],
        ["x", "y\n"],
        ["x", "\u202e"],
        ["x", 1],
        ["x", "\u200b"],
        ["x", "\u0958" * 41],
        ["x", "  "],
        ["y", "x\u2028z"],
    ],
)
async def test_malformed_options_never_reach_the_board(options):
    from src.ai_services.local_tools import parse_pi_input

    with pytest.raises(ValueError):
        parse_pi_input(
            dict(
                title="voicecordai:discord_ask",
                placeholder=json.dumps(dict(question="Which?", options=options)),
            )
        )


@pytest.mark.parametrize("bad", ["sk-" + "b" * 30, "token=PRIVATE", "@everyone```"])
async def test_options_never_send_or_show_credentials(server, bad):
    await server.task()
    job = await server.session.board.runner.started()
    pending = job.tool(question="Which?", options=["ok", bad])
    await server.settle()
    assert pending.done() and "option" in (await pending).lower()
    assert len(server.room.tasks) == 1


@pytest.mark.parametrize("winner", ["option", "voice", "text"])
async def test_options_share_one_claim_even_at_close(server, winner):
    await server.task()
    job = await server.session.board.runner.started()
    options = ["**One** @everyone", "🐈" * 40, "B", "C"]
    pending = job.tool(question="Pick", options=options)
    board = server.session.board
    await wait_until(lambda: board.targets()[1].question)
    msg = server.room.tasks[-1]
    assert (
        "\\*" in msg.content
        and "@everyone" not in msg.content
        and options[1] in msg.content
    )
    assert options[0] in tool(server).text
    assert [b.label for b in msg.view.children] == [
        "1",
        "2",
        "3",
        "4",
        "Other…",
        "Skip",
    ]
    assert len(msg.view.to_components()) == 2
    modal = task_click(server)
    await modal.press(msg, "Other…")
    assert modal.response.send_modal.called
    key = msg.view.children[0].custom_id
    click = task_click(server, uid=BOB)
    click.message = msg

    def voice():
        return tool(server, "tell_task", key="answer", text="voice").accepted

    def text():
        return board.tell(
            1, "text", by=server.room.people[ALICE], source_id=930
        ).accepted

    if winner == "voice":
        assert voice()
    elif winner == "text":
        assert text()
    await board.dispatch_button(key, click)
    assert ("queued" in click.answer) == (winner == "option")
    if winner != "text":
        assert not text()
    if winner != "voice":
        assert not voice()
    assert await pending == (options[0] if winner == "option" else winner)
    late = task_click(server, 951)
    late.message = msg
    await board.dispatch_button(key, late)
    assert "closed" in late.answer and not job.changes


async def test_options_deadline_and_stale_buttons(server):
    assert task_question.WAIT_S == 1800
    await server.task()
    job = await server.session.board.runner.started()
    pending = job.tool(
        question="🐈" * 1450, options=["界" * 79 + str(i) for i in range(4)]
    )
    board = server.session.board
    await wait_until(lambda: board.targets()[1].question)
    msg = server.room.tasks[-1]
    assert (
        "界" * 79 + "3" in msg.content and len(msg.content.encode("utf-16-le")) <= 4000
    )
    button = msg.view.children[0]
    wrong = task_click(server, 951)
    wrong.message = server.room.tasks[0]
    await board.dispatch_button(button.custom_id, wrong)
    assert "closed" in wrong.answer and not pending.done()
    msg.view.close()
    late = task_click(server, 952)
    await late.press(msg, "1")
    assert "closed" in late.answer and await pending == task_question.SKIP


@pytest.mark.parametrize("why", ["answer", "deadline", "cancel", "shutdown", "post"])
async def test_public_question_pauses_only_the_remaining_rpc_budget(
    server, tmp_path, why, monkeypatch
):
    from dataclasses import replace
    from tests.support.fake_runner import runner

    trace = tmp_path / "trace"
    board = server.session.board
    board.runner = rpc = runner(tmp_path, "board_pause")
    rpc.launch = replace(rpc.launch, timeout_s=0.75)
    if why == "deadline":
        monkeypatch.setattr(task_question, "WAIT_S", 0.12)
    posted = asyncio.Event()
    release = asyncio.Event()
    post = task_question.Question.post

    async def slow(self, notify):
        posted.set()
        if why == "post":
            await release.wait()
        if why == "answer":
            await asyncio.sleep(0.35)
        return await post(self, notify)

    monkeypatch.setattr(task_question.Question, "post", slow)
    assert board.submit("rpc", "Count the files\n*literally*", fresh_speech=True)[0]
    try:
        await asyncio.wait_for(posted.wait(), 2)
        if why != "post":
            await wait_until(lambda: board.targets()[1].question)
            msg = server.room.tasks[-1]
            if why == "answer":
                await asyncio.sleep(0.85)
                assert board.jobs() and msg.view
                await task_click(server).press(msg, "2")
            elif why == "deadline":

                async def blocked(*args, **kwargs):
                    if "Late" in args[0]:
                        await release.wait()
                    return await server.room.post(*args, **kwargs)

                msg.reply.side_effect = blocked
                assert tool(server, "tell_task", text="Late").accepted
            elif why == "cancel":
                assert board.cancel(1, server.room.people[ALICE])
            else:
                board.close_sync()
        if why == "answer":
            (process,) = rpc.jobs
            await wait_until(lambda: process.ended, limit_s=0.62)
        await asyncio.wait_for(board.wait_settled(), 2)
        if why in ("answer", "deadline", "post"):
            assert "timed out" in server.room.tasks[-1].content
            log = trace.read_text()
            if why == "post":
                assert "answered:" not in log
            else:
                assert (
                    "answered:" + ("B" if why == "answer" else task_question.SKIP)
                    in log
                )
        assert not rpc.jobs
    finally:
        release.set()


async def test_deadline_skips_without_an_answer_and_frees_the_slot(server, monkeypatch):
    monkeypatch.setattr(task_question, "WAIT_S", 0.15)
    await server.task()
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job)
    assert await asyncio.wait_for(pending, 1) == task_question.SKIP
    await wait_until(lambda: not question.view)
    again, current = await ask(server, job)
    await task_click(server).press(current, "Skip")
    assert await again == task_question.SKIP and not job.changes


async def test_every_answer_needs_owner_access_and_visible_text(server, monkeypatch):
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    card = await server.task()
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "off")
    await task_click(server).press(card, "Run")
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job)
    assert "Bot owner" in question.content
    denied = task_click(server, uid=BOB)
    await denied.press(question, "Answer publicly")
    assert denied.answer == "Not allowed." and not denied.response.send_modal.called
    visitor = task_click(server, uid=BOB)
    await visitor.press(question, "Skip")
    assert "owner" in visitor.answer
    board = server.session.board
    assert not tool(server, "tell_task", text="Answer").accepted
    assert not board.tell(1, "No", by=visitor.user, source_id=1).accepted
    assert not board.tell(
        1, "sk-" + "x" * 24, by=server.room.people[ALICE], source_id=2
    ).accepted
    assert not pending.done() and not question.reply.called
    await task_click(server, 3).press(question, "Skip")
    assert await pending == task_question.SKIP


async def test_clipped_code_question_keeps_the_public_deadline_outside_the_fence(
    server,
):
    await server.task()
    job = await server.session.board.runner.started()
    pending, question = await ask(server, job, "```\n" + "😀" * 1400 + "\n```")
    text = question.content
    assert len(text.encode("utf-16-le")) <= 4000
    assert text.count("```") == 2 and "\n```\nAnyone with access:" in text
    await task_click(server, 3).press(question, "Skip")
    assert await pending == task_question.SKIP
    await wait_until(lambda: not question.view)
    assert question.content.endswith("\n```") and question.content.count("```") == 2


async def test_question_limit_is_independent_of_changes_and_scrubs_before_display(
    server,
):
    await server.task()
    job = await server.session.board.runner.started()
    board = server.session.board
    for n in range(10):
        assert board.tell(1, "Go", by=server.room.people[ALICE], source_id=n).accepted
    await wait_until(lambda: len(job.changes) == 10)
    for n in range(5):
        pending, question = await ask(server, job, "token=MARKER " + "😀" * 1400)
        assert "[redacted]" in question.content and "MARKER" not in question.content
        assert len(question.content.encode("utf-16-le")) <= 4000
        before = question.content.splitlines()
        assert "Anyone with access" in before[-1] and "<t:" in before[-1]
        assert (
            len(server.session.conversation_memory.current.lines[-1].text.encode())
            <= 1200
        )
        assert board.tell(
            1, "Yes", by=server.room.people[ALICE], source_id=10 + n
        ).accepted
        assert await pending == "Yes"
        await wait_until(lambda q=question: not q.view)
        assert "closed" in question.content and "<t:" not in question.content
        assert before[1] in question.content
    assert "limit" in await job.tool(question="Sixth?")
    assert len(job.changes) == 10


@pytest.mark.parametrize("case", ["forbidden", "unknown", "cancel", "ok"])
async def test_file_checks_before_upload_and_never_retries(server, case, caplog):
    card = await server.task()
    job = await server.session.board.runner.started()

    async def read(name, limit):
        assert name == "file" and limit == 100
        if case == "cancel":
            server.session.board.close_sync()
        return b"contents"

    job.read_file = read
    if case == "forbidden":
        card.reply.side_effect = discord.Forbidden(
            SimpleNamespace(status=403, reason="Forbidden"), "MARKER"
        )
    elif case == "unknown":
        card.reply.side_effect = TimeoutError("MARKER")
    else:
        card.reply.side_effect = None
    for _ in range(5):
        reply = job.tool("discord_send_file", name="file")
        if case == "cancel":
            await asyncio.gather(reply, return_exceptions=True)
            assert not card.reply.called
            return
        assert (
            await reply
            == {
                "forbidden": "I may not attach files here.",
                "unknown": "Unknown whether it was sent.",
                "ok": "Sent.",
            }[case]
        )
    assert "limit" in await job.tool("discord_send_file", name="file")
    assert card.reply.await_count == 5 and "MARKER" not in caplog.text


async def test_question_then_stopping_take_priority_over_tool_progress(
    server, monkeypatch
):
    monkeypatch.setattr(task_cards, "EDIT_INTERVAL_S", 0.01)
    card = await server.task()
    job = await server.session.board.runner.started()
    _, question = await ask(server, job)
    job.on_progress("Reading files")
    await wait_until(lambda: "Waiting for an answer" in card.content)
    job.close_allowed.clear()
    try:
        assert server.session.board.cancel(1, server.room.people[ALICE])
        job.on_progress("Changing files")
        await wait_until(lambda: "Stopping" in card.content)
        assert "Reply to" not in card.content and card.view is None
    finally:
        job.close_allowed.set()
    await server.session.board.wait_settled()
    assert "Cancelled" in card.content and not question.view


async def test_progress_is_coalesced_and_drained_before_the_result(server, monkeypatch):
    monkeypatch.setattr(task_cards, "EDIT_INTERVAL_S", 0.08)
    card = await server.task()
    job = await server.session.board.runner.started()
    await wait_until(lambda: card.edit.called)
    release = asyncio.Event()
    edit = card.edit.side_effect

    async def blocked(**kwargs):
        if kwargs.get("view") is not None:
            await release.wait()
        await edit(**kwargs)

    card.edit.side_effect = blocked
    for line in ["Reading files", "Using a tool", "Changing files"]:
        job.on_progress(line)
    await asyncio.sleep(0)
    assert card.edit.await_count == 1
    await wait_until(lambda: card.edit.await_count == 2)
    assert "Changing files" in card.edit.await_args.kwargs["content"]
    job.on_progress("Reading files")
    job.finish()
    await server.settle()
    assert card.edit.await_count == 2
    release.set()
    await server.session.board.wait_settled()
    assert card.edit.await_count == 3 and "Done" in server.room.tasks[-1].content
    assert card.view.children[0].url == server.room.tasks[-1].jump_url
