"""One task, one control card and (where possible) one thread."""

import asyncio
from types import SimpleNamespace

import discord
import pytest
import pytest_asyncio

from tests.support.settings import Scenario
from tests.support.commands import Menu, text_command
from tests.support.inputs import ALICE, BOB, Server, task_click
from tests.support.sessions import wait_until
from tests.support.task_threads import message, threads

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def s(monkeypatch):
    server = await Server.open(monkeypatch)
    server.board = server.session.board
    server.threads = threads(server.room)
    try:
        yield server
    finally:
        await server.close()


async def start(s, text="Budget"):
    await s.command("task", text)
    job = await s.board.runner.started()
    card = s.room.tasks[0]
    assert card.id in s.threads
    return job, card, s.threads[card.id]


async def send(s, thread, text, mid=900, target=None):
    msg = message(s.room, thread, text, mid, target)
    await s.event("on_message", msg)
    return msg


async def finish(s, job):
    job.finish()
    await s.board.wait_settled()
    s.room.clock.advance(4)


@pytest.mark.parametrize("during", ["first", "lost_stream", "second"])
async def test_end_while_waiting_is_late(s, during):
    s.room.thread_factory = None
    card = await s.task()
    job = await s.board.runner.started()
    if during != "second":
        await s.event("on_disconnect")
    else:

        async def post(*a, **kw):
            msg = await s.room.post(*a, **kw)
            await s.event("on_disconnect")
            return msg

        card.reply.side_effect = post
    await s.command("tell", "1 Blue")
    await s.settle()
    if during == "first":
        job.finish()
    else:
        job.streaming = False
        if during == "lost_stream":
            s.guild.get_member = lambda _: None
            s.board.use(None)
        await s.event("on_resumed")
    await wait_until(
        lambda: len(s.room.tasks) > 1 and "Too late" in s.room.tasks[1].content
    )
    assert not job.changes


async def test_legacy_mention_and_server_question_time(s):
    job, _, t = await start(s)
    await send(s, t, "<@!99> Green")
    await wait_until(lambda: job.changes)
    assert job.changes == ["Change 1 to this task:\nGreen"]
    pending = job.tool(question="Which?")
    await wait_until(lambda: s.board.targets()[1].question)
    answer = message(s.room, t, "Two", 901, t.posts[-1].id)
    answer.created_at = t.posts[-1].created_at
    await s.event("on_message", answer)
    assert await asyncio.wait_for(pending, 1) == "Two"


async def test_original_input_and_same_card_across_rounds(s):
    job, card, t = await start(s, "Budget @everyone <@77> <@&88>\n" + "a" * 110)
    options = card.create_thread.await_args.kwargs
    assert options["auto_archive_duration"] == 4320 and len(options["name"]) <= 100
    assert "Budget" in options["name"] and "a" * 100 not in options["name"]
    assert t.posts[0].content.startswith("Mention me or use the buttons")
    for i, text in enumerate(
        ["hi", "<@99>blue", "OK <@99>", "<@98> <@99> yes", "/help"]
    ):
        await send(s, t, text, 700 + i)
    # Outside the thread a leading mention starts a separate task (test_message_inputs).
    await send(s, s.room.text, "Blue <@99>", 709)
    await send(s, t, "<@99> Blue", 710, 999999)
    await s.settle()
    assert not job.changes
    n = len(t.posts)
    msg = await send(s, t, "<@99> Use blue")
    msg.content = "Edited"
    await s.event("on_message", msg)
    await wait_until(lambda: job.changes)
    assert job.changes == ["Change 1 to this task:\nUse blue"] and len(t.posts) == n
    assert "✅" in str(msg.add_reaction.await_args_list)
    pending = job.tool(question="How many?")
    await wait_until(lambda: s.board.targets()[1].question)
    q = t.posts[-1]
    assert q.id == s.board.targets()[1].question
    answer = await send(s, t, "Two", 901, q.id)
    assert await asyncio.wait_for(pending, 1) == "Two"
    await s.settle()
    assert "✅" not in str(answer.add_reaction.await_args_list)
    assert "sent" in str(answer.reply.await_args).lower()
    stale = message(s.room, t, "<@99> delayed", 950)
    await finish(s, job)
    assert "Done" in card.content and "Done" in t.posts[-1].content
    await s.event("on_message", stale)
    await send(s, t, "Thanks!", 951)
    await send(s, t, "<@99> More", 952, t.posts[-1].id)
    await send(s, t, "<@99> More", 953, q.id)
    await send(s, t, "More", 954, card.id)
    assert not s.board.jobs()
    await send(s, t, "<@99> More", 955)
    second = await s.board.runner.started()
    assert (
        second.request.workspace is job.request.workspace
        and second.request.text == "More"
    )
    assert s.board.jobs()[0].card == card.jump_url and "More" in card.content
    assert any("Budget" in p.content for p in t.posts)
    await finish(s, second)
    assert len(s.threads) == 1 and s.room.text.send.await_count == 2
    assert all(
        not c.kwargs["allowed_mentions"].everyone
        and not c.kwargs["allowed_mentions"].roles
        for c in t.send.await_args_list
    )


@pytest.mark.parametrize(
    "case",
    ["create", "missing", "forbidden", "timeout", "archived", "unarchive_failed"],
)
async def test_definite_failure_falls_back_unknown_does_not_resend(s, case):
    if case == "create":
        threads(s.room, fail=True)
        await s.command("task", "Test")
        job = await s.board.runner.started()
        card = s.room.tasks[0]
    else:
        job, card, t = await start(s)
        t.send.reset_mock()
        if case == "missing":
            s.threads.clear()
        elif case == "forbidden":
            t.send.side_effect = discord.Forbidden(
                SimpleNamespace(status=403, reason=""), "no"
            )
        elif case == "timeout":
            t.send.side_effect = TimeoutError
        else:
            t.archived = True
            if case == "unarchive_failed":
                t.edit.side_effect = PermissionError
    await finish(s, job)
    if case == "archived":
        t.edit.assert_awaited_once_with(archived=False)
        assert "Done" in t.posts[-1].content
    elif case == "timeout":
        assert t.send.await_count == 1 and "Done" in card.content
        assert not card.edit.await_args.kwargs["allowed_mentions"].users
    else:
        assert "Done" in card.reply.await_args.args[0]
    assert card.reply.await_count == int(case not in ("archived", "timeout"))


@pytest.mark.parametrize("source", ["owner", "typed", "voice"])
async def test_mentions_and_current_question_only(s, monkeypatch, source):
    if source == "owner":
        monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    if source == "voice":
        assert s.board.submit("z", "Work", fresh_speech=True)[0]
    else:
        await text_command(s.bot, s.guild, s.room.people[BOB], "task", "Work")
    await wait_until(lambda: s.room.tasks)
    card = s.room.tasks[0]
    if source == "owner":
        await task_click(s).press(card, "Run")
    job = await s.board.runner.started()
    assert s.threads
    t = s.threads[card.id]
    before = message(s.room, t, "<@99> late", 899)
    pending = job.tool(question="Ask @everyone <@&88> <@77>")
    await wait_until(lambda: s.board.targets()[1].question)
    q = t.posts[-1]
    mentions = t.send.await_args.kwargs["allowed_mentions"]
    assert not mentions.everyone and not mentions.roles and not mentions.replied_user
    assert [u.id for u in mentions.users or []] == (
        {"voice": [], "typed": [BOB], "owner": [ALICE]}[source]
    )
    await s.event("on_message", before)
    await s.settle()
    assert not pending.done()
    await send(s, t, "<@99> Right", 900)
    assert await asyncio.wait_for(pending, 1) == "Right"
    next_q = job.tool(question="Again?")
    await wait_until(lambda: s.board.targets()[1].question)
    stale = await send(s, t, "<@99> old", 901, q.id)
    assert stale.reply.called and not next_q.done()
    await send(s, t, "<@99> New", 902)
    assert await asyncio.wait_for(next_q, 1) == "New"


async def test_evicted_message_and_stale_targets_never_wake_or_change(s, monkeypatch):
    from src.bot.tasks import task_route

    monkeypatch.setattr(task_route, "RECENT_IDS", 2)
    job, card, t = await start(s)
    msg = await send(s, t, "<@99> Yes", 710)
    await send(s, t, "<@99> B", 711)
    await send(s, t, "<@99> C", 712)
    await wait_until(lambda: len(job.changes) == 3)
    await s.event("on_message", msg)
    await s.settle()
    assert len(job.changes) == 3
    q = job.tool(question="Who?")
    await wait_until(lambda: s.board.targets()[1].question)
    old = t.posts[-1]
    delayed = message(s.room, t, "<@99> late", 720, card.id)
    await send(s, t, "Alice", 713, old.id)
    assert await asyncio.wait_for(q, 1) == "Alice"
    await s.event("on_message", delayed)
    for i in range(2):
        q = job.tool(question="Next?")
        await wait_until(lambda: s.board.targets()[1].question)
        await send(s, t, "Yes", 714 + i, t.posts[-1].id)
        assert await asyncio.wait_for(q, 1) == "Yes"
    await send(s, t, "<@99> old", 716, old.id)
    await finish(s, job)
    await s.event("on_message", msg)
    await send(s, t, "<@99> old", 717, old.id)
    assert len(job.changes) == 3 and not s.board.jobs()


async def test_follow_up_verifies_request_before_new_approval_and_rejects_old_buttons(
    s, monkeypatch
):
    job, card, t = await start(s)
    await finish(s, job)
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    send_post = t.send.side_effect

    async def changed(content, **kw):
        post = await send_post(content, **kw)
        if "Follow-up" in content:
            post.content = "different request"
        return post

    t.send.side_effect = changed
    await send(s, t, "<@99> Retry", 920)
    await s.board.wait_settled()
    assert s.board.sleeping() == (1,) and len(s.board.runner.jobs) == 1
    assert all(b.label != "Run" for b in card.view.children)
    s.room.clock.advance(4)
    t.send.side_effect = send_post
    await send(s, t, "<@99> Retry", 921)
    await wait_until(lambda: "Needs approval" in card.content)
    old = card.view.run
    assert "Retry" in card.content and "Retry" in t.posts[-1].content
    await task_click(s).press(card, "Reject")
    await s.board.wait_settled()
    s.room.clock.advance(4)
    await send(s, t, "<@99> Retry", 922)
    await wait_until(lambda: "Needs approval" in card.content)
    assert card.view.run.custom_id != old.custom_id
    click = task_click(s)
    click.message = card
    await old.callback(click)
    assert "Approved" not in click.answer
    wrong = task_click(s)
    wrong.message = t.posts[-1]
    await card.view.run.callback(wrong)
    assert "Approved" not in wrong.answer and len(s.board.runner.jobs) == 1
    await task_click(s).press(card, "Run")
    assert (await s.board.runner.started()).request.text == "Retry"


async def test_missing_cache_file_delivery_and_reaction_failure_never_retry_pi(s):
    job, card, t = await start(s)
    s.guild.get_thread = lambda _: None

    async def read_file(*args):
        return b"ok"

    job.read_file = read_file
    s.guild.filesize_limit = 200
    assert await job.tool("discord_send_file", name="ok.txt") == "Sent."
    assert "File" in t.posts[-1].content and s.guild.fetch_channel.called
    msg = message(s.room, t, "<@99> Blue", 1100)
    msg.add_reaction.side_effect = PermissionError
    await s.event("on_message", msg)
    await wait_until(lambda: job.changes)
    await s.event("on_message", msg)
    await s.settle()
    assert len(job.changes) == 1 and not card.reply.called
    assert any("Budget" in p.content for p in t.posts)


@pytest.mark.parametrize("delivery", ["unknown", "late", "read"])
async def test_thread_receipt_means_confirmed_change_only(s, delivery):
    job, card, t = await start(s)
    job.delivery.return_value = delivery
    msg = await send(s, t, "<@99> Green")
    await wait_until(lambda: len(msg.add_reaction.await_args_list) == 2)
    assert msg.add_reaction.await_args.args[0] == ("✅" if delivery == "read" else "⚠️")
    assert bool(msg.reply.called) == (delivery != "read")
    t.send.side_effect = discord.Forbidden(
        SimpleNamespace(status=403, reason=""), "missing"
    )
    pending = job.tool(question="More?")
    await wait_until(lambda: s.board.targets()[1].question)
    assert card.reply.called and "More?" in card.reply.await_args.args[0]
    await send(s, s.room.text, "No", 901, card.id)
    assert await asyncio.wait_for(pending, 1) == "No"


async def test_file_and_result_fallback_after_discord_closes_the_upload(s):
    from src.core.tasks import TaskResult

    job, card, t = await start(s)
    s.guild.filesize_limit = 20000

    async def read_file(*args):
        return b"complete"

    job.read_file = read_file

    async def forbidden(content, *, file, **kw):
        file.fp.read()
        file.close()
        raise discord.Forbidden(SimpleNamespace(status=403, reason=""), "missing")

    uploads = []

    async def reply(content, *, file, **kw):
        uploads.append((file.fp.read(), kw["allowed_mentions"]))
        return await s.room.post(content, **kw)

    t.send.side_effect = forbidden
    card.reply.side_effect = reply
    assert await job.tool("discord_send_file", name="ok.txt") == "Sent."
    value = "@everyone <@&77> <@88>" + "z" * 3000
    job.result = TaskResult(job.job_id, value)
    await finish(s, job)
    assert [data for data, _ in uploads] == [b"complete", value.encode()]
    assert all(
        not m.roles and not m.everyone and not m.replied_user for _, m in uploads
    )
    assert not uploads[0][1].users and [u.id for u in uploads[1][1].users] == [ALICE]


async def test_card_and_thread_rules_survive_partial_channel_and_pi_off(s):
    job, card, t = await start(s)
    partial = SimpleNamespace(id=t.id)
    await send(s, partial, "<@99> Blue")
    await wait_until(lambda: job.changes)
    s.board.use(None)
    declined = await send(s, partial, "<@99> Red", 901)
    assert "Turn on Pi" in declined.reply.await_args.args[0]
    pending = job.tool(question="Even now?")
    await wait_until(lambda: s.board.targets()[1].question)
    await send(s, partial, "Yes", 902, card.id)
    assert await asyncio.wait_for(pending, 1) == "Yes"
    assert len(job.changes) == 1


async def test_retirement_waits_for_the_terminal_failure_notice(s):
    job, card, t = await start(s)
    gate = asyncio.Event()

    async def wait(*a, **kw):
        await gate.wait()

    card.edit.side_effect = PermissionError
    s.room.text.send.reset_mock()
    s.room.text.send.side_effect = wait
    try:
        job.finish()
        await wait_until(lambda: s.room.text.send.called)
        s.room.clock.advance(5)
        assert not s.board.sleeping()
        await send(s, t, "<@99> More")
        assert len(s.board.runner.jobs) == 1
    finally:
        gate.set()


async def test_sleep_only_after_last_card_edit_and_no_embedded_tasks(s):
    job, card, t = await start(s)
    menu = Menu(s.room.people[ALICE])
    await menu.invoke(s.bot, s.guild, "task", channel=t, request="Nested")
    assert len(s.board.jobs()) == 1 and "thread" in menu.answer
    gate = asyncio.Event()
    edit = card.edit.side_effect

    async def block(**kw):
        if "Result" in kw["content"]:
            await gate.wait()
        return await edit(**kw)

    card.edit.side_effect = block
    try:
        job.finish()
        await wait_until(lambda: "Result" in t.posts[-1].content)
        s.room.clock.advance(10)
        await send(s, t, "<@99> More")
        assert not s.board.sleeping() and len(s.board.runner.jobs) == 1
        await s.command("tell", "1 More")
        assert len(s.board.runner.jobs) == 1
    finally:
        gate.set()
    await s.board.wait_settled()
    assert s.board.sleeping() == (1,)
