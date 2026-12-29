"""Task lifetime is the guild's, not the lifetime of a particular voice link."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from src.ai_services.events import ToolCall
from src.bot.tasks import task_access, task_board
from tests.support.settings import Scenario
from src.config.config import Config
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import FakeRunner
from tests.support.inputs import ALICE, Server, task_click, task_reply
from tests.support.providers import spec
from tests.support.sessions import Click, wait_until
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio


async def test_commands_before_first_connect(monkeypatch):
    room = await Room.open(monkeypatch)
    guild = room.session.guild
    user = room.people[ALICE]
    bot = await command_bot()
    bot.get_guild = lambda _id: guild
    cog = bot.get_cog("VoiceCog")
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({ALICE}))
    monkeypatch.setattr(Config, "validate_local_tasks", lambda: None)
    monkeypatch.setattr(task_board.PiLaunch, "from_config", lambda: object())

    class DurableFake(FakeRunner):
        def workspace(self):
            from src.ai_services.harness.pi_workspace import PiWorkspace

            return PiWorkspace(Config.PI_WORKDIR, "0123456789ab")

    monkeypatch.setattr(task_board, "PiSupervisor", DurableFake)
    await cog.on_ready()
    try:

        async def command(name, args=""):
            sent = await text_command(bot, guild, user, name, args)
            return sent.await_args.args[0]

        assert "available model" in await command("set", "openai-live local")
        assert "Pi off" in await command("settings")
        assert "Pi on" in await command("set", "local")
        menu = Menu(user)
        await menu.invoke(bot, guild, "task", request="Compare", channel=room.text)
        assert "Task 1" in menu.answer
        board = cog.board_for(guild.id)
        job = await board.runner.started()
        assert room.tasks[0].jump_url in await command("settings")
        assert "queued" in await command("tell", "1 Use blue")
        await wait_until(lambda: job.changes)
        await Click(user).press(room.tasks[0], "Cancel")
        assert job.abort
        await board.wait_settled()
        assert "Pi off" in await command("set", "cloud")
    finally:
        await bot.remove_cog("VoiceCog")
        await room.close()


@pytest.mark.parametrize(
    "end", ["disconnect", "unavailable", "ready", "removed", "missing", "unload"]
)
async def test_all_three_states_across_voice_loss_and_guild_loss(monkeypatch, end):
    server = await Server.open(monkeypatch)
    board = server.session.board
    try:
        await server.task("Nap")
        first = await board.runner.started()
        first.finish()
        await board.wait_settled()
        await server.task("Work")
        running = await board.runner.started()
        monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
        assert board.submit("approval", "Pending", fresh_speech=True)[0]
        await wait_until(lambda: len(server.room.tasks) == 4)
        card = server.room.tasks[-1]
        if end == "disconnect":
            await server.command("disconnect")
        elif end == "unavailable":
            await server.event("on_guild_unavailable", server.guild)
        elif end == "removed":
            await server.event("on_guild_remove", server.guild)
        elif end == "unload":
            await server.bot.remove_cog("VoiceCog")
        else:
            await server.event("on_disconnect")
            server.guild = (
                None if end == "missing" else SimpleNamespace(**vars(server.guild))
            )
            await server.event("on_connect")
            assert not running.abort
            await server.event("on_ready")
        if end in {"removed", "missing", "unload"}:
            assert running.abort and not board.sleeping()
            await board.wait_settled()
            assert (
                not first.request.workspace.deleted
                and running.closed
                and not board.jobs()
            )
            return
        assert not running.abort and board.sleeping() == (1,) and len(board.jobs()) == 2
        await task_click(server).press(card, "Run")
        if end == "unavailable":
            await asyncio.sleep(0)
            assert not any(job.prompted for job in board.runner.jobs[2:])
            await server.event("on_guild_available", server.guild)
        await wait_until(
            lambda: len(board.runner.jobs) == 3 and board.runner.jobs[2].prompted
        )
        await server.command("cancel", "all")
        assert running.abort and board.runner.jobs[2].abort
    finally:
        await server.close()


async def test_picker_only_stops_its_snapshot_after_disconnect(monkeypatch):
    server = await Server.open(monkeypatch)
    board = server.session.board
    try:
        card = await server.task()
        job = await board.runner.started()
        await server.command("disconnect")
        assert not job.abort
        await server.event("on_message", task_reply(server, card.id))
        await wait_until(lambda: job.changes)
        user = server.room.people[ALICE]
        picker = Menu(user)
        await picker.invoke(server.bot, server.guild, "cancel")
        menu = picker.response.send_message.await_args.kwargs["view"].children[0]
        assert menu.options[-1].label == "Stop all (1)"
        another = Menu(user)
        await another.invoke(
            server.bot,
            server.guild,
            "task",
            request="Another",
            channel=server.room.text,
        )
        assert "Task 2" in another.answer
        await wait_until(lambda: len(board.runner.jobs) == 2)
        with patch.object(type(menu), "values", ["all"]):
            await menu.callback(Click(user))
        assert job.abort and not board.runner.jobs[1].abort
    finally:
        await server.close()


@pytest.mark.parametrize("kind", ["prompt", "change", "answer"])
@pytest.mark.parametrize("resume", ["allowed", "revoked", "timeout", "stop"])
async def test_gateway_falls_during_publication_or_start(monkeypatch, kind, resume):
    s = await Server.open(monkeypatch, owner=999)
    board = s.session.board
    room = s.room
    user = room.people[ALICE]
    try:
        if kind == "prompt":
            board.runner.configure = lambda job: job.start.clear()
        await s.command("task", "A task")
        await wait_until(lambda: board.runner.jobs)
        job = board.runner.jobs[0]
        await job.spawned.wait()
        if kind == "answer":
            answer = job.tool(question="Which?")
            await wait_until(lambda: len(room.tasks) == 2)
        if kind != "prompt":
            room.discord.clear()

            async def slow(*args, **kwargs):
                await room.discord.wait()
                return await room.post(*args, **kwargs)

            room.tasks[-1].reply.side_effect = slow
            assert board.tell(1, "Blue", by=user, source_id=900).accepted
            await asyncio.sleep(0)
        if resume == "timeout":
            monkeypatch.setattr(task_access, "GATEWAY_WAIT_S", 0.02)
        await s.event("on_disconnect")
        job.start.set()
        room.discord.set()
        await asyncio.sleep(0.01)
        assert not job.changes and (kind != "prompt" or not job.prompted)
        if kind == "answer":
            assert not answer.done()
        if resume == "stop":
            await asyncio.wait_for(s.cog.cog_unload(), 1)
            assert job.closed and not job.changes
            return
        if resume == "revoked":
            monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({999}))
        if resume != "timeout":
            await s.event("on_resumed")
        if kind == "prompt":
            await wait_until(lambda: job.prompted or job.closed)
            assert job.prompted == (resume == "allowed")
        elif kind == "answer":
            if resume == "allowed":
                assert await asyncio.wait_for(answer, 1) == "Blue"
            else:
                await wait_until(lambda: "did not reach" in room.tasks[-1].content)
                assert not answer.done()
        else:
            await wait_until(
                lambda: job.changes or "Not sent" in room.tasks[-1].content
            )
            assert bool(job.changes) == (resume == "allowed")
    finally:
        room.discord.set()
        await s.close()


@pytest.mark.parametrize("start_detached", [True, False])
async def test_stale_tools_and_stale_detach_do_not_touch_new_listener(
    monkeypatch, start_detached
):
    s = await Server.open(monkeypatch)
    board = s.session.board
    try:
        old = s.session.deps.news
        if start_detached:
            await s.command("disconnect")
            await s.command("task", "Written without voice")
        else:
            await s.task()
        job = await board.runner.started()
        if not start_detached:
            await s.command("disconnect")
        assert not job.abort
        new = s.cog.board_for(s.guild.id)
        assert new is board
        room = await Room.open(monkeypatch, rejoin=s.room)
        session, news = room.session, room.session.deps.news
        await room.click(ALICE)
        board.detach(old)
        decision = board.submit_tool(
            ToolCall("late", "read_task", "{}"),
            link=old,
            admission=board.admission,
            fresh_speech=True,
            targets={},
        )
        assert not decision.accepted
        job.finish()
        await board.wait_settled()
        assert not old.pending and news.pending
        assert "Done" in session.conversation_memory.current.lines[-1].text
        await room.let(5)
        assert len(room.vendor.sessions[-1].announcements) == 1
        await session.cleanup()
    finally:
        await s.close()


@pytest.mark.parametrize(
    "destination", ["command", "configured", "missing", "wrong_guild"]
)
async def test_only_use_the_requested_task_channel(monkeypatch, destination):
    s = await Server.open(monkeypatch)
    try:
        board = s.session.board
        user = s.room.people[ALICE]
        if destination == "missing":
            assert not board.submit(42, "No channel", fresh_speech=True, by=user)[0]
            return
        source = MagicMock(spec=discord.TextChannel, guild=s.guild, id=12)
        chosen = MagicMock(spec=discord.TextChannel, guild=s.guild, id=999)
        source.send = AsyncMock(side_effect=s.room.post)
        chosen.send = AsyncMock(side_effect=s.room.post)
        if destination != "command":
            monkeypatch.setattr(Scenario, "TASK_CARD_CHANNEL", 999)
            s.guild.get_channel_or_thread = lambda n: chosen if n == 999 else None
            if destination == "wrong_guild":
                chosen.guild = SimpleNamespace(id=9999)
        s.room.text.send.reset_mock()
        menu = Menu(user)
        await menu.invoke(s.bot, s.guild, "task", request="Read", channel=source)
        if destination == "wrong_guild":
            assert "unavailable" in menu.answer and not board.jobs()
        else:
            await board.runner.started()
        assert ("<#999>" in menu.answer) == (destination == "configured")
        assert source.send.called == (destination == "command")
        assert chosen.send.called == (destination == "configured")
        s.room.text.send.assert_not_called()
    finally:
        await s.close()


async def test_late_voice_cleanup_and_question_retirement_are_link_local(monkeypatch):
    s = await Server.open(monkeypatch)
    board, old = s.session.board, s.session.deps.news
    release = asyncio.Event()
    s.session.ui_manager.cleanup = AsyncMock(side_effect=release.wait)
    try:
        await s.room.click(ALICE)
        card = await s.task()
        job = await board.runner.started()
        ask = job.tool(question="Which way?")
        await wait_until(lambda: len(s.room.tasks) == 2)
        line = old.peek()
        assert line and old.take(line)
        cleanup = s.session.start_cleanup()
        await wait_until(lambda: s.session.ui_manager.cleanup.called)
        next_room = await Room.open(monkeypatch, rejoin=s.room)
        try:
            await next_room.click(ALICE)
            # The lost line never crosses sessions. The new grant gets its own,
            # connection-only reminder, even before the old cleanup finishes.
            current = next_room.session.deps.news
            reminder = current.peek()
            assert not old.pending and reminder and reminder is not line
            assert (
                reminder.connection is not None and reminder.ticket is not line.ticket
            )
            old.done(line, "late")
            assert current.valid(reminder)
            await s.event("on_message", task_reply(s, card.id))
            assert await ask == "Use blue"
            assert not current.pending
            job.finish()
            await board.wait_settled()
            assert next_room.session.deps.news.pending and not old.pending
            release.set()
            await cleanup
            await next_room.let(5)
            lines = next_room.vendor.sessions[-1].announcements
            assert (
                len(lines) == 1 and "Done" in lines[0] and "Which way" not in lines[0]
            )
            assert board.sleeping() == (1,)
        finally:
            await next_room.session.cleanup()
    finally:
        release.set()
        await s.close()


async def test_latest_pi_request_wins_over_an_older_preflight(monkeypatch):
    s = await Server.open(monkeypatch)
    board = s.session.board
    started, release = asyncio.Event(), asyncio.Event()

    async def slow():
        started.set()
        await release.wait()
        return object()

    try:
        await s.command("disconnect")
        board.preflight = slow
        earlier = asyncio.create_task(s.command("set", "local"))
        await asyncio.wait_for(started.wait(), 1)
        await s.command("set", "cloud")
        release.set()
        await earlier
        assert not board.runner
    finally:
        release.set()
        await s.close()


async def test_failed_rebuild_cannot_resurrect_voice_tools_on_off_on(monkeypatch):
    s = await Server.open(monkeypatch)
    board, coord = s.session.board, s.session.ai_coordinator
    board.preflight = AsyncMock(return_value=object())
    try:
        await s.room.click(ALICE)
        await s.room.talk(ALICE, frames=40)
        first = s.room.vendor.sessions[-1]
        old = coord.provider_specs["openai-live"]

        def fail(**_):
            raise OSError("setup failed")

        coord.provider_specs["openai-live"] = spec("openai-live", factory=fail)
        for mode in ("cloud", "local"):
            reply = await text_command(
                s.bot, s.guild, s.room.people[ALICE], "set", mode
            )
            assert "Voice not updated" in reply.await_args.args[0]
            assert board.mode == mode and not coord.voice_current
        await s.room.settle()
        assert first.open and "not updated" in s.room.card
        await s.calls_a_tool("run_task", text="Stale")
        assert not board.jobs()
        await s.command("task", "Allowed by text")
        job = await board.runner.started()
        assert not first.notes
        coord.provider_specs["openai-live"] = old
        await s.command("set", "local")
        assert not first.open and coord.voice_current and not job.abort
    finally:
        await s.close()


async def test_model_only_change_during_an_earlier_pi_preflight(monkeypatch):
    s = await Server.open(monkeypatch)
    started, release = asyncio.Event(), asyncio.Event()
    board, coord = s.session.board, s.session.ai_coordinator

    async def slow():
        started.set()
        await release.wait()
        return object()

    try:
        await s.command("set", "cloud")
        board.preflight = slow
        earlier = asyncio.create_task(s.command("set", "local"))
        await asyncio.wait_for(started.wait(), 1)
        ack, go = asyncio.Event(), asyncio.Event()

        async def defer():
            ack.set()
            await go.wait()

        change = asyncio.create_task(
            s.session.set_provider(s.room.ctx, "gemini-live", acknowledge=defer)
        )
        await asyncio.wait_for(ack.wait(), 1)
        release.set()
        await earlier
        go.set()
        await change
        assert board.runner and coord.preferences.provider_name == "openai-live"
        assert not coord.voice_current
    finally:
        release.set()
        await s.close()


async def test_new_ready_uses_replacement_role_cache_at_the_prompt(monkeypatch):
    s = await Server.open(monkeypatch, owner=999)
    board = s.session.board
    try:
        board.runner.configure = lambda job: job.start.clear()
        await s.command("task", "Work")
        await wait_until(lambda: board.runner.jobs)
        job = board.runner.jobs[0]
        await s.event("on_disconnect")
        monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", {17})
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", set())
        s.room.people[ALICE].roles = [SimpleNamespace(id=17)]
        s.guild = SimpleNamespace(**vars(s.guild))
        s.guild.get_member = lambda uid: SimpleNamespace(id=uid, roles=[])
        await s.event("on_connect")
        job.start.set()
        await s.room.settle()
        assert not job.prompted and not job.closed
        await s.event("on_ready")
        await asyncio.wait_for(board.wait_settled(), 1)
        assert job.closed and not job.prompted
    finally:
        await s.close()


async def test_unload_joins_reap_despite_cancellation(monkeypatch):
    s = await Server.open(monkeypatch)
    await s.command("disconnect")
    await s.command("task", "Work")
    job = await s.session.board.runner.started()
    job.close_allowed.clear()
    unload = asyncio.create_task(s.cog.cog_unload())
    try:
        await asyncio.wait_for(job.closing.wait(), 1)
        unload.cancel()
        await s.room.settle()
        assert job.abort and not unload.done()
    finally:
        job.close_allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await unload
        await s.close()
    assert job.closed
