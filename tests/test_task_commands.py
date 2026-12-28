import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.ai_services.harness import PiLaunch, PiSupervisor
from src.ai_services.registry import PROVIDERS
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.live_window import LiveHealthNotice
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.preferences import SessionPreferences
from tests.support import probe
from tests.support.call_only_provider import FunctionCall
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import TaskHarness
from tests.support.inputs import ALICE, BOB, Server, task_reply
from tests.support.sessions import Click, wait_until
from tests.support.providers import spec
from tests.support.live_harness import MANUAL_CAPS, FakeProvider

pytestmark = pytest.mark.asyncio


def context(h):
    return SimpleNamespace(guild=h.session.guild, author=h.member, send=AsyncMock())


async def test_set_both_or_tasks_only_and_find_the_same_controls(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    session = server.session
    user = server.room.people[ALICE]
    coord = session.ai_coordinator
    coord.preferences = SessionPreferences("openai-live")
    coord.preflight = AsyncMock(return_value=object())
    card = session.ui_manager.standby_message
    card.jump_url = "https://discord.com/channels/123/456/789"
    try:
        menu = Menu(user)
        await menu.invoke(
            server.bot, server.guild, "set", model="gemini", tasks="local"
        )
        assert coord.preferences == SessionPreferences("gemini", "local")
        coord.preflight.assert_awaited_once()
        assert "Pi on" in menu.answer
        menu.response.defer.assert_awaited_once_with(ephemeral=False)
        menu.followup.send.return_value.delete.assert_awaited_once_with(delay=60)
        for name, args, expected in (
            ("set", "cloud", "cloud"),
            ("brain", "local", "local"),
            ("set", "gemini cloud", "cloud"),
        ):
            coord.preflight.return_value = object() if expected == "local" else None
            reply = await text_command(server.bot, server.guild, user, name, args)
            assert reply.await_count == 1
            assert coord.preferences == SessionPreferences("gemini", expected)
        for name in ("help", "settings", "connect", "brain"):
            sent = await text_command(server.bot, server.guild, user, name)
            assert sent.await_count == 1 and card.jump_url in sent.await_args.args[0]
            assert sent.await_args.kwargs["suppress_embeds"]
            assert bool(sent.await_args.kwargs.get("delete_after")) is (
                name == "connect"
            )
        assert session.ui_manager.standby_message is card
    finally:
        await server.close()


async def test_settings_link_only_posted_work_and_never_export_titles(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    room = server.room
    user = room.people[ALICE]
    coord = server.session.ai_coordinator
    coord.preferences = SessionPreferences("openai-live", "local")
    release = asyncio.Event()

    async def slow(*args, **kwargs):
        await release.wait()
        return await room.post(*args, **kwargs)

    async def settings():
        sent = await text_command(server.bot, server.guild, user, "settings")
        assert sent.await_args.kwargs[
            "suppress_embeds"
        ] and not sent.await_args.kwargs.get("delete_after")
        text = sent.await_args.args[0]
        assert "Private" not in text
        return text

    room.text.send.side_effect = slow
    try:
        sent = await asyncio.wait_for(
            text_command(server.bot, server.guild, user, "task", "Private title"), 1
        )
        assert (
            sent.await_args.kwargs["delete_after"] == 60
            and "Private" not in sent.await_args.args[0]
        )
        assert "posting" in await settings()
        release.set()
        job = await server.session.board.runner.started()
        question = job.tool(question="Private question")
        await wait_until(lambda: len(room.tasks) == 2)
        text = await settings()
        card, ask = room.tasks
        assert card.jump_url in text and ask.jump_url in text
        assert "delete_after" not in card.reply.await_args.kwargs
        picker = Menu(user)
        await picker.invoke(server.bot, server.guild, "cancel")
        (choice,) = (
            picker.response.send_message.await_args.kwargs["view"].children[0].options
        )
        assert (
            not choice.description and "Private" not in choice.label and not job.abort
        )
        assert server.session.board.tell(1, "Yes", by=user, source_id=123).accepted
        assert await question == "Yes"
        assert ask.jump_url not in await settings()
        assert "delete_after" not in ask.reply.await_args.kwargs
    finally:
        release.set()
        await server.close()


async def test_repeat_connect_links_to_controls_without_claiming_voice_during_loss(
    monkeypatch,
):
    server = await Server.open(monkeypatch, manual=False)
    session = server.session
    try:
        session.voice_connection.is_connected.return_value = False
        await session.handle_voice_connection_update(session.origin_channel_id, None)
        await server.room.settle()
        menu = Menu(server.room.people[ALICE])
        await menu.invoke(server.bot, server.guild, "connect")
        assert (
            "Voice lost" in server.room.card and "Already in voice" not in menu.answer
        )
        assert session.ui_manager.standby_message.jump_url in menu.answer
    finally:
        await server.close()


async def test_disconnect_settles_failed_delivery_before_removing_controls():
    h = TaskHarness()
    try:
        h.session.ui_manager.cleanup = AsyncMock()
        assert h.board.submit("a", "A request", by=h.member, fresh_speech=True)[0]
        await h.runner.started()
        card = h.cards[0]
        card.reply.side_effect = card.edit.side_effect = TimeoutError()

        order = []
        h.channel.send = AsyncMock(side_effect=lambda *_: order.append("notice"))
        h.session.ui_manager.cleanup.side_effect = lambda: order.append("cleanup")
        await h.session.cleanup()
        card.reply.assert_awaited_once()
        assert order == ["notice", "cleanup"]
        sent = h.channel.send.await_args
        assert (
            "couldn’t update the card" in sent.args[0]
            and "A request" not in sent.args[0]
        )
        assert not sent.kwargs.get("delete_after")
    finally:
        await h.close()


async def test_uncertain_manual_work_warning_is_not_a_receipt():
    h = TaskHarness()
    try:
        h.session.ai_coordinator.active_pi_launch = object()
        await h.session.live.on_health(
            LiveHealthNotice(98, "error", "tool_outputs_required")
        )
        await h.session.wait_quiescent()
        sent = h.channel.send.await_args
        assert "Check the task card before repeating work." in sent.args[0]
        assert not sent.kwargs.get("delete_after")
    finally:
        await h.close()


async def test_mode_change_preserves_consent_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "PI_COMMAND", sys.executable)
    monkeypatch.setattr(Config, "PI_WORKDIR", tmp_path)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "SECRETMARKER")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "SECRETMARKER")
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    h = TaskHarness(local=False)
    other = TaskHarness(local=False)
    s = h.session
    coord = s.ai_coordinator
    coord.provider_specs = PROVIDERS
    coord.active_ai_service_manager = h.provider
    s.voice_connection.is_connected = lambda: True
    await s.bot_state.set_state(BotStateEnum.STANDBY)
    s.live.start_live_mode = AsyncMock(return_value=True)
    s.ui_manager.standby_message.delete = AsyncMock()
    ctx = context(h)
    try:
        h.consent.grant(42)
        s.deps.memory.current.record("user", "SECRETMARKER")
        await s.switcher.set_brain(ctx, "local")
        assert "Pi unavailable" in ctx.send.await_args.args[0]
        assert coord.preferences.delegation_mode == "cloud"
        monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset({7}))
        monkeypatch.setattr(Config, "PI_AGENT_DIR", tmp_path)
        monkeypatch.setattr(Config, "PI_CLEAN_CONTEXT", True)
        await s.switcher.set_brain(ctx, "local")
        assert coord.preferences.delegation_mode == "local"
        assert coord.active_pi_launch
        assert (
            other.session.ai_coordinator.preferences.delegation_mode
            == Config.DELEGATION_MODE
            == "cloud"
        )
        assert 42 in h.consent.snapshot.grants
        assert "without approval" in s.ui_manager.get_message_content()
        cog = VoiceCog(MagicMock(), PROVIDERS)
        cog.session_for = lambda ctx: s
        await cog.settings_command.callback(cog, ctx)
        assert (
            "SECRETMARKER" not in ctx.send.await_args.args[0]
            and "Pi on" in ctx.send.await_args.args[0]
            and "Clean context: on" in ctx.send.await_args.args[0]
            and "Pi profile: custom" in ctx.send.await_args.args[0]
            and str(tmp_path) not in ctx.send.await_args.args[0]
        )
        await s.switcher.set_brain(ctx, "remote")
        assert (
            "cloud" in ctx.send.await_args.args[0]
            and "local" in ctx.send.await_args.args[0]
        )
        await cog.set_provider_command.callback(cog, ctx, "gemini")
        assert coord.preferences == SessionPreferences("gemini", "local")
        assert coord.active_pi_launch
        # An unsupported model pauses local admission, not the job or preference.
        s.ui_manager.standby_message = SimpleNamespace(
            channel=h.channel,
            delete=AsyncMock(),
            jump_url="https://discord.com/channels/1/7/80",
        )
        s.board.runner = h.runner
        assert s.board.submit("job", "Compare", fresh_speech=True)[0]
        job = await h.runner.started()
        await s.switcher.set_provider(ctx, "gemini-live", "local")
        assert "doesn’t support Pi" in ctx.send.await_args.args[0]
        assert coord.preferences.provider_name == "gemini"
        await s.switcher.set_provider(ctx, "gemini-live")
        assert "Pi paused" in ctx.send.await_args.args[0]
        assert not coord.active_pi_launch
        await s.switcher.set_brain(ctx, "local")
        assert "doesn’t support Pi" in ctx.send.await_args.args[0]
        await cog.settings_command.callback(cog, ctx)
        assert "Pi paused" in ctx.send.await_args.args[0]
        await s.switcher.set_provider(ctx, "openai-live")
        assert coord.active_pi_launch
        await cog.brain_command.callback(cog, ctx)
        assert "Pi on" in ctx.send.await_args.args[0]
        await cog.settings_command.callback(cog, ctx)
        assert (
            "Pi on" in ctx.send.await_args.args[0]
            and "spoken" in ctx.send.await_args.args[0]
        )
        assert not job.abort
        await s.switcher.set_provider(ctx, "gemini")
        assert coord.active_pi_launch
        await s.switcher.set_brain(ctx, "cloud")
        assert (
            not coord.active_pi_launch and coord.preferences.delegation_mode == "cloud"
        )
        assert not job.abort and s.board.running_count == 1
        job.finish()
        await s.board.wait_settled()
        before = coord.active_ai_service_manager
        monkeypatch.setattr(Config, "PI_COMMAND", "/nonexistent/SECRETMARKER")
        await s.switcher.set_provider(ctx, "openai", "local")
        assert coord.active_ai_service_manager is before
        assert (
            "SECRETMARKER" not in ctx.send.await_args.args[0]
            and "unavailable" in ctx.send.await_args.args[0]
        )
    finally:
        await coord.shutdown()
        await h.close()
        await other.close()


async def test_result_after_switch_is_available_without_a_new_agreement():
    h = TaskHarness()
    s = h.session
    other = FakeProvider(h.consent)
    other.capabilities = MANUAL_CAPS
    s.ai_coordinator.provider_specs = {
        "openai": spec("openai"),
        "gemini": spec("gemini", factory=lambda **kwargs: other),
    }
    s.ai_coordinator.active_ai_service_manager = h.provider
    s.ai_coordinator.preferences = SessionPreferences("openai", "local")
    await s.bot_state.set_active_ai_provider_name("openai")
    await s.bot_state.set_state(BotStateEnum.STANDBY)
    s.voice_connection.is_connected = lambda: True
    s.live.start_live_mode = AsyncMock(return_value=True)
    s.ui_manager.standby_message.delete = AsyncMock()
    try:
        h.consent.grant(43)
        talk = s.conversation_memory.current
        talk.record("user", "the list", now=h.clock())
        window = await h.ask()
        window.request(FunctionCall("a", "run_task", {"text": "List changes"}))
        job = await h.runner.started()
        h.rt.hangup()
        await s.wait_quiescent()
        await s.switcher.set_provider(context(h), "gemini", "cloud")
        assert s.ai_coordinator.active_ai_service_manager is other
        assert 43 in h.consent.snapshot.grants and not job.abort
        job.finish()
        await h.board.wait_settled()
        assert not other.calls
        assert s.conversation_memory.current is talk
        h.consent.revoke_sync(43)
        assert [m.text for m in talk.begin()] == [
            "the list",
            'Task 1 accepted: "List changes"',
            'Result of task 1 ("List changes"): Done',
        ]
    finally:
        await s.ai_coordinator.shutdown()
        await h.close()


@pytest.mark.parametrize("menu", [True, False])
async def test_two_people_can_stop_each_others_tasks(menu, monkeypatch):
    h = TaskHarness()
    bot = await command_bot(PROVIDERS, h.session)
    bob = SimpleNamespace(id=43, roles=[])
    try:
        for who in (h.member, bob):
            window = await h.ask(who.id)
            window.request(
                FunctionCall(str(who.id), "run_task", {"text": f"task for {who.id}"})
            )
            await h.session.wait_quiescent()
            h.rt.hangup()
            await h.session.wait_quiescent()
        await h.runner.started()
        assert len(h.runner.jobs) == 2
        picker = await text_command(bot, h.session.guild, bob, "cancel")
        (select,) = picker.await_args.kwargs["view"].children
        assert [item.value for item in select.options] == ["1", "2"]
        assert not any(item.description for item in select.options)
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {42})
        denied = await text_command(bot, h.session.guild, bob, "cancel", "1")
        denied.assert_not_awaited()
        monkeypatch.setattr(type(select), "values", ["2"])
        await select.callback(Click(bob))
        assert not any(job.abort for job in h.runner.jobs)
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {42, 43})
        if menu:
            request = Menu(bob)
            await request.invoke(bot, h.session.guild, "cancel", number=1)
            assert "Stopping task 1" in request.answer
        else:
            await select.callback(Click(h.member))
        chosen, other = (1, 2) if menu else (2, 1)
        assert h.runner.jobs[chosen - 1].abort and not h.runner.jobs[other - 1].abort
        await wait_until(lambda: h.board.running_count == 1)
        response = await text_command(
            bot, h.session.guild, h.member if menu else bob, "cancel"
        )
        (one,) = response.await_args.kwargs["view"].children
        assert [item.value for item in one.options] == [str(other)]
        assert not h.runner.jobs[other - 1].abort
        monkeypatch.setattr(type(one), "values", [str(other)])
        await one.callback(Click(h.member))
        await h.board.wait_settled()
        assert all(job.abort for job in h.runner.jobs)
    finally:
        await h.close()


@pytest.mark.parametrize("owner", ["off", "team", "user", "unknown"])
async def test_setup_uses_only_the_application_or_team_owner(monkeypatch, owner):
    monkeypatch.setattr(Config, "TASK_APPROVAL", "off" if owner == "off" else "owner")
    bot = await command_bot()
    bot.tree.sync = AsyncMock()
    bot.application_info = AsyncMock()
    app = SimpleNamespace(
        team=SimpleNamespace(owner_id=24) if owner == "team" else None,
        owner=SimpleNamespace(id=42),
    )
    monkeypatch.setattr(type(bot), "application", None if owner == "unknown" else app)
    await bot.setup_hook()
    cog = bot.get_cog("VoiceCog")
    assert cog.task_owner_id == {"team": 24, "user": 42}.get(owner)
    bot.application_info.assert_not_awaited()
    bot.tree.sync.assert_awaited_once()


@pytest.mark.parametrize("rejoin", [True, False])
async def test_empty_countdown_restarts_when_running_jobs_finish(monkeypatch, rejoin):
    h = TaskHarness()
    guild = h.session.guild
    bot = await command_bot(PROVIDERS, h.session)
    cog = bot.get_cog("VoiceCog")
    guild.voice_client.channel = h.voice
    h.voice.voice_states.clear()
    h.session.send_notice = AsyncMock()
    h.session.ui_manager.cleanup = AsyncMock()
    delay = 0.04
    monkeypatch.setattr(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", delay)
    timer = probe.start_empty_channel_timer(cog, guild)
    try:
        await asyncio.sleep(0)  # A job can start during the countdown.
        assert h.board.submit("first", "count", fresh_speech=True)[0]
        job = await h.runner.started()
        await asyncio.sleep(delay * 1.5)
        assert not timer.done()
        finished = time.monotonic()
        job.finish()
        await h.board.wait_settled()
        if rejoin:
            h.voice.voice_states[99] = None  # Even without a join event.
        await asyncio.wait_for(timer, 1)
        assert time.monotonic() >= finished + delay
        assert h.session.is_closed is not rejoin
    finally:
        await h.close()


@pytest.mark.parametrize("unload", [True, False])
async def test_session_end_stops_jobs_before_teardown(unload):
    h = TaskHarness()
    bot = await command_bot(PROVIDERS, h.session)
    try:
        window = await h.ask()
        window.request(FunctionCall("one", "run_task", {"text": "tidy"}))
        job = await h.runner.started()
        h.session.ui_manager.cleanup = AsyncMock()
        if unload:
            ending = asyncio.create_task(bot.get_cog("VoiceCog").cog_unload())
            await asyncio.sleep(0)  # Fence before the cog waits for cleanup.
            assert job.abort
            await ending
        else:
            response = await text_command(bot, h.session.guild, h.member, "disconnect")
            assert "Tasks stopped" in response.await_args.args[0]
            assert not response.await_args.kwargs.get("delete_after")
        assert job.abort and job.closed
        assert not h.board.jobs() and h.runner.closed
    finally:
        await h.close()


async def test_replies_only_to_this_sessions_card_or_notes_once(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    try:
        first = await server.task("first")
        second = await server.task("second")
        job, other = server.session.board.runner.jobs
        message = task_reply(server, second.id)
        await server.event("on_message", message)
        message.reply.assert_not_called()
        await server.event("on_message", message)
        assert "Already" in message.reply.await_args.args[0]
        await wait_until(lambda: other.changes)
        note = server.room.tasks[-1]
        assert note is not second
        await server.event("on_message", task_reply(server, note.id, 901))
        await wait_until(lambda: len(other.changes) == 2)
        assert not job.changes
        assert other.changes == [
            "Change 1 to this task:\nUse blue",
            "Change 2 to this task:\nUse blue",
        ]

        for i, fields in enumerate(
            [
                dict(content=Config.COMMAND_PREFIX + "cancel 2"),
                dict(type=discord.MessageType.default),
                dict(
                    reference=SimpleNamespace(
                        type=discord.MessageReferenceType.forward, message_id=first.id
                    )
                ),
                dict(reference=None),
                dict(author=SimpleNamespace(bot=True)),
                dict(webhook_id=7),
                dict(guild=SimpleNamespace(id=server.guild.id)),
                dict(guild=None),
            ]
        ):
            ignored = task_reply(server, first.id, 1000 + i)
            vars(ignored).update(fields)
            await server.event("on_message", ignored)
            ignored.reply.assert_not_called()
        await server.event("on_message", task_reply(server, 99999, 1100))
        await server.settle()
        assert not job.changes and len(other.changes) == 2
    finally:
        await server.close()


@pytest.mark.parametrize("menu", [True, False])
async def test_task_outside_voice_names_the_author_only_on_the_card(
    menu, monkeypatch, caplog
):
    caplog.set_level("INFO")
    server = await Server.open(monkeypatch, manual=False)
    try:
        room, session = server.room, server.session
        session.ai_coordinator.preferences = SessionPreferences("openai-live", "local")
        await room.click(BOB)
        await room.leave_voice(ALICE)
        room.people.pop(ALICE)
        user = MagicMock(
            spec=discord.Member,
            id=ALICE,
            display_name="Private*Name",
            roles=[SimpleNamespace(id=7)],
        )
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
        monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", {7})
        monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
        text = "PrivateRequest\nUse all files"
        if menu:
            command = Menu(user)
            await command.invoke(server.bot, server.guild, "task", request=text)
            answer = command.answer
        else:
            reply = await text_command(server.bot, server.guild, user, "task", text)
            answer = reply.await_args.args[0]
        assert "Task 1" in answer and "approval" in answer and "Private" not in answer
        await room.settle()
        (card,) = room.tasks
        header = r"Private\*Name"
        assert header in card.content and text in card.content
        assert not session.board.runner.jobs
        call = room.vendor.sessions[-1]
        assert not call.notes
        await Click(user).press(card, "Run")
        job = await session.board.runner.started()
        await room.settle()
        assert (
            job.request.text == text
            and header in card.content
            and "Working" in card.content
        )
        (line,) = session.conversation_memory.current.lines
        assert line.text == 'Task 1 accepted: "PrivateRequest"'
        assert call.notes == [
            'Background, not a request. Somebody gave Pi this task in text: Task 1: "PrivateRequest"'
        ]
        job.finish()
        await session.board.wait_settled()
        assert header in card.content and "Done" in room.tasks[-1].content
        assert room.tasks[-1].content.startswith(f"<@{ALICE}> ")
        assert card.reply.await_count == 1
        mentions = card.reply.await_args.kwargs["allowed_mentions"].to_dict()
        assert mentions == {"users": [ALICE], "parse": []}
        assert set(session.deps.news.peek().ticket.audience) == {BOB}
        again = await text_command(server.bot, server.guild, user, "task", text)
        assert (
            "just ended" in again.await_args.args[0]
            and "Done" not in again.await_args.args[0]
        )
        assert len(session.board.runner.jobs) == 1
        assert "Private" not in caplog.text
    finally:
        await server.close()


@pytest.mark.parametrize("issue", ["switch", "cloud", "budget", "access", "changed"])
async def test_typed_tasks_are_gated_before_pi(monkeypatch, issue):
    server = await Server.open(monkeypatch, manual=False)
    try:
        session, room = server.session, server.room
        if issue != "cloud":
            session.ai_coordinator.preferences = SessionPreferences(
                "openai-live", "local"
            )
        session.flags.switching_provider = issue == "switch"
        user = room.people[ALICE]
        if issue == "budget":
            user.display_name = "🐙" * 32
        if issue == "changed":

            async def changed(*args, **kwargs):
                card = await room.post(*args, **kwargs)
                card.content = "Changed"
                return card

            room.text.send.side_effect = changed
        if issue == "access":
            monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
        menu = Menu(user)
        await menu.invoke(server.bot, server.guild, "task", request="X" * 1900)
        await room.settle()
        if issue == "access":
            assert "approval" in menu.answer
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
            await Click(user).press(room.tasks[0], "Run")
            await room.settle()
            assert "Not started**\nAccess changed." in room.tasks[-1].content
        elif issue == "changed":
            assert "posting card" in menu.answer
            room.tasks[0].reply.assert_not_called()
        else:
            assert not room.tasks and not session.conversation_memory.current.lines
            assert {"cloud": "/set local", "switch": "switch", "budget": "Shorten"}[
                issue
            ] in menu.answer
        assert not session.board.runner.jobs and not session.board.jobs()
    finally:
        await server.close()


async def test_task_rechecks_access_at_the_prompt_write(monkeypatch, tmp_path):
    server = await Server.open(monkeypatch, manual=False)
    try:
        session = server.session
        session.ai_coordinator.preferences = SessionPreferences("openai-live", "local")
        trace = tmp_path / "trace"
        peer = Path(__file__).with_name("support") / "fake_pi.py"
        command = (sys.executable, str(peer), "board_normal", str(trace))
        session.board.runner = PiSupervisor(
            PiLaunch(command, tmp_path, {}, "vendor/model", 5)
        )
        loop = asyncio.get_running_loop()
        spawn = loop.subprocess_exec

        async def revoke_after_spawn(*args, **kwargs):
            child = await spawn(*args, **kwargs)
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
            return child

        monkeypatch.setattr(loop, "subprocess_exec", revoke_after_spawn)
        await server.command("task", "Count the files\n*literally*")
        await session.board.wait_settled()
        writes = trace.read_text().splitlines()
        assert "abort" in writes and "prompt" not in writes
    finally:
        await server.close()


async def test_task_replayed_after_a_rejection_is_not_posted_again(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    try:
        session = server.session
        session.ai_coordinator.preferences = SessionPreferences("openai-live", "local")
        monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
        user = server.room.people[ALICE]
        ctx = SimpleNamespace(
            guild=server.guild,
            author=user,
            send=AsyncMock(),
            interaction=None,
            message=SimpleNamespace(id=123),
        )
        task = server.cog.task_command.callback
        await task(server.cog, ctx, request="One")
        await server.room.settle()
        await Click(user).press(server.room.tasks[0], "Reject")
        await session.board.wait_settled()
        await task(server.cog, ctx, request="One")
        assert ctx.send.await_args.args[0] == "Already requested."
        assert (
            len(server.room.tasks) == 2
            and "Rejected" in server.room.tasks[-1].content
            and not session.board.jobs()
        )
    finally:
        await server.close()


async def test_say_does_not_start_a_manual_turn(monkeypatch):
    server = await Server.open(monkeypatch, manual=True)
    try:
        menu = Menu(server.room.people[ALICE])
        await menu.invoke(server.bot, server.guild, "say", text="Hello")
        assert "needs a shared call" in menu.answer and not server.speaker
    finally:
        await server.close()


async def test_tell_menu_and_text_share_the_same_task(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    try:
        await server.task()
        request = Menu(server.room.people[BOB])
        await request.invoke(server.bot, server.guild, "tell", number=1, text="One")
        assert "Change 1 queued" in request.answer
        await server.command("tell", "1 Another change")
        job = await server.session.board.runner.started()
        await wait_until(lambda: len(job.changes) == 2)
        assert job.changes == [
            "Change 1 to this task:\nOne",
            "Change 2 to this task:\nAnother change",
        ]
    finally:
        await server.close()


async def test_lookup_and_change_need_everyones_access_but_only_change_spends_speech(
    monkeypatch,
    caplog,
):
    caplog.set_level("INFO")
    server = await Server.open(monkeypatch, manual=False)
    try:
        await server.task()
        for who in (ALICE, BOB):
            await server.room.click(who)
        await server.room.talk(ALICE, frames=60)
        window = server.room.vendor.sessions[-1]
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({ALICE}))
        await server.calls_a_tool("read_task")
        await server.calls_a_tool("tell_task", number=1, text="No")
        assert all("not available" in r for r in window.replies)
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({ALICE, BOB}))
        await server.calls_a_tool("read_task")
        assert "Compare the files" in window.replies[-1]
        assert caplog.text.count("accepted=0 refused=0 lookups=1") == 2
        await server.calls_a_tool("tell_task", number=1, text="Yes")
        assert "Change 1 queued" in window.replies[-1]
        await server.calls_a_tool("run_task", text="No")
        assert "new speech" in window.replies[-1]
        job = await server.session.board.runner.started()
        assert job.changes == ["Change 1 to this task:\nYes"]
    finally:
        await server.close()


@pytest.mark.parametrize("manual", [False, True])
async def test_a_forgotten_connection_cannot_use_the_new_conversations_task(
    monkeypatch, manual
):
    server = await Server.open(monkeypatch, manual=manual)
    try:
        if manual:
            await server.press_mic()
            await server.turn_is_up(ALICE)
        else:
            await server.room.click(ALICE)
        server.session.conversation_memory.forget()
        await server.task("Only in the new conversation")
        await server.calls_a_tool("read_task")
        if manual:
            result = server.models[-1].sessions[-1].tool_outputs[-1][1][0].output
        else:
            result = server.room.vendor.sessions[-1].replies[-1]
        assert "not available" in result
    finally:
        await server.close()


@pytest.mark.parametrize("prefix", ["/", "🐙" * 32])
async def test_help_before_connect(monkeypatch, prefix):
    monkeypatch.setattr(Config, "COMMAND_PREFIX", prefix)
    cog = VoiceCog(MagicMock(), PROVIDERS)
    ctx = SimpleNamespace(send=AsyncMock(), guild=None)
    await cog.help_command.callback(cog, ctx)
    text = ctx.send.await_args.args[0]
    assert "Join" in text and "Leave" in text
    assert prefix in text
    assert "/say " in text and "/task " in text
    assert len(text.encode("utf-16-le")) <= 4000
    assert "/cancel" in text and "/tell " in text and "Alexa" in text
