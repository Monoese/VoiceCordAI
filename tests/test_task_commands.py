import asyncio
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.registry import PROVIDERS
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import is_local_disclosure
from src.core.preferences import SessionPreferences
from tests.support import probe
from tests.support.call_only_provider import FunctionCall
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import TaskHarness
from tests.support.sessions import Click, wait_until
from tests.support.providers import spec
from tests.support.live_harness import MANUAL_CAPS, FakeProvider

pytestmark = pytest.mark.asyncio


def context(h):
    return SimpleNamespace(guild=h.session.guild, author=h.member, send=AsyncMock())


async def test_mode_reset_and_isolation(tmp_path, monkeypatch):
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
    s.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    ctx = context(h)
    try:
        h.consent.grant(42)
        s.deps.memory.current.record("user", "SECRETMARKER", speakers=[42])
        epoch = h.consent.disclosure_epoch
        await s.switcher.set_brain(ctx, "local")
        assert "ALLOWED_USER_IDS" in ctx.send.await_args.args[0]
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
        assert is_local_disclosure(h.consent.disclosure_version)
        assert (
            h.consent.disclosure_epoch == epoch + 1
            and not h.consent.snapshot.grants
            and not h.consent.snapshot.agreed
        )
        s.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
        assert "without approval" in s.ui_manager.get_message_content()
        cog = VoiceCog(MagicMock(), PROVIDERS)
        cog.session_for = lambda ctx: s
        await cog.settings_command.callback(cog, ctx)
        assert (
            "SECRETMARKER" not in ctx.send.await_args.args[0]
            and "Pi: ready" in ctx.send.await_args.args[0]
            and "Clean context: on" in ctx.send.await_args.args[0]
            and "Pi profile: custom" in ctx.send.await_args.args[0]
            and str(tmp_path) not in ctx.send.await_args.args[0]
        )
        await s.switcher.set_brain(ctx, "remote")
        assert "cloud, local" in ctx.send.await_args.args[0]
        await cog.set_provider_command.callback(cog, ctx, "gemini")
        assert coord.preferences == SessionPreferences("gemini", "local")
        assert coord.active_pi_launch
        # An unsupported model pauses local admission, not the job or preference.
        s.ui_manager.standby_message = SimpleNamespace(
            channel=h.channel, delete=AsyncMock()
        )
        s.board.runner = h.runner
        assert s.board.submit("job", "Compare", fresh_speech=True)[0]
        job = await h.runner.started()
        await s.switcher.set_provider(ctx, "gemini-live", "local")
        assert "does not support local tasks" in ctx.send.await_args.args[0]
        assert coord.preferences.provider_name == "gemini"
        await s.switcher.set_provider(ctx, "gemini-live")
        assert "Background tasks: cloud." in ctx.send.await_args.args[0]
        assert not coord.active_pi_launch
        await s.switcher.set_brain(ctx, "local")
        assert "does not support local tasks" in ctx.send.await_args.args[0]
        await cog.settings_command.callback(cog, ctx)
        assert "no local tasks" in ctx.send.await_args.args[0]
        await s.switcher.set_provider(ctx, "openai-live")
        assert coord.active_pi_launch
        await cog.brain_command.callback(cog, ctx)
        assert "Available: cloud, local" in ctx.send.await_args.args[0]
        await cog.settings_command.callback(cog, ctx)
        assert (
            "Pi: ready" in ctx.send.await_args.args[0]
            and "aloud" in ctx.send.await_args.args[0]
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


async def test_result_after_switch_waits_for_everyones_new_agreement():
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
    s.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    try:
        h.consent.grant(43)
        talk = s.conversation_memory.current
        talk.record("user", "the list", speakers=[43], now=h.clock())
        window = await h.ask()
        window.request(FunctionCall("a", "run_task", {"text": "List changes"}))
        job = await h.runner.started()
        h.rt.hangup()
        await s.wait_quiescent()
        await s.switcher.set_provider(context(h), "gemini", "cloud")
        assert s.ai_coordinator.active_ai_service_manager is other
        assert not h.consent.snapshot.agreed and not job.abort
        job.finish()
        await h.board.wait_settled()
        assert not other.calls
        assert s.conversation_memory.current is talk
        h.consent.grant(42)
        assert not talk.begin(h.consent.snapshot.agreed)
        h.consent.grant(43)
        assert [m.text for m in talk.begin(h.consent.snapshot.agreed)] == [
            "the list",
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
        assert f"Stopping task {other}" in response.await_args.args[0]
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
            assert "All tasks stopped" in response.await_args.args[0]
        assert job.abort and job.closed
        assert not h.board.jobs() and h.runner.closed
    finally:
        await h.close()


async def test_help_before_connect():
    cog = VoiceCog(MagicMock(), PROVIDERS)
    ctx = SimpleNamespace(send=AsyncMock())
    await cog.help_command.callback(cog, ctx)
    text = ctx.send.await_args.args[0]
    assert all(name in text for name in PROVIDERS)
    assert "/cancel [number]" in text
    models = {
        line.split("`")[1]: line for line in text.splitlines() if line.startswith("•")
    }
    assert "local tasks" in models["openai-live"] and "aloud" in models["openai-live"]
    assert "no local tasks" in models["gemini-live"]
    assert "To hear a result, use Join" in text and "Alexa" in text
    assert "30s of silence" in text and "only your" in text
