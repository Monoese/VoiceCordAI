import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.registry import PROVIDERS
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import is_local_disclosure
from src.core.preferences import SessionPreferences
from tests.support.call_only_provider import FunctionCall
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import TaskHarness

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
        for roles in (frozenset(), frozenset({7})):
            monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", roles)
            monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset())
            await s.switcher.set_brain(ctx, "local")
            assert "ALLOWED_USER_IDS" in ctx.send.await_args.args[0]
            await s.switcher.set_provider(ctx, "openai", "local")
            assert "ALLOWED_USER_IDS" in ctx.send.await_args.args[0]
            assert coord.preferences.delegation_mode == "cloud"
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({42}))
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
        assert "1,500" in s.ui_manager.get_message_content()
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
        # A shared call has none: a mixed voice cannot prove who asks.
        await s.switcher.set_provider(ctx, "gemini-live", "local")
        assert "everybody shares" in ctx.send.await_args.args[0]
        assert coord.preferences.provider_name == "gemini"
        await s.switcher.set_provider(ctx, "gemini-live")
        assert "Background tasks: cloud." in ctx.send.await_args.args[0]
        assert not coord.active_pi_launch
        await s.switcher.set_brain(ctx, "local")
        assert "everybody shares" in ctx.send.await_args.args[0]
        await s.switcher.set_provider(ctx, "gemini", "local")
        assert coord.active_pi_launch
        await s.switcher.set_brain(ctx, "cloud")
        assert (
            not coord.active_pi_launch and coord.preferences.delegation_mode == "cloud"
        )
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


@pytest.mark.parametrize("menu", [True, False])
async def test_cancel_after_access_loss_and_block_switch(monkeypatch, menu):
    h = TaskHarness()
    ctx = context(h)
    h.session.ai_coordinator.provider_specs = PROVIDERS
    bot = await command_bot(PROVIDERS, h.session)
    try:
        window = await h.open()
        window.request(FunctionCall("a", "run_task", {"text": "hello"}))
        job = await h.runner.started()
        h.rt.hangup()
        await h.session.wait_quiescent()
        await h.session.set_provider(ctx, "gemini-live")
        assert "background tasks" in ctx.send.await_args.args[0]
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {999})
        if menu:
            request = Menu(h.member)
            await request.invoke(bot, h.session.guild, "cancel")
            answer = request.answer
        else:
            reply = await text_command(bot, h.session.guild, h.member, "cancel")
            answer = reply.await_args.args[0]
        assert job.abort == "user_cancel"
        assert "Stopping your Pi task" in answer
        await h.gateway.wait_settled()
        h.cards[0].delete.assert_awaited_once()
    finally:
        await h.close()


async def test_help_before_connect():
    cog = VoiceCog(MagicMock(), PROVIDERS)
    ctx = SimpleNamespace(send=AsyncMock())
    await cog.help_command.callback(cog, ctx)
    text = ctx.send.await_args.args[0]
    assert all(name in text for name in PROVIDERS)
    assert "另外" in text and "/cancel" in text
    assert "30s of silence" in text and "only your" in text
