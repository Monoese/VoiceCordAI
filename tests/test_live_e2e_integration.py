"""Live calls across session and SDK boundaries."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from src.bot.session.call_settings import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_sessions import session_on_fakes
from tests.support.providers import spec
from tests.support.sessions import Click
from tests.support.sessions import make_guild_and_channel as _make_guild_and_channel
from tests.support.sessions import wait_until as _wait_until
from tests.support.stack import VOICE, GeminiLive, receive, stack


@pytest.mark.asyncio
async def test_a_model_without_local_tasks_keeps_its_shared_call_cloud_only(
    monkeypatch,
):
    async with stack(GeminiLive, "join", monkeypatch, DELEGATION_MODE="local") as bot:
        await bot.open()
        assert "**Pi off**" in bot.session.ui_manager.get_message_content()
        assert bot.session.board.runner is None
        assert bot.session.ai_coordinator.preferences.delegation_mode == "cloud"


@pytest.mark.asyncio
async def test_voice_cog_hangup_command_routes_to_session():
    bot = MagicMock()
    cog = VoiceCog(bot=bot, provider_specs={})
    ctx = MagicMock()
    ctx.guild = SimpleNamespace(id=1234)
    ctx.send = AsyncMock()

    # No active session
    await cog.hangup_command.callback(cog, ctx)
    assert "connect" in ctx.send.call_args[0][0]

    # Active session
    fake_session = MagicMock()
    fake_session.is_closed = False
    fake_session.live.hangup_live_window = AsyncMock()
    cog._sessions[1234] = fake_session
    await cog.hangup_command.callback(cog, ctx)
    fake_session.live.hangup_live_window.assert_awaited_once_with(ctx)


@pytest.mark.asyncio
async def test_b1_a_switch_and_back_keeps_a_working_voice_reader(monkeypatch):
    """B1 regression: a switch uses real VoiceConnectionManager.stop_listening + start_listening."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    session = session_on_fakes(guild, bot, "openai-live", "gemini-live")
    session.voice_connection._owned_client = vc
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.disconnect = AsyncMock()

    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = text_channel
    ctx.author = member
    ctx.send = AsyncMock()

    try:
        assert await session.initialize_session(ctx) is True
        assert vc.is_listening() is True

        # Must stop the old reader before attaching the next VoiceIngress.
        await session.set_provider(ctx, "gemini-live")
        assert session.live.runtime is not None
        assert session.live.ingress is not None
        assert session.reader_ok is True
        assert vc.is_listening() is True
        assert session.bot_state.current_state is BotStateEnum.STANDBY

        await session.set_provider(ctx, "openai-live")
        assert session.live.runtime is not None
        assert session.reader_ok is True
        assert vc.is_listening() is True
        assert session.bot_state.current_state is BotStateEnum.STANDBY
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_b3_consent_reaction_during_handoff(monkeypatch):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    session = session_on_fakes(guild, bot, "openai-live", "gemini-live")
    session.voice_connection._owned_client = vc
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.disconnect = AsyncMock()

    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = text_channel
    ctx.author = member
    ctx.send = AsyncMock()

    entered_gap = asyncio.Event()
    release_gap = asyncio.Event()
    orig_finish = session.ui_manager.refresh_controls

    async def slow_finish(*args):
        entered_gap.set()
        await release_gap.wait()
        return await orig_finish(*args)

    session.ui_manager.refresh_controls = slow_finish  # type: ignore[method-assign]

    try:
        assert await session.initialize_session(ctx) is True
        old_msg_id = session.ui_manager.get_message_id()
        switch_task = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
        await entered_gap.wait()
        assert session.ui_manager.get_message_id() == old_msg_id
        await session.handle_consent_reaction(member.id, True)
        grant = session.consent_registry.snapshot.grants[member.id]
        assert session.bot_state.get_consented_user_ids() == {member.id}
        release_gap.set()
        await switch_task
        assert session.consent_registry.snapshot.grants[member.id] is grant
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_cross_vendor_live_switch_keeps_consent_and_the_conversation(
    monkeypatch,
):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with (
        FakeLiveWSServer() as openai_server,
        FakeGeminiLiveServer() as gemini_server,
    ):
        openai_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            instructions="",
            websocket_base_url=openai_server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        gemini_cfg = GeminiLiveSettings(
            api_key="local-only",
            model="gemini-live-duplex-1",
            voice="Kore",
            enable_google_search=True,
            instructions="",
            base_url=gemini_server.base_url,
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, openai_cfg),
                "gemini-live": spec("gemini-live", GeminiLiveProvider, gemini_cfg),
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            assert session.live.mixer is not None
            assert session.live.mixer.target_rate == 24000
            assert "OpenAI" in session.ui_manager.get_message_content()
            msg1 = session.ui_manager.standby_message
            assert msg1 is not None

            await Click(member).press(msg1, "Join")
            assert session.live.runtime.state is LiveWindowState.ACTIVE
            for seq, frame in enumerate(VOICE):
                receive(session, member, seq, frame)
            await _wait_until(
                lambda: any(
                    f.get("audio", "").strip("A=") for f in openai_server.frames
                )
            )
            await openai_server.send(
                {
                    "type": "session.input_transcript.delta",
                    "delta": "OpenAI private note",
                }
            )
            await _wait_until(lambda: bool(session.conversation_memory.current))
            permit = session.consent_registry.snapshot.calls[member.id]
            # The last transcript can follow session.close, before session.closed.
            openai_server.allow_closed.clear()
            switching = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
            try:
                await asyncio.wait_for(openai_server.close_received.wait(), 2)
                await openai_server.send(
                    {
                        "type": "session.input_transcript.delta",
                        "delta": " LAST WORDS",
                    }
                )
            finally:
                openai_server.allow_closed.set()
                await switching
            assert session.live.mixer is not None
            assert session.live.mixer.target_rate == 16000
            msg1.delete.assert_not_awaited()
            msg2 = session.ui_manager.standby_message
            assert msg2 is msg1
            assert "Google Gemini" in session.ui_manager.get_message_content()

            assert session.consent_registry.snapshot.calls[member.id] is permit
            await _wait_until(lambda: bool(gemini_server.creates))
            assert (
                "User: OpenAI private note LAST WORDS"
                in gemini_server.creates[0]["input"]
            )
            await session.live.hangup_live_window(ctx)
            await session.wait_quiescent()

            # Grant wake consent under gemini-live, then switch back to openai-live -> consent kept & pump back to 24 kHz.
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.consent_registry.snapshot.grants
            await session.set_provider(ctx, "openai-live")
            assert member.id in session.consent_registry.snapshot.grants
            assert session.bot_state.get_consented_user_ids() == {member.id}
            assert session.live.mixer is not None
            assert session.live.mixer.target_rate == 24000
            assert "OpenAI" in session.ui_manager.get_message_content()
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_degraded_live_vendor_switch_keeps_consent(
    monkeypatch,
):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with (
        FakeLiveWSServer() as openai_server,
        FakeGeminiLiveServer() as gemini_server,
    ):
        openai_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=openai_server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        gemini_cfg = GeminiLiveSettings(
            api_key="local-only",
            model="gemini-live-duplex-1",
            voice="Kore",
            enable_google_search=True,
            base_url=gemini_server.base_url,
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, openai_cfg),
                "gemini-live": spec("gemini-live", GeminiLiveProvider, gemini_cfg),
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.consent_registry.snapshot.grants

            # Simulate degraded Live state where capture failed and _live_runtime was torn down.
            await session.live.teardown_live_mode()
            assert session.live.runtime is None

            await session.set_provider(ctx, "gemini-live")
            assert member.id in session.consent_registry.snapshot.grants
            assert session.bot_state.get_consented_user_ids() == {member.id}
            assert "Google Gemini" in session.ui_manager.get_message_content()
        finally:
            await session.cleanup()
