"""Behavioural tests for GuildSession connect/provider validation and voice-channel routing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.guild_session import GuildSession
from src.bot.state import BotStateEnum
from tests.support.providers import spec, specs
from tests.support.sessions import make_turn_session


@pytest.mark.asyncio
async def test_set_provider_unknown_name_lists_every_valid_provider():
    factories = specs(
        spec("openai", factory=MagicMock()),
        spec("gemini", factory=MagicMock()),
        spec("openai-live", factory=MagicMock()),
    )
    guild = SimpleNamespace(id=1, voice_client=None)
    session = GuildSession(guild, MagicMock(), factories)
    ctx = SimpleNamespace(send=AsyncMock())
    try:
        await session.set_provider(ctx, "nope")

        ctx.send.assert_awaited_once()
        reply = ctx.send.await_args.args[0]
        assert "nope" in reply
        for name in factories:
            assert name in reply
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_initialize_session_stops_before_voice_connect_when_ai_fails():
    guild = SimpleNamespace(id=2, voice_client=None, me=None)
    session = GuildSession(guild, MagicMock(), {})
    session.ai_coordinator.ensure_connected = AsyncMock(return_value=False)
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    voice_channel = SimpleNamespace(id=99)
    ctx = SimpleNamespace(
        guild=guild,
        channel=SimpleNamespace(id=100),
        author=SimpleNamespace(voice=SimpleNamespace(channel=voice_channel)),
        send=AsyncMock(),
    )
    try:
        assert await session.initialize_session(ctx) is False
        session.voice_connection.connect_to_channel.assert_not_awaited()
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_ptt_falls_back_to_member_voice_channel_when_voice_states_absent():
    session = await make_turn_session()
    bot_channel = SimpleNamespace(id=7)  # intentionally no voice_states attribute
    other_channel = SimpleNamespace(id=8)
    session.voice_connection.current_channel = MagicMock(return_value=bot_channel)
    try:
        other_member = SimpleNamespace(
            id=10, display_name="Other", voice=SimpleNamespace(channel=other_channel)
        )
        await session.handle_pushtotalk_reaction(10, True, other_member)
        assert session.bot_state.current_state is BotStateEnum.STANDBY

        same_member = SimpleNamespace(
            id=11, display_name="Same", voice=SimpleNamespace(channel=bot_channel)
        )
        await session.handle_pushtotalk_reaction(11, True, same_member)
        assert session.bot_state.current_state is BotStateEnum.RECORDING
        assert session.bot_state.authority_user_id == 11
    finally:
        await session.cleanup()
