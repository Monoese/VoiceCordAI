"""Behavioural tests for GuildSession connect/provider validation and voice-channel routing."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.guild_session import GuildSession
from tests.support.providers import spec, specs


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
        assert "nope" not in reply
        for name, spec_entry in factories.items():
            assert (
                name in reply.split(": ")[1].rstrip(".").split(", ")
            ) is spec_entry.is_usable()
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_initialize_session_stops_before_voice_connect_when_ai_fails():
    guild = SimpleNamespace(id=2, voice_client=None, me=None)
    session = GuildSession(guild, MagicMock(), {})
    session.ai_coordinator.ensure_ready = AsyncMock(return_value=False)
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
