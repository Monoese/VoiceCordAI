"""Offline Discord ownership and provider teardown failures."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from discord.ext import voice_recv

from src.ai_services.interface import LiveProvider
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState
from src.config.config import Config

MARKER = "private-control-plane-detail"
pytestmark = pytest.mark.asyncio


@pytest.fixture
def voice(monkeypatch):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    monkeypatch.setattr(
        "src.bot.session.voice_connection_manager.install_dave_receive_adapter",
        lambda: None,
    )
    output = MagicMock(stop=AsyncMock())
    guild = SimpleNamespace(voice_client=None)
    channel = SimpleNamespace(connect=AsyncMock(), name="target")
    client = MagicMock(spec=voice_recv.VoiceRecvClient)
    client.is_connected.return_value = True
    client.is_listening.return_value = False
    return VoiceConnectionManager(guild, output), client, channel


async def test_move_existing_receiver_starts_playback(voice):
    manager, client, channel = voice
    manager.guild.voice_client = client
    client.channel = object()
    assert await manager.connect_to_channel(channel)
    client.move_to.assert_awaited_once_with(channel)
    channel.connect.assert_not_awaited()
    manager.audio_playback_manager.start.assert_called_once()


async def test_cancelled_connect_owns_and_releases_half_open_client(voice):
    manager, client, channel = voice

    async def partial(**kwargs):
        manager.guild.voice_client = client
        raise asyncio.CancelledError

    channel.connect.side_effect = partial
    with pytest.raises(asyncio.CancelledError):
        await manager.connect_to_channel(channel)
    assert await manager.disconnect()
    assert await manager.disconnect()
    client.disconnect.assert_awaited_once_with(force=True)
    manager.audio_playback_manager.start.assert_not_called()


async def test_unregistered_client_cannot_start_playback(voice):
    manager, client, channel = voice
    channel.connect.return_value = client
    assert not await manager.connect_to_channel(channel)
    manager.audio_playback_manager.start.assert_not_called()


async def test_connect_failure_is_redacted(voice, caplog):
    manager, _, channel = voice
    channel.connect.side_effect = RuntimeError(MARKER)
    assert not await manager.connect_to_channel(channel)
    assert "(RuntimeError at " in caplog.text and MARKER not in caplog.text


async def test_shutdown_detaches_the_provider_even_if_closing_it_fails(
    monkeypatch, caplog
):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    coord = AIServiceCoordinator(BotState(), MagicMock(), {}, 1)
    provider = MagicMock(spec=LiveProvider)
    provider.aclose = AsyncMock(side_effect=ValueError(MARKER))
    coord.active_ai_service_manager = provider
    await coord.shutdown()
    await coord.shutdown()
    assert coord.active_ai_service_manager is None
    provider.suppress_callbacks.assert_called_once()
    provider.aclose.assert_awaited_once()
    assert "(ValueError at " in caplog.text and MARKER not in caplog.text
