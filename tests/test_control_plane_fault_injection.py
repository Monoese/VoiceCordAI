"""Offline Discord ownership and Turn reconnect/teardown failures."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from discord.ext import voice_recv

from src.ai_services.interface import TurnSendResult
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState
from src.config.config import Config
from tests.support.fakes import FakeTurnManager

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
    assert "RuntimeError, ref=" in caplog.text and MARKER not in caplog.text


@pytest.mark.parametrize(
    "scenario, expected",
    [
        ("recover", TurnSendResult.SENT),
        ("timeout", TurnSendResult.FAILED),
        ("disconnected", TurnSendResult.FAILED),
        ("abort_before", TurnSendResult.ABORTED),
        ("abort_during", TurnSendResult.ABORTED),
        ("switch", TurnSendResult.ABORTED),
        ("format", TurnSendResult.FAILED),
    ],
)
async def test_reconnect_rechecks_abort_identity_and_format(scenario, expected):
    coord = AIServiceCoordinator(BotState(), MagicMock(), {}, 1)
    manager = FakeTurnManager(connected=False)
    coord.active_ai_service_manager = manager
    aborted = scenario == "abort_before"

    async def reconnect():
        nonlocal aborted
        aborted = scenario == "abort_during"
        if scenario == "switch":
            coord.active_ai_service_manager = FakeTurnManager()
        manager.connected = scenario != "disconnected"
        return scenario != "timeout"

    manager.wait_for_quarantine_reconnect = AsyncMock(side_effect=reconnect)
    fmt = (16000, 1) if scenario == "format" else (24000, 1)
    result = await coord.send_audio_turn(
        b"pcm", fmt, manager=manager, should_abort=lambda: aborted
    )
    assert result is expected
    assert manager.wait_for_quarantine_reconnect.await_count == (
        scenario != "abort_before"
    )
    assert manager.send_audio_turn.await_count == (expected is TurnSendResult.SENT)
    if scenario == "switch":
        coord.active_ai_service_manager.send_audio_turn.assert_not_awaited()


async def test_shutdown_detaches_and_closes_despite_disconnect_failure(
    monkeypatch, caplog
):
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    coord = AIServiceCoordinator(BotState(), MagicMock(), {}, 1)
    manager = FakeTurnManager()
    coord.active_ai_service_manager = manager
    manager.disconnect.side_effect = RuntimeError(MARKER)
    manager.aclose.side_effect = ValueError(MARKER)
    await coord.shutdown()
    await coord.shutdown()
    assert coord.active_ai_service_manager is None
    manager.suppress_callbacks.assert_called_once()
    manager.disconnect.assert_awaited_once()
    manager.aclose.assert_awaited_once()
    assert "RuntimeError, ref=" in caplog.text and "ValueError, ref=" in caplog.text
    assert MARKER not in caplog.text
