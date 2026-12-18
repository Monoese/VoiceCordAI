"""Shared builders for offline ``GuildSession`` tests.

Copied from ``tests/test_wave12_contracts.py`` (``provider``/``live``/``drain``)
and ``tests/test_ux_polish_contracts.py`` (``_flush_background_notices``).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.ai_services.interface import TurnSendResult
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotStateEnum

PCM = bytes(9600)  # 200 ms, 24 kHz mono


def fake_turn_provider():
    return SimpleNamespace(
        is_connected=lambda: True,
        processing_audio_format=(24000, 1),
        connect=AsyncMock(return_value=True),
        disconnect=AsyncMock(),
        cancel_ongoing_response=AsyncMock(return_value=True),
        suppress_callbacks=MagicMock(),
        suppress_owner=MagicMock(return_value=None),
        send_audio_turn=AsyncMock(return_value=TurnSendResult.SENT),
    )


async def make_turn_session(manager=None):
    guild = SimpleNamespace(id=1, voice_client=None)
    session = GuildSession(guild, MagicMock(), {})
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(
        return_value=SimpleNamespace(id=7, voice_states={1: None})
    )
    session.voice_connection.stop_playback = MagicMock()
    session.ai_coordinator.active_ai_service_manager = manager or fake_turn_provider()
    session._audio_processor.convert = AsyncMock(return_value=PCM)
    session.send_notice = AsyncMock()
    session._audio_sink = MagicMock()
    session._audio_sink.stop_and_get_audio.return_value = PCM
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.set_active_ai_provider_name("openai")
    return session


async def drain_turns(session):
    while session._turn_tasks or session._control_tasks:
        await asyncio.gather(
            *(t for _, t in session._turn_tasks.values()),
            *session._control_tasks,
            return_exceptions=True,
        )


async def flush_background(session) -> None:
    tasks = list(session._background_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
