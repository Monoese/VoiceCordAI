"""Shared builders for offline ``GuildSession`` tests."""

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


async def drain_turns(session: GuildSession) -> None:
    await session.wait_quiescent()


async def flush_background(session: GuildSession) -> None:
    await session.wait_quiescent()


def make_guild_and_channel(
    guild_id: int = 5001, channel_id: int = 7001, user_id: int = 42
):
    guild = MagicMock()
    guild.id = guild_id
    guild.name = "LiveTestGuild"
    member = MagicMock()
    member.id = user_id
    member.display_name = "Alice"
    member.name = "Alice"
    voice_channel = MagicMock()
    voice_channel.id = channel_id
    voice_channel.voice_states = {user_id: MagicMock()}
    member.voice = SimpleNamespace(channel=voice_channel)
    guild.get_member = MagicMock(
        side_effect=lambda uid: member if uid == user_id else None
    )

    vc = MagicMock()
    vc.is_connected.return_value = True
    vc.channel = voice_channel
    vc.is_playing.return_value = False
    vc.is_paused.return_value = False
    vc.source = None

    def _play(source, after=None):
        vc.source = source
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False
        vc._after = after

    def _pause():
        vc.is_playing.return_value = False
        vc.is_paused.return_value = True

    def _resume():
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False

    def _stop():
        vc.is_playing.return_value = False
        vc.is_paused.return_value = False
        vc.source = None

    listening = {"on": False}

    def _listen(sink, after=None):
        if listening["on"]:
            import discord as _discord

            raise _discord.ClientException("Already receiving audio.")
        listening["on"] = True

    def _stop_listening():
        listening["on"] = False

    vc.play = MagicMock(side_effect=_play)
    vc.pause = MagicMock(side_effect=_pause)
    vc.resume = MagicMock(side_effect=_resume)
    vc.stop = MagicMock(side_effect=_stop)
    vc.is_listening = MagicMock(side_effect=lambda: listening["on"])
    vc.stop_listening = MagicMock(side_effect=_stop_listening)
    vc.listen = MagicMock(side_effect=_listen)
    guild.voice_client = vc

    text_channel = MagicMock()
    text_channel.id = 8001
    text_channel.parent_id = None
    msg_counter = [100]

    async def _send(content: str):
        msg_counter[0] += 1
        msg = MagicMock()
        msg.id = msg_counter[0]
        msg.content = content
        msg.channel = text_channel
        msg.add_reaction = AsyncMock()
        msg.edit = AsyncMock()
        msg.delete = AsyncMock()
        return msg

    text_channel.send = AsyncMock(side_effect=_send)
    return guild, voice_channel, text_channel, member, vc


async def wait_until(predicate, *, limit_s: float = 4.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.02)
