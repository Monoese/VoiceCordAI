"""Shared builders for offline ``GuildSession`` tests."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.bot.session.guild_session import GuildSession
from tests.support.settings import OfflineGuild
from src.bot.tasks.task_board import TaskBoard
from src.bot.state import BotStateEnum
from tests.support.live_harness import FakeOutput, FakeProvider


def bare_board(guild_id):
    return TaskBoard(OfflineGuild(guild_id, lambda _: None, None), None, ready=False)


def session_with_board(
    guild, bot, provider_specs, *, task_owner_id=None, clock=time.monotonic
):
    guild.unavailable = False
    bot.get_guild = MagicMock(return_value=guild)
    board = TaskBoard(
        OfflineGuild(guild.id, lambda gid: bot.get_guild(gid), task_owner_id),
        None,
        ready=True,
        clock=clock,
    )
    return GuildSession(guild, bot, provider_specs, board=board, clock=clock)


def attached_board(deps, runner, *, owner_id):
    board = TaskBoard(
        OfflineGuild(deps.guild.id, deps.bot.get_guild, owner_id),
        runner,
        ready=True,
        clock=deps.news.clock,
    )
    board.attach(deps.news, deps.memory, deps.ui)
    return board


async def make_session(
    provider=None, *, task_owner_id=None, clock=time.monotonic, board=None
) -> GuildSession:
    """A connected session in STANDBY whose capture has not been started."""
    guild = SimpleNamespace(
        id=1,
        filesize_limit=10 * 1024**2,
        voice_client=None,
        me=SimpleNamespace(voice=SimpleNamespace(mute=False)),
    )
    session = (
        GuildSession(board.access.guild, MagicMock(), {}, board=board, clock=clock)
        if board
        else session_with_board(
            guild, MagicMock(), {}, task_owner_id=task_owner_id, clock=clock
        )
    )
    session.origin_channel_id = 7
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(
        return_value=SimpleNamespace(id=7, voice_states={1: None})
    )
    session.voice_connection.stop_playback = MagicMock()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    session.voice_connection.audio_playback_manager = FakeOutput()
    if provider is None:
        provider = FakeProvider(session.consent_registry)
    session.ai_coordinator.active_ai_service_manager = provider
    session.send_notice = session.notices.send_notice = AsyncMock()
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.set_active_ai_provider_name("openai-live")
    return session


def grant_token(session: GuildSession, user_id: int) -> int | None:
    grant = session.consent_registry.snapshot.grants.get(user_id)
    return None if grant is None else grant.token


def make_guild_and_channel(
    guild_id: int = 5001, channel_id: int = 7001, user_id: int = 42
):
    guild = MagicMock()
    guild.id = guild_id
    guild.filesize_limit = 10 * 1024**2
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

    async def _send(content: str, *, view=None):
        msg_counter[0] += 1
        msg = MagicMock()
        msg.id = msg_counter[0]
        msg.content = content
        msg.view = view
        msg.channel = text_channel
        msg.add_reaction = AsyncMock()
        msg.remove_reaction = AsyncMock()
        msg.edit = AsyncMock()
        msg.delete = AsyncMock()
        return msg

    text_channel.send = AsyncMock(side_effect=_send)
    return guild, voice_channel, text_channel, member, vc


class Click:
    """What Discord hands to a button: who pressed it, and two ways to answer."""

    def __init__(self, user):
        self.user = user
        self.message = None
        self.guild_id = 1
        self.private = True
        self.response = SimpleNamespace(defer=AsyncMock(), send_message=AsyncMock())
        self.followup = SimpleNamespace(send=AsyncMock())

    async def press(self, message, label):
        (button,) = (b for b in message.view.children if b.label == label)
        assert not message.view.is_finished(), "Discord knows no such button any more"
        self.message = message
        self.guild_id = 1
        await button.callback(self)

    @property
    def answer(self):
        """What only this person got to read."""
        sent = [
            *self.response.send_message.await_args_list,
            *self.followup.send.await_args_list,
        ]
        assert all(call.kwargs["ephemeral"] is self.private for call in sent)
        (call,) = sent
        return call.args[0] if call.args else call.kwargs["content"]


async def wait_until(predicate, *, limit_s: float = 4.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.02)


def hold_staging(session) -> tuple[asyncio.Event, asyncio.Event]:
    """Park the next `/set` off-lock, before its candidate exists."""
    entered, release = asyncio.Event(), asyncio.Event()

    prepare = session.ai_coordinator.prepare_candidate_provider

    async def stage(*args):
        entered.set()
        await release.wait()
        return await prepare(*args)

    session.ai_coordinator.prepare_candidate_provider = stage
    return entered, release
