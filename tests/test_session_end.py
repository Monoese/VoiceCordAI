"""Session end stops voice before a lock, notice or ack. Guild tasks survive."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from src.audio.contracts import PlaybackStreamHandle
from src.audio.output import OutputController
from src.bot.cogs import voice_cog
from src.bot.cogs.voice_cog import VoiceCog
from tests.support.sessions import session_with_board
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from tests.support.settings import Scenario
from src.config.config import Config
from src.exceptions import StateTransitionError
from tests.support import probe
from tests.support.fake_runner import FakeRunner
from tests.support.live_sessions import live_session, open_call
from tests.support.sessions import (
    Click,
    make_guild_and_channel,
    make_session,
    wait_until,
)

pytestmark = pytest.mark.asyncio
OWNER = SimpleNamespace(id=99, roles=[])


@pytest.mark.parametrize("end", ["fence_control_lost", "fence_cleanup"])
async def test_a_waiting_task_can_start_after_the_session_ends(end, monkeypatch):
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({OWNER.id}))
    session = await make_session(task_owner_id=OWNER.id)
    board, runner, cards = session.board, FakeRunner(), []
    board.runner = runner

    async def post(content, *, view, **_):
        card = SimpleNamespace(
            id=100,
            created_at=discord.utils.utcnow(),
            edited_at=None,
            content=content,
            view=view,
            edit=AsyncMock(),
            reply=AsyncMock(
                return_value=SimpleNamespace(
                    id=101, jump_url="https://discord.com/channels/1/7/101"
                )
            ),
        )
        cards.append(card)
        return card

    channel = SimpleNamespace(id=7, send=AsyncMock(side_effect=post))
    session.ui_manager.standby_message = SimpleNamespace(
        id=42, channel=channel, delete=AsyncMock()
    )
    assert board.submit("a", "Count the files", fresh_speech=True)[0]
    await wait_until(lambda: cards)

    getattr(session, end)()
    click = Click(OWNER)
    await click.press(cards[0], "Run")
    assert click.answer == "Approved."
    await session.cleanup()
    job = await runner.started()
    assert not job.abort
    await board.aclose()
    assert job.abort and job.closed


@pytest.mark.parametrize("end", ["fence_control_lost", "fence_cleanup"])
async def test_an_answer_that_outlived_its_connection_stops_too(end):
    session, provider = await live_session()
    call = await open_call(session, provider)
    output = session.audio_playback_manager
    output.active_handle = PlaybackStreamHandle("reply", 7, (24000, 1))
    assert session.live.runtime.stop_user(1)
    await session.wait_quiescent()
    assert call.gated
    stopped = session.voice_connection.stop_playback
    stopped.assert_not_called()

    getattr(session, end)()
    stopped.assert_called()
    await session.cleanup()


@pytest.mark.parametrize("end", ["fence_control_lost", "fence_cleanup"])
async def test_an_open_call_is_gated_before_any_await(end):
    session, provider = await live_session()
    call = await open_call(session, provider)
    getattr(session, end)()
    assert call.gated and not session.consent_registry.snapshot.calls
    await session.cleanup()


def _cog(session) -> VoiceCog:
    cog = VoiceCog(MagicMock(), {})
    probe.cog_sessions(cog)[session.guild.id] = session
    return cog


async def test_an_empty_room_is_silent_before_cleanup(monkeypatch):
    monkeypatch.setattr(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.01)
    session, provider = await live_session()
    call = await open_call(session, provider)
    posting, posted = asyncio.Event(), asyncio.Event()

    cleanup = session.ui_manager.cleanup

    async def slow():
        posting.set()
        await posted.wait()
        await cleanup()

    session.ui_manager.cleanup = slow
    cog = _cog(session)
    session.guild.voice_client = SimpleNamespace(
        channel=SimpleNamespace(voice_states={})
    )
    session.guild.me = None
    timer = probe.start_empty_channel_timer(cog, session.guild)
    await asyncio.wait_for(posting.wait(), 2)
    assert call.gated
    assert session.flags.closed or session.flags.control_lost
    assert not session.consent_registry.snapshot.calls
    posted.set()
    await timer
    assert session.is_cleaned_up


async def test_removal_from_the_server_does_not_wait_for_the_lock():
    session, provider = await live_session()
    call = await open_call(session, provider)
    cog = _cog(session)
    async with probe.cog_session_lock(cog, session.guild.id):
        removed = asyncio.create_task(cog.on_guild_remove(session.guild))
        await asyncio.sleep(0)
        assert call.gated and session.is_closed
    await removed
    assert session.is_cleaned_up


async def test_a_replaced_server_ends_its_session_before_discord_is_ready():
    """discord.py sends `connect` with the new servers, and `ready` seconds later."""
    session, provider = await live_session()
    call = await open_call(session, provider)
    cog = _cog(session)
    cog.bot.get_guild.return_value = session.guild
    await cog.on_connect()
    assert not call.gated
    cog.bot.get_guild.return_value = SimpleNamespace(id=session.guild.id)
    await cog.on_connect()
    assert call.gated
    await wait_until(lambda: session.is_cleaned_up)


@pytest.mark.parametrize("command", ["set", "brain"])
async def test_a_failed_switch_is_silent_before_it_answers(command):
    """Also when Discord refuses the answer."""
    session, provider = await live_session()
    call = await open_call(session, provider)
    cog = _cog(session)
    error = AsyncMock(side_effect=StateTransitionError("x"))
    session.set_provider = session.switcher.set_brain = error
    gated = []

    async def send(_text):
        gated.append(call.gated)
        raise RuntimeError("refused")

    session.ai_coordinator = SimpleNamespace(active_spec=object())
    ctx = SimpleNamespace(guild=session.guild, send=send)
    callback = getattr(
        cog, "set_provider_command" if command == "set" else "brain_command"
    )
    session.ai_coordinator.shutdown = AsyncMock()
    await callback.callback(cog, ctx, "openai-live" if command == "set" else "cloud")
    assert gated == [True] and session.is_cleaned_up


async def test_an_error_in_an_event_stops_everything_before_it_waits():
    session, provider = await live_session()
    call = await open_call(session, provider)
    cog = _cog(session)
    session.interaction_handler.handle_raw_reaction = AsyncMock(
        side_effect=StateTransitionError("x")
    )
    async with probe.cog_session_lock(cog, session.guild.id):
        event = asyncio.create_task(
            cog.on_raw_reaction_add(SimpleNamespace(guild_id=session.guild.id))
        )
        await asyncio.sleep(0)
        assert call.gated and session.is_closed
    await event
    assert session.is_cleaned_up


@pytest.mark.parametrize("cause", ["moved", "replaced"])
async def test_a_connect_that_loses_its_session_says_why(cause):
    """It holds the guild lock, so the ending that knows the reason comes too late."""
    guild, voice, text, member, client = make_guild_and_channel()
    client.disconnect = AsyncMock()
    guild.voice_client = client
    bot = MagicMock()
    bot.user.id = 99
    cog = VoiceCog(bot, {})
    session = session_with_board(guild, bot, {})
    session.notices.check_permissions = AsyncMock(return_value=True)
    session.ai_coordinator.ensure_ready = AsyncMock(return_value=True)
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.switcher.initialize_capture = AsyncMock(return_value=True)
    posting, posted = asyncio.Event(), asyncio.Event()

    async def create(_channel):
        posting.set()
        await posted.wait()
        return True

    session.ui_manager.create = create
    ctx = SimpleNamespace(guild=guild, author=member, channel=text, send=AsyncMock())
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        connect = asyncio.create_task(cog.connect_command.callback(cog, ctx))
        await asyncio.wait_for(posting.wait(), 2)
        if cause == "moved":
            event = cog.on_voice_state_update(
                SimpleNamespace(id=99, guild=guild),
                SimpleNamespace(channel=voice),
                SimpleNamespace(channel=SimpleNamespace(id=1), mute=False, deaf=False),
            )
        else:
            bot.get_guild.return_value = object()
            event = cog.on_connect()
        event = asyncio.create_task(event)
        await wait_until(lambda: session.is_closed)
        posted.set()
        await asyncio.wait_for(asyncio.gather(connect, event), 2)
    await cog.cog_unload()
    (answer,) = (call.args[0] for call in ctx.send.await_args_list)
    assert ("I was moved" if cause == "moved" else "reset the connection") in answer


@pytest.mark.parametrize("connected", [True, False])
async def test_only_connect_may_fetch_the_bot_from_another_channel(connected):
    """Also while a switch has no runtime for a moment."""
    session = await make_session()
    if not connected:
        await session.bot_state.reset_to_idle()
    assert session.live.runtime is None
    assert await session.handle_voice_connection_update(8, 7) is connected
    assert session.flags.control_lost is connected
    await session.cleanup()


async def test_unload_in_the_tick_in_which_a_cleanup_ends(monkeypatch):
    """The finished task is still listed; waiting only for it never yields."""
    cog = VoiceCog(MagicMock(), {})
    tasks = probe.cog_cleanup_tasks(cog)
    task = asyncio.create_task(asyncio.sleep(0))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    gather, calls = asyncio.gather, []

    def bounded(*args, **kwargs):
        calls.append(args)
        assert len(calls) < 5, "cog_unload never lets the loop run"
        return gather(*args, **kwargs)

    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert task.done() and task in tasks
    monkeypatch.setattr(voice_cog.asyncio, "gather", bounded)
    await cog.cog_unload()


async def test_an_ending_session_silences_a_sound_that_is_playing():
    """Read by the player as Discord's audio thread does, without a stream."""
    guild, *_ = make_guild_and_channel()
    output = OutputController(guild)
    connection = VoiceConnectionManager(guild, output)
    output.source.set_cue(b"\x01\x02" * (48000 * 2 // 10))
    assert output.is_playing_cue() and any(output.source.read())
    connection.stop_playback()
    assert not output.is_playing_cue() and not any(output.source.read())
