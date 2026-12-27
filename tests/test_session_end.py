"""However a session ends, everything stops at once: before a lock, a notice or an ack."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.events import WindowClosedEvent
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from src.bot.cogs.voice_cog import VoiceCog
from src.config.config import Config
from tests.support import probe
from tests.support.fake_runner import FakeRunner
from tests.support.live_harness import closed_result
from tests.support.live_sessions import ask, live_session, open_call
from tests.support.sessions import Click, make_session, wait_until

pytestmark = pytest.mark.asyncio
OWNER = SimpleNamespace(id=99, roles=[])


@pytest.mark.parametrize("end", ["fence_control_lost", "fence_cleanup"])
async def test_a_waiting_task_cannot_start_once_the_session_ends(end, monkeypatch):
    monkeypatch.setattr(Config, "TASK_APPROVAL", "owner")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({OWNER.id}))
    session = await make_session(task_owner_id=OWNER.id)
    board, runner, cards = session.board, FakeRunner(), []
    board.runner = runner

    async def post(content, *, view, **_):
        card = SimpleNamespace(content=content, view=view, edit=AsyncMock())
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
    assert click.answer == "This task has ended."
    await board.wait_settled()
    assert not runner.jobs
    await session.cleanup()


@pytest.mark.parametrize("end", ["fence_control_lost", "fence_cleanup"])
async def test_an_answer_that_outlived_its_connection_stops_too(end):
    session, provider = await live_session()
    call = await open_call(session, provider)
    await ask(session, call)
    output = session.audio_playback_manager
    output.active_handle = PlaybackStreamHandle(
        "reply", 7, (24000, 1), OutputProfile.LIVE
    )
    epoch = session.live.runtime.window_epoch
    provider.sink()(WindowClosedEvent(epoch, 1, closed_result("expired")))
    await session.wait_quiescent()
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
    assert call.gated and not session.consent_registry.snapshot.permits
    await session.cleanup()


def _cog(session) -> VoiceCog:
    cog = VoiceCog(MagicMock(), {})
    probe.cog_sessions(cog)[session.guild.id] = session
    return cog


async def test_an_automatic_end_is_silent_before_it_says_goodbye(monkeypatch):
    monkeypatch.setattr(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.01)
    session, provider = await live_session()
    call = await open_call(session, provider)
    posting, posted = asyncio.Event(), asyncio.Event()

    async def slow(_text):
        posting.set()
        await posted.wait()

    session.send_notice = AsyncMock(side_effect=slow)
    cog = _cog(session)
    session.guild.voice_client = SimpleNamespace(
        channel=SimpleNamespace(voice_states={})
    )
    session.guild.me = None
    timer = probe.start_empty_channel_timer(cog, session.guild)
    await asyncio.wait_for(posting.wait(), 2)
    assert call.gated
    await session.handle_pushtotalk_reaction(1, False)
    await session.handle_pushtotalk_reaction(1, True)
    assert not session.consent_registry.snapshot.permits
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
