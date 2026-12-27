"""Turn-based models: a stop also covers an "Alexa" the real detector has just found."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.audio import wakeword
from src.bot.session.live_policy import LiveWindowState
from tests.support import probe
from tests.support.ingress import write
from tests.support.live_sessions import live_session, open_call
from tests.support.shared_call import ALICE, BOB
from tests.support.stack import VOICE, HearsTheVoice

pytestmark = pytest.mark.asyncio
HERE = SimpleNamespace(channel=SimpleNamespace(id=7))
ELSEWHERE = SimpleNamespace(channel=SimpleNamespace(id=9))
NOWHERE = SimpleNamespace(channel=None)


@pytest_asyncio.fixture
async def stage(monkeypatch):
    monkeypatch.setattr(wakeword, "WakeWordModel", HearsTheVoice)
    session, provider = await live_session()
    session.guild.get_member = lambda uid: SimpleNamespace(
        id=uid, display_name=str(uid), name=str(uid), roles=[]
    )
    session.voice_connection.current_channel.return_value = SimpleNamespace(
        id=7, voice_states={ALICE: None, BOB: None}
    )
    yield session, provider
    provider.resolve_all()
    await session.cleanup()


async def hang_up(session):
    ctx = SimpleNamespace(
        author=SimpleNamespace(id=ALICE), send=AsyncMock(), defer=AsyncMock()
    )
    await session.live.hangup_live_window(ctx)


async def leave_and_return(session):
    alice = SimpleNamespace(id=ALICE)
    await session.handle_member_voice_update(alice, HERE, NOWHERE)
    await session.handle_member_voice_update(alice, NOWHERE, HERE)


async def move_away_and_back(session):
    alice = SimpleNamespace(id=ALICE)
    await session.handle_member_voice_update(alice, ELSEWHERE, HERE)


async def lose_voice(session):
    connected = session.voice_connection.is_connected
    connected.return_value = False
    await session.handle_voice_connection_update(7, None)
    connected.return_value = True
    await session.handle_voice_connection_update(None, 7)


async def lose_reader(session):
    session.deps.on_reader_stopped()


def wait_for_the_detector(pool, uid):
    """Blocks the loop on purpose, so the detector's callback has to wait."""
    deadline = time.monotonic() + 3
    while not probe.word_was_found(pool, uid):
        assert time.monotonic() < deadline, "The detector never answered"
        time.sleep(0.002)


async def said_alexa(session, uid):
    await session.handle_consent_reaction(uid, True)
    for seq in range(1, 9):
        sound = VOICE[seq % len(VOICE)]
        write(session.live.ingress, seq, uid=uid, ssrc=uid, sound=sound)
    wait_for_the_detector(session.live.wake_pool, uid)


PERSONAL = [hang_up, leave_and_return, move_away_and_back]


@pytest.mark.parametrize("stop", [None, *PERSONAL, lose_voice, lose_reader])
async def test_a_stop_covers_a_word_that_was_just_found(stage, stop):
    session, provider = stage
    await said_alexa(session, ALICE)
    if stop is not None:
        await stop(session)
    await asyncio.sleep(0.02)
    opened = session.live.runtime.state is not LiveWindowState.STANDBY
    assert opened is (stop is None)


@pytest.mark.parametrize("stop", PERSONAL)
async def test_a_personal_stop_leaves_the_word_of_somebody_else_alone(stage, stop):
    session, _ = stage
    await said_alexa(session, BOB)
    await stop(session)
    await asyncio.sleep(0.02)
    assert session.live.runtime.status.owner_user_id == BOB


@pytest.mark.parametrize("stop", PERSONAL)
async def test_a_personal_stop_leaves_the_turn_of_somebody_else_alone(stage, stop):
    session, provider = stage
    call = await open_call(session, provider, uid=BOB)
    await stop(session)
    assert not call.gated and session.live.runtime.status.owner_user_id == BOB
