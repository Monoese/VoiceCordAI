"""What stops everybody also covers every "Alexa" that is still being recognized."""

import asyncio

import pytest
import pytest_asyncio

from src.core.preferences import SessionPreferences
from tests.support.sessions import wait_until
from tests.support.shared_call import ALICE, BOB
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def room(monkeypatch):
    room = await Room.open(monkeypatch)
    yield room
    await room.close()


async def voice(room, connected):
    room.session.voice_connection.is_connected.return_value = connected
    hop = (None, 7) if connected else (7, None)
    await room.session.handle_voice_connection_update(*hop)
    await room.settle()


async def test_a_lost_voice_link_covers_earlier_words(room):
    recognized = await room.said_alexa(ALICE)
    await voice(room, False)
    await voice(room, True)
    await recognized()
    assert not room.inside
    await room.say_alexa(ALICE)
    assert room.inside == {ALICE}


async def test_a_lost_voice_link_does_not_wait_for_the_action_lock(room):
    await room.click(BOB)
    recognized = await room.said_alexa(ALICE)
    room.session.voice_connection.is_connected.return_value = False
    async with room.session.deps.lock:
        lost = asyncio.create_task(room.session.handle_voice_connection_update(7, None))
        await asyncio.sleep(0)
        assert not room.inside
    await lost
    await voice(room, True)
    await recognized()
    assert not room.inside
    (post,) = room.told  # Whoever was in the call still learns that it ended.
    assert "The call has ended" in post


async def test_a_dead_reader_covers_earlier_words(room):
    before = room.session.live.wake_pool.scans
    recognized = await room.said_alexa(ALICE)
    serial = before[ALICE].serial
    room.session.deps.on_reader_stopped()
    assert before[ALICE].invalid_through > serial
    await recognized()
    assert not room.inside


def set_provider(room):
    return room.session.set_provider(room.ctx, "gemini-live")


def set_brain(room):
    preferences = SessionPreferences("openai-live", "local")
    room.session.ai_coordinator.preferences = preferences
    return room.session.switcher.set_brain(room.ctx, "cloud")


@pytest.mark.parametrize("change", [set_provider, set_brain])
@pytest.mark.parametrize("disposing", [False, True])
async def test_a_switch_covers_earlier_words(room, change, disposing):
    """Both fake models use one sample rate, so the detectors go on meanwhile."""
    await room.click(BOB)
    old = room.vendor
    if not disposing:
        recognized = await room.said_alexa(ALICE)
    old.may_close.clear()
    switch = asyncio.create_task(change(room))
    await wait_until(lambda: room.session.flags.switching_provider)
    if disposing:
        recognized = await room.said_alexa(ALICE)
    old.may_close.set()
    await switch
    await room.settle()
    await recognized()
    assert room.inside == {BOB}
    await room.say_alexa(ALICE)
    assert room.inside == {ALICE, BOB}


async def test_a_switch_does_not_resume_what_a_lost_gateway_suspended(room):
    await room.ear(ALICE)
    old = room.vendor
    old.may_close.clear()
    await room.click(BOB)
    switch = asyncio.create_task(room.session.set_provider(room.ctx, "gemini-live"))
    await wait_until(lambda: room.session.flags.switching_provider)
    room.session.live.suspend_wake()
    old.may_close.set()
    await switch
    scan = room.session.live.wake_pool.scans[ALICE]
    serial = scan.serial
    await room.talk(ALICE, frames=2)
    assert scan.serial == serial and not scan.pending


@pytest.mark.parametrize("held", [False, True])
async def test_the_end_sound_waits_for_the_link_to_return(room, held):
    """discord.py still says `connected` until its own disconnect has finished."""
    await room.click(BOB)
    room.cues.clear()
    lock = room.session.deps.lock
    if held:
        await lock.acquire()
    lost = asyncio.create_task(room.session.handle_voice_connection_update(7, None))
    await room.settle()
    room.session.voice_connection.is_connected.return_value = False
    if held:
        lock.release()
    await lost
    await room.settle()
    assert not room.cues
    await voice(room, True)
    assert room.cues == ["live_end"]
