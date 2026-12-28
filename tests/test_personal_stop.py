"""A person's own stop also covers an "Alexa" that is still being recognized."""

from types import SimpleNamespace

import pytest
import pytest_asyncio

from src.config.config import Config
from tests.support.commands import Menu, command_bot, text_command
from tests.support.ingress import write
from tests.support.live_harness import MANUAL_CAPS, FakeProvider
from tests.support.live_sessions import open_call
from tests.support.providers import spec
from tests.support.sessions import Click
from tests.support.shared_call import ALICE, BOB
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def room(monkeypatch):
    room = await Room.open(monkeypatch)
    yield room
    await room.close()


async def hang_up(room):
    await room.command(ALICE, room.session.live.hangup_live_window)


async def press_leave(room):
    await room.click(ALICE, "Leave")


async def leave_and_return(room):
    await room.leave_voice(ALICE)
    await room.leave_voice(ALICE, back=True)


async def move_away_and_back(room):
    """Both at once: discord.py drops the first event and reports B -> A."""
    await room.session.handle_member_voice_update(
        room.people[ALICE],
        SimpleNamespace(channel=SimpleNamespace(id=99)),
        SimpleNamespace(channel=room.channel),
    )


STOPS = [hang_up, press_leave, leave_and_return, move_away_and_back]


@pytest.mark.parametrize("stop", STOPS)
@pytest.mark.parametrize("bob_talks", [False, True])
async def test_a_stop_covers_a_word_still_being_recognized(room, stop, bob_talks):
    if bob_talks:
        await room.click(BOB)
    recognized = await room.said_alexa(ALICE)
    await stop(room)
    await recognized()
    assert room.inside == ({BOB} if bob_talks else set())
    await room.say_alexa(ALICE)  # A new one works.
    assert ALICE in room.inside


@pytest.mark.parametrize("stop", STOPS)
async def test_a_stop_leaves_the_word_of_somebody_else_alone(room, stop):
    recognized = await room.said_alexa(BOB)
    await stop(room)
    await recognized()
    assert room.inside == {BOB}


@pytest.mark.parametrize("stop", STOPS)
async def test_a_stop_ends_the_call_for_one_person(room, stop):
    await room.click(ALICE)
    await room.click(BOB)
    await stop(room)
    assert room.inside == {BOB}


async def test_a_new_detector_ignores_what_arrived_before_it(room):
    """Packets wait in the decoder while somebody leaves and returns."""
    await room.ear(ALICE)
    live = room.session.live
    write(live.ingress, 1, uid=ALICE, ssrc=ALICE)
    late = live.wake_pool.scans[ALICE].last_at
    await leave_and_return(room)
    scan = live.wake_pool.scans[ALICE]
    assert scan.started_at > late and scan.last_at > late


@pytest.mark.parametrize("menu", [True, False])
async def test_whoever_only_added_the_ear_may_hang_up_without_access(
    room, monkeypatch, menu
):
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", {42})
    room.people[ALICE].roles = [SimpleNamespace(id=42)]
    recognized = await room.said_alexa(ALICE)
    room.people[ALICE].roles = []
    bot = await command_bot(session=room.session)
    if menu:
        request = Menu(room.people[ALICE])
        await request.invoke(bot, room.session.guild, "hangup")
        answer = request.answer
    else:
        reply = await text_command(
            bot, room.session.guild, room.people[ALICE], "hangup"
        )
        answer = reply.await_args.args[0]
    assert "not in the call" in answer
    room.people[ALICE].roles = [SimpleNamespace(id=42)]
    await recognized()
    assert not room.inside


async def test_the_word_of_somebody_who_lost_access_calls_nobody(room, monkeypatch):
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", {42})
    for uid in (ALICE, BOB):
        room.people[uid].roles = [SimpleNamespace(id=42)]
    await room.click(BOB)
    await room.ear(ALICE)
    for uid in (ALICE, BOB):
        room.people[uid].roles = []
    await room.say_alexa(ALICE)
    assert room.inside == {BOB}  # Losing access throws nobody out of a call.
    assert "not on the list" in room.told[-1]


async def test_leave_on_an_old_card_stops_a_turn_too(room):
    """A click can cross the edit that takes the button away."""
    session = room.session
    manual = FakeProvider(session.consent_registry)
    manual.capabilities = MANUAL_CAPS
    session.ai_coordinator.provider_specs["openai"] = spec(
        "openai", factory=lambda **_: manual
    )
    old_card = SimpleNamespace(view=session.ui_manager.make_buttons())
    await session.set_provider(room.ctx, "openai")
    call = await open_call(session, manual, uid=ALICE)
    click = Click(room.people[ALICE])
    await click.press(old_card, "Leave")
    assert call.gated and "not in the call" in click.answer
