"""Every input, raced with an "Alexa" on its way and with a 🎙️ that is still lit."""

import pytest
import pytest_asyncio

from src.bot.session.conversation_memory import Line
from src.bot.session.live_policy import LiveWindowState
from tests.support.inputs import (
    BOTH,
    INPUTS,
    Server,
    driven,
    inputs_in_the_source,
)
from tests.support.sessions import wait_until
from tests.support.shared_call import ALICE, BOB, CAROL

pytestmark = pytest.mark.asyncio

every_input = pytest.mark.parametrize("what", INPUTS)
no_connection_needed = pytest.mark.parametrize(
    "what", [name for name, each in INPUTS.items() if not each.needs_connection]
)


@pytest_asyncio.fixture
async def shared(monkeypatch):
    server = await Server.open(monkeypatch, manual=False)
    yield server
    await server.close()


@pytest_asyncio.fixture
async def manual(monkeypatch):
    server = await Server.open(monkeypatch, manual=True)
    yield server
    await server.close()


async def test_no_input_is_missing_here():
    assert {driven(key) for key in INPUTS} == inputs_in_the_source()


# ------------------------------------------------------------- a shared call
@every_input
@pytest.mark.parametrize("who", [ALICE, BOB])
async def test_a_word_said_before_it(shared, what, who):
    each = INPUTS[what]
    others = {CAROL} if each.needs_connection else set()
    for uid in others:
        await shared.room.click(uid)
    recognized = await shared.room.said_alexa(who)
    await each.drive(shared)
    await shared.settle()
    before = others | ({ALICE} if each.joins else set())
    assert shared.inside == before
    await recognized()
    assert shared.inside == before | ({who} & each.words)
    assert shared.over is each.ends_session
    if not shared.over:
        await shared.room.ear(who)
        await shared.room.say_alexa(who)
        assert who in shared.inside


@every_input
async def test_a_call_that_was_going_on(shared, what):
    each = INPUTS[what]
    for uid in BOTH:
        await shared.room.click(uid)
    await each.drive(shared)
    await shared.settle()
    assert shared.inside == each.call
    assert shared.over is each.ends_session
    if not shared.over:
        await shared.room.click(CAROL)
        assert shared.inside == each.call | {CAROL}


@every_input
async def test_who_still_hears_a_pending_result(shared, what):
    each = INPUTS[what]
    for uid in BOTH:
        await shared.room.ear(uid)
        await shared.room.say_alexa(uid)
    news = shared.session.deps.news
    ticket = news.expect(shared.session.conversation_memory.current)
    item = ticket.say(Line("assistant", "Pending result"))
    assert news.peek() is item and set(ticket.audience) == BOTH
    await each.drive(shared)
    await shared.settle()
    assert (set(ticket.audience) if news.valid(item) else set()) == each.audience


# ----------------------------------------------------- one person at a time
@no_connection_needed
@pytest.mark.parametrize("who", [ALICE, BOB])
async def test_a_word_said_before_it_to_a_model_with_turns(manual, what, who):
    each = INPUTS[what]
    recognized = await manual.room.said_alexa(who)
    await each.drive(manual)
    await manual.settle()
    before = ALICE if each.asks else None
    assert manual.speaker == before
    await recognized()
    assert manual.speaker == (before or (who if who in each.words else None))
    assert manual.over is each.ends_session


@every_input
@pytest.mark.parametrize("who", [ALICE, BOB])
async def test_a_turn_with_the_mic_still_on(manual, what, who):
    """One 🎙️ is one press: a repeated add must not start what this ended."""
    each = INPUTS[what]
    await manual.press_mic(who)
    await manual.turn_is_up(who)
    await each.drive(manual)
    await manual.settle()
    assert manual.over is each.ends_session
    assert manual.speaker == (who if who in each.turn else None)
    if who in each.turn or manual.over:
        return
    turns = manual.session.live.turns
    await wait_until(lambda: turns.state is LiveWindowState.STANDBY)
    await manual.press_mic(who)
    assert manual.speaker == (who if each.takes_mics_off else None)
    await manual.release_mic(who)
    await manual.settle()
    await wait_until(lambda: turns.state is LiveWindowState.STANDBY)
    await manual.press_mic(who)
    await manual.turn_is_up(who)
