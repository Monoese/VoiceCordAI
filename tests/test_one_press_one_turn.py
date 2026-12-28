"""Adding 🎙️ is one press. Only taking it off makes the next one possible."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.ai_services.events import WindowClosedEvent
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from src.bot.session import link_recovery
from src.bot.session.live_policy import LiveWindowState
from src.config.config import Config
from tests.support import probe
from tests.support.live_harness import FakeClock, chunk, closed_result
from tests.support.live_sessions import Card, ask, live_session, open_call
from tests.support.sessions import wait_until
from tests.support.shared_call import ALICE, BOB
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio
S = LiveWindowState


def context(uid=ALICE):
    return SimpleNamespace(
        author=SimpleNamespace(id=uid), send=AsyncMock(), defer=AsyncMock()
    )


@pytest_asyncio.fixture
async def stage():
    session, provider = await live_session()
    session.guild.get_member = lambda uid: SimpleNamespace(
        id=uid, display_name={ALICE: "Alice", BOB: "Bob"}[uid], name=str(uid), roles=[]
    )
    session.voice_connection.current_channel.return_value.voice_states = {
        ALICE: None,
        BOB: None,
    }
    yield session, provider
    provider.resolve_all()
    await session.cleanup()


async def mic(session, uid, added):
    await session.handle_pushtotalk_reaction(uid, added)
    await asyncio.sleep(0)


async def hang_up(session, _provider):
    await session.live.hangup_live_window(context())


async def clear(session, _provider):
    await session.live.clear_history(context())


async def leave_and_return(session, _provider):
    here, gone = (
        SimpleNamespace(channel=SimpleNamespace(id=7)),
        SimpleNamespace(channel=None),
    )
    alice = SimpleNamespace(id=ALICE)
    await session.handle_member_voice_update(alice, here, gone)
    await session.handle_member_voice_update(alice, gone, here)


async def lose_voice(session, _provider):
    connected = session.voice_connection.is_connected
    connected.return_value = False
    await session.handle_voice_connection_update(7, None)
    connected.return_value = True
    await session.handle_voice_connection_update(None, 7)


async def end_by_server(session, provider):
    epoch = session.live.runtime.window_epoch
    provider.sink()(WindowClosedEvent(epoch, 1, closed_result("expired")))


ENDS = [hang_up, clear, leave_and_return, lose_voice, end_by_server]


async def standby(session):
    await session.wait_quiescent()
    await wait_until(lambda: session.live.runtime.state is S.STANDBY)


async def nothing_starts(session, provider, uid=ALICE):
    calls = len(provider.calls)
    await mic(session, uid, True)
    await session.wait_quiescent()
    assert session.live.runtime.state is S.STANDBY and len(provider.calls) == calls
    assert not session.consent_registry.snapshot.permits


@pytest.mark.parametrize("end", ENDS)
async def test_a_repeated_add_reopens_nothing(stage, end):
    session, provider = stage
    first = await open_call(session, provider)
    await end(session, provider)
    await standby(session)
    assert first.gated
    await nothing_starts(session, provider)
    await mic(session, ALICE, False)
    assert not (await open_call(session, provider)).gated


async def test_a_press_refused_because_somebody_speaks_is_used_up(stage):
    session, provider = stage
    call = await open_call(session, provider, uid=BOB)
    await mic(session, ALICE, True)
    assert set(session.consent_registry.snapshot.permits) == {BOB}
    await session.live.hangup_live_window(context(BOB))
    await standby(session)
    assert call.gated
    await nothing_starts(session, provider)


async def test_a_press_that_could_not_connect_is_used_up(stage):
    session, provider = stage
    await mic(session, ALICE, True)
    await wait_until(lambda: provider.pending)
    provider.fail_all()
    await standby(session)
    await nothing_starts(session, provider)


@pytest.mark.parametrize("why", ["access", "deaf", "switching"])
async def test_a_refused_press_starts_nothing_later(stage, monkeypatch, why):
    session, provider = stage
    if why == "access":
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
    elif why == "deaf":
        session.flags.deafened = True
    else:
        session.flags.switching_provider = True
    await mic(session, ALICE, True)
    session.flags.deafened = session.flags.switching_provider = False
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset())
    await nothing_starts(session, provider)
    await mic(session, ALICE, False)
    await open_call(session, provider)


async def test_a_press_on_a_shared_model_starts_no_turn_after_the_switch(monkeypatch):
    room = await Room.open(monkeypatch)
    try:
        press = room.session.handle_pushtotalk_reaction
        await press(ALICE, True, room.people[ALICE])
        await press(ALICE, True, room.people[ALICE])
        await room.settle()
        assert ALICE in room.session.live.lit_mics
        assert len(room.told) == 1  # The repeat is no second question.
        await press(ALICE, False)
        assert not room.session.live.lit_mics
    finally:
        await room.close()


async def test_a_late_removal_never_cuts_the_answer(monkeypatch):
    """The mic was released for them, and the answer outlived its connection."""
    clock, pumps = FakeClock(), []
    probe.patch_fuzz_edges(monkeypatch, clock, pumps)
    session, provider = await live_session()
    call = await open_call(session, provider)
    pumps[-1].feed(chunk(1))
    clock.advance(30)
    session.live.runtime.tick()
    pumps[-1].end(speech=True)
    await wait_until(lambda: call.ended_after == 1)
    output = session.audio_playback_manager
    reply = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.LIVE)
    output.active_handle, output.state = reply, "playing"
    await end_by_server(session, provider)
    await standby(session)
    assert reply not in output.flushed
    await mic(session, ALICE, False)
    assert reply not in output.flushed
    await session.live.hangup_live_window(context())
    assert reply in output.flushed  # A stop still reaches it.
    await session.cleanup()


@pytest.mark.parametrize("kind", [None, "ptt", "consent"])
async def test_clearing_the_reactions_takes_the_mic_off(stage, kind):
    session, provider = stage
    session.ui_manager.restore_reactions = AsyncMock()
    await open_call(session, provider)
    await hang_up(session, provider)
    await standby(session)
    await session.handle_reactions_cleared(kind)
    if kind == "consent":
        await nothing_starts(session, provider)
    else:
        await open_call(session, provider)


# ------------------------------------------------------------- after an outage
@pytest.fixture
def used_up(stage):
    async def prepare():
        session, provider = stage
        await open_call(session, provider)
        await hang_up(session, provider)
        await standby(session)
        session.links.gateway_lost()
        return session, provider

    return prepare


async def test_a_read_that_sees_the_mic_off_allows_the_next_press(used_up):
    session, provider = await used_up()
    Card(session)
    assert await session.reconcile_after_gateway_reset()
    await open_call(session, provider)


@pytest.mark.parametrize("case", ["lit", "super", "failed", "added", "lost_again"])
async def test_a_read_that_proves_nothing_allows_no_press(used_up, case, monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 60)
    session, provider = await used_up()
    card = Card(session, mic={ALICE} if case == "lit" else ())
    if case == "super":
        card.super_mic = {ALICE}
    if case == "failed":
        card.error = TimeoutError()
    card.release.clear()
    read = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    if case == "added":
        await mic(session, ALICE, True)
    if case == "lost_again":
        session.links.gateway_lost()
    card.release.set()
    assert await read
    await nothing_starts(session, provider)


@pytest.mark.parametrize("known", [False, True])
async def test_a_press_nobody_told_us_about_is_answered(stage, known):
    session, provider = stage
    if known:
        await open_call(session, provider)
    session.links.gateway_lost()
    Card(session, mic={ALICE})
    assert await session.reconcile_after_gateway_reset()
    await session.wait_quiescent()
    told = [c.args[0] for c in session.notices.send_notice.await_args_list]
    assert any("Discord reconnected. Please" in text for text in told) is not known
    assert (session.live.runtime.state is S.STANDBY) is not known
    if not known:  # Discord can still send that add, or send it twice.
        await clear(session, provider)
        await nothing_starts(session, provider)
        await mic(session, ALICE, False)
        await open_call(session, provider)


@pytest.mark.parametrize("how", ["removed", "cleared", "added_and_removed"])
async def test_a_mic_taken_off_during_the_read_is_off(stage, how):
    """Discord answered the read before that, so the answer still has the 🎙️."""
    session, provider = stage
    session.ui_manager.restore_reactions = AsyncMock()
    card = Card(session, mic={ALICE})
    card.release.clear()
    session.links.gateway_lost()
    read = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    if how == "cleared":
        await session.handle_reactions_cleared("ptt")
    else:
        if how == "added_and_removed":
            await open_call(session, provider)
        await mic(session, ALICE, False)
    card.release.set()
    assert await read
    assert not session.live.lit_mics
    await hang_up(session, provider)
    await standby(session)
    await open_call(session, provider)


async def test_a_press_after_a_removal_during_the_read_keeps_its_call(used_up):
    session, provider = await used_up()
    card = Card(session)
    card.release.clear()
    read = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    await mic(session, ALICE, False)
    call = await open_call(session, provider)
    card.release.set()
    assert await read
    assert not call.gated
    await nothing_added_twice(session, call)


async def nothing_added_twice(session, call):
    await mic(session, ALICE, True)
    assert not call.gated and session.live.runtime.window_epoch == call.window_epoch


# --------------------------------------------------------------------- the card
async def test_the_card_names_everybody_whose_mic_does_nothing(stage):
    session, provider = stage
    await open_call(session, provider, uid=BOB)
    await mic(session, ALICE, True)  # Busy.
    await session.live.hangup_live_window(context(BOB))
    await standby(session)
    card = session.ui_manager.get_message_content()
    assert "Alice" in card and "Bob" in card and "still lit" in card
    await mic(session, ALICE, False)
    card = session.ui_manager.get_message_content()
    assert "Alice" not in card and "Bob" in card
    await mic(session, BOB, False)
    assert "still lit" not in session.ui_manager.get_message_content()


async def test_a_question_that_was_answered_leaves_no_tip(stage):
    session, provider = stage
    call = await open_call(session, provider)
    await ask(session, call)
    await hang_up(session, provider)
    await standby(session)
    assert "still lit" not in session.ui_manager.get_message_content()
