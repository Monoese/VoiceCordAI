"""One push-to-talk press is one utterance and its answer."""

import asyncio
import random
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.events import (
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
)
from src.audio.contracts import (
    OutputProfile,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.bot.session import link_recovery
from src.bot.session.live_policy import LiveWindowState as S
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import is_stored_disclosure
from tests.support.live_harness import (
    ALICE,
    BOB,
    MANUAL_CAPS,
    SETTINGS,
    capabilities,
    chunk,
    closed_result,
    identity_for,
    make_harness,
)
from tests.support.live_sessions import MIC, Card, live_session
from tests.support.providers import spec
from tests.support.sessions import wait_until

REPLY = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.TURN)


async def press(h, user=ALICE, *, opened=True):
    h.consent.issue_ptt_permit(user)
    admission = h.rt.on_ptt_added(user, user_name=f"u{user}")
    if opened:
        await h.settle()
        h.provider.resolve_all()
        await h.settle()
    return admission


async def speak(h, chunks=2):
    for i in range(chunks):
        assert h.pump.feed(chunk(i + 1))
    await h.settle()


async def release(h, user=ALICE, *, speech=True):
    assert h.rt.on_ptt_released(user)
    assert h.pump.finished
    h.pump.end(speech=speech)
    await h.settle()


def finish_reply(h):
    h.emit(ReplyFinishedEvent(h.rt.window_epoch, 1))


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_connect", [False, True])
async def test_a_press_gets_one_answer_and_closes_when_it_has_played(slow_connect):
    h = await make_harness(manual=True)
    assert await press(h, opened=not slow_connect) == "opened"
    h.pump.vad(True, 0.0)  # Still talking when they let go.
    await speak(h)
    await release(h)
    if slow_connect:
        assert not h.provider.sessions
        h.provider.resolve_all()
        await h.settle()
    session = h.provider.sessions[-1]
    assert session.pushes == [chunk(1), chunk(2)] and session.ended_after == 2
    assert h.rt.status.answering
    late = OwnerVadChanged(identity_for(session.owner), True, 0.0)
    h.pump.vad_events.push(late)  # Detected before the release, delivered after.
    await h.settle()

    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "hello", None, None))
    h.output.state = "playing"
    finish_reply(h)  # Everything is queued, but still audible.
    h.clock.advance(60)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.output.state = "idle"
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert session.close_calls == [("answered", False)]
    assert not h.consent.snapshot.permits  # Used up, without a revocation.
    assert not h.rt.status.stale_ptt_hint and not h.health
    assert len(h.memory) == 1
    assert not h.provider.violations
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_connect", [False, True])
async def test_a_silent_press_asks_nothing_and_says_so(slow_connect):
    h = await make_harness(manual=True)
    await press(h, opened=not slow_connect)
    await release(h, speech=False)
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.STANDBY and not h.consent.snapshot.permits
    assert all(s.ended_after is None for s in h.provider.sessions)
    assert [n.kind for n in h.health] == ["no_speech"]
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["opening", "held", "draining", "answering"])
@pytest.mark.parametrize(
    "stop", ["abort", "ear", "disclosure", "hangup", "left", "voice", "disconnect"]
)
async def test_a_stop_in_any_phase_asks_for_nothing_more(phase, stop):
    h = await make_harness(manual=True)
    h.consent.grant(ALICE)
    await press(h, opened=phase != "opening")
    await speak(h)
    if phase == "draining":
        assert h.rt.on_ptt_released(ALICE)
    if phase == "answering":
        await release(h)
    h.output.active_handle, h.output.state = REPLY, "playing"
    match stop:
        case "abort":
            h.rt.on_ptt_removed(ALICE)
            h.consent.revoke_ptt_permit_sync(ALICE)
        case "ear":
            h.consent.revoke_sync(ALICE)
        case "disclosure":
            h.consent.advance_disclosure_epoch("live_stored.v1")
        case "hangup":
            h.rt.hangup()
        case "left":
            h.rt.on_member_left(ALICE)
        case "voice":
            h.rt.on_voice_lost()
        case "disconnect":
            h.rt.on_disconnect()
    assert h.output.flushed  # Before anything is awaited.
    ended = [s.ended_after for s in h.provider.sessions]
    h.pump.end()
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert [s.ended_after for s in h.provider.sessions] == ended
    assert (ended == [2]) is (phase == "answering")
    assert not h.provider.violations
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["held", "answering"])
async def test_someone_else_cannot_take_over_a_press(phase):
    h = await make_harness(manual=True)
    await press(h)
    if phase == "answering":
        await release(h)
    h.clock.advance(SETTINGS.idle_timeout_s + SETTINGS.handoff_idle_s - 10)
    h.rt.tick()
    assert await press(h, BOB) == "busy"
    assert h.rt.status.owner_user_id == ALICE
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_held_press_outlasts_the_idle_limit_but_not_the_cap():
    h = await make_harness(manual=True)
    await press(h)
    h.clock.advance(SETTINGS.idle_timeout_s * 3)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(SETTINGS.max_window_s)
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert h.rt.status.stale_ptt_hint  # The reaction is still lit.
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_missing_answer_ends_the_window_only_after_silence():
    h = await make_harness(manual=True)
    await press(h)
    await speak(h)
    await release(h)
    h.clock.advance(SETTINGS.answer_timeout_s - 1)
    h.output.state = "playing"
    h.rt.tick()  # Slow, but it speaks.
    h.output.state = "idle"
    h.rt.tick()
    h.clock.advance(SETTINGS.answer_timeout_s - 1)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(2)
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert [n.kind for n in h.health] == ["no_answer"]
    assert await press(h) == "opened"
    assert not h.rt.status.stale_ptt_hint
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_new_press_stops_the_rest_of_the_last_answer():
    h = await make_harness(manual=True)
    await press(h)
    await speak(h)
    await release(h)
    h.output.active_handle = REPLY
    h.emit(WindowClosedEvent(h.rt.window_epoch, 1, closed_result("expired")))
    await h.settle()
    assert h.rt.state is S.STANDBY and not h.output.flushed
    assert await press(h) == "opened"
    assert h.output.flushed == [REPLY]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_other_calls_keep_their_push_to_talk():
    h = await make_harness()  # A provider without manual turns.
    await press(h)
    assert not h.rt.on_ptt_released(ALICE)
    assert h.rt.on_ptt_removed(ALICE)
    await h.rt.shutdown()


# ------------------------------------------------------------ through the session
async def manual_session():
    return await live_session(MANUAL_CAPS)


@pytest.mark.asyncio
async def test_pressing_again_replaces_the_answer():
    session, provider = await manual_session()
    runtime = session.live.runtime
    await session.handle_pushtotalk_reaction(1, True)
    first = session.consent_registry.snapshot.permits[1]
    await session.handle_pushtotalk_reaction(1, True)  # A duplicate changes nothing.
    assert session.consent_registry.snapshot.permits[1] is first
    await session.handle_pushtotalk_reaction(1, False)
    assert runtime.status.answering
    assert session.consent_registry.snapshot.permits[1] is first

    await session.handle_pushtotalk_reaction(1, True)
    second = session.consent_registry.snapshot.permits[1]
    assert second is not first
    await wait_until(lambda: runtime.status.window_epoch == 2)
    assert provider.calls[-1]["owner"].grant_token == second.token
    assert not runtime.status.answering
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [False, True])
async def test_a_reread_drops_a_held_press_but_not_its_answer(released):
    session, _provider = await manual_session()
    Card(session)  # No reaction on the card either way.
    runtime = session.live.runtime
    await session.handle_pushtotalk_reaction(1, True)
    epoch = runtime.status.window_epoch
    if released:
        await session.handle_pushtotalk_reaction(1, False)
    session.links.gateway_lost()
    assert await session.reconcile_after_gateway_reset()
    alive = runtime.status.answering and runtime.status.window_epoch == epoch
    assert alive is released
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_long_outage_stops_an_answer(monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0.01)
    session, _provider = await manual_session()
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    assert not session.live.runtime.status.answering
    await session.cleanup()


# ------------------------------------------------------------------ interleavings
@pytest.mark.asyncio
async def test_random_interleavings_never_send_without_permission():
    for seed in range(150):
        rng = random.Random(seed)
        h = await make_harness(manual=True)
        held: set[int] = set()
        for _ in range(40):
            user = rng.choice([ALICE, BOB])
            match rng.randrange(11):
                case 0 | 1:
                    if user not in held:
                        held.add(user)
                        if h.rt.answers(user):
                            h.consent.revoke_ptt_permit_sync(user)
                        await press(h, user, opened=False)
                case 2 | 3:
                    if user in held:
                        held.discard(user)
                        if not h.rt.on_ptt_released(user):
                            h.rt.on_ptt_removed(user)
                            h.consent.revoke_ptt_permit_sync(user)
                case 4:
                    h.provider.resolve_all()
                case 5:
                    h.pump.feed(chunk(rng.randrange(200)))
                case 6:
                    if h.pump.finished:
                        h.pump.finished = 0
                        h.pump.end(speech=rng.random() < 0.8)
                case 7:
                    if h.provider.calls:
                        finish_reply(h)
                case 8:
                    h.output.state = rng.choice(["idle", "playing"])
                    h.clock.advance(rng.choice([0.1, 5, 31]))
                    h.rt.tick()
                case 9:
                    h.rt.hangup()
                case 10:
                    held.discard(user)
                    h.rt.on_ptt_removed(user)
                    h.consent.revoke_ptt_permit_sync(user)
            if rng.random() < 0.6:
                await asyncio.sleep(0)
        assert not h.provider.violations, (seed, h.provider.violations)
        h.output.state = "idle"
        for user in list(held):
            if not h.rt.on_ptt_released(user):
                h.rt.on_ptt_removed(user)
                h.consent.revoke_ptt_permit_sync(user)
        h.pump.end(speech=False)
        h.provider.resolve_all()
        await h.settle()
        h.clock.advance(3600)
        h.rt.tick()
        await h.settle()
        assert h.rt.state is S.STANDBY, seed
        assert not h.consent.snapshot.permits, seed
        assert not h.provider.violations, (seed, h.provider.violations)
        await h.rt.shutdown()


# ------------------------------------------------------------------ status card
@pytest.mark.asyncio
async def test_the_card_says_what_removing_the_reaction_does():
    session, _provider = await manual_session()
    session.ai_coordinator.provider_specs["openai"] = spec("openai", manual_turns=True)
    session.consent_registry.advance_disclosure_epoch("live.v1")
    session.ui_manager.disclosure_version = "live.v1"
    card = session.ui_manager.get_message_content
    assert "remove it to send" in card() and "keep it on" not in card()

    await session.handle_pushtotalk_reaction(1, True)
    runtime = session.live.runtime
    await wait_until(lambda: runtime.state is not S.STANDBY)
    await session.bot_state.set_state(BotStateEnum.LIVE_OPENING)
    await session.bot_state.set_state(BotStateEnum.LIVE_ACTIVE)
    session.ui_manager.live_status = runtime.status
    assert f"remove {MIC} to send" in card()
    await session.handle_pushtotalk_reaction(1, False)
    session.ui_manager.live_status = runtime.status
    assert "⏳ Answering" in card()
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("continuity", ["none", "fork"])
async def test_a_provider_that_stores_nothing_is_never_labelled_stored(
    monkeypatch, continuity
):
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", True)
    session, provider = await live_session(capabilities(continuity=continuity))
    session.live.start_live_mode = AsyncMock(return_value=True)
    assert await session.switcher.initialize_capture(MagicMock())
    version = session.consent_registry.disclosure_version
    assert is_stored_disclosure(version) is (continuity == "fork")
    await session.cleanup()
