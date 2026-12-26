"""One push-to-talk press is one utterance and its answer."""

import asyncio
import logging
import os
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from src.ai_services.events import (
    DelegationStartedEvent,
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
)
from src.ai_services.live_uplink import GatedPcmUplink
from src.audio.contracts import (
    OutputProfile,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.audio.ingress import VoiceIngress
from src.audio.owner_pump import OwnerStreamPump
from src.bot.session import link_recovery
from src.bot.session.live_policy import LiveWindowSettings, LiveWindowState as S
from src.bot.state import BotStateEnum
from tests.support import probe
from tests.support.ingress import tick, write
from tests.support.live_harness import (
    ALICE,
    BOB,
    CHANNEL,
    MANUAL_CAPS,
    SETTINGS,
    FakeClock,
    FakePump,
    FakeSession,
    chunk,
    closed_result,
    identity_for,
    make_harness,
)
from tests.support.live_sessions import MIC, Card, ask, live_session, open_call
from tests.support.providers import spec
from tests.support.sessions import wait_until
from tests.support.stack import VOICE, Gemini, OpenAIRealtime, receive, stack

REPLY = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.TURN)


async def press(h, user=ALICE, *, opened=True):
    h.consent.issue_ptt_permit(user)
    admission = h.rt.on_ptt_added(user, user_name=f"u{user}")
    if opened:
        await h.settle()
        h.provider.resolve_all()
        await h.settle()
    return admission


async def breathe():
    """Let the loop run without waiting for a close that a test holds back."""
    for _ in range(10):
        await asyncio.sleep(0)


async def speak(h, chunks=2):
    for i in range(chunks):
        assert h.pump.feed(chunk(i + 1))
    await breathe()


async def release(h, user=ALICE, *, speech=True):
    assert h.rt.on_ptt_released(user)
    assert h.pump.finished
    h.pump.end(speech=speech)
    await breathe()


def finish_reply(h):
    h.emit(ReplyFinishedEvent(h.rt.window_epoch, 1))


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_connect", [False, True])
async def test_a_press_gets_one_answer_and_closes_when_it_has_played(slow_connect):
    h = await make_harness()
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
    assert [line.text for line in h.memory.current.lines] == ["hello"]
    assert not h.provider.violations
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_connect", [False, True])
async def test_a_silent_press_asks_nothing_and_says_so(slow_connect):
    h = await make_harness()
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
    "stop", ["abort", "clear", "disclosure", "hangup", "left", "voice", "disconnect"]
)
async def test_a_stop_in_any_phase_asks_for_nothing_more(phase, stop):
    h = await make_harness()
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
        case "clear":
            h.rt.forget()
        case "disclosure":
            h.consent.advance_disclosure_epoch("live_local.v1")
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
async def test_a_held_press_protects_its_speaker_until_release():
    h = await make_harness()
    await press(h)
    h.clock.advance(20)
    assert await press(h, BOB) == "busy"
    assert h.rt.status.owner_user_id == ALICE
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("wake", [False, True])
@pytest.mark.parametrize("third", [False, True])
async def test_takeover_records_from_the_first_word_while_the_answer_closes(
    wake, third
):
    h = await make_harness()
    await press(h)
    await speak(h)
    await release(h)
    old = h.provider.sessions[-1]
    h.output.state = "playing"
    h.provider.may_close.clear()
    if wake:
        grant = h.consent.grant(BOB)
        assert h.rt.on_wake_word_detected(BOB, grant.token, after_seq=7) == "handoff"
        assert h.pump.activations[-1][1] == 7
    else:
        assert await press(h, BOB, opened=False) == "handoff"
    assert old.gated and h.output.flushes == 1
    assert h.rt.status.owner_user_id == BOB
    assert h.pump.feed(chunk(17))
    carol = h.consent.grant(3)
    assert h.rt.on_wake_word_detected(3, carol.token) == "busy"
    h.pump.vad(True, h.clock())
    h.clock.advance(5)
    await breathe()
    assert h.rt.on_wake_word_detected(3, carol.token) == "busy"
    if wake:
        h.pump.vad(False, h.clock())
        await breathe()
        h.clock.advance(1.99)
        assert h.rt.on_wake_word_detected(3, carol.token) == "busy"
        h.clock.advance(0.02)
    else:
        await release(h, BOB)
    h.output.state = "idle"
    if third:
        assert h.rt.on_wake_word_detected(3, carol.token) == "handoff"
        assert h.pump.feed(chunk(18))
    await breathe()
    assert len(h.provider.calls) == 1
    assert all(n.active_owner_user_id == BOB for n in h.busy)
    assert [(n.kind, n.user_id) for n in h.health] == (
        [("replaced", BOB)] if third else []
    )
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    _, current = h.provider.sessions
    assert current.owner.user_id == (3 if third else BOB)
    assert current.pushes == [chunk(18 if third else 17)]
    assert current.ended_after == (1 if not wake and not third else None)
    assert not h.provider.violations
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["leave", "revoke", "clear", "voice"])
async def test_stopping_a_waiting_wake_capture_drops_its_first_words(stop):
    h = await make_harness()
    await press(h)
    await speak(h)
    await release(h)
    h.provider.may_close.clear()
    first = h.consent.grant(BOB)
    assert h.rt.on_wake_word_detected(BOB, first.token) == "handoff"
    await speak(h)
    assert [(n.kind, n.user_id) for n in h.health] == [("replaced", ALICE)]
    match stop:
        case "leave":
            h.rt.on_member_left(BOB)
        case "revoke":
            h.consent.revoke_sync(BOB)
        case "clear":
            h.rt.forget()
        case "voice":
            h.rt.on_voice_lost()
    assert h.pump.identity is None
    if stop == "revoke":
        fresh = h.consent.grant(BOB)
        assert h.rt.on_wake_word_detected(BOB, first.token) == "denied"
        assert h.rt.on_wake_word_detected(BOB, fresh.token) == "handoff"
        h.pump.feed(chunk(9))
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert [s.pushes for s in h.provider.sessions[1:]] == (
        [[chunk(9)]] if stop == "revoke" else []
    )
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["first", "late", "never"])
async def test_silence_releases_once_even_when_the_real_release_races(release):
    h = await make_harness()
    call = await h.open_active(ALICE, via="ptt")
    h.pump.vad(True, h.clock())
    await speak(h)
    h.clock.advance(3600)
    h.rt.tick()
    assert not h.pump.finished and not call.gated
    h.pump.vad(False, h.clock())
    await breathe()
    h.clock.advance(29.99)
    h.rt.tick()
    assert not h.pump.finished
    h.clock.advance(0.01)
    if release == "first":
        assert h.rt.on_ptt_released(ALICE)
    h.rt.tick()
    assert h.pump.finished == 1 and h.rt.answers(ALICE)
    if release == "late":
        assert h.rt.on_ptt_released(ALICE)
    h.rt.tick()
    assert h.pump.finished == 1
    h.pump.end()
    await h.settle()
    assert call.ended_after == 2 and not h.provider.violations
    finish_reply(h)
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert h.rt.status.stale_ptt_hint is (release == "never")
    assert not h.health
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("speech", [True, False])
async def test_a_forgotten_mic_uses_the_pumps_speech_decision(speech):
    h = await make_harness()
    call = await h.open_active(ALICE, via="ptt")
    await speak(h)
    h.clock.advance(30)
    h.rt.tick()
    assert h.pump.finished == 1
    h.pump.end(speech=speech)
    await h.settle()
    if speech:
        assert call.ended_after == 2
        h.clock.advance(30)
        h.rt.tick()
        await h.settle()
    else:
        assert call.ended_after is None
    assert [n.kind for n in h.health] == ["no_answer" if speech else "no_speech"]
    assert h.rt.state is S.STANDBY and h.rt.status.stale_ptt_user_id == ALICE
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["withdraw_first", "withdraw_last", "takeover"])
async def test_no_question_escapes_a_stop_during_automatic_release(stop):
    h = await make_harness()
    call = await h.open_active(ALICE, via="ptt")
    await speak(h)
    h.clock.advance(30)
    if stop == "withdraw_first":
        h.consent.revoke_ptt_permit_sync(ALICE)
    h.rt.tick()
    if stop != "withdraw_first":
        assert h.pump.finished == 1
        h.pump.end()  # Queued but not yet delivered.
    if stop == "takeover":
        assert await press(h, BOB, opened=False) == "handoff"
        assert not h.health  # A silent mic was never owed an answer.
        assert not h.rt.on_ptt_released(ALICE)
        h.rt.on_ptt_removed(ALICE)
        h.consent.revoke_ptt_permit_sync(ALICE)
    else:
        h.consent.revoke_ptt_permit_sync(ALICE)
        assert h.pump.identity is None
        assert await press(h, ALICE, opened=False) == "handoff"
    await breathe()
    assert call.gated and call.ended_after is None
    assert h.pump.identity.user_id == (BOB if stop == "takeover" else ALICE)
    assert not h.pump.finished and not h.provider.violations
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("waiting", [True, False])
async def test_the_silence_clock_starts_at_capture_not_connection(waiting):
    h = await make_harness()
    if waiting:
        await queue_bob(h)
    else:
        await press(h, BOB, opened=False)
        await speak(h)
    h.clock.advance(25)
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    h.clock.advance(5)
    h.rt.tick()
    assert h.pump.finished == 1
    h.pump.end()
    await h.settle()
    assert h.provider.sessions[-1].ended_after == 2
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_only_the_waiting_speaker_can_hang_up_the_waiting_question():
    h = await make_harness()
    await queue_bob(h)
    await release(h, BOB)
    assert not h.rt.hangup_turn(ALICE)
    assert h.rt.answers(BOB)
    assert h.rt.hangup_turn(BOB)
    assert not h.rt.answers(BOB)
    h.provider.may_close.set()
    await h.settle()
    assert len(h.provider.calls) == 1
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_missing_answer_ends_the_window_only_after_silence():
    h = await make_harness()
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


async def press_while_closing(h):
    """Ask, then press again while the socket of the first window still closes."""
    h.consent.grant(ALICE)
    await press(h)
    await speak(h)
    await release(h)
    h.provider.may_close.clear()
    h.consent.revoke_ptt_permit_sync(ALICE)
    h.pump.finished = 0
    assert await press(h, opened=False) == "handoff"
    await breathe()
    assert h.rt.state is S.CLOSING


@pytest.mark.asyncio
@pytest.mark.parametrize("released_before", [False, True])
async def test_a_press_is_recorded_while_the_last_window_closes(released_before):
    h = await make_harness()
    await press_while_closing(h)
    await speak(h, 3)
    if released_before:
        await release(h)
        assert h.rt.answers(ALICE)
    assert len(h.provider.sessions) == 1  # Never two connections.
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    if not released_before:
        await release(h)
    second = h.provider.sessions[1]
    assert second.pushes == [chunk(1), chunk(2), chunk(3)]
    assert second.ended_after == 3 and h.rt.status.answering
    assert not h.provider.violations
    finish_reply(h)
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY and not h.consent.snapshot.permits
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_silent_press_during_the_close_opens_nothing():
    h = await make_harness()
    await press_while_closing(h)
    await release(h, speech=False)
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.STANDBY and not h.consent.snapshot.permits
    assert [n.kind for n in h.health] == ["no_speech"]
    assert all(not s.pushes for s in h.provider.sessions[1:])
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [False, True])
@pytest.mark.parametrize("stop", ["abort", "hangup", "left", "voice"])
async def test_a_stop_during_the_close_forgets_the_waiting_press(released, stop):
    h = await make_harness()
    await press_while_closing(h)
    await speak(h)
    if released:
        assert h.rt.on_ptt_released(ALICE)
    match stop:
        case "abort":
            h.rt.on_ptt_removed(ALICE)
            h.consent.revoke_ptt_permit_sync(ALICE)
        case "hangup":
            h.rt.hangup()
        case "left":
            h.rt.on_member_left(ALICE)
        case "voice":
            h.rt.on_voice_lost()
    assert h.pump.identity is None  # Recording stops before anything is awaited.
    assert not h.rt.answers(ALICE)
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.STANDBY and len(h.provider.sessions) == 1
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_one_frame_60_ms_late_still_asks_the_model():
    h = await make_harness()
    ingress = VoiceIngress(h.consent)
    pump = OwnerStreamPump(ingress)
    h.rt.attach_capture(
        pump, guild_session_id=7, voice_epoch=1, reader_epoch=ingress.reader_epoch
    )
    try:
        session = await h.open_active(ALICE, via="ptt")
        for seq, frame in enumerate(VOICE * 2):
            if seq != 5:
                write(ingress, seq, sound=frame)
            if seq == 8:  # Three 20 ms slots after its peers.
                write(ingress, 5, sound=VOICE[5])
            tick(pump)
        assert h.rt.on_ptt_released(ALICE)
        tick(pump, 10)
        await h.settle()
        assert session.ended_after == len(session.pushes) > 0
        assert not h.health
    finally:
        await h.rt.shutdown()
        ingress.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["waiting", "opening", "bridge", "flush", "upload"])
async def test_lost_audio_never_commits_a_shorter_question(where, monkeypatch):
    h = await make_harness()
    if where == "waiting":
        await press_while_closing(h)
    else:
        await press(h, opened=where in ("upload", "bridge"))
    if where in ("flush", "upload"):
        original = FakeSession.push

        def refuse_second(session, pcm):
            return len(session.pushes) != 1 and original(session, pcm)

        monkeypatch.setattr(FakeSession, "push", refuse_second)
    # At the bridge even the end marker itself can push an audio chunk out.
    count = {"waiting": 300, "opening": 300, "bridge": 4096}.get(where, 2)
    for i in range(count):
        assert h.pump.feed(chunk(i))
    assert h.rt.on_ptt_released(ALICE)
    assert h.pump.end()
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    monkeypatch.undo()
    attempts = h.provider.sessions[1:] if where == "waiting" else h.provider.sessions
    assert all(s.ended_after is None for s in attempts)
    assert [n.kind for n in h.health] == ["incomplete"]
    assert h.rt.state is S.STANDBY and not h.consent.snapshot.permits
    await press(h)
    await speak(h)
    await release(h)
    assert h.provider.sessions[-1].ended_after == 2
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [Gemini, OpenAIRealtime])
@pytest.mark.parametrize("loss", ["frames", "upload"])
async def test_an_incomplete_question_never_reaches_the_wire_commit(
    model, loss, monkeypatch
):
    async with stack(model, "press", monkeypatch) as bot:
        await bot.open()
        await bot.speak()
        if loss == "frames":
            for _ in range(50):
                bot.seq += 1
                receive(bot.session, bot.member, bot.seq, VOICE[0])
        else:
            monkeypatch.setattr(GatedPcmUplink, "DRAIN_TIMEOUT_S", 0)
        await bot.release()
        await wait_until(lambda: bot.standby)
        await wait_until(lambda: bot.notices)
        assert len(bot.notices) == 1 and "Please ask again" in bot.notices[0]
        if model is Gemini:
            assert not bot.model.server.of_type("input.audio.activity_end")
        else:
            assert "input_audio_buffer.commit" not in bot.model.server.types


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [Gemini, OpenAIRealtime])
@pytest.mark.parametrize("wake", [False, True])
async def test_another_speaker_interrupts_and_gets_the_answer(model, wake, monkeypatch):
    async with stack(model, "press", monkeypatch) as bot:
        bob = SimpleNamespace(id=BOB, display_name="Bob", roles=[])
        bot.voice.voice_states[BOB] = None
        if wake:
            await bot.session.handle_consent_reaction(BOB, True, bob)
            await wait_until(lambda: bot.session.live.wake_pool.has_user(BOB))
        await bot.open()
        bot.pace = 0.02
        await bot.ask("first question", "one two three four five six last", seconds=4)
        await bot.model.finish()
        talk = bot.session.conversation_memory.current
        await wait_until(lambda: any(line.role == "assistant" for line in talk.lines))
        if not wake:
            await bot.session.handle_pushtotalk_reaction(BOB, True, bob)
        sounds = bot.model.sounds
        for seq, frame in enumerate(VOICE * (3 if wake else 1), 1):
            receive(bot.session, bob, seq, frame)
            await asyncio.sleep(0.02)
        await wait_until(lambda: bot.model.calls == 2 and bot.active)
        assert bot.runtime.status.owner_user_id == BOB and await bot.silent()
        assert "first question" in bot.model.told and "one" in bot.model.told
        assert "last" not in bot.model.told
        await wait_until(lambda: bot.model.sounds > sounds)
        if not wake:
            await bot.session.handle_pushtotalk_reaction(BOB, False, bob)
            if model is Gemini:
                await wait_until(
                    lambda: (
                        len(bot.model.server.of_type("input.audio.activity_end")) == 2
                    )
                )
        before = bot.played
        await bot.model.answer("second question", "second answer", manual=not wake)
        await wait_until(lambda: bot.played > before)
        assert not bot.notices


@pytest.mark.asyncio
async def test_eight_seconds_of_speech_wait_for_the_previous_connection(caplog):
    h = await make_harness(settings=LiveWindowSettings.from_config())
    await queue_bob(h)
    await speak(h, 198)  # With the first two chunks, 200 x 40 ms.
    h.clock.advance(8)
    await release(h, BOB)
    with caplog.at_level(logging.INFO, logger="src.bot.session.live_window"):
        h.provider.may_close.set()
        await h.settle()
    h.provider.resolve_all()
    await h.settle()
    first, second = h.provider.sessions
    assert not first.pushes and second.ended_after == 200
    assert second.pushes == [chunk(1), chunk(2)] + [chunk(i) for i in range(1, 199)]
    assert any("settled" in m and "close_s=8.0" in m for m in caplog.messages)
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_repeating_the_wake_word_during_ones_own_reply_keeps_the_call():
    h = await make_harness()
    session = await h.open_active(ALICE)
    h.clock.advance(3)  # No longer protected by the first breath.
    h.output.state = "playing"
    assert (
        h.rt.on_wake_word_detected(ALICE, session.owner.grant_token) == "already_owner"
    )
    await h.settle()
    assert h.rt.session is session and not session.gated and not h.output.flushed
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", ["reply", "transcript", "playback", "task"])
async def test_no_missed_answer_notice_after_the_answer_or_task_started(answered):
    h = await make_harness()
    await press(h)
    await speak(h)
    await release(h)
    epoch = h.rt.window_epoch
    match answered:
        case "reply":
            finish_reply(h)
        case "transcript":
            h.emit(TranscriptDeltaEvent(epoch, 1, "assistant", "yes", None, None))
        case "playback":
            h.output.state = "playing"
            h.rt.tick()
            h.output.state = "idle"
        case "task":
            h.emit(DelegationStartedEvent(epoch, 1, "task", None, "tool", None, True))
    assert await press(h, BOB) == "handoff"
    assert not h.health
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_slow_close_does_not_free_the_socket_on_a_timer():
    h = await make_harness(settings=replace(SETTINGS, close_timeout_s=0.01))
    await queue_bob(h)
    await asyncio.sleep(0.03)
    assert len(h.provider.calls) == 1
    h.provider.may_close.set()
    await h.settle()
    assert len(h.provider.calls) == 2
    await h.rt.shutdown()


async def queue_bob(h):
    """Bob presses while Alice's idle wake word call hands over to them."""
    h.consent.grant(ALICE)
    await h.open_active(ALICE)
    h.clock.advance(2.0)
    h.provider.may_close.clear()
    assert await press(h, BOB, opened=False) == "handoff"
    await speak(h)
    assert h.pump.identity.user_id == BOB


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["abort", "left"])
async def test_a_waiting_speaker_who_stops_or_leaves_sends_nothing(stop):
    h = await make_harness()
    await queue_bob(h)
    if stop == "abort":
        h.consent.revoke_ptt_permit_sync(BOB)
    else:
        h.rt.on_member_left(BOB)
    assert h.pump.identity is None
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert [s.owner.user_id for s in h.provider.sessions] == [ALICE]
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("released", [False, True])
async def test_clearing_drops_the_question_that_waits_for_its_turn(released):
    h = await make_harness()
    await queue_bob(h)
    if released:
        await release(h, BOB)
    h.rt.forget()
    assert h.pump.identity is None
    h.provider.may_close.set()
    await h.settle()
    assert h.rt.state is S.STANDBY and len(h.provider.calls) == 1
    assert h.rt.status.stale_ptt_user_id == (None if released else BOB)
    assert (BOB in h.consent.snapshot.permits) is not released
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_caller_who_leaves_does_not_cancel_who_is_next():
    h = await make_harness()
    await queue_bob(h)
    h.rt.on_member_left(ALICE)
    assert h.pump.identity.user_id == BOB
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert h.provider.sessions[-1].owner.user_id == BOB
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["opening", "held", "answering", "waiting"])
async def test_taking_the_ear_off_leaves_a_question_alone(phase):
    """The ear only listens for the wake word. This question was asked with the mic."""
    h = await make_harness()
    h.consent.grant(ALICE)
    if phase == "waiting":
        await press_while_closing(h)
    else:
        await press(h, opened=phase != "opening")
    await speak(h)
    if phase == "answering":
        await release(h)
    h.consent.revoke_sync(ALICE)
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    if phase != "answering":
        await release(h)
    assert h.provider.sessions[-1].ended_after == 2 and h.rt.status.answering
    finish_reply(h)
    h.rt.tick()
    await h.settle()
    assert h.rt.state is S.STANDBY and not h.health
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_withdrawal_on_another_thread_stops_the_waiting_press_at_once():
    h = await make_harness()
    await press_while_closing(h)

    def withdraw():
        h.consent.revoke_ptt_permit_sync(ALICE)
        assert h.pump.identity is None

    await asyncio.to_thread(withdraw)
    h.provider.may_close.set()
    await h.settle()
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_press_during_the_close_of_an_answered_one_gets_its_own_permit():
    session, provider = await live_session(MANUAL_CAPS)
    rt = session.live.runtime
    call = await open_call(session, provider)
    first = session.consent_registry.snapshot.permits[1]
    await ask(session, call)
    provider.may_close.clear()
    provider.calls[-1]["events"](ReplyFinishedEvent(rt.window_epoch, 1))
    rt.tick()
    await breathe()
    assert rt.state is S.CLOSING
    await session.handle_pushtotalk_reaction(1, True)
    second = session.consent_registry.snapshot.permits[1]
    assert second.token != first.token
    provider.may_close.set()
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: rt.state is S.ACTIVE)
    assert session.consent_registry.snapshot.permits[1] is second
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_reader_replaced_during_the_close_ends_the_waiting_press():
    """Its recording is incomplete, and a released press cannot start over."""
    h = await make_harness()
    await press_while_closing(h)
    await speak(h)
    assert h.rt.on_ptt_released(ALICE)
    h.rt.attach_capture(
        FakePump(asyncio.get_running_loop()),
        guild_session_id=7,
        voice_epoch=1,
        reader_epoch=2,
        channel_id=CHANNEL,
    )
    h.provider.may_close.set()
    await h.settle()
    assert h.rt.state is S.STANDBY and len(h.provider.calls) == 1
    assert not h.consent.snapshot.permits and h.pump.identity is None
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_the_last_owner_cannot_cut_the_next_speaker():
    h = await make_harness()
    h.consent.grant(ALICE)
    await h.open_active(ALICE)  # By wake word, and quiet for long enough.
    h.clock.advance(2.0)
    h.provider.may_close.clear()
    assert await press(h, BOB, opened=False) == "handoff"
    await speak(h)
    h.consent.revoke_sync(ALICE)
    await speak(h, 1)
    h.provider.may_close.set()
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert h.provider.sessions[1].pushes == [chunk(1), chunk(2), chunk(1)]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_new_press_stops_the_rest_of_the_last_answer():
    h = await make_harness()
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


# ------------------------------------------------------------ through the session
async def manual_session():
    return await live_session(MANUAL_CAPS)


@pytest.mark.asyncio
@pytest.mark.parametrize("during_answer", [True, False])
async def test_a_lit_mic_cannot_ask_again_until_removed(monkeypatch, during_answer):
    clock = FakeClock()
    pumps = []
    probe.patch_fuzz_edges(monkeypatch, clock, pumps)
    session, provider = await manual_session()
    try:
        rt = session.live.turns
        call = await open_call(session, provider)
        mic = session.handle_pushtotalk_reaction
        pumps[-1].feed(chunk(1))
        clock.advance(30)
        rt.tick()
        assert pumps[-1].finished
        pumps[-1].end(speech=during_answer)
        await session.wait_quiescent()
        if during_answer:
            await wait_until(lambda: call.ended_after == 1)
        else:
            await wait_until(lambda: rt.state is S.STANDBY)
            await session.wait_quiescent()
            assert (
                "didn't hear anything" in session.notices.send_notice.await_args.args[0]
            )
        await mic(1, True)  # A repeated add, without a removal.
        assert rt.window_epoch == 1 and len(pumps[-1].activations) == 1
        await mic(1, False)
        assert call.gated is not during_answer
        await mic(1, True)
        await wait_until(lambda: rt.window_epoch == 2)
        assert pumps[-1].identity.grant_token != call.owner.grant_token
    finally:
        await session.cleanup()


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
    start = int(os.getenv("VCAI_FUZZ_START", "0"))
    for seed in range(start, start + int(os.getenv("VCAI_FUZZ_SEEDS", "150"))):
        rng = random.Random(seed)
        h = await make_harness()
        held: set[int] = set()
        for _ in range(40):
            user = rng.choice([ALICE, BOB, 3])
            match rng.randrange(16):
                case 12:
                    grant = h.consent.grant(user)
                    h.rt.on_wake_word_detected(user, grant.token)
                case 13:
                    h.consent.revoke_sync(user)
                case 14:
                    h.pump.vad(rng.choice([True, False]), h.clock())
                case 15:
                    h.rt.on_member_left(user)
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
                case 5 if h.pump.identity:
                    h.pump.feed(chunk(h.pump.identity.user_id))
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
                    h.rt.hangup_turn(user)
                case 11:
                    if h.provider.may_close.is_set():
                        h.provider.may_close.clear()
                    else:
                        h.provider.may_close.set()
                case 10:
                    held.discard(user)
                    h.rt.on_ptt_removed(user)
                    h.consent.revoke_ptt_permit_sync(user)
            for call in h.provider.sessions:
                assert all(pcm == chunk(call.owner.user_id) for pcm in call.pushes), (
                    seed
                )
            assert sum(not call.gated for call in h.provider.sessions) <= 1
            if rng.random() < 0.6:
                await asyncio.sleep(0)
        assert not h.provider.violations, (seed, h.provider.violations)
        h.output.state = "idle"
        h.provider.may_close.set()
        for user in list(held):
            if not h.rt.on_ptt_released(user):
                h.rt.on_ptt_removed(user)
                h.consent.revoke_ptt_permit_sync(user)
        if h.pump.finished:
            h.pump.end(speech=False)
        h.pump.vad(False, h.clock())  # A wake speaker also stops talking.
        await h.settle()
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
    assert "remove it to get the answer" in card() and "keep it on" not in card()

    await session.handle_pushtotalk_reaction(1, True)
    runtime = session.live.runtime
    await wait_until(lambda: runtime.state is not S.STANDBY)
    await session.bot_state.set_state(BotStateEnum.LIVE_OPENING)
    await session.bot_state.set_state(BotStateEnum.LIVE_ACTIVE)
    session.ui_manager.live_status = runtime.status
    assert f"remove {MIC} to get the answer" in card()
    await session.handle_pushtotalk_reaction(1, False)
    session.ui_manager.live_status = runtime.status
    assert "⏳ Answering" in card()
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_clock_that_stops_by_itself_counts_as_a_stopped_reader():
    session, _provider = await manual_session()
    session.live.pump.close()
    await wait_until(lambda: not session.flags.reader_ok)
    await session.wait_quiescent()
    assert "stopped receiving" in session.ui_manager.get_message_content()
    await session.cleanup()
