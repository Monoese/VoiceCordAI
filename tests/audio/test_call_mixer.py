"""Several people on one clock: each voice stays apart, and gone means gone."""

import asyncio
import random
import time
from unittest.mock import Mock

import numpy as np
import pytest

from src.ai_services.live_uplink import GatedPcmUplink
from src.audio import capture_clock
from src.audio.call_mixer import CallMixer
from src.audio.contracts import CallChunk
from src.audio.ingress import VoiceIngress
from src.audio.mixing import VoiceMixer
from src.core.consent import ConsentRegistry
from tests.support.ingress import drain, identity, rtp, tick, write

SIZE = 1920  # 40 ms of 24 kHz mono s16le.


@pytest.fixture
def sink():
    reader = VoiceIngress(ConsentRegistry())
    yield reader
    reader.cleanup()


@pytest.fixture
def mixer(sink):
    return CallMixer(sink, loop=Mock())


def join(sink, mixer, uid, **kwargs):
    permit = sink.registry.join_call(uid, **kwargs)
    mixer.add(identity(sink, permit))
    return permit


def say(sink, uid, value, seqs):
    for seq in seqs:
        write(sink, seq, uid=uid, ssrc=uid, value=value)


def levels(chunks):
    """The loudest level of every voice, by the permit it was captured under."""
    heard = {}
    for chunk in chunks:
        for token, pcm in chunk.voices:
            level = int(np.abs(np.frombuffer(pcm, "<i2")).max())
            heard[token] = max(heard.get(token, 0), level)
    return heard


def tokens(chunks):
    return {token for chunk in chunks for token, _ in chunk.voices}


# ------------------------------------------------------------------ the clock
def test_everybody_is_heard_and_kept_apart(sink, mixer):
    alice, bob = join(sink, mixer, 1), join(sink, mixer, 2)
    mixer.set_running(True)
    say(sink, 1, 1000, range(1, 9))
    say(sink, 2, 3000, range(1, 9))
    tick(mixer, 12)
    heard = levels(drain(mixer.chunks))
    assert heard[alice.token] == pytest.approx(1000, rel=0.1)
    assert heard[bob.token] == pytest.approx(3000, rel=0.1)


def test_the_stream_never_pauses_even_when_nobody_speaks(sink, mixer):
    mixer.set_running(True)
    tick(mixer, 10)
    join(sink, mixer, 1)
    tick(mixer, 10)
    chunks = drain(mixer.chunks)
    assert len(chunks) == 10
    assert all(chunk.voices == () and chunk.size == SIZE for chunk in chunks)


def test_nothing_is_queued_while_the_call_is_not_running(sink, mixer):
    join(sink, mixer, 1)
    say(sink, 1, 1000, range(1, 9))
    tick(mixer, 12)
    assert drain(mixer.chunks) == []
    mixer.set_running(True)
    tick(mixer, 4)
    assert drain(mixer.chunks)
    mixer.set_running(False)
    tick(mixer, 4)
    assert drain(mixer.chunks) == []


@pytest.mark.parametrize("how", ["leave", "revoke"])
def test_who_leaves_is_gone_from_the_next_chunk_and_others_stay(sink, mixer, how):
    alice, bob = join(sink, mixer, 1), join(sink, mixer, 2)
    mixer.set_running(True)
    say(sink, 1, 1000, range(1, 20))
    say(sink, 2, 3000, range(1, 20))
    tick(mixer, 7)  # Alice's first half of a chunk is already converted.
    drain(mixer.chunks)
    if how == "leave":
        mixer.remove_sync(1)
    else:
        sink.registry.leave_call_sync(1)
    tick(mixer, 7)
    assert tokens(drain(mixer.chunks)) == {bob.token}
    assert not mixer.hears(1, alice.token)


def test_leaving_while_a_frame_is_converted_drops_that_frame(sink, mixer, monkeypatch):
    permit = join(sink, mixer, 1)
    mixer.set_running(True)
    say(sink, 1, 1000, range(1, 9))
    decode = capture_clock.SpeakerLane.decode

    def leave_meanwhile(lane, *args):
        frame = decode(lane, *args)
        sink.registry.leave_call_sync(1)
        return frame

    tick(mixer, 4)
    drain(mixer.chunks)
    monkeypatch.setattr(capture_clock.SpeakerLane, "decode", leave_meanwhile)
    tick(mixer, 4)
    assert permit.token not in tokens(drain(mixer.chunks))


@pytest.mark.parametrize("rate", [None, 16000])
def test_forgetting_drops_the_past_and_keeps_the_person(sink, mixer, monkeypatch, rate):
    permit = join(sink, mixer, 1)
    mixer.set_running(True)
    say(sink, 1, 9000, range(1, 20))
    decode = capture_clock.SpeakerLane.decode

    def forget_meanwhile(lane, *args):
        frame = decode(lane, *args)
        mixer.forget_sync(target_rate=rate)
        return frame

    tick(mixer, 6)
    before = time.monotonic()
    with monkeypatch.context() as patch:
        patch.setattr(capture_clock.SpeakerLane, "decode", forget_meanwhile)
        tick(mixer)
    write(sink, 20, uid=1, ssrc=1, value=9000, at=before)  # Was still in the decoder.
    tick(mixer, 30)
    assert not tokens(drain(mixer.chunks))
    say(sink, 1, 500, range(60, 70))
    tick(mixer, 14)
    chunks = drain(mixer.chunks)
    assert levels(chunks) == {permit.token: pytest.approx(500, rel=0.1)}
    assert {c.size for c in chunks} == {(rate or 24000) * 2 * 40 // 1000}


def test_a_clock_that_fails_says_that_nobody_is_heard(sink, monkeypatch):
    mixer = CallMixer(sink, loop=Mock())
    permit = join(sink, mixer, 1)
    monkeypatch.setattr(mixer, "_tick", Mock(side_effect=RuntimeError))
    mixer.start()
    mixer.join(2)
    assert not mixer.is_alive() and not mixer.hears(1, permit.token)
    with pytest.raises(asyncio.QueueShutDown):
        mixer.chunks.get_nowait()


def test_coming_back_starts_a_new_lane_without_old_audio(sink, mixer):
    old = join(sink, mixer, 1)
    mixer.set_running(True)
    say(sink, 1, 9000, range(1, 6))
    sink.registry.leave_call_sync(1)
    new = join(sink, mixer, 1)
    assert new.token != old.token
    say(sink, 1, 500, range(20, 26))
    tick(mixer, 12)
    assert levels(drain(mixer.chunks)) == {new.token: pytest.approx(500, rel=0.1)}


def test_an_old_packet_released_late_is_not_heard(sink, mixer):
    asked = time.monotonic()
    join(sink, mixer, 1)
    mixer.set_running(True)
    write(sink, 1, at=asked - 1, value=9000)
    tick(mixer, 6)
    assert not tokens(drain(mixer.chunks))


def test_the_wake_word_brings_the_words_said_with_it(sink, mixer):
    ear = sink.registry.grant(1)
    sink.add_scan(ear)
    say(sink, 1, 2000, range(1, 5))
    permit = sink.registry.join_call(1, ear_token=ear.token, called=True)
    mixer.add(identity(sink, permit), after_seq=1)
    mixer.set_running(True)
    tick(mixer, 10)
    assert levels(drain(mixer.chunks))[permit.token] == pytest.approx(2000, rel=0.1)


def test_a_wake_word_said_before_leaving_cannot_bring_anybody_back(sink, mixer):
    ear = sink.registry.grant(1)
    scan = sink.add_scan(ear)
    old = sink.registry.join_call(1, ear_token=ear.token)
    mixer.add(identity(sink, old))
    say(sink, 1, 2000, range(1, 5))
    detected = scan.serial  # Its detection is still on the way.
    sink.registry.leave_call_sync(1)
    assert detected <= scan.invalid_through and not scan.pending
    permit = sink.registry.join_call(1, ear_token=ear.token)
    with pytest.raises(ValueError):
        mixer.add(identity(sink, permit), after_seq=detected)


def test_a_packet_from_before_leaving_never_reaches_the_ear_again(sink, mixer):
    ear = sink.registry.grant(1)
    scan = sink.add_scan(ear)
    old = sink.registry.join_call(1, ear_token=ear.token, called=True)
    mixer.add(identity(sink, old))
    before = time.monotonic()  # Arrived now, but the decoder still holds it.
    sink.registry.leave_call_sync(1)
    write(sink, 1, at=before, value=9000)
    assert not scan.pending
    write(sink, 2, value=500)
    assert [packet.seq for _, packet in scan.pending] == [2]
    # The decoder starts afresh too, although the ear stayed on.
    late, packet = rtp(3), rtp(4)
    sink.arrivals.record(late, 1, before)
    sink.arrivals.record(packet, 1, time.monotonic())
    assert sink.arrivals.authorization_started(late) is None
    assert sink.arrivals.authorization_started(packet) > ear.granted_at


def test_a_button_does_not_reach_back_to_what_the_ear_heard(sink, mixer):
    ear = sink.registry.grant(1)
    sink.add_scan(ear)
    say(sink, 1, 8000, range(1, 6))
    permit = sink.registry.join_call(1)
    mixer.add(identity(sink, permit), after_seq=1)
    mixer.set_running(True)
    tick(mixer, 12)
    assert not tokens(drain(mixer.chunks))


@pytest.mark.parametrize("source", ["ear", "press"])
def test_only_a_permit_for_the_call_opens_a_lane(sink, mixer, source):
    registry = sink.registry
    grant = registry.grant(1) if source == "ear" else registry.issue_ptt_permit(1)
    with pytest.raises(ValueError):
        mixer.add(identity(sink, grant))


def test_who_leaves_is_taken_out_of_the_chunks_that_wait(sink, mixer):
    alice, bob = join(sink, mixer, 1), join(sink, mixer, 2)
    mixer.set_running(True)
    say(sink, 1, 1000, range(1, 12))
    say(sink, 2, 3000, range(1, 12))
    tick(mixer, 9)  # Four chunks, and Alice's half of the next one.
    sink.registry.leave_call_sync(1)
    join(sink, mixer, 1)
    tick(mixer, 1)
    chunks = drain(mixer.chunks)
    assert len(chunks) == 5 and tokens(chunks) == {bob.token}
    assert not any(alice.token in chunk.speaking for chunk in chunks)


def test_starting_twice_does_not_break_the_stream(sink, mixer):
    join(sink, mixer, 1)
    mixer.set_running(True)
    tick(mixer, 3)
    mixer.set_running(True)
    tick(mixer, 3)
    assert len(drain(mixer.chunks)) == 3


def test_a_joiner_with_earlier_words_catches_up_in_a_pause(sink, mixer):
    """Otherwise they would stay behind everybody else for the whole call."""
    ear = sink.registry.grant(1)
    sink.add_scan(ear)
    say(sink, 1, 2000, range(1, 21))
    permit = sink.registry.join_call(1, ear_token=ear.token, called=True)
    other = join(sink, mixer, 2)
    mixer.set_running(True)
    tick(mixer, 4)
    mixer.add(identity(sink, permit), after_seq=1)
    heard = {permit.token: [], other.token: []}

    def run(ticks, talk=()):
        for t in range(ticks):
            now = 21 + next(slots)
            if t in talk:
                for uid in (1, 2):
                    write(sink, now, uid=uid, ssrc=uid, value=5000)
            tick(mixer)
            for chunk in drain(mixer.chunks):
                for token, pcm in chunk.voices:
                    if np.abs(np.frombuffer(pcm, "<i2")).max() > 4000:
                        heard[token].append(now)

    slots = iter(range(1000))
    run(40)  # Nobody speaks while the earlier words are played.
    run(30, talk=range(10, 12))
    first, second = (min(times) for times in heard.values())
    assert abs(first - second) <= 2


def test_a_repeated_or_late_join_does_not_disturb_the_lane(sink, mixer):
    old = join(sink, mixer, 1)
    late = identity(sink, old)
    sink.registry.leave_call_sync(1)
    new = join(sink, mixer, 1)
    mixer.add(identity(sink, new))
    with pytest.raises(ValueError):
        mixer.add(late)
    mixer.set_running(True)
    say(sink, 1, 1000, range(1, 9))
    tick(mixer, 12)
    assert tokens(drain(mixer.chunks)) == {new.token}


def test_a_new_call_permit_starts_with_a_fresh_decoder(sink):
    """Opus state would otherwise carry the speech of the pause into the call."""

    def started(seq):
        packet = rtp(seq)
        sink.arrivals.record(packet, 1, time.monotonic())
        return sink.arrivals.authorization_started(packet)

    assert started(1) is None
    first = sink.registry.join_call(1)
    assert started(2) == first.granted_at
    sink.registry.leave_call_sync(1)
    assert started(3) is None
    assert started(4) is None
    second = sink.registry.join_call(1)
    assert started(5) == second.granted_at > first.granted_at


def test_a_dead_or_closed_clock_hears_nobody(sink, mixer):
    permit = join(sink, mixer, 1)
    assert not mixer.hears(1, permit.token)  # Never started.
    mixer.start()
    try:
        assert mixer.hears(1, permit.token)
        assert not mixer.hears(1, permit.token + 1) and not mixer.hears(2, 0)
    finally:
        mixer.close()
        mixer.join(2)
    assert not mixer.hears(1, permit.token)
    with pytest.raises(RuntimeError):
        mixer.add(identity(sink, permit))


def test_local_vad_names_who_speaks(sink, mixer, monkeypatch):
    alice, bob = join(sink, mixer, 1), join(sink, mixer, 2)
    mixer.set_running(True)
    monkeypatch.setattr(
        capture_clock.webrtcvad.Vad,
        "is_speech",
        lambda _, pcm, rate: any(pcm),
        raising=False,
    )
    say(sink, 1, 1000, range(1, 3))  # So short that only one half knows of it.
    tick(mixer, 8)
    assert {alice.token} in [chunk.speaking for chunk in drain(mixer.chunks)]
    tick(mixer, 8)
    assert drain(mixer.chunks)[-1].speaking == set()
    assert bob.token != alice.token


# ------------------------------------------------------------------ the mix
def voice(level):
    return np.full(SIZE // 2, level, "<i2").tobytes()


def mixed(mixer, *levels):
    return np.frombuffer(mixer.mix([voice(x) for x in levels], SIZE), "<i2")


def test_one_voice_is_passed_on_untouched_and_nobody_is_silence():
    mixer = VoiceMixer()
    assert mixer.mix([voice(-32768)], SIZE) == voice(-32768)
    assert mixer.mix([], SIZE) == bytes(SIZE)


def test_quiet_voices_are_added():
    assert set(mixed(VoiceMixer(), 1000, -200, 30)) == {830}


def test_loud_voices_are_turned_down_together_and_slowly_up_again():
    mixer = VoiceMixer()
    loud = mixed(mixer, 30000, 30000).astype(int)
    assert (loud > 31900).all()  # The first 2 ms may be cut off, but never wrap.
    assert (loud[48:] <= 32000).all()
    after = [int(mixed(mixer, 5000, 5000)[-1]) for _ in range(40)]
    assert after == sorted(after) and after[0] < 6000 and after[-1] == 10000


def test_one_loud_voice_stays_whole_after_the_others_went_silent():
    mixer = VoiceMixer()
    mixed(mixer, 30000, 30000)
    alone = mixed(mixer, -32768).astype(int)
    assert (alone < -16000).all() and (np.diff(alone) <= 0).all()  # No wrap-around.


# ------------------------------------------------------------------ the queue
def opened():
    uplink = GatedPcmUplink(asyncio.get_running_loop(), preroll_max_ms=0)
    uplink.mark_started()
    assert uplink.activate()
    return uplink


def chunk(**voices):
    parts = tuple((int(k[1:]), voice(v)) for k, v in voices.items())
    return CallChunk(parts, SIZE, frozenset(token for token, _ in parts))


@pytest.mark.asyncio
async def test_a_queued_voice_can_still_be_taken_out():
    uplink = opened()
    for _ in range(3):
        assert uplink.push(chunk(t1=1000, t2=200))
    assert await uplink.next_chunk() == voice(1200)
    uplink.drop_voice_sync(1)
    assert await uplink.next_chunk() == voice(200)
    uplink.drop_voice_sync(2)
    assert await uplink.next_chunk() == bytes(SIZE)  # The stream goes on.


@pytest.mark.asyncio
async def test_no_voice_is_sent_after_its_permit_ended(sink, mixer):
    """Random joins and leaves: what the writer gets is only ever permitted."""
    rng = random.Random(7)
    uplink = opened()
    registry = sink.registry
    registry.subscribe(lambda permit: uplink.drop_voice_sync(permit.token))
    mixer.set_running(True)
    # One bit per person, so that a mix says who is in it.
    level = {uid: 512 << uid for uid in (0, 1, 2)}
    sent = queued = 0
    for seq in range(1, 1500):
        uid = rng.choice((0, 1, 2))
        action = rng.random()
        if action < 0.03:
            registry.leave_call_sync(uid)
        elif action < 0.12 and uid not in registry.snapshot.calls:
            join(sink, mixer, uid)
        for person, value in level.items():
            write(sink, seq, uid=person, ssrc=person, value=value)
        tick(mixer)
        if action > 0.4:
            for item in drain(mixer.chunks):
                valid = {p.token for p in registry.snapshot.calls.values()}
                for token in tokens([item]) - valid:
                    item = item.without(token)
                queued += uplink.push(item)
        if action > 0.45 and queued:
            queued -= 1
            pcm = np.frombuffer(await uplink.next_chunk(), "<i2")
            present = round(int(pcm[-1]) / 512)
            allowed = sum(1 << uid for uid in registry.snapshot.calls)
            assert not present & ~allowed
            sent += present > 0
    assert sent > 100
