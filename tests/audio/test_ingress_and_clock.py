"""Reader, wake and owner acceptance tests. Drive clock slots without sleeps."""

import asyncio
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from discord.ext.voice_recv import router
from discord.ext.voice_recv.buffer import HeapJitterBuffer

from src.audio import capture_clock, wakeword
from src.audio.call_mixer import CallMixer
from src.audio.capture_clock import CoalescedAsyncQueue
from src.audio.dave_adapter import PacketArrivals, install_dave_receive_adapter
from src.audio.ingress import PREROLL_FRAMES, VoiceIngress
from src.audio.processing import (
    DISCORD_FORMAT,
    OPENAI_FORMAT,
    WAKE_WORD_FORMAT,
    RealtimeAudioProcessor,
)
from src.audio.wakeword import WakeWordPool
from src.config.config import Config
from src.core.consent import ConsentRegistry
from tests.support.sessions import wait_until
from tests.support.ingress import (
    BlockingModel,
    drain,
    identity,
    pcm,
    rtp,
    tick,
    write,
)


@pytest.fixture
def sink():
    reader = VoiceIngress(ConsentRegistry())
    yield reader
    reader.cleanup()


@pytest.mark.parametrize("source", ["wake_word", "button"])
def test_jitter_buffer_residue_before_consent(monkeypatch, sink, source):
    # Install the real adapter on a router feeding the pinned heap. No extra
    # attributes can be set on the real slotted RTPPacket.
    heap = HeapJitterBuffer()
    monkeypatch.setattr(
        router.PacketRouter, "feed_rtp", lambda self, packet: heap.push(packet)
    )
    install_dave_receive_adapter()
    vc = SimpleNamespace(
        _ssrc_to_id={7: 1}, _connection=SimpleNamespace(dave_protocol_version=0)
    )
    fake = SimpleNamespace(reader=SimpleNamespace(voice_client=vc), sink=sink)
    user = SimpleNamespace(id=1)
    registry = sink.registry
    registry.grant(1)  # An ear cannot authorize earlier audio for Join.
    router.PacketRouter.feed_rtp(fake, rtp(117))
    assert heap.pop() is None
    if source == "wake_word":
        registry.revoke_sync(1)
        grant = registry.grant(1)
    else:
        grant = registry.join_call(1)
    owner = sink.open_owner(identity(sink, grant))
    router.PacketRouter.feed_rtp(fake, rtp(118))
    stale = heap.pop()
    assert stale.sequence == 117
    sink.write(user, SimpleNamespace(packet=stale, pcm=pcm(117)))
    assert not owner.pending
    router.PacketRouter.feed_rtp(fake, rtp(119))
    sink.write(user, SimpleNamespace(packet=heap.pop(), pcm=pcm(118)))
    assert [p.seq for p in owner.pending] == [118]


def test_arrival_is_bounded_one_use_and_rejects_duplicate_rtp_key():
    table = PacketArrivals(4, capacity=1)
    old = rtp(1)
    new = rtp(2)
    table.record(old, 1, 1.0)
    table.record(new, 1, 2.0)
    assert table.take(old) is None
    assert table.take(rtp(2)) is None
    assert table.take(new).reader_epoch == 4
    assert table.take(new) is None


def test_unknown_unmapped_synthetic_wrong_reader_or_early_owner(sink):
    grant = sink.registry.grant(1)
    owner = sink.open_owner(
        replace(identity(sink, grant), captured_at=grant.granted_at + 1)
    )
    user = SimpleNamespace(id=1)
    for uid, source in ((1, None), (2, user), (None, user)):
        packet = rtp(117)
        if uid is not None:
            sink.arrivals.record(packet, uid, grant.granted_at + 2)
        sink.write(source, SimpleNamespace(packet=packet, pcm=pcm(1)))
    write(sink, 119, at=grant.granted_at + 0.5)
    sink.arrivals = PacketArrivals(sink.reader_epoch - 1)
    write(sink, 120, at=grant.granted_at + 2)
    assert not owner.pending


def test_router_p99_and_reader_queue_isolation(monkeypatch, sink):
    def forbidden(*args, **kwargs):
        pytest.fail("DSP on router thread")

    monkeypatch.setattr(wakeword.WakeWordModel, "score", forbidden)
    monkeypatch.setattr(RealtimeAudioProcessor, "convert_sync", forbidden)
    grant = sink.registry.grant(1)
    old = VoiceIngress(sink.registry)
    old_owner = old.open_owner(identity(old, grant))
    write(old, 1)
    owner = sink.open_owner(identity(sink, grant))
    scan = sink.add_scan(grant)
    assert not sink.wants_opus()
    user = SimpleNamespace(id=1)
    data = SimpleNamespace(pcm=bytearray(pcm(1)))
    costs = []
    for i in range(1000):
        data.packet = rtp(i)
        sink.arrivals.record(data.packet, 1, time.monotonic())
        start = time.perf_counter_ns()
        sink.write(user, data)
        costs.append(time.perf_counter_ns() - start)
    assert sorted(costs)[989] < 200_000
    data.pcm[:] = pcm(2)
    old.cleanup()
    assert not old_owner.pending and owner.pending and scan.pending
    assert owner.pending[-1].pcm == pcm(1)
    assert owner.pending[-1] is scan.pending[-1][1]
    assert owner.pending.pop().seq == scan.pending[-1][1].seq == 999
    assert scan.dropped == 1000 - scan.pending.maxlen
    sink.suspend_wake()
    write(sink, 1000, value=1)
    assert owner.pending[-1].seq == 1000 and not scan.pending
    sink.cleanup()
    assert not owner.pending and not scan.pending


def mixer_for(sink, *, seq=0):
    mixer = CallMixer(sink, loop=Mock())
    mixer.add(identity(sink, sink.registry.join_call(1), seq))
    mixer.set_running(True)
    return mixer


def audio(chunk):
    if not chunk.voices:
        return bytes(chunk.size)
    ((_, data),) = chunk.voices
    return data


def test_exact_dtx_and_wraparound_with_reordered_and_late_packets(sink):
    mixer = mixer_for(sink, seq=31)
    start = 0xFFFFFF00
    write(sink, 1, ts=start)
    write(sink, 2, ts=start + 960)
    tick(mixer, 4)
    silence, first = drain(mixer.chunks)
    assert not silence.voices and len(audio(first)) == 1920
    assert first.voices[0][0] == sink.registry.snapshot.calls[1].token
    assert audio(first) == RealtimeAudioProcessor().convert_sync(
        pcm(100) + pcm(200), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )
    write(sink, 3, ts=start + 960)
    tick(mixer, 38)
    write(sink, 44, ts=start + 43 * 960)
    write(sink, 43, ts=start + 42 * 960)
    tick(mixer, 4)
    chunks = drain(mixer.chunks)
    assert len(chunks) == 21
    assert [audio(c) for c in chunks[:20]] == [bytes(1920)] * 20
    assert audio(chunks[20]) == RealtimeAudioProcessor().convert_sync(
        pcm(4300) + pcm(4400), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )
    assert mixer._lanes[1].jitter.late == 1


def test_ssrc_switch_resets_anchor_and_filter(sink):
    mixer = mixer_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(mixer, 4)
    assert len(drain(mixer.chunks)) == 2
    write(sink, 3, ssrc=8, ts=0xABCDE000)
    write(sink, 4, ssrc=8, ts=0xABCDE000 + 960)
    tick(mixer, 4)
    assert audio(mixer.chunks.get_nowait()) == bytes(1920)
    assert audio(mixer.chunks.get_nowait()) == RealtimeAudioProcessor().convert_sync(
        pcm(300) + pcm(400), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )


def test_gate_close_during_inflight_conversion(monkeypatch, sink):
    mixer = mixer_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(mixer, 3)
    started = threading.Event()
    release = threading.Event()
    processor = mixer._lanes[1].processor
    convert = processor.convert_sync

    def blocked(*args):
        started.set()
        release.wait(3)
        return convert(*args)

    monkeypatch.setattr(processor, "convert_sync", blocked)
    worker = threading.Thread(target=mixer._tick)
    worker.start()
    try:
        assert started.wait(2)
        sink.registry.leave_call_sync(1)
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(3)
    assert all(not c.voices and not c.speaking for c in drain(mixer.chunks))


@pytest.mark.asyncio
async def test_clock_thread_reader_cleanup_stops_and_unblocks_loop(sink):
    mixer = CallMixer(sink)
    mixer.add(identity(sink, sink.registry.join_call(1)))
    mixer.set_running(True)
    mixer.start()
    chunk = await asyncio.wait_for(mixer.chunks.get(), 3)
    assert audio(chunk) == bytes(1920)
    sink.cleanup()
    await asyncio.to_thread(mixer.join, 2)
    assert not mixer.is_alive()
    with pytest.raises(asyncio.QueueShutDown):
        await mixer.chunks.get()


@pytest.mark.asyncio
async def test_bridge_burst_coalesces_and_rearms_without_lost_wakeups():
    loop = asyncio.get_running_loop()
    proxy = Mock(wraps=loop)
    queue = CoalescedAsyncQueue[int](proxy, 100)
    for i in range(100):
        assert queue.push(i)
    assert proxy.call_soon_threadsafe.call_count == 1
    assert [await queue.get() for _ in range(100)] == list(range(100))
    # Drain before the scheduled callback runs, then enqueue again.
    assert queue.push(100)
    assert proxy.call_soon_threadsafe.call_count == 1
    assert await asyncio.wait_for(queue.get(), 1) == 100
    for i in range(5):
        task = asyncio.create_task(queue.get())
        await asyncio.sleep(0)
        await asyncio.to_thread(queue.push, i)
        assert await asyncio.wait_for(task, 1) == i
    for i in range(110):
        queue.push(i)
    assert queue.dropped == 10
    assert drain(queue) == list(range(10, 110))
    queue.close()
    assert not queue.push(111)


@pytest.mark.asyncio
async def test_wake_worker_scores_full_windows_and_splices_the_prefix_once(
    monkeypatch, sink
):
    model = BlockingModel(2)
    monkeypatch.setattr(wakeword, "WakeWordModel", lambda _: model)
    loop_thread = threading.get_ident()
    hits = asyncio.Queue()

    def detected(*args):
        assert threading.get_ident() == loop_thread
        hits.put_nowait(args)

    pool = WakeWordPool(sink, detected)
    grant = sink.registry.grant(1)
    other = sink.registry.grant(2)
    try:
        assert pool.add_user(1, grant.token) and pool.add_user(1, grant.token)
        assert not pool.add_user(1, other.token)
        assert pool.detector_count() == 1 and pool.has_user(1)
        for seq in range(1, 5):
            write(sink, seq)
        uid, token, serial, at = await asyncio.wait_for(hits.get(), 3)
        assert at >= grant.granted_at
        assert (uid, token, serial) == (
            1,
            grant.token,
            4,
        )
        assert model.reset.called
        for seq in range(5, 10):
            write(sink, seq)
        assert await asyncio.to_thread(model.entered.wait, 3)
        assert all(tid != loop_thread for tid in model.threads)
        assert [s.nbytes for s in model.samples] == [2560, 2560]
        history = pool.preroll(1, token, after_seq=serial)
        assert [f.serial for f in history] == [5, 6, 7]
        assert all(len(f.pcm) == 960 for f in history)
        # Frame 8 is in-flight and 9 is queued. They must splice exactly once,
        # even with inference stopped.
        permit = sink.registry.join_call(1, ear_token=grant.token, called=True)
        mixer = CallMixer(sink)
        mixer.add(identity(sink, permit, seq=serial + 1), after_seq=serial)
        mixer.set_running(True)
        write(sink, 10)
        tick(mixer, 8)
        silence, *chunks = drain(mixer.chunks)
        assert not silence.voices and len(chunks) == 3
        assert all(c.voices[0][0] == permit.token for c in chunks)
        samples = np.frombuffer(b"".join(audio(c) for c in chunks), dtype="<i2")
        assert list(samples.reshape(6, 480)[:, -1]) == [500, 600, 700, 800, 900, 1000]
        assert samples.tobytes() == RealtimeAudioProcessor().convert_sync(
            b"".join(pcm(i * 100) for i in range(5, 11)),
            DISCORD_FORMAT,
            OPENAI_FORMAT,
            "uninterrupted",
        )
        assert mixer._lanes[1].processor is not pool._processor
        sink.registry.revoke_sync(1)
        assert not pool.preroll(1, token, after_seq=0)
        assert pool.detector_count() == 0 and not pool.has_user(1)
        assert not mixer.hears(1, permit.token)
    finally:
        model.resume.set()
        pool.close()
        await asyncio.to_thread(pool.join, 3)
    assert not pool._thread.is_alive() and hits.empty()
    assert model.reset.called


@pytest.mark.asyncio
async def test_overload_drops_stale_prediction_and_resets_features(monkeypatch):
    model = BlockingModel(1)
    monkeypatch.setattr(wakeword, "WakeWordModel", lambda _: model)
    sink = VoiceIngress(ConsentRegistry(), scan_capacity=4)
    hits = asyncio.Queue()
    pool = WakeWordPool(sink, lambda *args: hits.put_nowait(args))
    grant = sink.registry.grant(1)
    try:
        assert pool.add_user(1, grant.token)
        for seq in range(1, 5):
            write(sink, seq)
        assert await asyncio.to_thread(model.entered.wait, 3)
        for seq in range(5, 21):
            write(sink, seq)
        assert sink._scans[1].dropped > 0
        model.resume.set()
        hit = await asyncio.wait_for(hits.get(), 3)
        assert hit[2] == 20 and hits.empty()
        assert model.reset.call_count >= 2
        assert model.reset.called
        history = pool.preroll(1, grant.token, after_seq=0)
        assert [f.serial for f in history] == [17, 18, 19, 20]
        sink.registry.revoke_all_sync()
        assert pool.detector_count() == 0
        assert not pool.preroll(1, grant.token, after_seq=0)
    finally:
        model.resume.set()
        sink.cleanup()
        await asyncio.to_thread(pool.join, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", ["call", "ear"])
async def test_retired_call_scanner_cannot_report_after_regrant_or_roundtrip(
    monkeypatch, sink, switch
):
    model = BlockingModel(1)
    monkeypatch.setattr(wakeword, "WakeWordModel", lambda _: model)
    callback = Mock()
    pool = WakeWordPool(sink, callback)
    grant = sink.registry.join_call(1)
    try:
        assert pool.add_user(1, grant.token)
        for seq in range(1, 5):
            write(sink, seq)
        assert await asyncio.to_thread(model.entered.wait, 3)
        old = time.monotonic()
        if switch == "ear":
            ear = sink.registry.grant(1)
            assert pool.add_user(1, ear.token)
            sink.registry.revoke_sync(1)
        else:
            sink.registry.leave_call_sync(1)
            assert not pool.has_user(1)
            grant = sink.registry.join_call(1)
        assert pool.add_user(1, grant.token)
        for seq in range(5, 9):
            write(sink, seq, at=old)
        model.resume.set()
        for seq in range(9, 13):
            write(sink, seq)
        await wait_until(lambda: callback.called)
        assert callback.call_count == 1 and callback.call_args.args[2] == 4
        assert callback.call_args.args[3] > old
        assert len(model.samples) == 2
    finally:
        model.resume.set()
        sink.cleanup()
        await asyncio.to_thread(pool.join, 3)


@pytest.mark.asyncio
async def test_revoke_during_onnx_cannot_publish_even_after_regrant(monkeypatch, sink):
    model = BlockingModel(1)
    monkeypatch.setattr(wakeword, "WakeWordModel", lambda _: model)
    callback = Mock()
    pool = WakeWordPool(sink, callback)
    grant = sink.registry.grant(1)
    try:
        assert pool.add_user(1, grant.token)
        for seq in range(1, 5):
            write(sink, seq)
        assert await asyncio.to_thread(model.entered.wait, 3)
        assert pool.preroll(1, grant.token, after_seq=0)
        sink.registry.revoke_sync(1)
        assert not pool.has_user(1)
        new = sink.registry.grant(1)
        assert not pool.add_user(1, grant.token)
        assert pool.add_user(1, new.token)
        assert not pool.preroll(1, grant.token, after_seq=0)
        assert not pool.preroll(1, new.token, after_seq=0)
    finally:
        model.resume.set()
        pool.close()
        await asyncio.to_thread(pool.join, 3)
    callback.assert_not_called()
    assert model.reset.called


def test_bounded_per_grant_preroll_and_button_isolation(sink):
    grant = sink.registry.grant(1)
    scan = sink.add_scan(grant)
    assert scan.preroll.maxlen == PREROLL_FRAMES <= 150
    write(sink, 1)
    button = sink.registry.join_call(1)
    owner = sink.open_owner(identity(sink, button))
    assert not owner.pending and not owner.prefix
    sink.registry.revoke_sync(1)
    assert not scan.pending
    write(sink, 2)
    assert [p.seq for p in owner.pending] == [2]


def test_absolute_deadline_skips_stalled_slots(monkeypatch, sink):
    mixer = mixer_for(sink)
    clock = Mock()
    # At the second deadline the OS wakes us 105 ms late.
    clock.perf_counter.side_effect = [0, 0, 0, 0.001, 0.125, 0.126]
    monkeypatch.setattr(capture_clock, "time", clock)
    wait = Mock(side_effect=[False, False, True])
    monkeypatch.setattr(mixer._shutdown, "wait", wait)
    tick_mock = Mock()
    monkeypatch.setattr(mixer, "_tick", tick_mock)
    mixer.run()
    assert [c.args[0] for c in tick_mock.call_args_list] == [0, 5]
    assert mixer.skipped_slots == 5
    assert wait.call_args.args[0] == pytest.approx(0.014)


def test_first_packet_after_a_stall(sink):
    mixer = mixer_for(sink)
    write(sink, 1)
    mixer._tick(skipped=50)
    tick(mixer, 2)
    tick(mixer, 1)
    assert any(audio(drain(mixer.chunks)[1]))


@pytest.mark.asyncio
async def test_disabling_scan_invalidates_a_pending_loop_callback(monkeypatch, sink):
    model = BlockingModel(0)
    monkeypatch.setattr(wakeword, "WakeWordModel", lambda _: model)
    scheduled = threading.Event()
    loop = Mock()
    loop.is_closed.return_value = False
    loop.call_soon_threadsafe.side_effect = lambda *args: scheduled.set()
    callback = Mock()
    pool = WakeWordPool(sink, callback, loop=loop)
    grant = sink.registry.grant(1)
    try:
        assert pool.add_user(1, grant.token)
        for seq in range(1, 5):
            write(sink, seq)
        assert await asyncio.to_thread(scheduled.wait, 3)
        sink.suspend_wake()
        sink.resume_wake()
        deliver, *args = loop.call_soon_threadsafe.call_args.args
        deliver(*args)
        callback.assert_not_called()
        assert not pool.preroll(1, grant.token, after_seq=0)
        with pytest.raises(ValueError):
            sink.open_owner(identity(sink, grant), after_seq=4)
    finally:
        sink.cleanup()
        await asyncio.to_thread(pool.join, 3)


@pytest.mark.asyncio
async def test_offline_onnx_replay_matches_a_direct_scan(monkeypatch, sink):
    # Compare actual model input and predictions, including post-warmup
    # windows, with resampling and scanning the same PCM frame by frame.
    rng = np.random.default_rng(17)
    frames = [
        rng.integers(-5000, 5000, 1920, dtype=np.int16).tobytes() for _ in range(24)
    ]
    results = []
    complete = threading.Event()
    predict = wakeword.WakeWordModel.score

    def compare(model, samples):
        score = predict(model, samples)
        results.append((samples.tobytes(), score))
        if len(results) == 12:
            complete.set()
        return score

    monkeypatch.setattr(wakeword.WakeWordModel, "score", compare)
    user = SimpleNamespace(id=1)
    pool = WakeWordPool(sink, Mock())
    try:
        path = Config.WAKE_WORD_MODEL_PATH
        model = wakeword.WakeWordModel(path)
        resampler = RealtimeAudioProcessor()
        scan = b"".join(
            resampler.convert_sync(frame, DISCORD_FORMAT, WAKE_WORD_FORMAT, "1")
            for frame in frames
        )
        for at in range(0, len(scan) - 2559, 2560):
            model.score(np.frombuffer(scan[at : at + 2560], dtype=np.int16))
        assert len(results) == 6
        grant = sink.registry.grant(1)
        assert pool.add_user(1, grant.token)
        for i, frame in enumerate(frames):
            packet = rtp(i)
            sink.arrivals.record(packet, 1, time.monotonic())
            sink.write(user, SimpleNamespace(packet=packet, pcm=frame))
        assert await asyncio.to_thread(complete.wait, 10)
        for (old_pcm, old_score), (new_pcm, new_score) in zip(
            results[:6], results[6:], strict=True
        ):
            assert old_pcm == new_pcm
            assert new_score == pytest.approx(old_score, abs=1e-6)
    finally:
        sink.cleanup()
        await asyncio.to_thread(pool.join, 3)


def _latency_step(ticks):
    return {t: [t] if t < 100 else [t - 3] for t in range(ticks) if not 100 <= t < 103}


def _clock_drift(ticks):
    # The sender loses one 20 ms frame every 150 ticks.
    arrivals = {}
    for packet in range(ticks):
        arrivals.setdefault(packet + packet // 150, []).append(packet)
    return arrivals


def _forward_jump(ticks):
    return {t: [t if t < 100 else t + 250] for t in range(ticks)}


def _paused_clock(ticks):
    return {t: [t if t < 100 else t - 10] for t in range(ticks) if not 100 <= t < 110}


def _stale_burst(ticks):
    # 100 ms of late packets arrive together with the current one.
    arrivals = {t: [t] for t in range(ticks) if not 100 <= t < 150}
    arrivals[150] = [*range(100, 106), 150]
    return arrivals


def _reordered(ticks):
    return {t: [t ^ 1] for t in range(ticks)}


def _stable(ticks):
    return {t: [t] for t in range(ticks)}


@pytest.mark.parametrize(
    "scenario",
    [
        _stable,
        _reordered,
        _stale_burst,
        _latency_step,
        _clock_drift,
        _forward_jump,
        _paused_clock,
    ],
)
@pytest.mark.parametrize("first_ts", [0, 0xFFFFFFFF - 150 * 960])
def test_owner_stays_audible_when_packets_leave_the_playout_window(
    sink, scenario, first_ts
):
    """A sender outside the jitter window must recover, not stay silent for the call."""
    mixer = mixer_for(sink)
    ticks = 700
    arrivals = scenario(ticks)
    newest, lags, silent = 0, [], 0
    for t in range(ticks):
        for index in arrivals.get(t, ()):
            newest = max(newest, index)
            write(sink, index, ts=first_ts + index * 960, value=index + 1)
        tick(mixer, 1)
        for chunk in drain(mixer.chunks):
            if t < 400:
                continue
            # Each frame carries its own index as a constant level.
            level = int(np.frombuffer(audio(chunk), "<i2")[-1])
            if level == 0:
                silent += 1
            else:
                lags.append(newest + 1 - level)
    # One drift slip costs at most the five ticks that prove it.
    assert silent <= (6 if scenario is _clock_drift else 0)
    assert len(lags) >= 140
    assert max(lags) <= 5


def test_reanchor_needs_five_rejected_ticks_and_resets_the_filter(sink):
    mixer = mixer_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(mixer, 4)
    drain(mixer.chunks)
    jump = 1000
    for i in range(4):
        write(sink, jump + i, value=5000)
        tick(mixer, 1)
    # DTX ticks neither count nor clear the run.
    tick(mixer, 6)
    assert not any(any(audio(c)) for c in drain(mixer.chunks))
    write(sink, jump + 10, value=100)
    write(sink, jump + 11, value=200)
    tick(mixer, 6)
    heard = b"".join(audio(c) for c in drain(mixer.chunks))
    reference = RealtimeAudioProcessor().convert_sync(
        pcm(200), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )
    # Only the newest rejected packet survives, filtered from a clean state.
    assert reference in heard


def test_first_packet_after_a_resume_gets_a_fresh_decoder(sink):
    """Opus state would otherwise carry suspended speech into the next frame."""
    sink.registry.grant(1)

    def started(seq):
        packet = rtp(seq)
        sink.arrivals.record(packet, 1, time.monotonic())
        return sink.arrivals.authorization_started(packet)

    before = started(1)
    sink.suspend_wake()
    assert started(2) == before
    sink.resume_wake()
    resumed = started(3)
    assert resumed > before and started(4) == resumed


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", ["token", "reader"])
async def test_capture_never_starts_on_an_old_permission(sink, stale):
    old = sink.registry.join_call(1)
    sink.registry.leave_call_sync(1)
    current = sink.registry.join_call(1)
    wrong = {
        "token": {"grant_token": old.token},
        "reader": {"reader_epoch": sink.reader_epoch + 1},
    }[stale]
    mixer = CallMixer(sink)
    mixer.set_running(True)
    with pytest.raises(ValueError, match="Stale"):
        mixer.add(replace(identity(sink, current), **wrong))
    mixer.add(identity(sink, current))
    write(sink, 1, at=old.granted_at)  # Decoded under the new permission.
    tick(mixer, 6)
    assert not any(any(audio(chunk)) for chunk in drain(mixer.chunks))
