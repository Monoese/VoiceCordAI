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

from src.audio import owner_pump, wakeword
from src.audio.contracts import UtteranceEnd
from src.audio.dave_adapter import PacketArrivals, install_dave_receive_adapter
from src.audio.ingress import PREROLL_FRAMES, VoiceIngress
from src.audio.owner_pump import CoalescedAsyncQueue, OwnerChunk, OwnerStreamPump
from src.audio.processing import DISCORD_FORMAT, OPENAI_FORMAT, RealtimeAudioProcessor
from src.audio.wakeword import WakeWordPool
from src.core.consent import ConsentRegistry
from src.config.config import Config
from tests.support.ingress import (
    BlockingModel,
    identity,
    pcm,
    rtp,
    write,
    write_turn,
)


@pytest.fixture
def sink():
    reader = VoiceIngress(ConsentRegistry())
    yield reader
    reader.cleanup()


@pytest.mark.parametrize("source", ["wake_word", "ptt"])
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
    if source == "ptt":
        registry.grant(
            1
        )  # Existing wake permission never authorizes earlier PTT audio.
    else:
        registry.grant(1)
    router.PacketRouter.feed_rtp(fake, rtp(117))
    assert heap.pop() is None
    if source == "wake_word":
        registry.revoke_sync(1)
        grant = registry.grant(1)
    else:
        grant = registry.issue_ptt_permit(1)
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

    monkeypatch.setattr(wakeword.Model, "predict", forbidden)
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


def pump_for(sink, *, seq=0, target_rate=24000):
    grant = sink.registry.issue_ptt_permit(1)
    pump = OwnerStreamPump(sink, loop=Mock(), target_rate=target_rate)
    pump.activate(identity(sink, grant, seq))
    return pump


def tick(pump, count):
    for _ in range(count):
        pump._tick()


def drain(queue):
    items = []
    while True:
        try:
            items.append(queue.get_nowait())
        except asyncio.QueueEmpty:
            return items


def test_exact_dtx_and_wraparound_with_reordered_and_late_packets(sink):
    pump = pump_for(sink, seq=31)
    start = 0xFFFFFF00
    write(sink, 1, ts=start)
    write(sink, 2, ts=start + 960)
    tick(pump, 4)
    first = pump.chunks.get_nowait()
    assert first.identity.seq == 31 and len(first.pcm) == 1920
    assert first.pcm == RealtimeAudioProcessor().convert_sync(
        pcm(100) + pcm(200), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )
    write(sink, 3, ts=start + 960)
    tick(pump, 38)
    write(sink, 44, ts=start + 43 * 960)
    write(sink, 43, ts=start + 42 * 960)
    tick(pump, 4)
    chunks = drain(pump.chunks)
    assert [c.identity.seq for c in chunks] == list(range(32, 53))
    assert [c.pcm for c in chunks[:20]] == [bytes(1920)] * 20
    assert chunks[20].pcm == RealtimeAudioProcessor().convert_sync(
        pcm(4300) + pcm(4400), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )
    assert pump._stream.jitter.late == 1


def test_ssrc_switch_resets_anchor_and_filter(sink):
    pump = pump_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(pump, 4)
    pump.chunks.get_nowait()
    write(sink, 3, ssrc=8, ts=0xABCDE000)
    write(sink, 4, ssrc=8, ts=0xABCDE000 + 960)
    tick(pump, 4)
    assert pump.chunks.get_nowait().pcm == bytes(1920)
    assert pump.chunks.get_nowait().pcm == RealtimeAudioProcessor().convert_sync(
        pcm(300) + pcm(400), DISCORD_FORMAT, OPENAI_FORMAT, "reference"
    )


def test_gate_discards_half_and_stops_silence_mute_keeps_clock(sink):
    pump = pump_for(sink)
    write(sink, 1)
    tick(pump, 3)
    assert pump._stream.half
    pump.gate_close_sync()
    write(sink, 2)
    tick(pump, 60)
    assert not drain(pump.chunks)
    grant = sink.registry.issue_ptt_permit(2)
    pump.activate(identity(sink, grant))
    tick(pump, 4)
    assert pump.chunks.get_nowait().pcm == bytes(1920)
    pump.set_muted_sync(True)
    write(sink, 3, uid=2)
    assert not pump._stream.queue.pending
    tick(pump, 6)
    assert [c.pcm for c in drain(pump.chunks)] == [bytes(1920)] * 3
    pump.set_muted_sync(False)
    write(sink, 4, uid=2)
    tick(pump, 4)
    assert any(any(c.pcm) for c in drain(pump.chunks))
    sink.registry.revoke_ptt_permit_sync(2)
    tick(pump, 8)
    assert not drain(pump.chunks)


def test_owner_vad_30ms_and_target_format(sink):
    pump = pump_for(sink, target_rate=16000)
    vad = pump._stream.vad = Mock()
    vad.is_speech.side_effect = [True, True, False, False]
    tick(pump, 8)
    events = drain(pump.vad_events)
    assert [ev.speaking for ev in events] == [True, False]
    assert all(ev.identity.reader_epoch == sink.reader_epoch for ev in events)
    assert all(ev.observed_at >= ev.identity.captured_at for ev in events)
    assert vad.is_speech.call_count == 4
    assert all(c.args == (bytes(960), 16000) for c in vad.is_speech.call_args_list)
    assert [len(c.pcm) for c in drain(pump.chunks)] == [1280] * 3


def test_gate_close_during_inflight_conversion(monkeypatch, sink):
    pump = pump_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(pump, 3)
    started = threading.Event()
    release = threading.Event()
    convert = pump._convert

    def blocked(*args):
        started.set()
        release.wait(3)
        return convert(*args)

    monkeypatch.setattr(pump, "_convert", blocked)
    worker = threading.Thread(target=pump._tick)
    worker.start()
    try:
        assert started.wait(2)
        sink.registry.revoke_ptt_permit_sync(1)
        assert worker.is_alive()
    finally:
        release.set()
        worker.join(3)
    assert not drain(pump.chunks) and not drain(pump.vad_events)


@pytest.mark.asyncio
async def test_clock_thread_reader_cleanup_stops_and_unblocks_loop(sink):
    pump = OwnerStreamPump(sink)
    pump.activate(identity(sink, sink.registry.grant(1)))
    pump.start()
    chunk = await asyncio.wait_for(pump.chunks.get(), 3)
    assert chunk.pcm == bytes(1920)
    sink.cleanup()
    await asyncio.to_thread(pump.join, 2)
    assert not pump.is_alive()
    with pytest.raises(asyncio.QueueShutDown):
        await pump.chunks.get()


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
async def test_wake_worker_budget_full_windows_and_atomic_prefix_splice(
    monkeypatch, sink
):
    model = BlockingModel(2)
    monkeypatch.setattr(wakeword, "Model", lambda **kwargs: model)
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 1)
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
        assert not pool.add_user(2, other.token)
        assert not pool.add_user(1, other.token)
        assert pool.detector_count() == 1 and pool.has_user(1)
        for seq in range(1, 5):
            write(sink, seq)
        uid, token, epoch, at, serial = await asyncio.wait_for(hits.get(), 3)
        assert (uid, token, epoch, serial) == (
            1,
            grant.token,
            grant.disclosure_epoch,
            4,
        )
        assert at >= grant.granted_at
        model.assert_reset()
        for seq in range(5, 10):
            write(sink, seq)
        assert await asyncio.to_thread(model.entered.wait, 3)
        assert all(tid != loop_thread for tid in model.threads)
        assert [s.nbytes for s in model.samples] == [2560, 2560]
        history = pool.preroll(1, token, after_seq=serial)
        assert [f.serial for f in history] == [5, 6, 7]
        assert all(len(f.pcm) == 960 for f in history)
        # Frame 8 is in-flight and 9 is queued. They must splice exactly once,
        # even with inference stopped, and no pre-wake audio can enter PTT.
        ptt = sink.registry.issue_ptt_permit(1)
        pump = OwnerStreamPump(sink)
        with pytest.raises(ValueError):
            pump.activate(identity(sink, ptt), after_seq=serial)
        pump.activate(identity(sink, grant, seq=serial + 1), after_seq=serial)
        write(sink, 10)
        tick(pump, 8)
        chunks = drain(pump.chunks)
        assert [c.identity.seq for c in chunks] == [5, 6, 7]
        samples = np.frombuffer(b"".join(c.pcm for c in chunks), dtype="<i2")
        assert list(samples.reshape(6, 480)[:, -1]) == [500, 600, 700, 800, 900, 1000]
        assert samples.tobytes() == RealtimeAudioProcessor().convert_sync(
            b"".join(pcm(i * 100) for i in range(5, 11)),
            DISCORD_FORMAT,
            OPENAI_FORMAT,
            "uninterrupted",
        )
        assert pump._stream.processor is not pool._processor
        sink.registry.revoke_sync(1)
        assert not pool.preroll(1, token, after_seq=0)
        assert pool.detector_count() == 0 and not pool.has_user(1)
        assert pump._stream is None
    finally:
        model.resume.set()
        pool.close()
        await asyncio.to_thread(pool.join, 3)
    assert not pool._thread.is_alive() and hits.empty()
    model.assert_reset()


@pytest.mark.asyncio
async def test_overload_drops_stale_prediction_and_resets_features(monkeypatch):
    model = BlockingModel(1)
    monkeypatch.setattr(wakeword, "Model", lambda **kwargs: model)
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
        assert hit[-1] == 20 and hits.empty()
        assert model.reset.call_count >= 2
        model.assert_reset()
        history = pool.preroll(1, grant.token, after_seq=0)
        assert [f.serial for f in history] == [17, 18, 19, 20]
        sink.registry.advance_disclosure_epoch("live_stored.v1")
        assert pool.detector_count() == 0
        assert not pool.preroll(1, grant.token, after_seq=0)
    finally:
        model.resume.set()
        sink.cleanup()
        await asyncio.to_thread(pool.join, 3)


@pytest.mark.asyncio
async def test_revoke_during_onnx_cannot_publish_even_after_regrant(monkeypatch, sink):
    model = BlockingModel(1)
    monkeypatch.setattr(wakeword, "Model", lambda **kwargs: model)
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
    model.assert_reset()


def test_bounded_per_grant_preroll_and_ptt_isolation(sink):
    grant = sink.registry.grant(1)
    scan = sink.add_scan(grant)
    assert scan.preroll.maxlen == PREROLL_FRAMES <= 150
    write(sink, 1)
    ptt = sink.registry.issue_ptt_permit(1)
    owner = sink.open_owner(identity(sink, ptt))
    assert not owner.pending and not owner.prefix
    sink.registry.revoke_sync(1)
    assert not scan.pending
    write(sink, 2)
    assert [p.seq for p in owner.pending] == [2]


def test_absolute_deadline_skips_stalled_slots(monkeypatch, sink):
    from src.audio import owner_pump

    pump = pump_for(sink)
    clock = Mock()
    # At the second deadline the OS wakes us 105 ms late.
    clock.perf_counter.side_effect = [0, 0, 0, 0.001, 0.125, 0.126]
    monkeypatch.setattr(owner_pump, "time", clock)
    wait = Mock(side_effect=[False, False, True])
    monkeypatch.setattr(pump._shutdown, "wait", wait)
    tick_mock = Mock()
    monkeypatch.setattr(pump, "_tick", tick_mock)
    pump.run()
    assert [c.args[0] for c in tick_mock.call_args_list] == [0, 5]
    assert pump.skipped_slots == 5
    assert wait.call_args.args[0] == pytest.approx(0.014)


def test_first_packet_after_stall_and_mid_chunk_mute(sink):
    pump = pump_for(sink)
    write(sink, 1)
    pump._tick(skipped=50)
    tick(pump, 2)
    assert pump._stream.half and any(pump._stream.half)
    first = pump.chunks.get_nowait()
    assert first.pcm == bytes(1920)
    pump.set_muted_sync(True)
    tick(pump, 1)
    muted = pump.chunks.get_nowait()
    assert muted.identity.seq == first.identity.seq + 1
    assert muted.pcm == bytes(1920)


@pytest.mark.asyncio
async def test_overlapping_readers_share_detector_budget(monkeypatch, sink):
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 1)
    monkeypatch.setattr(wakeword, "Model", lambda **kwargs: BlockingModel(0))
    replacement = VoiceIngress(sink.registry)
    first = WakeWordPool(sink, Mock())
    second = WakeWordPool(replacement, Mock())
    grant = sink.registry.grant(1)
    try:
        assert first.add_user(1, grant.token)
        assert not second.add_user(1, grant.token)
        first.remove_user(1)
        assert second.add_user(1, grant.token)
        sink.cleanup()
        assert second.has_user(1)
    finally:
        sink.cleanup()
        replacement.cleanup()
        await asyncio.to_thread(first.join, 3)
        await asyncio.to_thread(second.join, 3)


@pytest.mark.asyncio
async def test_disabling_scan_invalidates_a_pending_loop_callback(monkeypatch, sink):
    model = BlockingModel(0)
    monkeypatch.setattr(wakeword, "Model", lambda **kwargs: model)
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
async def test_offline_onnx_replay_matches_legacy_sink(monkeypatch, sink):
    from src.audio.sinks import ManualControlSink
    from src.bot.state import BotState, BotStateEnum

    # Compare actual model input and predictions, including post-warmup
    # windows, with the legacy 40 ms resampling path on the same PCM.
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    await state.grant_consent(1)
    legacy = ManualControlSink(state, {1}, Mock(), Mock())
    rng = np.random.default_rng(17)
    frames = [
        rng.integers(-5000, 5000, 1920, dtype=np.int16).tobytes() for _ in range(24)
    ]
    results = []
    complete = threading.Event()
    predict = wakeword.Model.predict

    def compare(model, samples):
        score = predict(model, samples)
        results.append((samples.tobytes(), score))
        if len(results) == 12:
            complete.set()
        return score

    monkeypatch.setattr(wakeword.Model, "predict", compare)
    user = SimpleNamespace(id=1)
    pool = WakeWordPool(sink, Mock())
    try:
        for frame in frames:
            write_turn(legacy, user, SimpleNamespace(pcm=frame))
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
        legacy.cleanup()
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
    pump = pump_for(sink)
    ticks = 700
    arrivals = scenario(ticks)
    newest, lags, silent = 0, [], 0
    for t in range(ticks):
        for index in arrivals.get(t, ()):
            newest = max(newest, index)
            write(sink, index, ts=first_ts + index * 960, value=index + 1)
        tick(pump, 1)
        for chunk in drain(pump.chunks):
            if t < 400:
                continue
            # Each frame carries its own index as a constant level.
            level = int(np.frombuffer(chunk.pcm, "<i2")[-1])
            if level == 0:
                silent += 1
            else:
                lags.append(newest + 1 - level)
    # One drift slip costs at most the five ticks that prove it.
    assert silent <= (6 if scenario is _clock_drift else 0)
    assert len(lags) >= 140
    assert max(lags) <= 5


def test_reanchor_needs_five_rejected_ticks_and_resets_the_filter(sink):
    pump = pump_for(sink)
    write(sink, 1)
    write(sink, 2)
    tick(pump, 4)
    drain(pump.chunks)
    jump = 1000
    for i in range(4):
        write(sink, jump + i, value=5000)
        tick(pump, 1)
    # DTX ticks neither count nor clear the run.
    tick(pump, 6)
    assert not any(any(c.pcm) for c in drain(pump.chunks))
    write(sink, jump + 10, value=100)
    write(sink, jump + 11, value=200)
    tick(pump, 6)
    heard = b"".join(c.pcm for c in drain(pump.chunks))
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


# -------------------------------------------------------------- push-to-talk release
def _loud(seq):
    return 12000 if seq % 2 else -12000


def test_a_release_sends_what_arrived_before_it_and_then_an_end(sink, monkeypatch):
    monkeypatch.setattr(owner_pump.webrtcvad.Vad, "is_speech", lambda *_: True)
    pump = pump_for(sink)
    for seq in range(1, 6):
        write(sink, seq)
        tick(pump, 1)
    late = rtp(6)  # Arrived in time, still in the voice library's queue.
    sink.arrivals.record(late, 1, time.monotonic())
    pump.finish_sync()
    write(sink, 7, value=9999)
    sink.write(SimpleNamespace(id=1), SimpleNamespace(packet=late, pcm=pcm(600)))
    tick(pump, 20)
    *chunks, end = drain(pump.chunks)
    assert isinstance(end, UtteranceEnd) and end.speech
    assert all(isinstance(c, OwnerChunk) for c in chunks)
    heard = np.frombuffer(b"".join(c.pcm for c in chunks), "<i2")
    assert 590 <= heard.max() <= 620  # Packet 6, but not packet 7.
    assert end.identity.grant_token == chunks[0].identity.grant_token
    tick(pump, 5)
    assert not drain(pump.chunks)
    sink.registry.issue_ptt_permit(1)  # The capture is free for the next press.


def test_a_silent_press_is_reported_as_such(sink):
    pump = pump_for(sink)
    pump.finish_sync()
    tick(pump, 20)
    assert drain(pump.chunks)[-1].speech is False


def test_a_withdrawal_after_the_release_drops_the_end_too(sink):
    pump = pump_for(sink)
    write(sink, 1)
    pump.finish_sync()
    tick(pump, 1)
    sink.registry.revoke_ptt_permit_sync(1)
    tick(pump, 20)
    assert not drain(pump.chunks)
