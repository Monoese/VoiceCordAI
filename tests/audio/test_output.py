"""Deterministic tests for the in-process PCM output (Phase 1b).

No Discord connection or FFmpeg is used: a fake voice client plays the role of
discord.py's `AudioPlayer` thread (calling `source.read()` on demand) and a
fake loop provides a controllable monotonic clock, `call_later` and
`call_soon_threadsafe`.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import threading
import wave
from collections import deque
from unittest.mock import MagicMock

import discord
import numpy as np
import pytest

from src.audio import output as output_mod
from src.audio.contracts import (
    CaptureIdentity,
    OutputPort,
    OutputProfile,
    OwnerVadChanged,
)
from src.audio.output import (
    DUCK_GAIN,
    FLUSH_FADE_SAMPLES,
    FRAME_BYTES,
    FRAME_SAMPLES,
    SILENCE_FRAME,
    OutputController,
    PcmOutputSource,
)
from src.audio.processing import AudioFormat, RealtimeAudioProcessor
from src.config.config import Config

RATE_24K = AudioFormat(24000, 1, 2)
BIG = 1 << 40  # Effectively unbounded Turn budget for source-level tests.


# --------------------------------------------------------------------------- fakes
class FakeHandle:
    def __init__(self, when: float, seq: int, callback, args) -> None:
        self.when = when
        self.seq = seq
        self.callback = callback
        self.args = args
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def __lt__(self, other: FakeHandle) -> bool:
        return (self.when, self.seq) < (other.when, other.seq)


class FakeLoop:
    """Minimal deterministic stand-in for the asyncio loop methods we use."""

    def __init__(self) -> None:
        self.now = 1000.0
        self._timers: list[FakeHandle] = []
        self._soon: deque = deque()
        self._seq = itertools.count()
        self._lock = threading.Lock()

    def time(self) -> float:
        return self.now

    def call_later(self, delay: float, callback, *args) -> FakeHandle:
        handle = FakeHandle(self.now + delay, next(self._seq), callback, args)
        heapq.heappush(self._timers, handle)
        return handle

    def call_soon_threadsafe(self, callback, *args) -> None:
        with self._lock:
            self._soon.append((callback, args))

    def run_pending(self) -> None:
        while True:
            with self._lock:
                if not self._soon:
                    return
                callback, args = self._soon.popleft()
            callback(*args)

    def advance(self, seconds: float) -> None:
        target = self.now + seconds
        self.run_pending()
        while self._timers and self._timers[0].when <= target + 1e-12:
            handle = heapq.heappop(self._timers)
            if handle.cancelled:
                continue
            self.now = max(self.now, handle.when)
            handle.callback(*handle.args)
            self.run_pending()
        self.now = target

    @property
    def armed(self) -> int:
        return sum(not handle.cancelled for handle in self._timers)


class FakeVoiceClient:
    """Tracks play/pause/resume/stop_playing like discord.py's VoiceClient."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.connected = True
        self.source = None
        self.after = None
        self._paused = False

    def is_connected(self) -> bool:
        return self.connected

    def is_playing(self) -> bool:
        return self.source is not None and not self._paused

    def is_paused(self) -> bool:
        return self.source is not None and self._paused

    def play(self, source, *, after=None) -> None:
        if self.is_playing():
            raise discord.ClientException("Already playing audio.")
        self.calls.append("play")
        self.source = source
        self.after = after
        self._paused = False

    def pause(self) -> None:
        self.calls.append("pause")
        if self.source is not None:
            self._paused = True

    def resume(self) -> None:
        self.calls.append("resume")
        self._paused = False

    def stop_playing(self) -> None:
        self.calls.append("stop_playing")
        self.source = None

    def stop(self) -> None:  # Must never be used: it kills voice_recv's reader too.
        self.calls.append("stop")
        self.source = None

    def pump(self, frames: int = 1) -> list[bytes]:
        """Simulate the AudioPlayer thread reading `frames` 20 ms frames."""
        out = []
        for _ in range(frames):
            if self.source is None or self._paused:
                break
            data = self.source.read()
            if not data:
                self.finish()
                break
            out.append(data)
        return out

    def finish(self, error: Exception | None = None) -> None:
        """Simulate the player thread exiting: after(error) then source.cleanup()."""
        source, after = self.source, self.after
        self.source = None
        if after is not None:
            after(error)
        if source is not None:
            source.cleanup()


@pytest.fixture
def loop() -> FakeLoop:
    return FakeLoop()


@pytest.fixture
def vc() -> FakeVoiceClient:
    return FakeVoiceClient()


@pytest.fixture
def guild(vc) -> MagicMock:
    g = MagicMock(spec=discord.Guild)
    g.id = 4242
    g.voice_client = vc
    return g


@pytest.fixture
def ctrl(guild, loop) -> OutputController:
    return OutputController(guild, loop=loop)


def pcm_const(value: int, ms: float, rate: int = 24000, channels: int = 1) -> bytes:
    n = int(round(rate * ms / 1000.0)) * channels
    return np.full(n, value, dtype="<i2").tobytes()


def pcm_sine(
    ms: float,
    rate: int = 24000,
    channels: int = 1,
    freq: float = 440.0,
    amp: float = 12000.0,
    start: int = 0,
) -> bytes:
    n = int(round(rate * ms / 1000.0))
    t = (np.arange(n) + start) / rate
    mono = np.rint(amp * np.sin(2 * np.pi * freq * t)).astype("<i2")
    if channels == 2:
        mono = np.repeat(mono, 2)
    return mono.tobytes()


def st(value: int, ms: float) -> bytes:
    """48 kHz stereo PCM: passes through the DSP untouched, so values are exact."""
    return pcm_const(value, ms, rate=48000, channels=2)


def frames_of(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").reshape(-1, 2).astype(np.int64)


def vad(speaking: bool, at: float) -> OwnerVadChanged:
    ident = CaptureIdentity(1, 1, 1, 7, "wake_word", 1, 1, at, 0)
    return OwnerVadChanged(identity=ident, speaking=speaking, observed_at=at)


def drive(loop: FakeLoop, vc: FakeVoiceClient, frames: int) -> list[bytes]:
    """Run the player for `frames` reads, advancing the clock 20 ms per frame."""
    out = []
    for _ in range(frames):
        out.extend(vc.pump(1))
        loop.advance(0.020)
    return out


# --------------------------------------------------------------------------- 1. contract
def test_output_controller_implements_output_port(guild, loop):
    assert isinstance(OutputController(guild, loop=loop), OutputPort)


def test_source_is_pcm_and_never_blocks_on_underrun():
    events = []
    source = PcmOutputSource(notify=lambda kind, gen: events.append((kind, gen)))
    assert source.is_opus() is False
    assert source.read() == SILENCE_FRAME
    assert source.read() == SILENCE_FRAME
    assert len(SILENCE_FRAME) == FRAME_BYTES == 3840
    assert source.underrun_frames == 2
    assert events == [("drained", source.generation)]  # Coalesced, generation-tagged.
    source.cleanup()  # Player-thread cleanup is not a teardown.
    assert source.read() == SILENCE_FRAME
    source.close()
    assert source.read() == b""


def test_contended_read_returns_silence_instead_of_blocking():
    source = PcmOutputSource()
    source.begin(1, RATE_24K, OutputProfile.TURN, BIG)
    source.enqueue(1, pcm_const(1000, 100))
    assert source._read_guard.acquire(blocking=False)
    try:
        assert source.read() == SILENCE_FRAME
    finally:
        source._read_guard.release()
    assert source.played_ms(1) == 0


# --------------------------------------------------------------------------- 2. 10-minute drift
def test_ten_minute_24k_stream_has_exact_sample_count():
    source = PcmOutputSource()
    source.begin(1, RATE_24K, OutputProfile.TURN, BIG)
    chunk = pcm_sine(40, amp=8000)  # 960 samples, phase-continuous at 440 Hz*40 ms.
    total_ms = 10 * 60 * 1000
    chunks = total_ms // 40
    reads = 0
    for i in range(chunks):
        source.enqueue(1, chunk)
        source.read()
        source.read()
        reads += 2
        if i % 1500 == 1499:  # Each minute: cursor equals wall frames, no drift.
            assert source.played_ms(1) == reads * 20
    source.end_stream(1)
    while not source.stream_drained(1):
        source.read()
    assert source.underrun_frames == 0
    assert source.delivered_frames(1) == total_ms * 48  # 28,800,000 frames exactly.
    assert source.played_ms(1) == total_ms
    assert abs(source.played_ms(1) - reads * 20) < 20


# --------------------------------------------------------------------------- 3. DSP equivalence
@pytest.mark.parametrize(
    "rate,channels", [(24000, 1), (16000, 1), (32000, 1), (48000, 2)]
)
def test_chunked_output_matches_full_buffer_realtime_dsp(rate, channels):
    fmt = AudioFormat(rate, channels, 2)
    full = pcm_sine(1000, rate=rate, channels=channels, freq=997.0)
    expected = frames_of(
        RealtimeAudioProcessor().convert_sync(full, fmt, output_mod.OUTPUT_FORMAT)
    )

    source = PcmOutputSource()
    source.begin(1, fmt, OutputProfile.TURN, BIG)
    frame_bytes = 2 * channels
    sizes = itertools.cycle([7, 33, 20, 3, 61, 12])  # ms, deliberately off-grid
    pos, out = 0, []
    while pos < len(full):
        n = int(rate * next(sizes) / 1000) * frame_bytes
        source.enqueue(1, full[pos : pos + n])
        pos += n
        while source.queued_ms() >= 45:  # Keep the ring primed: no starvation gaps.
            data = source.read()
            assert len(data) == FRAME_BYTES
            out.append(data)
    source.end_stream(1)
    while not source.stream_drained(1) or len(out) * FRAME_SAMPLES < len(expected):
        out.append(source.read())
        if len(out) > 200:
            break
    got = frames_of(b"".join(out))
    delivered = source.delivered_frames(1)
    assert delivered == len(expected)
    assert source.underrun_frames == 0
    assert np.max(np.abs(got[:delivered] - expected)) <= 1
    # No discontinuities at 20 ms boundaries beyond what the signal itself has.
    signal_step = np.max(np.abs(np.diff(expected, axis=0)))
    assert np.max(np.abs(np.diff(got[:delivered], axis=0))) <= signal_step + 2


# --------------------------------------------------------------------------- 4. flush fade
def test_flush_fades_from_last_sample_to_silence_without_a_step():
    source = PcmOutputSource()
    source.begin(1, RATE_24K, OutputProfile.TURN, BIG)
    source.enqueue(1, pcm_const(20000, 200))
    for _ in range(3):
        last = frames_of(source.read())[-1]
    assert last[0] > 19000

    played = source.flush(1)
    assert played == 60
    assert source.enqueue(1, pcm_const(20000, 40)) is False  # Synchronously invalid.
    assert source.queued_ms() == 0

    fade = frames_of(source.read())
    seq = np.concatenate(([last], fade))
    deltas = np.abs(np.diff(seq[:, 0]))
    assert deltas.max() <= abs(int(last[0])) / FLUSH_FADE_SAMPLES + 1
    assert FLUSH_FADE_SAMPLES <= 480  # ≤ 10 ms at 48 kHz.
    assert np.all(fade[FLUSH_FADE_SAMPLES:] == 0)
    assert np.all(np.diff(np.abs(fade[:FLUSH_FADE_SAMPLES, 0])) <= 0)
    assert source.read() == SILENCE_FRAME


def test_controller_flush_is_synchronous_and_played_ms_excludes_padding_and_underruns(
    ctrl, vc, loop
):
    h = ctrl.begin("resp", (24000, 1))
    ctrl.enqueue(h, pcm_const(5000, 100))
    assert vc.calls == ["play"]
    drive(loop, vc, 3)  # 60 ms audio
    vc.pump(4)  # 40 ms audio + underruns
    assert ctrl.snapshot().underrun_frames >= 1
    ctrl.enqueue(h, pcm_const(5000, 30))  # Not a multiple of 20 ms.
    vc.pump(1)  # Plays one full 20 ms frame.
    vc.pump(1)  # Holds the 10 ms remainder for one read...
    assert ctrl.get_played_ms("resp") == 120
    vc.pump(1)  # ...then plays it padded/faded to a full frame.
    assert ctrl.get_played_ms("resp") == 130

    played = ctrl.flush(h)
    assert played == 130
    ctrl.enqueue(h, pcm_const(5000, 100))  # Stale after flush: ignored.
    ctrl.end_stream(h)
    assert ctrl.snapshot().queued_ms == 0
    assert ctrl.get_played_ms("resp") == 130
    assert ctrl.flush(h) == 130  # Repeat flush of the same allocation is harmless.

    # A cue afterwards never counts toward the response's played_ms.
    cue = ctrl.begin("cue_start_recording_1", (48000, 2))
    ctrl.enqueue(cue, pcm_const(3000, 60, rate=48000, channels=2))
    ctrl.end_stream(cue)
    vc.pump(3)
    assert ctrl.get_played_ms("resp") == 130
    assert ctrl.get_played_ms("cue_start_recording_1") == 60


def test_short_final_partial_frame_counts_only_real_samples():
    source = PcmOutputSource()
    source.begin(1, AudioFormat(48000, 2, 2), OutputProfile.TURN, BIG)
    source.enqueue(1, st(4000, 30))
    source.end_stream(1)
    first, second = frames_of(source.read()), frames_of(source.read())
    assert np.all(first[:, 0] == 4000)
    assert source.played_ms(1) == 30
    assert np.all(second[:480, 0] == 4000)
    assert np.all(second[480 + FLUSH_FADE_SAMPLES :] == 0)
    assert np.max(np.abs(np.diff(second[:, 0]))) <= 4000 / FLUSH_FADE_SAMPLES + 1


# --------------------------------------------------------------------------- 5. stream_id reuse
def test_reused_stream_id_isolated_from_stale_handle(ctrl, vc, loop):
    old = ctrl.begin("resp", (24000, 1))
    ctrl.enqueue(old, pcm_const(1000, 100))
    drive(loop, vc, 2)
    new = ctrl.begin("resp", (24000, 1))
    assert new.token != old.token and new.stream_id == old.stream_id

    ctrl.enqueue(old, pcm_const(1000, 100))
    ctrl.end_stream(old)
    assert ctrl.flush(old) is None
    assert ctrl.snapshot().active_handle == new
    assert ctrl.snapshot().queued_ms == 0

    ctrl.enqueue(new, pcm_const(2000, 100))
    assert ctrl.snapshot().queued_ms == pytest.approx(100)
    assert ctrl.flush(old) is None
    assert ctrl.snapshot().queued_ms == pytest.approx(100)
    assert ctrl.get_played_ms("resp") == 0
    drive(loop, vc, 2)
    assert ctrl.get_played_ms("resp") == 40


def test_stale_after_callback_cannot_unmount_newer_player(ctrl, vc, loop):
    h = ctrl.begin("a", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 100))
    stale_after = vc.after
    vc.connected = False
    vc.finish()  # Player 1 died (e.g. voice dropped).
    loop.run_pending()
    assert not ctrl.mounted and ctrl.state == "priming"
    vc.connected = True
    loop.advance(0.2)  # Priming timeout re-arms play() with the queued audio.
    assert vc.calls == ["play", "play"]
    assert ctrl.mounted

    stale_after(None)  # Late duplicate callback from player 1.
    loop.run_pending()
    assert ctrl.mounted and ctrl.state == "playing"
    h2 = ctrl.begin("a", (24000, 1))
    ctrl.enqueue(h2, pcm_const(1000, 100))
    assert vc.calls == ["play", "play"]


# --------------------------------------------------------------------------- 6. speaking ring
def test_prefill_play_drain_pause_then_resume_not_replay(ctrl, vc, loop):
    h = ctrl.begin("t1", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 40))
    assert vc.calls == [] and ctrl.state == "priming"
    ctrl.enqueue(h, pcm_const(1000, 40))  # 80 ms Turn prefill reached.
    assert vc.calls == ["play"] and ctrl.state == "playing"
    ctrl.end_stream(h)

    drive(loop, vc, 4)  # Last frame with EOS known posts the drain notification.
    assert ctrl.state == "draining"
    assert ctrl.get_played_ms("t1") == 80
    assert not ctrl.is_playing_cue() and ctrl.snapshot().active_handle is None
    loop.advance(0.17)  # Hangover armed at frame 4; drive() already ticked 20 ms.
    assert "pause" not in vc.calls
    loop.advance(0.02)
    assert vc.calls == ["play", "pause"] and ctrl.state == "idle" and ctrl.paused

    h2 = ctrl.begin("t2", (24000, 1))
    ctrl.enqueue(h2, pcm_const(1000, 100))
    assert vc.calls == ["play", "pause", "resume"]  # Resume, never a duplicate play().
    assert ctrl.state == "playing"


def test_late_low_water_notification_after_new_audio_does_not_pause(ctrl, vc, loop):
    h = ctrl.begin("t", (24000, 1), profile=OutputProfile.LIVE)
    ctrl.enqueue(h, pcm_const(1000, 60))
    vc.pump(3)
    vc.pump(1)  # Underrun: drained notification is posted but not yet delivered.
    ctrl.enqueue(h, pcm_const(1000, 60))  # New audio lands first.
    loop.run_pending()  # Now the late notification arrives.
    assert ctrl.state == "playing"
    loop.advance(1.0)
    assert "pause" not in vc.calls

    # A hangover timer that fires with audio queued also must not pause.
    vc.pump(3)
    vc.pump(1)
    loop.run_pending()
    assert ctrl.state == "draining"
    ctrl.source.enqueue(h.token, pcm_const(1000, 40))  # Bypass to simulate a race.
    loop.advance(0.5)
    assert "pause" not in vc.calls


def test_after_unmounts_player_and_next_audio_rearms_play(ctrl, vc, loop):
    h = ctrl.begin("t", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 100))
    ctrl.end_stream(h)
    drive(loop, vc, 6)
    loop.advance(0.3)
    assert vc.calls == ["play", "pause"]
    vc.finish(RuntimeError("voice reconnect"))  # Paused player torn down externally.
    loop.run_pending()
    assert not ctrl.mounted and ctrl.state == "idle"

    h2 = ctrl.begin("t2", (24000, 1))
    ctrl.enqueue(h2, pcm_const(1000, 100))
    assert vc.calls == ["play", "pause", "play"]
    assert ctrl.source.read() != b""  # Source survived the player's cleanup().


def test_short_packet_below_prefill_plays_via_eos_and_priming_timeout(ctrl, vc, loop):
    h = ctrl.begin("short", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 20))
    assert vc.calls == []
    ctrl.end_stream(h)  # EOS releases priming immediately.
    assert vc.calls == ["play"]
    drive(loop, vc, 3)
    loop.advance(0.3)
    assert ctrl.get_played_ms("short") == 20

    live = ctrl.begin("live", (24000, 1), profile=OutputProfile.LIVE)
    ctrl.enqueue(live, pcm_const(1000, 20))  # Below the 50 ms Live prefill, no EOS.
    assert ctrl.state == "priming" and vc.calls[-1] == "pause"
    loop.advance(0.119)
    assert ctrl.state == "priming"
    loop.advance(0.002)  # 120 ms priming timeout.
    assert vc.calls[-1] == "resume" and ctrl.state == "playing"


def test_stop_calls_stop_playing_even_when_paused_never_stop(ctrl, vc, loop):
    h = ctrl.begin("t", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 100))
    ctrl.end_stream(h)
    drive(loop, vc, 6)
    loop.advance(0.3)
    assert ctrl.paused and not vc.is_playing()  # is_playing() is False while paused.
    asyncio.run(ctrl.stop())
    assert vc.calls == ["play", "pause", "stop_playing"]
    assert "stop" not in vc.calls
    assert ctrl.source.read() == b""
    loop.advance(1.0)  # Cancelled timers stay harmless.
    assert vc.calls[-1] == "stop_playing"


def test_live_handle_survives_idle_and_resumes(ctrl, vc, loop):
    h = ctrl.begin("live", (24000, 1), profile=OutputProfile.LIVE)
    ctrl.enqueue(h, pcm_const(1000, 60))
    drive(loop, vc, 4)
    loop.advance(0.37)
    assert "pause" not in vc.calls  # 400 ms Live hangover.
    loop.advance(0.05)
    assert vc.calls == ["play", "pause"]
    assert ctrl.snapshot().active_handle == h
    ctrl.enqueue(h, pcm_const(1000, 60))
    assert vc.calls == ["play", "pause", "resume"]


# --------------------------------------------------------------------------- 7. overflow
def test_turn_overflow_keeps_contiguous_prefix(ctrl, vc, monkeypatch):
    monkeypatch.setattr(Config, "AUDIO_PLAYBACK_MAX_BUFFERED_SECONDS", 0.1)
    vc.connected = False  # Keep everything queued.
    h = ctrl.begin("t", (24000, 1))
    ctrl.enqueue(h, pcm_const(1, 40))
    ctrl.enqueue(h, pcm_const(2, 40))
    assert not ctrl.stream_overflowed("t")
    ctrl.enqueue(h, pcm_const(3, 40))  # Exceeds the 100 ms budget.
    assert ctrl.stream_overflowed("t")
    assert ctrl.snapshot().queued_ms == pytest.approx(80)
    source = ctrl.source
    frames = [frames_of(source.read())[100, 0] for _ in range(4)]
    assert frames == [1, 1, 2, 2]
    ctrl.enqueue(h, pcm_const(4, 20))  # Space freed, but the stream stays truncated.
    assert ctrl.snapshot().queued_ms == 0
    assert ctrl.get_played_ms("t") == 80
    assert ctrl.stream_overflowed("t")


def test_live_overflow_caps_depth_and_drops_oldest(ctrl, vc):
    vc.connected = False
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    for i in range(110):  # 2.2 s of 20 ms speech chunks, nothing read.
        ctrl.enqueue(h, st(1000 + i, 20))
    assert ctrl.snapshot().queued_ms == pytest.approx(2000)
    assert ctrl.source.discarded_ms(h.token) == (0, 200)
    assert not ctrl.stream_overflowed("live")
    first = frames_of(ctrl.source.read())
    assert first[100, 0] == 1010  # Oldest 10 chunks dropped, newest kept.


@pytest.mark.parametrize("chunk_ms", [20, 40, 100])
def test_live_backlog_shortens_long_pauses_but_keeps_all_speech(ctrl, vc, chunk_ms):
    """A stall delivers its backlog at once; only the middle of a pause may go."""
    vc.connected = False
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)

    def send(first: int, step: int, ms: int) -> None:
        for i in range(ms // chunk_ms):
            ctrl.enqueue(h, st(first + step * i, chunk_ms))

    send(1000, 0, 400)
    send(1, 1, 1000)  # A pause whose chunks are told apart by their level.
    send(2000, 0, 400)
    send(60, 0, 200)  # A short pause between words is left alone.
    send(3000, 0, 200)

    heard = frames_of(
        b"".join(
            ctrl.source.read() for _ in range(int(ctrl.snapshot().queued_ms) // 20)
        )
    )[:, 0]
    per_ms = 48
    assert [np.sum(heard == v) // per_ms for v in (1000, 2000, 3000)] == [400, 400, 200]
    assert np.sum(heard == 60) == 200 * per_ms
    pause = heard[(heard > 0) & (heard < 60)]
    assert 200 <= len(pause) // per_ms <= 200 + chunk_ms
    assert pause[0] == 1 and pause[-1] == 1000 // chunk_ms  # Both edges survive.
    skipped, dropped = ctrl.source.discarded_ms(h.token)
    assert (skipped, dropped) == (1000 - len(pause) // per_ms, 0)


def test_shortened_pause_of_uneven_chunks_never_eats_speech(ctrl, vc):
    vc.connected = False
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    for _ in range(4):
        ctrl.enqueue(h, st(5000, 100))
    for ms in (100, 100, 100, 20, 20, 60, 100, 20, 20, 20, 20, 20, 40):
        ctrl.enqueue(h, st(7, ms))
    queued = int(ctrl.snapshot().queued_ms)
    heard = frames_of(b"".join(ctrl.source.read() for _ in range(queued // 20)))[:, 0]
    assert np.sum(heard == 5000) == 400 * 48
    assert 200 * 48 <= np.sum(heard == 7) <= 400 * 48


def test_live_silence_is_not_skipped_without_a_backlog(ctrl, vc, loop):
    h = ctrl.begin("live", (24000, 1), profile=OutputProfile.LIVE)
    for _ in range(14):
        ctrl.enqueue(h, pcm_const(0, 20))
    for _ in range(50):  # 300 ms queued at most.
        ctrl.enqueue(h, pcm_const(0, 20))
        vc.pump(1)
        loop.advance(0.02)
    assert ctrl.source.discarded_ms(h.token) == (0, 0)


def test_live_speech_counts_as_audible_until_the_backlog_has_played(ctrl, vc, loop):
    h = ctrl.begin("live", (24000, 1), profile=OutputProfile.LIVE)
    for _ in range(15):
        ctrl.enqueue(h, pcm_const(9000, 100))
    for _ in range(14):
        ctrl.enqueue(h, pcm_const(0, 100))
        vc.pump(5)
        loop.advance(0.1)
        assert ctrl.snapshot().speech_state == "playing"
    loop.advance(1.0)
    assert ctrl.snapshot().speech_state == "idle"


# --------------------------------------------------------------------------- 8. Live barge-in
def _live_playing(ctrl, vc, loop, ms=200):
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.enqueue(h, st(20000, ms))
    assert ctrl.state == "playing"
    return h


def test_short_vad_blip_does_not_duck(ctrl, vc, loop):
    _live_playing(ctrl, vc, loop)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.1)
    ctrl.on_owner_vad(vad(False, loop.now))
    loop.advance(0.5)
    assert not ctrl.ducked
    assert ctrl.source.gain_target == 1.0


@pytest.mark.parametrize("stream_exists", [True, False])
def test_an_answer_that_starts_while_the_owner_talks_is_cut_too(
    ctrl, vc, loop, stream_exists
):
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(1)
    if not stream_exists:
        h = ctrl.begin("next", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.enqueue(h, st(20000, 2000))
    loop.advance(0.13)
    assert ctrl.ducked
    loop.advance(0.21)
    assert ctrl.barge_flushes == 1 and ctrl.snapshot().queued_ms == 0
    # They are still talking, and the model starts once more.
    ctrl.enqueue(h, st(20000, 2000))
    loop.advance(0.35)
    assert ctrl.barge_flushes == 2
    ctrl.on_owner_vad(vad(False, loop.now))
    ctrl.enqueue(h, st(20000, 2000))
    loop.advance(1)
    assert not ctrl.ducked and ctrl.barge_flushes == 2


@pytest.mark.parametrize("before", [0.06, 1.07])
def test_the_end_of_a_question_does_not_duck_the_answer(ctrl, vc, loop, before):
    """The end of speech is noticed late, when the answer may already play."""
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(before)
    ctrl.enqueue(h, st(20000, 2000))
    loop.advance(0.1)
    ctrl.on_owner_vad(vad(False, loop.now))
    assert not ctrl.ducked and ctrl.source.gain_target == 1.0
    loop.advance(0.5)
    assert not ctrl.ducked


def test_silence_before_an_answer_does_not_count_as_talking_over_it(ctrl, vc, loop):
    h = ctrl.begin("live", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.on_owner_vad(vad(True, loop.now))
    ctrl.enqueue(h, st(0, 200))
    for _ in range(9):
        vc.pump()
        loop.advance(0.02)
    ctrl.enqueue(h, st(20000, 600))
    loop.advance(0.05)
    ctrl.on_owner_vad(vad(False, loop.now))
    assert not ctrl.ducked
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.13)
    assert ctrl.ducked


def test_nothing_is_timed_while_the_owner_talks_and_nothing_plays(ctrl, vc, loop):
    h = _live_playing(ctrl, vc, loop)
    ctrl.on_owner_vad(vad(True, loop.now))
    ctrl.flush(h)
    loop.advance(0.5)
    assert not loop.armed


def test_turn_profile_never_ducks(ctrl, vc, loop):
    h = ctrl.begin("t", (24000, 1))
    ctrl.enqueue(h, pcm_const(20000, 200))
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.5)
    assert not ctrl.ducked


def test_sustained_speech_ducks_minus_12db_with_5ms_ramp(ctrl, vc, loop):
    _live_playing(ctrl, vc, loop)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.119)
    assert not ctrl.ducked
    loop.advance(0.002)
    assert ctrl.ducked
    assert ctrl.source.gain_target == pytest.approx(10 ** (-12 / 20))
    assert DUCK_GAIN == pytest.approx(0.25119, abs=1e-5)
    frame = frames_of(vc.pump(1)[0])[:, 0]
    assert frame[0] < 20000 and frame[0] > 19000  # Ramp starts from unity...
    assert np.all(np.diff(frame[:240]) <= 0)
    assert frame[239] == round(20000 * DUCK_GAIN)  # ...reaches -12 dB at 240 samples.
    assert np.all(frame[240:] == round(20000 * DUCK_GAIN))
    assert np.max(np.abs(np.diff(frame))) <= 20000 * (1 - DUCK_GAIN) / 240 + 1


def test_no_delta_for_200ms_after_duck_fade_flushes_but_keeps_live_handle(
    ctrl, vc, loop
):
    h = _live_playing(ctrl, vc, loop, ms=600)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.121)  # Duck.
    duck_at = loop.now
    vc.pump(1)
    loop.advance(0.19)
    assert ctrl.barge_flushes == 0
    loop.advance(0.02)  # 200 ms after max(duck_at, last_delta_at).
    assert loop.now - duck_at >= 0.2
    assert ctrl.barge_flushes == 1
    assert ctrl.snapshot().queued_ms == 0
    assert not ctrl.ducked and ctrl.source.gain_target == 1.0

    fade = frames_of(vc.pump(1)[0])[:, 0]
    assert abs(int(fade[0])) <= round(20000 * DUCK_GAIN)  # Continues from ducked level.
    assert np.all(fade[FLUSH_FADE_SAMPLES:] == 0)

    # Same Live handle still plays the next server delta at full gain.
    assert ctrl.snapshot().active_handle == h
    ctrl.enqueue(h, st(20000, 60))
    assert ctrl.state == "playing"
    frames = [frames_of(f)[:, 0] for f in vc.pump(3)]
    assert frames[-1][500] == 20000


def _stream(ctrl, vc, loop, handle, value, seconds):
    for _ in range(round(seconds * 10)):
        ctrl.enqueue(handle, st(value, 100))
        vc.pump(5)
        loop.advance(0.1)


@pytest.mark.parametrize("spoken_over_s", [0, 0.5])
def test_interruption_flushes_backlog_although_the_model_streams_silence(
    ctrl, vc, loop, spoken_over_s
):
    h = _live_playing(ctrl, vc, loop, ms=1500)
    ctrl.on_owner_vad(vad(True, loop.now))
    _stream(ctrl, vc, loop, h, 20000, spoken_over_s)
    ctrl.enqueue(h, st(20000, 200))
    _stream(ctrl, vc, loop, h, 0, 0.5)
    assert ctrl.barge_flushes == 1
    assert ctrl.snapshot().queued_ms <= 200
    _stream(ctrl, vc, loop, h, 0, 0.8)
    assert ctrl.snapshot().speech_state == "idle"
    # The whole answer that follows is queued again, up to the normal limit.
    ctrl.enqueue(h, st(20000, 1500))
    assert ctrl.snapshot().queued_ms >= 1500


def test_brief_interjection_keeps_the_queued_reply(ctrl, vc, loop):
    """Long enough to duck, too short to mean "stop"."""
    h = _live_playing(ctrl, vc, loop, ms=1500)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.2)
    assert ctrl.ducked
    ctrl.on_owner_vad(vad(False, loop.now))
    _stream(ctrl, vc, loop, h, 0, 1.0)
    assert not ctrl.ducked and ctrl.barge_flushes == 0
    assert ctrl.source.discarded_ms(h.token)[1] == 0
    assert ctrl.get_played_ms("live") == 1000


def test_talking_over_a_reply_drops_only_the_stale_backlog(ctrl, vc, loop):
    h = _live_playing(ctrl, vc, loop, ms=1500)
    ctrl.on_owner_vad(vad(True, loop.now))
    _stream(ctrl, vc, loop, h, 15000, 1.0)
    assert ctrl.ducked and ctrl.barge_flushes == 0
    assert ctrl.snapshot().queued_ms <= 300
    ctrl.on_owner_vad(vad(False, loop.now))
    loop.advance(0.5)
    assert not ctrl.ducked
    for _ in range(12):
        ctrl.enqueue(h, st(15000, 100))
    assert ctrl.snapshot().queued_ms >= 1200


def test_owner_keeps_reply_ducked_across_a_pause_in_it(ctrl, vc, loop):
    h = _live_playing(ctrl, vc, loop, ms=100)
    ctrl.on_owner_vad(vad(True, loop.now))
    _stream(ctrl, vc, loop, h, 20000, 0.3)
    _stream(ctrl, vc, loop, h, 0, 0.6)
    assert ctrl.ducked and ctrl.barge_flushes == 0


def test_continuous_deltas_keep_duck_at_least_300ms_then_unduck(ctrl, vc, loop):
    h = _live_playing(ctrl, vc, loop, ms=100)
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.121)
    duck_at = loop.now
    assert ctrl.ducked
    for _ in range(10):  # 400 ms of deltas while owner speaks.
        ctrl.enqueue(h, st(20000, 40))
        vc.pump(2)
        loop.advance(0.04)
    assert ctrl.ducked and ctrl.barge_flushes == 0
    ctrl.on_owner_vad(vad(False, loop.now))  # >300 ms since duck: un-duck now.
    loop.advance(0.0)
    assert not ctrl.ducked
    assert ctrl.source.gain_target == 1.0
    assert loop.now - duck_at >= 0.3

    # Owner stops early: un-duck waits for the 300 ms minimum.
    ctrl.on_owner_vad(vad(True, loop.now))
    loop.advance(0.121)
    duck_at = loop.now
    ctrl.enqueue(h, st(20000, 40))
    ctrl.on_owner_vad(vad(False, loop.now))
    for _ in range(4):
        ctrl.enqueue(h, st(20000, 40))
        vc.pump(2)
        loop.advance(0.04)
        if loop.now - duck_at < 0.3:
            assert ctrl.ducked
    loop.advance(0.2)
    assert not ctrl.ducked and ctrl.barge_flushes == 0
    # Un-duck ramps smoothly back to unity.
    ctrl.enqueue(h, st(20000, 60))
    levels = np.concatenate([frames_of(f)[:, 0] for f in vc.pump(3)])
    assert levels[-1] == 20000
    assert np.max(np.abs(np.diff(levels))) <= 20000 * (1 - DUCK_GAIN) / 240 + 1


def test_stale_barge_timers_are_noops_after_flush(ctrl, vc, loop):
    h = _live_playing(ctrl, vc, loop)
    ctrl.on_owner_vad(vad(True, loop.now))
    ctrl.flush(h)  # Window closed before the duck timer fires.
    loop.advance(1.0)
    assert not ctrl.ducked and ctrl.barge_flushes == 0


# --------------------------------------------------------------------------- cues
def _write_wav(path, rate=24000, ms=100, value=6000):
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(pcm_const(value, ms, rate=rate))


@pytest.mark.asyncio
async def test_a_cue_file_is_loaded_once_and_mixed_over_the_reply(
    guild, vc, tmp_path, monkeypatch
):
    _write_wav(tmp_path / "cue.wav")
    monkeypatch.setattr(Config, "AUDIO_CUE_LIVE_START", tmp_path / "cue.wav")
    ctrl = OutputController(guild)
    ctrl.start()
    resp = ctrl.begin("resp", (24000, 1))
    ctrl.enqueue(resp, pcm_const(1000, 200))
    assert not ctrl.overlay_cue("live_start")  # Not decoded yet: loads it.
    await asyncio.gather(*ctrl._cue_loads.values())
    (tmp_path / "cue.wav").unlink()
    assert len(ctrl._cue_cache["live_start"]) == 4800 * 2 * 2  # 100 ms, 48k stereo.
    assert ctrl.overlay_cue("live_start") and ctrl.source.cue_ms() == 100
    frames = [frames_of(f) for f in vc.pump(6)]
    assert abs(frames[2][500, 0] - 7000) <= 10
    assert frames[2][500, 1] == frames[2][500, 0]
    assert ctrl.source.cue_ms() == 0
    assert ctrl.get_played_ms("resp") == 120
    await ctrl.stop()
    assert "stop" not in vc.calls


@pytest.mark.asyncio
async def test_real_loop_thread_notifications(guild, vc):
    """read()/after() on another thread only post to the loop."""
    ctrl = OutputController(guild)
    h = ctrl.begin("t", (24000, 1))
    ctrl.enqueue(h, pcm_const(1000, 100))
    ctrl.end_stream(h)
    assert vc.calls == ["play"]
    worker = threading.Thread(target=vc.pump, args=(7,))
    worker.start()
    worker.join()
    await asyncio.sleep(0)
    assert ctrl.state == "draining"
    await asyncio.sleep(0.25)
    assert vc.calls == ["play", "pause"]
    await ctrl.stop()
    assert vc.calls == ["play", "pause", "stop_playing"]


def test_superseding_stream_freezes_previous_played_ms(ctrl, vc, loop):
    a = ctrl.begin("a", (24000, 1))
    ctrl.enqueue(a, pcm_const(1000, 200))
    drive(loop, vc, 2)
    b = ctrl.begin("b", (24000, 1))  # Interrupts "a" with a fade.
    assert ctrl.get_played_ms("a") == 40
    ctrl.enqueue(a, pcm_const(1000, 40))  # Superseded handle is inert.
    ctrl.enqueue(b, pcm_const(1000, 100))
    drive(loop, vc, 3)
    assert ctrl.get_played_ms("a") == 40
    assert ctrl.get_played_ms("b") == 60


def test_b3_same_stream_enqueue_during_empty_read_preserves_next_drain(guild, vc, loop):
    """B3 regression: enqueuing on the active handle while an empty read is mid-DSP must not lose the next drain."""
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    h = ctrl.begin("live-drain", (24000, 1), profile=OutputProfile.LIVE)
    pcm_60ms = (np.ones(24000 * 60 // 1000, dtype=np.int16) * 2000).tobytes()
    ctrl.enqueue(h, pcm_60ms)
    loop.advance(0.1)
    vc.pump(3)
    assert ctrl.snapshot().queued_ms == 0

    orig_gain = ctrl._source._gain_curve
    injected = {"done": False}

    def _hook_gain(*args, **kwargs):
        if not injected["done"]:
            injected["done"] = True
            ctrl.enqueue(h, pcm_60ms)
        return orig_gain(*args, **kwargs)

    ctrl._source._gain_curve = _hook_gain  # type: ignore[method-assign]
    vc.pump(1)  # Empty read sees concurrent enqueue before commit.
    loop.run_pending()
    vc.pump(4)  # Consume the second 60 ms + trailing empty read.
    loop.advance(0.6)
    assert ctrl.snapshot().state == "idle"
    assert vc.calls == ["play", "pause"]
    assert ctrl.get_played_ms("live-drain") == 120


def test_nb2_reset_owner_vad_allows_first_barge_in_on_new_window(guild, vc, loop):
    """NB2 regression: reset_owner_vad clears latched speaking state across window boundaries."""
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    ident1 = CaptureIdentity(1, 1, 1, 42, "wake_word", 1, 0, loop.time(), 0)
    ctrl.on_owner_vad(OwnerVadChanged(ident1, True, loop.time()))
    # Window ends without a falling VAD edge from the pump.
    ctrl.reset_owner_vad()

    h = ctrl.begin("live-2", (24000, 1), profile=OutputProfile.LIVE)
    pcm_400ms = (np.ones(24000 * 400 // 1000, dtype=np.int16) * 2000).tobytes()
    ctrl.enqueue(h, pcm_400ms)
    loop.advance(0.1)
    vc.pump(1)
    assert ctrl.snapshot().state == "playing"

    ident2 = CaptureIdentity(1, 1, 1, 42, "wake_word", 1, 0, loop.time(), 1)
    ctrl.on_owner_vad(OwnerVadChanged(ident2, True, loop.time()))
    loop.advance((Config.LIVE_BARGE_MIN_SPEECH_MS + 40) / 1000.0)
    assert ctrl._ducked is True


def cache_cue(ctrl: OutputController, name: str, pcm: bytes) -> None:
    ctrl._cue_cache[name] = pcm


def test_overlay_cue_survives_a_live_stream_starting_right_after_it(guild, vc, loop):
    """A Live model sends audio ~80 ms after connecting; the ready cue must still be heard."""
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    cache_cue(ctrl, "live_start", pcm_const(1000, 100, rate=48000, channels=2))
    assert ctrl.overlay_cue("live_start") is True
    assert ctrl.is_playing_cue() is True
    vc.pump(1)

    handle = ctrl.begin("live-1-1", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.enqueue(handle, pcm_const(2000, 200, rate=48000, channels=2))
    assert ctrl.snapshot().active_handle == handle
    assert ctrl.is_playing_cue() is False  # Model audio counts as speech.
    peaks = [np.frombuffer(f, dtype="<i2").max() for f in vc.pump(8)]
    assert peaks == [3000] * 4 + [2000] * 4  # Mixed, then the model alone.
    assert ctrl.get_played_ms("live-1-1") == 160  # The cue is never counted.


def test_overlay_cue_after_flush_plays_out_then_pauses(guild, vc, loop):
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    cache_cue(ctrl, "live_end", pcm_const(1000, 600, rate=48000, channels=2))
    handle = ctrl.begin("live-1-1", (48000, 2), profile=OutputProfile.LIVE)
    ctrl.enqueue(handle, pcm_const(2000, 200, rate=48000, channels=2))
    ctrl.flush(handle)
    assert ctrl.overlay_cue("live_end") is True
    heard = 0
    for _ in range(150):
        heard += sum(np.frombuffer(f, dtype="<i2").max() == 1000 for f in vc.pump(1))
        loop.advance(0.02)
    assert heard == 30  # All 600 ms, longer than the Live hangover.
    assert vc.is_paused() and ctrl.snapshot().state == "idle"
    assert ctrl.is_playing_cue() is False


def test_overlay_cue_cut_off_with_its_player_does_not_resurface(guild, vc, loop):
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    cache_cue(ctrl, "live_end", pcm_const(1000, 600, rate=48000, channels=2))
    ctrl.overlay_cue("live_end")
    vc.pump(1)
    vc.finish()
    loop.run_pending()
    assert ctrl.source.cue_ms() == 0 and ctrl.is_playing_cue() is False


def test_overlay_cue_requires_cached_cue(guild, vc, loop):
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    prewarm_calls: list[str] = []
    ctrl.prewarm_cue = prewarm_calls.append  # type: ignore[method-assign]
    assert ctrl.overlay_cue("live_start") is False
    assert prewarm_calls == ["live_start"]


@pytest.mark.parametrize(
    "path", [Config.AUDIO_CUE_LIVE_START, Config.AUDIO_CUE_LIVE_END]
)
def test_bundled_live_cues_are_short_pcm(path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getsampwidth() == 2
        assert wav.getnframes() / wav.getframerate() < 0.5


def test_streamed_silence_plays_but_is_not_speech(guild, vc, loop):
    """gpt-live keeps sending audio between replies; that must not look like talking."""
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    handle = ctrl.begin("live-1-1", (24000, 1), profile=OutputProfile.LIVE)

    def stream(value: int, seconds: float) -> set[str]:
        states = set()
        for _ in range(round(seconds * 10)):
            ctrl.enqueue(handle, pcm_const(value, 100))
            vc.pump(5)
            loop.advance(0.1)
            states.add(ctrl.snapshot().speech_state)
        return states

    assert stream(0, 5) == {"idle"}
    assert ctrl.snapshot().state == "playing"
    assert ctrl.get_played_ms("live-1-1") >= 4900  # Silence is still played.
    assert stream(-32768, 1) == {"playing"}
    assert stream(300, 1) == {"playing"}  # Quiet speech counts.
    assert stream(20, 0.5) == {"playing"}  # A pause between words does not.
    stream(20, 1)
    assert stream(20, 1) == {"idle"}
    ctrl.enqueue(handle, pcm_const(3000, 100))
    ctrl.flush(handle)
    assert ctrl.snapshot().speech_state == "idle"


def test_turn_output_reports_its_player_state(guild, vc, loop):
    ctrl = OutputController(guild, loop=loop)
    ctrl.start()
    handle = ctrl.begin("resp", (24000, 1))
    ctrl.enqueue(handle, pcm_const(0, 200))
    assert ctrl.snapshot().speech_state == ctrl.snapshot().state == "playing"
