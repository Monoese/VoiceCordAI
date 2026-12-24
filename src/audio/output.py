"""In-process PCM output: one persistent `discord.AudioSource` plus its controller.

`PcmOutputSource` is mounted once on the `VoiceClient` and stays mounted while
the speaking ring is paused between utterances. It stores queued PCM in the
*source* format (e.g. 24 kHz mono) and converts it to Discord's 48 kHz stereo on
the `AudioPlayer` thread with its own `RealtimeAudioProcessor`, which no other
thread ever touches.

Threading rules (see the v3 review, §3.2):

* The ring lock is held only to pop/swap raw source bytes, read the generation
  and commit counters (delivered samples, last sample, underruns). All numpy /
  SciPy work (resampling, gain ramps, fades) runs outside the lock, and its
  result is discarded if the generation changed meanwhile (flush, new stream).
* `read()` never blocks and never returns ``b""`` unless the source was closed
  for teardown; an empty ring yields a 20 ms silence frame.
* Only the event loop calls `play()`, `pause()`, `resume()` and
  `stop_playing()`. The `read()` and `after()` threads only post
  generation-tagged callbacks with `loop.call_soon_threadsafe`.

`OutputController` implements `OutputPort` on top of the source: Turn/Live
profiles, prefill + priming timeout, drain hangover → `pause()`, `after()`
re-arm, smooth fade-out flush, and the Live owner-VAD duck → flush → un-duck
heuristic.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
import wave
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any
from collections.abc import Callable

import discord
import numpy as np

from src.audio.contracts import (
    OutputPort,
    OutputProfile,
    OutputStateSnapshot,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.audio.processing import (
    DISCORD_FORMAT,
    AudioFormat,
    QualityAudioProcessor,
    RealtimeAudioProcessor,
    _resample_ratio,
    load_audio_file,
)
from src.config.config import Config
from src.exceptions import AudioProcessingError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

__all__ = [
    "DUCK_GAIN",
    "FRAME_BYTES",
    "FRAME_SAMPLES",
    "OUTPUT_FORMAT",
    "OutputController",
    "PcmOutputSource",
    "SILENCE_FRAME",
    "create_output_port",
]

OUTPUT_FORMAT: AudioFormat = DISCORD_FORMAT
FRAME_MS = 20
OUTPUT_RATE = OUTPUT_FORMAT.sample_rate
OUTPUT_CHANNELS = OUTPUT_FORMAT.channels
FRAME_SAMPLES = OUTPUT_RATE * FRAME_MS // 1000  # 960 samples per channel
FRAME_BYTES = FRAME_SAMPLES * OUTPUT_CHANNELS * OUTPUT_FORMAT.sample_width  # 3840
SILENCE_FRAME = b"\x00" * FRAME_BYTES

FLUSH_FADE_SAMPLES = OUTPUT_RATE * 10 // 1000  # 10 ms linear fade-out (480)
DUCK_RAMP_SAMPLES = OUTPUT_RATE * 5 // 1000  # 5 ms gain ramp (240)
UNDUCK_RAMP_SAMPLES = OUTPUT_RATE * 10 // 1000  # 10 ms gain ramp back to 1.0
DUCK_GAIN = 10 ** (-12 / 20)  # -12 dB ≈ 0.25119

TURN_PREFILL_MS = 80.0
LIVE_PREFILL_MS = 50.0
PRIMING_TIMEOUT_MS = 120.0
TURN_HANGOVER_MS = 200.0
LIVE_HANGOVER_MS = 400.0
# A stalled link delivers its backlog at once. Keep that speech, then shorten long
# pauses until the queue is back under LIVE_CATCH_UP_MS.
LIVE_MAX_BUFFER_MS = 2000.0
LIVE_CATCH_UP_MS = 300.0
PAUSE_EDGE_MS = 100.0  # Kept on both sides of a shortened pause.
LIVE_BARGE_BUFFER_MS = 300.0  # Stale speech kept while the owner talks over it.
# Live models may stream silence between replies. Speech peaks far above this
# (-48 dBFS); the hold bridges pauses between words.
AUDIBLE_PEAK = 128
AUDIBLE_HOLD_S = 0.8

_DSP_STATE_KEY = "pcm_output"
_MAX_TRACKED_STREAMS = 16
_MAX_READ_ATTEMPTS = 3

SourceNotify = Callable[[str, int], None]


def _pcm_peak(pcm: bytes) -> int:
    samples = np.frombuffer(pcm, dtype="<i2", count=len(pcm) // 2)
    # abs() would overflow on -32768.
    return max(int(samples.max()), -int(samples.min())) if len(samples) else 0


def _played_ms(out_frames: int) -> int:
    """Milliseconds of model audio in `out_frames` 48 kHz frames (floor)."""
    return out_frames * 1000 // OUTPUT_RATE


class _SourceStream:
    """Queued source-format PCM for one stream allocation (guarded by the ring lock)."""

    __slots__ = (
        "token",
        "format",
        "frame_bytes",
        "ratio",
        "profile",
        "max_bytes",
        "chunks",
        "head",
        "queued_bytes",
        "partial",
        "eos",
        "overflowed",
        "quiet_run",
        "skipped_bytes",
        "dropped_bytes",
        "delivered_frames",
    )

    def __init__(
        self,
        token: int,
        audio_format: AudioFormat,
        profile: OutputProfile,
        max_bytes: int,
    ) -> None:
        self.token = token
        self.format = audio_format
        self.frame_bytes = audio_format.channels * audio_format.sample_width
        self.ratio = _resample_ratio(audio_format.sample_rate, OUTPUT_RATE)
        self.profile = profile
        self.max_bytes = max(self.frame_bytes, max_bytes - max_bytes % self.frame_bytes)
        self.chunks: deque[bytes] = deque()
        self.head = 0  # Read offset into chunks[0].
        self.queued_bytes = 0
        self.partial = b""  # Sub-frame remainder waiting for the next chunk.
        self.eos = False
        self.overflowed = False
        self.quiet_run = 0  # Silent chunks appended since the last speech.
        self.skipped_bytes = 0  # Silence removed to catch up.
        self.dropped_bytes = 0  # Oldest audio evicted by the queue limit.
        # 48 kHz frames of this stream's audio actually returned by read().
        self.delivered_frames = 0

    @property
    def played_ms(self) -> int:
        return _played_ms(self.delivered_frames)

    @property
    def bytes_per_ms(self) -> float:
        return self.format.sample_rate * self.frame_bytes / 1000.0

    def queued_ms(self) -> float:
        return self.queued_bytes / self.bytes_per_ms

    def append(self, data: bytes) -> None:
        self.chunks.append(data)
        self.queued_bytes += len(data)

    def pop(self, n_bytes: int) -> bytes:
        parts = []
        remaining = min(n_bytes, self.queued_bytes)
        while remaining > 0:
            chunk = self.chunks[0]
            available = len(chunk) - self.head
            take = min(available, remaining)
            parts.append(chunk[self.head : self.head + take])
            remaining -= take
            self.queued_bytes -= take
            if take == available:
                self.chunks.popleft()
                self.head = 0
            else:
                self.head += take
        return b"".join(parts)

    def append_live(self, data: bytes, quiet: bool) -> None:
        self.append(data)
        self.quiet_run = self.quiet_run + 1 if quiet else 0
        if quiet and self.queued_ms() > LIVE_CATCH_UP_MS:
            self._shorten_pause()
        self.drop_oldest_until_fits()

    def _shorten_pause(self) -> None:
        """Remove one chunk from the middle of a long pause at the end of the queue.

        Its edges stay: they hold quiet word endings and onsets.
        """
        edge = PAUSE_EDGE_MS * self.bytes_per_ms
        run = min(self.quiet_run, len(self.chunks))  # Some may have played.
        sizes = [len(self.chunks[-i]) for i in range(1, run + 1)]
        after = 0
        for i, size in enumerate(sizes):
            if after >= edge and sum(sizes[i + 1 :]) >= edge:
                del self.chunks[-(i + 1)]
                self.queued_bytes -= size
                self.skipped_bytes += size
                self.quiet_run -= 1
                return
            after += size

    def drop_oldest_until_fits(self) -> None:
        """Live overrun: drop whole oldest chunks (or a frame-aligned head slice)."""
        before = self.queued_bytes
        while self.queued_bytes > self.max_bytes and self.chunks:
            excess = self.queued_bytes - self.max_bytes
            available = len(self.chunks[0]) - self.head
            if available <= excess:
                self.chunks.popleft()
                self.head = 0
                self.queued_bytes -= available
            else:
                trim = -(-excess // self.frame_bytes) * self.frame_bytes
                self.head += trim
                self.queued_bytes -= trim
        self.dropped_bytes += before - self.queued_bytes

    def clear(self) -> None:
        self.chunks.clear()
        self.head = 0
        self.queued_bytes = 0
        self.partial = b""
        self.quiet_run = 0


class PcmOutputSource(discord.AudioSource):
    """Persistent non-Opus `AudioSource` that converts queued PCM on the read thread."""

    def __init__(self, *, notify: SourceNotify | None = None) -> None:
        self._lock = threading.Lock()
        # Serialises read() callers (e.g. a stopping player overlapping a new one)
        # without ever blocking: a contended read just returns silence.
        self._read_guard = threading.Lock()
        self._notify = notify

        # --- State guarded by self._lock --------------------------------------
        self._gen = 0  # Bumped on every invalidation (begin/flush/clear/close).
        self._stream: _SourceStream | None = None
        self._closed = False
        self._fade_armed = False
        self._last_sample = np.zeros(OUTPUT_CHANNELS, dtype=np.float64)
        self._gain_target = 1.0
        self._gain_ramp = DUCK_RAMP_SAMPLES
        self._gain_seq = 0
        self._underrun_frames = 0
        self._drain_notified = False
        self._frames_read = 0
        self._cue = b""  # Output-format PCM mixed over whatever is playing.
        self._cue_pos = 0

        # --- State owned exclusively by the read() thread ---------------------
        self._processor = RealtimeAudioProcessor()
        self._dsp_gen = -1
        self._carry = np.zeros((0, OUTPUT_CHANNELS), dtype=np.float64)
        self._starved_reads = 0
        self._gain_current = 1.0
        self._gain_from = 1.0
        self._gain_pos = 0
        self._seen_gain_seq = 0

    # ------------------------------------------------------------------ AudioSource
    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        """Called by `AudioPlayer` when its thread exits.

        The source outlives individual players (pause/resume, `after()` re-arm),
        so this is intentionally not a teardown; `close()` is.
        """
        logger.debug("PcmOutputSource detached from its player thread.")

    def read(self) -> bytes:
        if self._closed:
            return b""
        if not self._read_guard.acquire(blocking=False):
            return SILENCE_FRAME
        try:
            for _ in range(_MAX_READ_ATTEMPTS):
                frame = self._try_read_frame()
                if frame is not None:
                    return self._mix_cue(frame)
            return self._mix_cue(SILENCE_FRAME)
        finally:
            self._read_guard.release()

    def _mix_cue(self, frame: bytes) -> bytes:
        """Add the next cue slice. Stream accounting never sees the cue."""
        with self._lock:
            cue = self._cue[self._cue_pos : self._cue_pos + FRAME_BYTES]
            self._cue_pos += len(cue)
        if not cue or not frame:
            return frame
        mixed = np.frombuffer(frame, dtype="<i2").astype(np.int32)
        part = np.frombuffer(cue, dtype="<i2")
        mixed[: len(part)] += part
        return np.clip(mixed, -32768, 32767).astype("<i2").tobytes()

    def _try_read_frame(self) -> bytes | None:
        """One read attempt; None means the generation moved, so retry."""
        with self._lock:
            if self._closed:
                return b""
            gen = self._gen
            stream = self._stream
            fade = self._fade_armed
            last = self._last_sample.copy()
            gain_target, gain_ramp, gain_seq = (
                self._gain_target,
                self._gain_ramp,
                self._gain_seq,
            )
            reset_dsp = self._dsp_gen != gen
            carry_len = 0 if reset_dsp else len(self._carry)
            starved = 0 if reset_dsp else self._starved_reads
            held = False
            raw = b""
            src_format: AudioFormat | None = None
            if stream is not None:
                src_format = stream.format
                need_out = FRAME_SAMPLES - carry_len
                if need_out > 0 and stream.queued_bytes:
                    up, down = stream.ratio
                    need_in = -(-need_out * down // up) + (1 if down > 1 else 0)
                    available = stream.queued_bytes // stream.frame_bytes
                    if available >= need_in or stream.eos or starved:
                        raw = stream.pop(min(need_in, available) * stream.frame_bytes)
                    else:
                        held = True  # Wait one read for the rest of the frame.
            stream_empty = stream is None or stream.queued_bytes == 0
            stream_eos = stream is not None and stream.eos

        # ---- DSP outside the lock (read thread owns processor/carry/gain) ----
        if reset_dsp:
            self._processor.reset_state(_DSP_STATE_KEY)
            self._carry = np.zeros((0, OUTPUT_CHANNELS), dtype=np.float64)
            self._starved_reads = 0
            self._dsp_gen = gen
        frames = self._carry
        if raw and src_format is not None:
            converted = self._processor.convert_sync(
                raw, src_format, OUTPUT_FORMAT, state_key=_DSP_STATE_KEY
            )
            new = (
                np.frombuffer(converted, dtype="<i2")
                .reshape(-1, OUTPUT_CHANNELS)
                .astype(np.float64)
            )
            frames = np.concatenate((frames, new)) if len(frames) else new

        if len(frames) >= FRAME_SAMPLES:
            audio_n = FRAME_SAMPLES
            self._starved_reads = 0
        elif len(frames) and (stream_eos and stream_empty or self._starved_reads):
            audio_n = len(frames)  # Final/starved partial frame: pad the rest.
            self._starved_reads = 0
        else:
            audio_n = 0  # Underrun, or hold a partial frame for one read.
            if len(frames) or held:
                self._starved_reads += 1
        rest = frames[audio_n:]

        buf = np.zeros((FRAME_SAMPLES, OUTPUT_CHANNELS), dtype=np.float64)
        gains = self._gain_curve(gain_target, gain_ramp, gain_seq)
        if audio_n:
            buf[:audio_n] = frames[:audio_n] * gains[:audio_n, None]
            if fade:
                # Crossfade out of the previous stream's last sample.
                n = min(FLUSH_FADE_SAMPLES, audio_n)
                down_ramp = 1.0 - np.arange(1, n + 1) / FLUSH_FADE_SAMPLES
                buf[:n] = (
                    buf[:n] * (1.0 - down_ramp)[:, None] + last * down_ramp[:, None]
                )
        if audio_n < FRAME_SAMPLES:
            start = buf[audio_n - 1].copy() if audio_n else last
            n = min(FLUSH_FADE_SAMPLES, FRAME_SAMPLES - audio_n)
            ramp = 1.0 - np.arange(1, n + 1) / FLUSH_FADE_SAMPLES
            buf[audio_n : audio_n + n] = start * ramp[:, None]
        pcm = np.clip(np.rint(buf), -32768, 32767).astype("<i2")
        finished_now = stream_eos and stream_empty and not len(rest)

        post = False
        with self._lock:
            if self._gen != gen or self._closed:
                return None if not self._closed else b""
            if stream is not None and audio_n:
                stream.delivered_frames += audio_n
            if audio_n == 0:
                self._underrun_frames += 1
            self._frames_read += 1
            self._fade_armed = False
            self._last_sample = pcm[-1].astype(np.float64)
            still_empty = stream is None or stream.queued_bytes == 0
            finished_now = stream_eos and still_empty and not len(rest)
            if (
                (audio_n == 0 or finished_now)
                and still_empty
                and not self._drain_notified
            ):
                self._drain_notified = True
                post = True
        self._carry = rest
        if post and self._notify is not None:
            try:
                self._notify("drained", gen)
            except Exception as exc:  # pragma: no cover - never break the player thread
                log_unexpected(
                    logger,
                    "PCM drain notification failed",
                    exc=exc,
                    level=logging.ERROR,
                )
        return pcm.tobytes()

    def _gain_curve(self, target: float, ramp: int, seq: int) -> np.ndarray:
        """Per-sample gain for the next frame, linearly ramping toward `target`."""
        if seq != self._seen_gain_seq:
            self._seen_gain_seq = seq
            self._gain_from = self._gain_current
            self._gain_pos = 0
        if ramp <= 0 or self._gain_pos >= ramp:
            self._gain_current = target
            return np.full(FRAME_SAMPLES, target)
        idx = np.arange(1, FRAME_SAMPLES + 1) + self._gain_pos
        frac = np.minimum(idx / ramp, 1.0)
        gains = self._gain_from + (target - self._gain_from) * frac
        self._gain_pos += FRAME_SAMPLES
        self._gain_current = float(gains[-1])
        return gains

    # ------------------------------------------------------------------ loop side
    @property
    def generation(self) -> int:
        with self._lock:
            return self._gen

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def underrun_frames(self) -> int:
        with self._lock:
            return self._underrun_frames

    @property
    def frames_read(self) -> int:
        with self._lock:
            return self._frames_read

    @property
    def gain(self) -> float:
        """Current applied gain (advanced by the read thread)."""
        return self._gain_current

    @property
    def gain_target(self) -> float:
        with self._lock:
            return self._gain_target

    def _arm_fade_locked(self) -> None:
        if np.any(self._last_sample):
            self._fade_armed = True
        self._gen += 1
        self._drain_notified = False

    def begin(
        self,
        token: int,
        audio_format: AudioFormat,
        profile: OutputProfile,
        max_bytes: int,
    ) -> tuple[int, int, bool] | None:
        """Replace the current stream (its queued audio is dropped with a fade).

        Returns the replaced stream's ``(token, played_ms, overflowed)``, read
        atomically with the swap so no delivered frame is missed.
        """
        if audio_format.sample_width != 2 or audio_format.channels not in (1, 2):
            raise AudioProcessingError(
                f"Unsupported output source format: {audio_format}"
            )
        stream = _SourceStream(token, audio_format, profile, max_bytes)
        with self._lock:
            if self._closed:
                return None
            old = self._stream
            self._arm_fade_locked()
            self._stream = stream
            if old is None:
                return None
            return old.token, old.played_ms, old.overflowed

    def _current(self, token: int) -> _SourceStream | None:
        stream = self._stream
        return stream if stream is not None and stream.token == token else None

    def enqueue(self, token: int, pcm: bytes, *, quiet: bool = False) -> bool:
        """Queue source-format PCM for `token`; False if stale, ended or dropped.

        A backlogged Live stream may skip `quiet` chunks.
        """
        with self._lock:
            stream = self._current(token)
            if stream is None or stream.eos or self._closed:
                return False
            data = stream.partial + bytes(pcm)
            cut = len(data) - len(data) % stream.frame_bytes
            data, stream.partial = data[:cut], data[cut:]
            if not data:
                return True
            if stream.profile is OutputProfile.LIVE:
                stream.append_live(data, quiet)
            else:
                if (
                    stream.overflowed
                    or stream.queued_bytes + len(data) > stream.max_bytes
                ):
                    # Keep the contiguous prefix; played_ms can then describe it.
                    stream.overflowed = True
                    stream.partial = b""
                    return False
                stream.append(data)
            self._drain_notified = False
            return True

    def end_stream(self, token: int) -> bool:
        with self._lock:
            stream = self._current(token)
            if stream is None or stream.eos:
                return False
            stream.eos = True
            stream.partial = b""
            self._drain_notified = False
            return True

    def flush(
        self, token: int | None = None, *, keep_stream: bool = False
    ) -> int | None:
        """Clear queued audio and arm a fade; returns the stream's played_ms.

        Without `keep_stream` the stream is detached so later enqueues for its
        token are ignored. With it (Live barge-in), only the tail is cleared.
        """
        with self._lock:
            stream = self._stream if token is None else self._current(token)
            if stream is None:
                return None
            played = stream.played_ms
            stream.clear()
            if not keep_stream:
                self._stream = None
            self._arm_fade_locked()
            return played

    def limit_queue(self, token: int, limit_ms: float) -> None:
        """Change a Live stream's queue limit, dropping its oldest excess now."""
        with self._lock:
            stream = self._current(token)
            if stream is None or stream.profile is not OutputProfile.LIVE:
                return
            limit = int(limit_ms * stream.bytes_per_ms)
            stream.max_bytes = limit - limit % stream.frame_bytes
            stream.drop_oldest_until_fits()

    def discarded_ms(self, token: int) -> tuple[int, int]:
        """This stream's (skipped silence, evicted audio) in milliseconds."""
        with self._lock:
            stream = self._current(token)
            if stream is None:
                return 0, 0
            per_ms = stream.bytes_per_ms
            return (
                round(stream.skipped_bytes / per_ms),
                round(stream.dropped_bytes / per_ms),
            )

    def set_gain(self, target: float, ramp_samples: int) -> None:
        with self._lock:
            self._gain_target = float(target)
            self._gain_ramp = int(ramp_samples)
            self._gain_seq += 1

    def set_cue(self, pcm: bytes) -> None:
        """Replace the cue mixed over the output; empty cancels it."""
        with self._lock:
            self._cue = pcm
            self._cue_pos = 0

    def cue_ms(self) -> float:
        """Milliseconds of cue not yet delivered."""
        with self._lock:
            return (len(self._cue) - self._cue_pos) / FRAME_BYTES * FRAME_MS

    def close(self) -> None:
        """Permanent teardown: the next read() returns b"" so the player exits."""
        with self._lock:
            self._closed = True
            self._cue = b""
            self._cue_pos = 0
            self._stream = None
            self._gen += 1

    def played_ms(self, token: int) -> int | None:
        with self._lock:
            stream = self._current(token)
            return stream.played_ms if stream is not None else None

    def delivered_frames(self, token: int) -> int | None:
        with self._lock:
            stream = self._current(token)
            return stream.delivered_frames if stream is not None else None

    def stream_overflowed(self, token: int) -> bool:
        with self._lock:
            stream = self._current(token)
            return bool(stream is not None and stream.overflowed)

    def stream_drained(self, token: int) -> bool:
        """True once `token` ended (EOS) and its queue is empty."""
        with self._lock:
            stream = self._current(token)
            return bool(stream is not None and stream.eos and stream.queued_bytes == 0)

    def queued_ms(self) -> float:
        with self._lock:
            stream = self._stream
            return stream.queued_ms() if stream is not None else 0.0


class _Timer:
    """A cancellable `call_later` whose stale callbacks are harmless no-ops."""

    def __init__(self) -> None:
        self._seq = 0
        self._handle: Any = None

    @property
    def armed(self) -> bool:
        return self._handle is not None

    def arm(self, loop: Any, delay_s: float, callback: Callable[[], None]) -> None:
        self.cancel()
        if loop is None:
            return
        seq = self._seq

        def fire() -> None:
            if seq != self._seq:
                return
            self._handle = None
            callback()

        self._handle = loop.call_later(max(0.0, delay_s), fire)

    def cancel(self) -> None:
        self._seq += 1
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None


def _read_wav_pcm(path: Path) -> tuple[bytes, AudioFormat]:
    """Decode a PCM `.wav` with the stdlib (no FFmpeg)."""
    with wave.open(str(path), "rb") as wav_file:
        audio_format = AudioFormat(
            sample_rate=wav_file.getframerate(),
            channels=wav_file.getnchannels(),
            sample_width=wav_file.getsampwidth(),
        )
        pcm = wav_file.readframes(wav_file.getnframes())
    return pcm, audio_format


def _to_output_format(pcm: bytes, audio_format: AudioFormat) -> bytes:
    """One-shot conversion of a cue to 48 kHz stereo (never the read-thread DSP)."""
    return QualityAudioProcessor().convert_sync(pcm, audio_format, OUTPUT_FORMAT)


class OutputController:
    """Event-loop `OutputPort` driving one persistent `PcmOutputSource`.

    State machine: ``idle`` → ``priming`` → ``playing`` → ``draining`` → ``idle``.
    """

    def __init__(
        self,
        guild: discord.Guild,
        *,
        loop: Any | None = None,
    ) -> None:
        self.guild = guild
        self._loop = loop
        self._source = PcmOutputSource(notify=self._post_from_thread)
        self._token_counter = itertools.count(1)
        self._latest_tokens: dict[str, int] = {}
        self._played: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self._overflowed: set[str] = set()
        self._active: PlaybackStreamHandle | None = None
        self._active_eos = False
        self._last_profile = OutputProfile.TURN
        self._state: str = "idle"
        self._closed = False

        # Player bookkeeping (never inferred from is_playing() alone).
        self._mounted = False
        self._paused = False
        self._mounted_vc: Any = None
        self._player_gen = 0

        self._priming_timer = _Timer()
        self._hangover_timer = _Timer()
        self._duck_timer = _Timer()
        self._barge_flush_timer = _Timer()
        self._unduck_timer = _Timer()

        # Live barge-in heuristic state.
        self._owner_speaking = False
        self._ducked = False
        self._duck_at: float | None = None
        self.barge_flushes = 0

        self._last_delta_at: float | None = None
        self._last_speech_at: float | None = None  # Last audible Live delta.
        self._underruns_before = 0  # The source counts across streams.
        self._audible_until: float | None = None  # When queued Live speech ends.
        self._silence_peak = 0  # Loudest chunk judged silent, for tuning.
        self._cue_counter = 0
        self._cue_cache: dict[str, bytes] = {}
        self._cue_loads: dict[str, asyncio.Task] = {}

    # ------------------------------------------------------------------ helpers
    @property
    def source(self) -> PcmOutputSource:
        return self._source

    @property
    def state(self) -> str:
        return self._state

    @property
    def mounted(self) -> bool:
        return self._mounted

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def ducked(self) -> bool:
        return self._ducked

    def _ensure_loop(self) -> Any:
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                return None
        return self._loop

    def _now(self) -> float:
        loop = self._ensure_loop()
        return loop.time() if loop is not None else time.monotonic()

    def _voice_client(self) -> Any:
        vc = getattr(self.guild, "voice_client", None)
        if vc is None:
            return None
        is_connected = getattr(vc, "is_connected", None)
        if callable(is_connected) and not is_connected():
            return None
        return vc

    def _player_running(self) -> bool:
        return self._mounted and not self._paused

    def _is_active(self, handle: PlaybackStreamHandle) -> bool:
        active = self._active
        return (
            active is not None
            and active.token == handle.token
            and active.stream_id == handle.stream_id
        )

    def _profile(self) -> OutputProfile:
        return self._active.profile if self._active is not None else self._last_profile

    def _prefill_ms(self) -> float:
        return (
            LIVE_PREFILL_MS
            if self._profile() is OutputProfile.LIVE
            else TURN_PREFILL_MS
        )

    def _hangover_s(self) -> float:
        ms = (
            LIVE_HANGOVER_MS
            if self._profile() is OutputProfile.LIVE
            else TURN_HANGOVER_MS
        )
        return ms / 1000.0

    def _record_played(self, stream_id: str, token: int, played_ms: int) -> None:
        self._played[stream_id] = (token, played_ms)
        self._played.move_to_end(stream_id)
        while len(self._played) > _MAX_TRACKED_STREAMS:
            old_id, _ = self._played.popitem(last=False)
            if self._active is None or self._active.stream_id != old_id:
                self._overflowed.discard(old_id)
                self._latest_tokens.pop(old_id, None)

    def _finalize_active(self, stats: tuple[int, int, bool] | None = None) -> None:
        """Freeze the active stream's played_ms/overflow and forget the handle."""
        active = self._active
        if active is None:
            return
        if stats is not None and stats[0] == active.token:
            played, overflowed = stats[1], stats[2]
        else:
            played = self._source.played_ms(active.token)
            overflowed = self._source.stream_overflowed(active.token)
        if played is not None:
            self._record_played(active.stream_id, active.token, played)
        if overflowed:
            self._overflowed.add(active.stream_id)
        self._active = None
        self._active_eos = False

    def _post_from_thread(self, kind: str, gen: int) -> None:
        """Called on the read() thread: hop to the loop, never touch state here."""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._on_source_event, kind, gen)
        except RuntimeError:
            pass  # Loop closed during shutdown.

    def _make_after(self, player_gen: int) -> Callable[[Exception | None], None]:
        loop = self._loop

        def after(error: Exception | None) -> None:
            if loop is None:
                return
            try:
                loop.call_soon_threadsafe(self._on_player_after, player_gen, error)
            except RuntimeError:
                pass

        return after

    # ------------------------------------------------------------------ player control
    def _start_output(self) -> bool:
        """Mount (play) or resume the player. Event loop only."""
        if self._closed:
            return False
        vc = self._voice_client()
        if vc is None:
            return False
        self._ensure_loop()
        if self._mounted and self._mounted_vc is not vc:
            self._mounted = False  # Voice client object replaced.
            self._paused = False
        if self._mounted and self._paused and not self._vc_has_player(vc):
            self._mounted = False  # Player vanished while paused; re-arm play().
            self._paused = False
        if not self._mounted:
            self._player_gen += 1
            try:
                vc.play(self._source, after=self._make_after(self._player_gen))
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Guild %s: PCM player could not start",
                    self.guild.id,
                    exc=exc,
                )
                return False
            self._mounted = True
            self._paused = False
            self._mounted_vc = vc
        elif self._paused:
            vc.resume()
            self._paused = False
        self._priming_timer.cancel()
        self._hangover_timer.cancel()
        self._state = "playing"
        active = self._active
        if active is not None:
            logger.debug(
                "Guild %s: PCM output playing stream=%s profile=%s queued_ms=%.0f.",
                self.guild.id,
                active.stream_id,
                active.profile.value,
                self._source.queued_ms(),
            )
        return True

    @staticmethod
    def _vc_has_player(vc: Any) -> bool:
        try:
            return bool(vc.is_paused() or vc.is_playing())
        except Exception:
            return True

    def _enter_draining(self) -> None:
        if not self._player_running():
            self._state = "idle"
            return
        if self._state != "draining" or not self._hangover_timer.armed:
            self._state = "draining"
            self._hangover_timer.arm(
                self._ensure_loop(), self._hangover_s(), self._on_hangover
            )

    def _on_audio_available(self) -> None:
        if self._player_running():
            self._hangover_timer.cancel()
            self._priming_timer.cancel()
            self._state = "playing"
            return
        if self._state != "priming":
            self._state = "priming"
            self._priming_timer.arm(
                self._ensure_loop(),
                PRIMING_TIMEOUT_MS / 1000.0,
                self._on_priming_timeout,
            )
        if self._active_eos or self._source.queued_ms() >= self._prefill_ms():
            self._start_output()

    def _on_priming_timeout(self) -> None:
        if self._closed or self._state != "priming":
            return
        if self._source.queued_ms() <= 0 or not self._start_output():
            self._state = "idle"  # Next enqueue re-primes.

    def _on_hangover(self) -> None:
        if self._closed or not self._player_running():
            return
        if self._source.queued_ms() > 0:
            self._state = "playing"
            return
        if (cue_ms := self._source.cue_ms()) > 0:
            self._hangover_timer.arm(
                self._ensure_loop(),
                cue_ms / 1000.0 + self._hangover_s(),
                self._on_hangover,
            )
            return
        if self._active is not None and self._active_eos:
            if self._source.stream_drained(self._active.token):
                self._finalize_active()
        vc = self._mounted_vc
        if vc is not None:
            vc.pause()  # speaking=none + Opus silence frames.
        self._paused = True
        self._state = "idle"

    def _on_source_event(self, kind: str, gen: int) -> None:
        if self._closed or kind != "drained":
            return
        if gen != self._source.generation:
            return  # Superseded by a flush/new stream.
        if self._source.queued_ms() > 0:
            return  # Late low-water notification: new audio already arrived.
        if self._active is not None and self._active_eos:
            if self._source.stream_drained(self._active.token):
                self._finalize_active()
        if self._player_running():
            self._enter_draining()

    def _on_player_after(self, player_gen: int, error: Exception | None) -> None:
        if player_gen != self._player_gen or not self._mounted:
            return  # Stale player.
        if error is not None:
            log_unexpected(
                logger,
                "Guild %s: PCM player stopped",
                self.guild.id,
                exc=error,
                level=logging.ERROR,
            )
        self._mounted = False
        self._paused = False
        self._mounted_vc = None
        self._hangover_timer.cancel()
        self._source.set_cue(b"")  # Never surface a cut-off cue in the next player.
        if self._closed:
            return
        if self._active is not None and self._source.queued_ms() > 0:
            self._state = "idle"
            self._on_audio_available()
        else:
            self._priming_timer.cancel()
            self._state = "idle"

    # ------------------------------------------------------------------ OutputPort
    def start(self) -> None:
        self._ensure_loop()
        if self._source.closed:
            self._source = PcmOutputSource(notify=self._post_from_thread)
        self._closed = False

    async def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        for timer in (
            self._priming_timer,
            self._hangover_timer,
            self._duck_timer,
            self._barge_flush_timer,
            self._unduck_timer,
        ):
            timer.cancel()
        self._finalize_active()
        vc = self._mounted_vc if self._mounted_vc is not None else self._voice_client()
        ours = self._mounted or (
            vc is not None and getattr(vc, "source", None) is self._source
        )
        if vc is not None and ours:
            stop_playing = getattr(vc, "stop_playing", None)
            try:
                if callable(stop_playing):
                    stop_playing()  # Never vc.stop(): it also kills voice_recv's reader.
                else:
                    vc.stop()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Guild %s: stopping PCM player failed",
                    self.guild.id,
                    exc=exc,
                    level=logging.ERROR,
                )
        self._mounted = False
        self._paused = False
        self._mounted_vc = None
        self._player_gen += 1
        self._source.close()
        self._ducked = False
        self._owner_speaking = False
        self._state = "idle"
        for task in list(self._cue_loads.values()):
            task.cancel()
        self._cue_loads.clear()

    def begin(
        self,
        stream_id: str,
        response_format: tuple[int, int],
        *,
        profile: OutputProfile = OutputProfile.TURN,
    ) -> PlaybackStreamHandle:
        rate, channels = response_format
        if rate <= 0 or channels not in (1, 2):
            raise ValueError(f"Unsupported response format: {response_format!r}")
        self._ensure_loop()
        self._reset_barge()
        self._priming_timer.cancel()
        token = next(self._token_counter)
        handle = PlaybackStreamHandle(stream_id, token, (rate, channels), profile)
        audio_format = AudioFormat(rate, channels, Config.SAMPLE_WIDTH)
        bytes_per_s = rate * channels * Config.SAMPLE_WIDTH
        if profile is OutputProfile.LIVE:
            max_bytes = int(bytes_per_s * LIVE_MAX_BUFFER_MS / 1000.0)
        else:
            max_bytes = int(bytes_per_s * Config.AUDIO_PLAYBACK_MAX_BUFFERED_SECONDS)
        replaced = self._source.begin(token, audio_format, profile, max_bytes)
        self._finalize_active(replaced)
        self._latest_tokens[stream_id] = token
        self._overflowed.discard(stream_id)
        self._record_played(stream_id, token, 0)
        self._active = handle
        self._active_eos = False
        self._last_speech_at = None
        self._underruns_before = self._source.underrun_frames
        self._audible_until = None
        self._silence_peak = 0
        self._last_profile = profile
        if self._player_running():
            self._state = "draining"
            self._hangover_timer.arm(
                self._ensure_loop(), self._hangover_s(), self._on_hangover
            )
        else:
            self._state = "idle"
        return handle

    def enqueue(self, handle: PlaybackStreamHandle, pcm: bytes) -> None:
        if self._closed or not pcm or not self._is_active(handle):
            return
        live = handle.profile is OutputProfile.LIVE
        peak = _pcm_peak(pcm) if live else 0
        quiet = live and peak < AUDIBLE_PEAK
        accepted = self._source.enqueue(handle.token, pcm, quiet=quiet)
        if self._source.stream_overflowed(handle.token):
            self._overflowed.add(handle.stream_id)
        if not accepted:
            return
        now = self._last_delta_at = self._now()
        if quiet:
            self._silence_peak = max(self._silence_peak, peak)
        elif live:
            self._last_speech_at = now
            self._audible_until = now + self._source.queued_ms() / 1000.0
        self._on_audio_available()

    def end_stream(self, handle: PlaybackStreamHandle) -> None:
        if self._closed or not self._is_active(handle) or self._active_eos:
            return
        self._source.end_stream(handle.token)
        self._active_eos = True
        if self._player_running():
            return  # The read thread reports the drain.
        if self._source.queued_ms() > 0:
            self._on_audio_available()  # Short final packet: EOS releases priming.
        else:
            self._finalize_active()
            self._priming_timer.cancel()
            self._state = "idle"

    def flush(self, handle: PlaybackStreamHandle | None = None) -> int | None:
        if handle is None:
            target = self._active
            if target is None:
                return None
        else:
            if self._latest_tokens.get(handle.stream_id) != handle.token:
                return None  # Superseded allocation: never touch the newer stream.
            if not self._is_active(handle):
                return self.get_played_ms(handle.stream_id)
            target = handle
        tail_ms = self._source.queued_ms()
        skipped_ms, dropped_ms = self._source.discarded_ms(target.token)
        played = self._source.flush(target.token)
        if played is None:
            played = self.get_played_ms(target.stream_id) or 0
        self._record_played(target.stream_id, target.token, played)
        if self._source.stream_overflowed(target.token):
            self._overflowed.add(target.stream_id)
        self._active = None
        self._active_eos = False
        self._reset_barge()
        self._priming_timer.cancel()
        if self._player_running():
            self._state = "draining"
            self._hangover_timer.arm(
                self._ensure_loop(), self._hangover_s(), self._on_hangover
            )
        else:
            self._hangover_timer.cancel()
            self._state = "idle"
        logger.debug(
            "Guild %s: PCM output flushed stream=%s played_ms=%s underruns=%d "
            "skipped_silence_ms=%d dropped_ms=%d tail_ms=%.0f silence_peak=%d.",
            self.guild.id,
            target.stream_id,
            played,
            self._source.underrun_frames - self._underruns_before,
            skipped_ms,
            dropped_ms,
            tail_ms,
            self._silence_peak,
        )
        return played

    def get_played_ms(self, stream_id: str) -> int | None:
        token = self._latest_tokens.get(stream_id)
        if token is None:
            return None
        live = self._source.played_ms(token)
        if live is not None:
            return live
        recorded = self._played.get(stream_id)
        if recorded is not None and recorded[0] == token:
            return recorded[1]
        return None

    def stream_overflowed(self, stream_id: str) -> bool:
        if stream_id in self._overflowed:
            return True
        token = self._latest_tokens.get(stream_id)
        return token is not None and self._source.stream_overflowed(token)

    def is_playing_cue(self) -> bool:
        active = self._active
        if active is None:
            return self._source.cue_ms() > 0
        return active.stream_id.startswith("cue_")

    def snapshot(self) -> OutputStateSnapshot:
        return OutputStateSnapshot(
            state=self._state,  # type: ignore[arg-type]
            active_handle=self._active,
            queued_ms=self._source.queued_ms(),
            last_delta_at=self._last_delta_at,
            underrun_frames=self._source.underrun_frames,
            audible=self._audible(),
        )

    def _audible(self) -> bool | None:
        if self._profile() is not OutputProfile.LIVE:
            return None
        until = self._audible_until
        return (
            self._active is not None
            and until is not None
            and self._now() < until + AUDIBLE_HOLD_S
        )

    # ------------------------------------------------------------------ Live barge-in
    def _barge_eligible(self) -> bool:
        return (
            self._active is not None
            and self._active.profile is OutputProfile.LIVE
            and self._state == "playing"
        )

    def _reset_barge(self) -> None:
        self._duck_timer.cancel()
        self._barge_flush_timer.cancel()
        self._unduck_timer.cancel()
        if self._ducked:
            self._source.set_gain(1.0, 0)
        self._ducked = False
        self._duck_at = None
        self._limit_live_queue(LIVE_MAX_BUFFER_MS)

    def _limit_live_queue(self, limit_ms: float) -> None:
        if self._active is not None:
            self._source.limit_queue(self._active.token, limit_ms)
        if self._audible_until is not None:  # Speech cannot outlast the queue.
            end = self._now() + self._source.queued_ms() / 1000.0
            self._audible_until = min(self._audible_until, end)

    def reset_owner_vad(self) -> None:
        """Reset owner speaking latch and barge-in timers at a window boundary."""
        self._owner_speaking = False
        self._reset_barge()

    def on_owner_vad(self, event: OwnerVadChanged) -> None:
        if self._closed:
            return
        if event.speaking:
            if self._owner_speaking:
                return
            self._owner_speaking = True
            self._unduck_timer.cancel()
            if self._ducked:
                return
            hold_s = Config.LIVE_BARGE_MIN_SPEECH_MS / 1000.0
            delay = max(0.0, event.observed_at + hold_s - self._now())
            self._duck_timer.arm(self._ensure_loop(), delay, self._on_duck_timer)
        else:
            if not self._owner_speaking:
                return
            self._owner_speaking = False
            self._duck_timer.cancel()  # Blip shorter than the hysteresis: no duck.
            if self._ducked:
                self._schedule_unduck()

    def _on_duck_timer(self) -> None:
        if self._closed or not self._owner_speaking or self._ducked:
            return
        if not self._barge_eligible():
            return
        now = self._now()
        self._source.set_gain(DUCK_GAIN, DUCK_RAMP_SAMPLES)
        self._ducked = True
        self._duck_at = now
        self._arm_barge_flush(now)

    def _barge_reference(self) -> float:
        duck_at = self._duck_at if self._duck_at is not None else self._now()
        if self._last_speech_at is None:
            return duck_at
        return max(duck_at, self._last_speech_at)  # Streamed silence is no reply.

    def _arm_barge_flush(self, now: float) -> None:
        due = self._barge_reference() + Config.LIVE_BARGE_FLUSH_MS / 1000.0
        self._barge_flush_timer.arm(
            self._ensure_loop(), due - now, self._on_barge_flush_timer
        )

    def _on_barge_flush_timer(self) -> None:
        if self._closed or not self._ducked:
            return
        now = self._now()
        hold_s = Config.LIVE_BARGE_FLUSH_MS / 1000.0
        speech_queued = self._audible_until is not None and self._audible_until > now
        if not self._owner_speaking or not speech_queued:
            # A brief "mm-hm", or nothing left to cut off: keep watching.
            self._barge_flush_timer.arm(
                self._ensure_loop(), hold_s, self._on_barge_flush_timer
            )
            return
        if now - self._barge_reference() + 1e-9 < hold_s:
            # The model keeps talking. Play what it says now, not a stale backlog.
            self._limit_live_queue(LIVE_BARGE_BUFFER_MS)
            self._arm_barge_flush(now)
            return
        self._barge_flush()

    def _barge_flush(self) -> None:
        """Fade out the Live tail without invalidating the Live handle."""
        active = self._active
        self._duck_timer.cancel()
        self._unduck_timer.cancel()
        self._barge_flush_timer.cancel()
        self._ducked = False
        self._duck_at = None
        if active is None or active.profile is not OutputProfile.LIVE:
            self._source.set_gain(1.0, 0)
            return
        self._source.flush(active.token, keep_stream=True)
        self._limit_live_queue(LIVE_MAX_BUFFER_MS)
        self._source.set_gain(1.0, 0)  # The fade starts from the ducked last sample.
        self.barge_flushes += 1
        self._priming_timer.cancel()
        if self._player_running():
            self._state = "draining"
            self._hangover_timer.arm(
                self._ensure_loop(), self._hangover_s(), self._on_hangover
            )
        else:
            self._state = "idle"

    def _schedule_unduck(self) -> None:
        duck_at = self._duck_at if self._duck_at is not None else self._now()
        due = duck_at + Config.LIVE_BARGE_UNDUCK_MS / 1000.0
        self._unduck_timer.arm(self._ensure_loop(), due - self._now(), self._on_unduck)

    def _on_unduck(self) -> None:
        if self._closed or not self._ducked or self._owner_speaking:
            return
        self._source.set_gain(1.0, UNDUCK_RAMP_SAMPLES)
        self._ducked = False
        self._duck_at = None
        self._limit_live_queue(LIVE_MAX_BUFFER_MS)
        self._barge_flush_timer.cancel()

    # ------------------------------------------------------------------ cues
    @staticmethod
    def _cue_path(cue_name: str) -> Path | None:
        path = {
            "start_recording": Config.AUDIO_CUE_START_RECORDING,
            "live_start": Config.AUDIO_CUE_LIVE_START,
            "live_end": Config.AUDIO_CUE_LIVE_END,
        }.get(cue_name)
        if path is None:
            return None
        base = Path(path)
        wav = base.with_suffix(".wav")
        if wav.exists():
            return wav
        return base if base.exists() else None

    async def _decode_cue(self, cue_path: Path) -> bytes:
        if cue_path.suffix.lower() == ".wav":
            try:
                pcm, audio_format = await asyncio.to_thread(_read_wav_pcm, cue_path)
            except wave.Error:
                pcm, audio_format = await load_audio_file(cue_path)
        else:
            pcm, audio_format = await load_audio_file(cue_path)
        if audio_format.sample_width != 2:
            raise AudioProcessingError(
                f"Cue {cue_path} is not 16-bit PCM: {audio_format}"
            )
        return await asyncio.to_thread(_to_output_format, pcm, audio_format)

    async def _load_cue(self, cue_name: str, cue_path: Path) -> bytes:
        cached = self._cue_cache.get(cue_name)
        if cached is not None:
            return cached
        task = self._cue_loads.get(cue_name)
        if task is None:
            task = asyncio.create_task(self._decode_cue(cue_path))
            self._cue_loads[cue_name] = task
        try:
            pcm = await asyncio.shield(task)
        finally:
            if task.done() and self._cue_loads.get(cue_name) is task:
                del self._cue_loads[cue_name]
        self._cue_cache[cue_name] = pcm
        return pcm

    def prewarm_cue(self, cue_name: str = "start_recording") -> None:
        cue_path = self._cue_path(cue_name)
        if cue_path is None:
            logger.error("Audio cue %r not found", cue_name)
            return
        if cue_name in self._cue_cache or cue_name in self._cue_loads:
            return
        if self._ensure_loop() is None:
            return
        task = asyncio.create_task(self._decode_cue(cue_path))
        self._cue_loads[cue_name] = task

        def done(finished: asyncio.Task) -> None:
            if self._cue_loads.get(cue_name) is finished:
                del self._cue_loads[cue_name]
            if finished.cancelled():
                return
            error = finished.exception()
            if error is not None:
                log_unexpected(
                    logger, "Prewarming audio cue %r failed", cue_name, exc=error
                )
            else:
                self._cue_cache[cue_name] = finished.result()

        task.add_done_callback(done)

    def overlay_cue(self, cue_name: str) -> bool:
        """Mix a cached cue over the output. Never replaces a stream, never awaits.

        A Live model starts sending audio within ~100 ms of connecting, so a cue
        played as its own stream would be replaced before anyone hears it.
        """
        if self._closed or self._voice_client() is None:
            return False
        pcm = self._cue_cache.get(cue_name)
        if pcm is None:
            self.prewarm_cue(cue_name)
            return False
        self._source.set_cue(pcm)
        if not self._player_running():
            if not self._start_output():
                self._source.set_cue(b"")
                return False
            if self._source.queued_ms() <= 0:
                self._enter_draining()  # Pauses again once the cue has played.
        return True

    async def play_cue(self, cue_name: str) -> None:
        """Play a pre-decoded 48 kHz stereo cue as a high-priority stream."""
        if self._closed or self._voice_client() is None:
            return
        cue_path = self._cue_path(cue_name)
        if cue_path is None:
            logger.error("Audio cue %r not found", cue_name)
            return
        try:
            pcm = await self._load_cue(cue_name, cue_path)
        except Exception as exc:
            log_unexpected(
                logger,
                "Audio cue %r could not be loaded",
                cue_name,
                exc=exc,
                level=logging.ERROR,
            )
            return
        if self._closed:
            return
        self._cue_counter += 1
        handle = self.begin(
            f"cue_{cue_name}_{self._cue_counter}",
            (OUTPUT_RATE, OUTPUT_CHANNELS),
            profile=OutputProfile.TURN,
        )
        self.enqueue(handle, pcm)
        self.end_stream(handle)


def create_output_port(guild: discord.Guild, backend: str | None = None) -> OutputPort:
    """Build the configured output backend (`AUDIO_OUTPUT_BACKEND`)."""
    name = (backend or Config.AUDIO_OUTPUT_BACKEND or "ffmpeg").strip().lower()
    if name == "pcm":
        return OutputController(guild)
    if name == "ffmpeg":
        from src.audio.playback import AudioPlaybackManager

        return AudioPlaybackManager(guild)
    raise ValueError(f"Unknown audio output backend: {name!r}")
