"""Clocked single-owner PCM and local VAD. No provider or playback dependencies."""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import webrtcvad

from src.audio.contracts import CaptureIdentity, OwnerVadChanged, UtteranceEnd
from src.audio.ingress import (
    PREROLL_FRAMES,
    IngressPacket,
    OwnerQueue,
    PrerollFrame,
    VoiceIngress,
)
from src.audio.processing import (
    DISCORD_FORMAT,
    OPENAI_FORMAT,
    VAD_FORMAT,
    AudioFormat,
    RealtimeAudioProcessor,
)
from src.core.consent import ConsentGrant
from src.config.config import Config, bytes_for_ms
from src.utils.logger import get_logger

logger = get_logger(__name__)


class CoalescedAsyncQueue[T]:
    """Bounded drop-oldest bridge for one asyncio consumer.

    Only the loop touches the event. Schedule on an empty-to-nonempty
    transition, with at most one outstanding callback even across drains.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, maxsize: int):
        if maxsize < 1:
            raise ValueError("maxsize must be positive")
        self._loop = loop
        self._items: deque[T] = deque(maxlen=maxsize)
        self._lock = threading.Lock()
        self._ready = asyncio.Event()
        self._pending = False
        self._closed = False
        self.dropped = 0

    def _schedule(self) -> None:
        if not self._pending:
            self._pending = True
            try:
                self._loop.call_soon_threadsafe(self._wake)
            except RuntimeError:  # Loop already shut down.
                self._closed = True
                self._items.clear()

    def _wake(self) -> None:
        with self._lock:
            self._pending = False
            if self._items or self._closed:
                self._ready.set()

    def push(self, item: T) -> bool:
        with self._lock:
            if self._closed:
                return False
            empty = not self._items
            if len(self._items) == self._items.maxlen:
                self.dropped += 1
            self._items.append(item)
            if empty:
                self._schedule()
            return not self._closed

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._items.clear()
            self._schedule()

    def get_nowait(self) -> T:
        with self._lock:
            if self._items:
                return self._items.popleft()
            if self._closed:
                raise asyncio.QueueShutDown
            self._ready.clear()
            raise asyncio.QueueEmpty

    async def get(self) -> T:
        while True:
            try:
                return self.get_nowait()
            except asyncio.QueueEmpty:
                await self._ready.wait()


@dataclass(frozen=True, slots=True)
class OwnerChunk:
    """One 40 ms append. identity.seq numbers chunks, independently of RTP."""

    identity: CaptureIdentity
    pcm: bytes


type _Frame = IngressPacket | PrerollFrame
_PERIOD = 0.020
_RTP_STEP = 960
_MASK = 0xFFFFFFFF
_REANCHOR_TICKS = 5
# After a release, packets that arrived in time may still be in the decoder's queue.
_FINISH_MIN_TICKS = 3
_FINISH_MAX_TICKS = 10
_MIN_SPEECH_WINDOWS = 3  # 90 ms; one 30 ms hit is often just noise.


class _Jitter:
    """Index by unwrapped playout slot. One slot per tick, even during DTX."""

    def __init__(self):
        self.frames: dict[int, _Frame] = {}
        self.slot = -2  # 40 ms of lookahead before the first output frame.
        self.ssrc: int | None = None
        self.anchor_ts = 0
        self.anchor_slot = 0
        self.late = 0
        self.reanchors = 0
        self._accepted = False  # Any packet in the window since the last settle().
        self._rejected: _Frame | None = None  # Newest one outside it.
        self._rejected_ticks = 0

    def put(self, packet: _Frame) -> bool:
        switched = packet.ssrc != self.ssrc
        if switched:
            self.frames.clear()
            self.ssrc = packet.ssrc
            self.anchor_ts = packet.rtp_ts
            self.anchor_slot = self.slot + 2
        # Signed distance from the current playout cursor, not an unsigned
        # comparison of absolute RTP timestamps.
        expected = self.anchor_ts + (self.slot - self.anchor_slot) * _RTP_STEP
        delta = ((packet.rtp_ts - expected + 0x80000000) & _MASK) - 0x80000000
        if 0 <= delta <= (PREROLL_FRAMES + 64) * _RTP_STEP:
            self.frames.setdefault(self.slot + round(delta / _RTP_STEP), packet)
            self._accepted = True
            return switched
        if delta < 0:
            self.late += 1
        newest = self._rejected
        if newest is None or (packet.rtp_ts - newest.rtp_ts) & _MASK < 0x80000000:
            self._rejected = packet
        return switched

    def settle(self) -> bool:
        """Judge one tick's packets, before take(). Return True on a re-anchor.

        A lasting delay, clock drift or RTP jump puts every later packet outside
        the window, which would mute the speaker for the rest of the call. Count
        ticks, not packets: one stale burst must not move a working anchor.
        Ticks without packets (DTX) say nothing either way.
        """
        accepted, newest = self._accepted, self._rejected
        self._accepted, self._rejected = False, None
        if accepted:
            self._rejected_ticks = 0
        elif newest is not None:
            self._rejected_ticks += 1
            if self._rejected_ticks >= _REANCHOR_TICKS:
                self._rejected_ticks = 0
                self.reanchors += 1
                self.ssrc = None
                self.put(newest)
                self._accepted = False
                return True
        return False

    def skip(self, skipped: int) -> None:
        self.slot += skipped
        self.frames = {i: frame for i, frame in self.frames.items() if i >= self.slot}

    def take(self) -> _Frame | None:
        packet = self.frames.pop(self.slot, None)
        self.slot += 1
        return packet


class _Stream:
    """Detached atomically on close. DSP mutates this only on the pump thread."""

    def __init__(
        self, identity: CaptureIdentity, queue: OwnerQueue, *, muted: bool = False
    ):
        self.identity = identity
        self.queue = queue
        self.muted = muted
        self.jitter = _Jitter()
        self.processor = RealtimeAudioProcessor()
        self.vad = webrtcvad.Vad(Config.VAD_AGGRESSIVENESS)
        self.vad_buffer = bytearray()
        self.speaking = False
        self.half = b""
        self.half_at = 0.0
        self.speech_windows = 0
        self.finishing: int | None = None  # Ticks since the speaker let go.


class OwnerStreamPump(threading.Thread):
    """One clock per reader. Activate before start or while the thread is idle.

    Consume chunks.get() and vad_events.get() on the loop. Recheck the
    identity before sending anything obtained before revocation. During
    OPENING leave chunks queued as bounded pre-roll until wire permission.
    """

    def __init__(
        self,
        ingress: VoiceIngress,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        target_rate: int = 24000,
    ):
        super().__init__(name="owner-stream", daemon=True)
        loop = loop or asyncio.get_running_loop()
        self.ingress = ingress
        self._target = AudioFormat(target_rate, 1)
        self._silence = bytes(bytes_for_ms(target_rate, 1, 20))
        self._vad_silence = bytes(bytes_for_ms(16000, 1, 20))
        self.chunks = CoalescedAsyncQueue[OwnerChunk | UtteranceEnd](
            loop, max(1, PREROLL_FRAMES // 2)
        )
        self.vad_events = CoalescedAsyncQueue[OwnerVadChanged](loop, 32)
        self._lock = ingress.registry.publication_lock
        self._shutdown = threading.Event()
        self._stream: _Stream | None = None
        self._next_seq = 0
        self.skipped_slots = 0
        with self._lock:
            ingress.on_close(self.close)
            ingress.registry.subscribe(self._revoke)

    def activate(
        self, identity: CaptureIdentity, *, after_seq: int | None = None
    ) -> None:
        with self._lock:
            if self._shutdown.is_set():
                raise RuntimeError("Pump closed")
            if self._stream is not None:
                self.gate_close_sync()
            queue = self.ingress.open_owner(identity, after_seq=after_seq)
            self._stream = _Stream(identity, queue)
            self._next_seq = identity.seq

    def _revoke(self, grant: ConsentGrant) -> None:
        if self._stream is not None and self._stream.queue.grant is grant:
            self.gate_close_sync()

    def gate_close_sync(self) -> None:
        """Permanently detach this capture, including all in-flight DSP."""
        stats: tuple[int, int, int, int, int] | None = None
        with self._lock:
            if self._stream is not None:
                stats = (
                    self._stream.identity.user_id,
                    self._stream.jitter.late,
                    self._stream.jitter.reanchors,
                    self.skipped_slots,
                    self.chunks.dropped,
                )
                self.ingress.close_owner(self._stream.queue)
                self._stream = None
            self.chunks.clear()
            self.vad_events.clear()
        if stats is not None:
            logger.debug(
                "OwnerStreamPump gate closed user=%s late=%d reanchors=%d skipped_slots=%d dropped_chunks=%d.",
                *stats,
            )

    def finish_sync(self) -> None:
        """Capture nothing that arrives from now on, then send what is left and an end.

        A withdrawal still wins: closing the gate drops the end as well.
        """
        with self._lock:
            stream = self._stream
            if stream is None or stream.finishing is not None:
                return
            stream.finishing = 0
            with self.ingress.routing_lock:
                stream.queue.ended_at = time.monotonic()

    def set_muted_sync(self, muted: bool) -> None:
        with self._lock:
            old = self._stream
            if old is None or old.muted == muted:
                return
            # Swapping streams fences in-flight DSP, FIR history and half
            # chunks. Do not let a jitter-buffered muted packet in on resume.
            self.ingress.close_owner(old.queue)
            identity = replace(old.identity, captured_at=time.monotonic())
            queue = self.ingress.open_owner(identity, muted=muted)
            self._stream = _Stream(identity, queue, muted=muted)
            self._stream.jitter.slot = 0
            if old.half:
                # Preserve the 40 ms cadence without retaining any audio.
                self._stream.half = self._silence
                self._stream.half_at = old.half_at
            if muted:
                self.chunks.clear()
                self.vad_events.clear()
                if old.speaking:
                    self.vad_events.push(
                        OwnerVadChanged(identity, False, time.monotonic())
                    )

    def close(self) -> None:
        with self._lock:
            if self._shutdown.is_set():
                return
            self._shutdown.set()
            self.gate_close_sync()
            self.ingress.registry.unsubscribe(self._revoke)
            self.ingress.remove_close_callback(self.close)
            self.chunks.close()
            self.vad_events.close()

    def run(self) -> None:
        deadline = time.perf_counter()
        while not self._shutdown.wait(max(0.0, deadline - time.perf_counter())):
            skipped = max(0, int((time.perf_counter() - deadline) / _PERIOD))
            deadline += (skipped + 1) * _PERIOD
            self.skipped_slots += skipped
            self._tick(skipped)

    def _tick(self, skipped: int = 0) -> None:
        with self._lock:
            stream = self._stream
            if stream is None:
                return
            queue = stream.queue
            with self.ingress.routing_lock:
                packets = queue.prefix + tuple(queue.pending)
                queue.prefix = ()
                queue.pending.clear()

        jitter = stream.jitter
        if skipped:
            # Advance before anchoring a newly arrived SSRC. Otherwise its
            # first timestamp would be permanently behind the playout cursor.
            jitter.skip(skipped)
            stream.processor.clear_all_states()
        if not stream.muted:
            for packet in packets:
                if jitter.put(packet):
                    stream.processor.clear_all_states()
        if jitter.settle():
            stream.processor.clear_all_states()
        packet = jitter.take()
        if jitter.slot <= 0:
            return

        pcm, vad_pcm = self._convert(stream, packet)
        stream.vad_buffer.extend(vad_pcm)
        vad_size = bytes_for_ms(16000, 1, 30)
        speaking = stream.speaking
        if len(stream.vad_buffer) >= vad_size:
            speaking = stream.vad.is_speech(bytes(stream.vad_buffer[:vad_size]), 16000)
            stream.speech_windows += speaking
            del stream.vad_buffer[:vad_size]

        now = time.monotonic()
        at = packet.arrival_at if packet is not None else now
        with self._lock:
            if self._stream is not stream:
                return
            if speaking != stream.speaking:
                stream.speaking = speaking
                identity = replace(stream.identity, seq=self._next_seq, captured_at=at)
                self.vad_events.push(OwnerVadChanged(identity, speaking, now))
            if stream.half:
                self._push_chunk(stream, stream.half + pcm)
                stream.half = b""
            else:
                stream.half = pcm
                stream.half_at = at
            if stream.finishing is not None:
                self._finish_locked(stream)

    def _push_chunk(self, stream: _Stream, pcm: bytes) -> None:
        identity = replace(
            stream.identity, seq=self._next_seq, captured_at=stream.half_at
        )
        self.chunks.push(OwnerChunk(identity, pcm))
        self._next_seq += 1

    def _finish_locked(self, stream: _Stream) -> None:
        assert stream.finishing is not None
        stream.finishing += 1
        if stream.finishing < _FINISH_MIN_TICKS or (
            stream.jitter.frames and stream.finishing < _FINISH_MAX_TICKS
        ):
            return
        if stream.half:
            self._push_chunk(stream, stream.half + self._silence)
        speech = stream.speech_windows >= _MIN_SPEECH_WINDOWS
        self.chunks.push(UtteranceEnd(stream.identity, speech))
        self.ingress.close_owner(stream.queue)
        self._stream = None

    def _convert(self, stream: _Stream, packet: _Frame | None) -> tuple[bytes, bytes]:
        if packet is None:
            # Missing slots must be digital zero, including the first after
            # speech. No FIR tail may spill into a DTX or privacy gap.
            stream.processor.clear_all_states()
            return self._silence, self._vad_silence
        source = OPENAI_FORMAT if isinstance(packet, PrerollFrame) else DISCORD_FORMAT
        convert = stream.processor.convert_sync
        pcm = convert(packet.pcm, source, self._target, "owner")
        vad_pcm = convert(packet.pcm, source, VAD_FORMAT, "vad")
        if isinstance(packet, PrerollFrame) and packet.filter_seed:
            # One Discord frame exceeds both FIR lengths. Prime the next
            # raw conversion without emitting the same samples twice.
            convert(packet.filter_seed, DISCORD_FORMAT, self._target, "owner")
            convert(packet.filter_seed, DISCORD_FORMAT, VAD_FORMAT, "vad")
        return pcm, vad_pcm
