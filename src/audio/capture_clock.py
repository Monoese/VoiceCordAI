"""The 20 ms clock of a voice reader, and what it does to one speaker's packets.

No provider or playback dependencies.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import NamedTuple

import webrtcvad

from src.audio.contracts import CaptureIdentity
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
from src.config.config import Config, bytes_for_ms
from src.core.consent import ConsentGrant
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

type _Frame = IngressPacket | PrerollFrame
_PERIOD = 0.020
_RTP_STEP = 960
_MASK = 0xFFFFFFFF
_REANCHOR_TICKS = 5
_LOOKAHEAD = 2  # Slots, 40 ms.
_VAD_SILENCE = bytes(bytes_for_ms(16000, 1, 20))
_VAD_SIZE = bytes_for_ms(16000, 1, 30)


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

    def replace_all(self, change: Callable[[T], T]) -> None:
        with self._lock:
            self._items = deque(map(change, self._items), self._items.maxlen)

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


class _Jitter:
    """Index by unwrapped playout slot. One slot per tick, even during DTX."""

    def __init__(self):
        self.frames: dict[int, _Frame] = {}
        self.slot = -_LOOKAHEAD  # Fill up before the first output frame.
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
            self.anchor_slot = self.slot + _LOOKAHEAD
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
        if self.frames and (ahead := min(self.frames) - self.slot) > _LOOKAHEAD:
            # Nobody spoke in between. Someone who joined with words said earlier
            # catches up here, instead of staying behind the others for good.
            self.slot += ahead - _LOOKAHEAD
        packet = self.frames.pop(self.slot, None)
        self.slot += 1
        return packet


class LaneFrame(NamedTuple):
    """20 ms of one speaker."""

    pcm: bytes
    at: float  # When it arrived.
    speaking: bool
    silent: bool  # Nothing arrived for this slot, so it is digital zero.


class SpeakerLane:
    """One speaker on the clock. Only the clock thread calls `decode`."""

    def __init__(self, identity: CaptureIdentity, queue: OwnerQueue, target_rate: int):
        self.identity = identity
        self.queue = queue
        self.jitter = _Jitter()
        self.speech_windows = 0
        self._target = AudioFormat(target_rate, 1)
        self._silence = bytes(bytes_for_ms(target_rate, 1, 20))
        self.processor = RealtimeAudioProcessor()
        self.vad = webrtcvad.Vad(Config.VAD_AGGRESSIVENESS)
        self.vad_buffer = bytearray()
        self._heard = False

    def take_packets(self) -> tuple[_Frame, ...]:
        """The caller holds the routing lock."""
        packets = self.queue.prefix + tuple(self.queue.pending)
        self.queue.prefix = ()
        self.queue.pending.clear()
        return packets

    def decode(self, packets: tuple[_Frame, ...], skipped: int) -> LaneFrame | None:
        """The next slot, or None during the first 40 ms of lookahead."""
        jitter = self.jitter
        if skipped:
            # Advance before anchoring a newly arrived SSRC. Otherwise its
            # first timestamp would be permanently behind the playout cursor.
            jitter.skip(skipped)
            self.processor.clear_all_states()
        for packet in packets:
            if jitter.put(packet):
                self.processor.clear_all_states()
        if jitter.settle():
            self.processor.clear_all_states()
        packet = jitter.take()
        if jitter.slot <= 0:
            return None
        pcm, vad_pcm = self._convert(packet)
        self.vad_buffer.extend(vad_pcm)
        if len(self.vad_buffer) >= _VAD_SIZE:
            self._heard = self.vad.is_speech(bytes(self.vad_buffer[:_VAD_SIZE]), 16000)
            self.speech_windows += self._heard
            del self.vad_buffer[:_VAD_SIZE]
        at = packet.arrival_at if packet is not None else time.monotonic()
        return LaneFrame(pcm, at, self._heard, packet is None)

    def _convert(self, packet: _Frame | None) -> tuple[bytes, bytes]:
        if packet is None:
            # Missing slots must be digital zero, including the first after
            # speech. No FIR tail may spill into a DTX or privacy gap.
            self.processor.clear_all_states()
            return self._silence, _VAD_SILENCE
        source = OPENAI_FORMAT if isinstance(packet, PrerollFrame) else DISCORD_FORMAT
        convert = self.processor.convert_sync
        pcm = convert(packet.pcm, source, self._target, "owner")
        vad_pcm = convert(packet.pcm, source, VAD_FORMAT, "vad")
        if isinstance(packet, PrerollFrame) and packet.filter_seed:
            # One Discord frame exceeds both FIR lengths. Prime the next
            # raw conversion without emitting the same samples twice.
            convert(packet.filter_seed, DISCORD_FORMAT, self._target, "owner")
            convert(packet.filter_seed, DISCORD_FORMAT, VAD_FORMAT, "vad")
        return pcm, vad_pcm


class CaptureClock(threading.Thread):
    """One 20 ms clock per reader. Ends with it, and hears every revocation."""

    def __init__(self, ingress: VoiceIngress, name: str):
        super().__init__(name=name, daemon=True)
        self.ingress = ingress
        self._lock = ingress.registry.publication_lock
        self._shutdown = threading.Event()
        self.skipped_slots = 0

    def _attach(self) -> None:
        """Last in the constructor: callbacks may come from now on."""
        with self._lock:
            self.ingress.on_close(self.close)
            self.ingress.registry.subscribe(self._revoke)

    def _revoke(self, grant: ConsentGrant) -> None:
        raise NotImplementedError

    def _gate_all_sync(self) -> None:
        raise NotImplementedError

    def _tick(self, skipped: int = 0) -> None:
        raise NotImplementedError

    def close(self) -> None:
        with self._lock:
            if self._shutdown.is_set():
                return
            self._shutdown.set()
            self._gate_all_sync()
            self.ingress.registry.unsubscribe(self._revoke)
            self.ingress.remove_close_callback(self.close)

    def run(self) -> None:
        try:
            self._run()
        except Exception as exc:
            log_unexpected(logger, "%s failed", self.name, exc=exc)
        finally:
            self.close()  # Whoever waits for audio learns that none will come.

    def _run(self) -> None:
        deadline = time.perf_counter()
        while not self._shutdown.wait(max(0.0, deadline - time.perf_counter())):
            skipped = max(0, int((time.perf_counter() - deadline) / _PERIOD))
            deadline += (skipped + 1) * _PERIOD
            self.skipped_slots += skipped
            self._tick(skipped)
