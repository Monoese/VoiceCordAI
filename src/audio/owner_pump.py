"""Clocked single-owner PCM and local VAD. No provider or playback dependencies."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace

from src.audio.capture_clock import CaptureClock, CoalescedAsyncQueue, SpeakerLane
from src.audio.contracts import CaptureIdentity, OwnerVadChanged, UtteranceEnd
from src.audio.ingress import PREROLL_FRAMES, VoiceIngress
from src.config.config import bytes_for_ms
from src.core.consent import ConsentGrant
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OwnerChunk:
    """One 40 ms append. identity.seq numbers chunks, independently of RTP."""

    identity: CaptureIdentity
    pcm: bytes


# After a release, packets that arrived in time may still be in the decoder's queue.
_FINISH_MIN_TICKS = 3
_FINISH_MAX_TICKS = 50  # One second: enough to drain a full 32-frame burst.
_MIN_SPEECH_WINDOWS = 3  # 90 ms; one 30 ms hit is often just noise.


class _Stream(SpeakerLane):
    """Detached atomically on close. DSP mutates this only on the pump thread."""

    speaking = False  # As last reported.
    half = b""
    half_at = 0.0
    decoded = 0
    finishing: int | None = None  # Ticks since the speaker let go.


class OwnerStreamPump(CaptureClock):
    """The one speaker of a push-to-talk or wake-word window.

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
        super().__init__(ingress, "owner-stream")
        loop = loop or asyncio.get_running_loop()
        self.target_rate = target_rate
        self._silence = bytes(bytes_for_ms(target_rate, 1, 20))
        self.chunks = CoalescedAsyncQueue[OwnerChunk | UtteranceEnd](
            loop, max(1, PREROLL_FRAMES // 2)
        )
        self.vad_events = CoalescedAsyncQueue[OwnerVadChanged](loop, 32)
        self._stream: _Stream | None = None
        self._next_seq = 0
        self._attach()

    def activate(
        self, identity: CaptureIdentity, *, after_seq: int | None = None
    ) -> None:
        with self._lock:
            if self._shutdown.is_set():
                raise RuntimeError("Pump closed")
            if self._stream is not None:
                self.gate_close_sync()
            queue = self.ingress.open_owner(identity, after_seq=after_seq)
            self._stream = _Stream(identity, queue, self.target_rate)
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

    def _gate_all_sync(self) -> None:
        self.gate_close_sync()
        self.chunks.close()
        self.vad_events.close()

    def _tick(self, skipped: int = 0) -> None:
        with self._lock:
            stream = self._stream
            if stream is None:
                return
            with self.ingress.routing_lock:
                packets = stream.take_packets()
        frame = stream.decode(packets, skipped)
        if frame is None:
            return
        now = time.monotonic()
        with self._lock:
            if self._stream is not stream:
                return
            stream.decoded += not frame.silent
            if frame.speaking != stream.speaking:
                stream.speaking = frame.speaking
                identity = replace(
                    stream.identity, seq=self._next_seq, captured_at=frame.at
                )
                self.vad_events.push(OwnerVadChanged(identity, frame.speaking, now))
            if stream.half:
                self._push_chunk(stream, stream.half + frame.pcm)
                stream.half = b""
            else:
                stream.half = frame.pcm
                stream.half_at = frame.at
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
        # Freeze the count under the routing lock, including late decoder writes.
        self.ingress.close_owner(stream.queue)
        complete = stream.decoded == stream.queue.received
        end = replace(stream.identity, seq=self._next_seq)
        self.chunks.push(UtteranceEnd(end, speech, complete))
        self._stream = None
