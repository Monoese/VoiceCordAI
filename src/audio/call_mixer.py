"""Everybody in a shared call on one clock. Their voices stay apart in every chunk."""

from __future__ import annotations

import asyncio

from src.audio.capture_clock import (
    CaptureClock,
    CoalescedAsyncQueue,
    LaneFrame,
    SpeakerLane,
)
from src.audio.contracts import CallChunk, CaptureIdentity
from src.audio.ingress import VoiceIngress
from src.audio.output import AUDIBLE_PEAK, pcm_peak
from src.config.config import bytes_for_ms
from src.core.consent import ConsentGrant

_QUEUED_CHUNKS = 64  # 2.5 s: the loop normally takes each one at once.


class CallMixer(CaptureClock):
    """Emits one `CallChunk` every 40 ms while running, also when nobody speaks.

    Whoever leaves is also taken out of the chunks still queued here. A chunk
    already taken from the queue has to be checked again before it is passed on.
    """

    def __init__(
        self,
        ingress: VoiceIngress,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        target_rate: int = 24000,
    ):
        super().__init__(ingress, "call-mixer")
        self.target_rate = target_rate
        self._silence = bytes(bytes_for_ms(target_rate, 1, 20))
        self.chunks = CoalescedAsyncQueue[CallChunk](
            loop or asyncio.get_running_loop(), _QUEUED_CHUNKS
        )
        self._lanes: dict[int, SpeakerLane] = {}
        self._running = False
        self._half: dict[SpeakerLane, LaneFrame] | None = None  # The first 20 ms.
        self._attach()

    def add(self, identity: CaptureIdentity, *, after_seq: int | None = None) -> None:
        """Hear this person from now on, and from `after_seq` if they used the wake word.

        Repeating it changes nothing. A lane ends with its permit, so one that is
        still there belongs to the current permit, and any other identity is stale.
        """
        if identity.consent_source != "call":
            raise ValueError("Not a permit for a call")
        with self._lock:
            if self._shutdown.is_set():
                raise RuntimeError("Mixer closed")
            if (lane := self._lanes.get(identity.user_id)) is not None:
                if lane.identity.grant_token != identity.grant_token:
                    raise ValueError("Stale capture identity")
                return
            queue = self.ingress.open_owner(identity, after_seq=after_seq)
            self._lanes[identity.user_id] = SpeakerLane(
                identity, queue, self.target_rate
            )

    def remove_sync(self, user_id: int) -> None:
        with self._lock:
            lane = self._lanes.pop(user_id, None)
            if lane is not None:
                self.ingress.close_owner(lane.queue)
                token = lane.identity.grant_token
                self.chunks.replace_all(lambda chunk: chunk.without(token))

    def forget_sync(self, *, target_rate: int | None = None) -> None:
        """Everybody stays, but nothing said until now comes out any more.

        That includes packets still in the decoder and the frame being converted now.
        """
        with self._lock:
            if target_rate is not None:
                self.target_rate = target_rate
                self._silence = bytes(bytes_for_ms(target_rate, 1, 20))
            self.ingress.forget_wake()
            for user_id, lane in self._lanes.items():
                self.ingress.restart_owner(lane.queue)
                self._lanes[user_id] = SpeakerLane(
                    lane.identity, lane.queue, self.target_rate
                )
            self._half = None
            self.chunks.clear()

    def hears(self, user_id: int, token: int) -> bool:
        """True if this person's voice reaches the call."""
        with self._lock:
            lane = self._lanes.get(user_id)
            return (
                lane is not None
                and lane.identity.grant_token == token
                and self.is_alive()
                and not self._shutdown.is_set()
            )

    def set_running(self, running: bool) -> None:
        with self._lock:
            if running == self._running:
                return
            self._running = running
            self._half = None
            if not running:
                self.chunks.clear()

    def _revoke(self, grant: ConsentGrant) -> None:
        lane = self._lanes.get(grant.user_id)
        if lane is not None and lane.queue.grant is grant:
            self.remove_sync(grant.user_id)

    def _gate_all_sync(self) -> None:
        for user_id in tuple(self._lanes):
            self.remove_sync(user_id)
        self.set_running(False)
        self.chunks.close()

    def _tick(self, skipped: int = 0) -> None:
        with self._lock:
            lanes = tuple(self._lanes.values())
            if not lanes and not self._running:
                return
            with self.ingress.routing_lock:
                taken = [(lane, lane.take_packets()) for lane in lanes]
        frames = [(lane, lane.decode(packets, skipped)) for lane, packets in taken]
        with self._lock:
            now = {
                lane: frame
                for lane, frame in frames
                # Not while its buffer still fills, nor when it is gone meanwhile.
                if frame and self._lanes.get(lane.identity.user_id) is lane
            }
            if not self._running:
                return
            if self._half is None:
                self._half = now
                return
            first, self._half = self._half, None
            voices: list[tuple[int, bytes]] = []
            speaking: set[int] = set()
            spoken_at: list[tuple[int, float]] = []
            for lane in self._lanes.values():
                halves = first.get(lane), now.get(lane)
                token = lane.identity.grant_token
                if any(half and not half.silent for half in halves):
                    pcm = b"".join(h.pcm if h else self._silence for h in halves)
                    voices.append((token, pcm))
                if any(half and half.speaking for half in halves):
                    speaking.add(token)
                    for frame in halves:
                        if (
                            frame
                            and frame.speaking
                            and not frame.silent
                            and pcm_peak(frame.pcm) >= AUDIBLE_PEAK
                        ):
                            spoken_at.append((token, frame.at))
            self.chunks.push(
                CallChunk(
                    tuple(voices),
                    2 * len(self._silence),
                    frozenset(speaking),
                    tuple(spoken_at),
                )
            )
