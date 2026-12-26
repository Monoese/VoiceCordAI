"""Per-reader PCM routing. The router never runs DSP or waits for a consumer."""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

from discord.ext import voice_recv

from src.audio.contracts import CaptureIdentity
from src.audio.dave_adapter import PacketArrivals
from src.core.consent import ConsentGrant, ConsentRegistry
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import attempt_all

logger = get_logger(__name__)

PREROLL_FRAMES = min(3000, Config.LIVE_PREROLL_MAX_MS) // 20


@dataclass(frozen=True, slots=True)
class IngressPacket:
    user_id: int
    ssrc: int
    rtp_ts: int
    seq: int
    arrival_at: float
    reader_epoch: int
    pcm: bytes


@dataclass(frozen=True, slots=True)
class PrerollFrame:
    """One converted 24 kHz mono frame. serial is independent of RTP wrap."""

    serial: int
    ssrc: int
    rtp_ts: int
    arrival_at: float
    pcm: bytes
    filter_seed: bytes = b""


class ScanQueue:
    """Only the wake worker consumes pending. Keep its head until DSP commits."""

    def __init__(self, grant: ConsentGrant, capacity: int):
        self.grant = grant
        self.started_at = grant.granted_at  # Nothing that arrived earlier counts.
        self.last_at = grant.granted_at  # Arrival of the newest packet it took.
        self.pending: deque[tuple[int, IngressPacket]] = deque(maxlen=capacity)
        self.preroll: deque[PrerollFrame] = deque(maxlen=PREROLL_FRAMES)
        self.serial = 0
        self.invalid_through = 0
        self.last_pcm = b""
        self.dropped = 0

    def invalidate(self) -> None:
        """Forget all so far, including packets that still wait in the decoder."""
        self.started_at = time.monotonic()
        self.pending.clear()
        self.preroll.clear()
        self.last_pcm = b""
        self.serial += 1  # Force a feature reset before the next frame.
        self.invalid_through = self.serial

    def history(self, after_seq: int) -> tuple[PrerollFrame, ...]:
        cutoff = time.monotonic() - PREROLL_FRAMES * 0.020
        return tuple(
            frame
            for frame in self.preroll
            if frame.serial > after_seq and frame.arrival_at >= cutoff
        )


@dataclass(slots=True)
class OwnerQueue:
    grant: ConsentGrant
    started_at: float
    pending: deque[IngressPacket]
    prefix: tuple[PrerollFrame | IngressPacket, ...]
    dropped: int = 0  # Evicted from this queue or still waiting at close.
    ended_at: float = math.inf  # The speaker let go; send nothing newer.


class VoiceIngress(voice_recv.AudioSink):
    """Use a fresh sink per reader. Lock order is publication, then routing.

    The routing lock only protects queue operations and the exact cut between
    wake history and live input. write never acquires the publication lock.
    """

    _epochs = itertools.count(1)

    def __init__(
        self,
        registry: ConsentRegistry,
        reader_epoch: int | None = None,
        *,
        owner_capacity: int = 32,
        scan_capacity: int = 24,
    ):
        super().__init__()
        self.registry = registry
        self.reader_epoch = next(self._epochs) if reader_epoch is None else reader_epoch
        self.arrivals = PacketArrivals(
            self.reader_epoch, authorized_since=self._authorized_since
        )
        self._owner_capacity = owner_capacity
        self._scan_capacity = scan_capacity
        self.routing_lock = threading.Lock()
        self.scan_ready = threading.Event()
        self._scans: dict[int, ScanQueue] = {}
        self._owners: dict[int, OwnerQueue] = {}
        self._on_close: set[Callable[[], None]] = set()
        self.closed = False
        self._wake_since: float | None = 0.0  # None while suspended.
        if min(owner_capacity, scan_capacity) <= 0:
            raise ValueError("Queue capacities must be positive")
        registry.subscribe(self._revoke)

    def _authorized_since(self, user_id: int) -> float | None:
        snap = self.registry.snapshot
        grants = (m.get(user_id) for m in (snap.grants, snap.permits, snap.calls))
        since = max((g.granted_at for g in grants if g is not None), default=None)
        if since is None:
            return None
        # What was suspended or forgotten must not live on in the Opus decoder.
        scan = self._scans.get(user_id)
        forgotten = scan.started_at if scan is not None else 0.0
        return max(since, self._wake_since or 0.0, forgotten)

    def wants_opus(self) -> bool:
        return False

    def suspend_wake(self) -> None:
        """Forget wake audio and accept none until resume_wake."""
        with self.registry.publication_lock, self.routing_lock:
            self._wake_since = None
            for scan in self._scans.values():
                scan.invalidate()

    def forget_wake(self, user_id: int | None = None) -> None:
        """Go on listening, but only for what arrives from now on."""
        with self.registry.publication_lock, self.routing_lock:
            if user_id is not None:
                if scan := self._scans.get(user_id):
                    scan.invalidate()
                return
            if self._wake_since is not None:
                self._wake_since = time.monotonic()
            for scan in self._scans.values():
                scan.invalidate()

    def resume_wake(self) -> None:
        """Scan again. Packets that arrived before now stay rejected."""
        with self.registry.publication_lock, self.routing_lock:
            self._wake_since = time.monotonic()

    def on_close(self, callback: Callable[[], None]) -> None:
        with self.registry.publication_lock:
            if self.closed:
                raise RuntimeError("Reader is closed")
            self._on_close.add(callback)

    def remove_close_callback(self, callback: Callable[[], None]) -> None:
        with self.registry.publication_lock:
            self._on_close.discard(callback)

    def _revoke(self, grant: ConsentGrant) -> None:
        with self.routing_lock:
            scan = self._scans.get(grant.user_id)
            if scan and scan.grant is grant:
                self._drop_scan(scan)
            elif scan and grant.source == "call":
                scan.invalidate()  # A word said before they left calls nobody back.
            owner = self._owners.get(grant.user_id)
            if owner and owner.grant is grant:
                self._drop_owner(owner)

    def add_scan(self, grant: ConsentGrant) -> ScanQueue:
        with self.routing_lock:
            if (
                self.closed
                or self.registry.snapshot.grants.get(grant.user_id) is not grant
            ):
                raise ValueError("Inactive wake grant")
            if grant.user_id in self._scans:
                raise ValueError("Scan queue already has a consumer")
            queue = ScanQueue(grant, self._scan_capacity)
            self._scans[grant.user_id] = queue
            return queue

    def _drop_scan(self, queue: ScanQueue) -> None:
        if self._scans.get(queue.grant.user_id) is queue:
            del self._scans[queue.grant.user_id]
        queue.invalidate()

    def remove_scan(self, queue: ScanQueue) -> None:
        with self.routing_lock:
            self._drop_scan(queue)

    def open_owner(
        self,
        identity: CaptureIdentity,
        *,
        after_seq: int | None = None,
    ) -> OwnerQueue:
        """after_seq opts into wake audio strictly after the detection window.

        Only what the grant covers: one issued at the wake word reaches back to it.

        Snapshot the in-flight raw tail along with committed pre-roll. The
        worker remains the sole scan consumer. Subsequent packets go directly
        to the owner queue even while inference is blocked.
        """
        with self.routing_lock:
            grant = self.registry.snapshot.get(
                identity.user_id, identity.consent_source
            )
            if (
                self.closed
                or identity.reader_epoch != self.reader_epoch
                or grant is None
                or grant.token != identity.grant_token
                or grant.disclosure_epoch != identity.disclosure_epoch
            ):
                raise ValueError("Stale capture identity")
            if identity.user_id in self._owners:
                raise RuntimeError("Owner already active")
            prefix: tuple[PrerollFrame | IngressPacket, ...] = ()
            started_at = identity.captured_at
            if after_seq is not None:
                ear = self.registry.snapshot.grants.get(identity.user_id)
                scan = self._scans.get(identity.user_id)
                if (
                    scan is None
                    or scan.grant is not ear
                    or grant.source == "ptt"
                    or not scan.invalid_through < after_seq <= scan.serial
                ):
                    raise ValueError("Invalid wake boundary")
                history = list(scan.history(after_seq))
                if history:
                    # Preserve the FIR history across the converted/raw seam
                    # without storing stereo input for the entire ring.
                    history[-1] = replace(history[-1], filter_seed=scan.last_pcm)
                cutoff = time.monotonic() - PREROLL_FRAMES * 0.020
                tail = [
                    packet
                    for serial, packet in scan.pending
                    if serial > after_seq and packet.arrival_at >= cutoff
                ]
                if PREROLL_FRAMES:
                    prefix = tuple(
                        frame
                        for frame in (history + tail)[-PREROLL_FRAMES:]
                        if frame.arrival_at >= grant.granted_at
                    )
                # Go on right after the scan: more may still be in the decoder.
                started_at = min(started_at, scan.last_at)
            owner = OwnerQueue(
                grant,
                max(started_at, grant.granted_at),
                deque(maxlen=self._owner_capacity),
                prefix,
            )
            self._owners[identity.user_id] = owner
            return owner

    def _drop_owner(self, owner: OwnerQueue) -> None:
        owner.dropped += len(owner.pending)
        owner.pending.clear()
        owner.prefix = ()
        if self._owners.get(owner.grant.user_id) is owner:
            del self._owners[owner.grant.user_id]

    def restart_owner(self, queue: OwnerQueue) -> None:
        """Go on, but only with what arrives from now on."""
        with self.routing_lock:
            queue.started_at = time.monotonic()
            queue.pending.clear()
            queue.prefix = ()

    def close_owner(self, queue: OwnerQueue) -> None:
        with self.routing_lock:
            self._drop_owner(queue)

    def write(self, user, data: voice_recv.VoiceData) -> None:
        if self.closed or (packet := getattr(data, "packet", None)) is None:
            return
        arrival = self.arrivals.take(packet)
        uid = getattr(user, "id", None)
        if (
            arrival is None
            or arrival.reader_epoch != self.reader_epoch
            or uid is None
            or arrival.user_id != uid
            or len(data.pcm) != Config.DISCORD_CHUNK_SIZE
        ):
            return
        at = arrival.arrival_at
        with self.routing_lock:
            snap = self.registry.snapshot
            owner = self._owners.get(uid)
            since = self._wake_since
            scan = self._scans.get(uid) if since is not None and at >= since else None
            send_owner = (
                owner is not None
                and owner.started_at <= at <= owner.ended_at
                and snap.get(uid, owner.grant.source) is owner.grant
            )
            send_scan = (
                scan is not None
                and at >= scan.started_at
                and snap.grants.get(uid) is scan.grant
            )
            if not (send_owner or send_scan):
                return
            frame = IngressPacket(
                uid,
                packet.ssrc,
                packet.timestamp,
                packet.sequence,
                at,
                self.reader_epoch,
                bytes(data.pcm),
            )
            if send_owner and owner is not None:
                owner.dropped += len(owner.pending) == owner.pending.maxlen
                owner.pending.append(frame)
            if send_scan and scan is not None:
                scan.serial += 1
                scan.last_at = max(scan.last_at, at)
                if len(scan.pending) == scan.pending.maxlen:
                    scan.dropped += 1
                scan.pending.append((scan.serial, frame))
                self.scan_ready.set()

    def cleanup(self) -> None:
        if not hasattr(self, "registry"):
            return
        with self.registry.publication_lock:
            if self.closed:
                return
            with self.routing_lock:
                self.closed = True
                for owner in tuple(self._owners.values()):
                    self._drop_owner(owner)
                for queue in tuple(self._scans.values()):
                    self._drop_scan(queue)
            self.arrivals.close()
            self.registry.unsubscribe(self._revoke)
            attempt_all(
                logger, "A voice reader callback failed", steps=tuple(self._on_close)
            )
            self._on_close.clear()
            self.scan_ready.set()
