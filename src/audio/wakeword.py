"""Per-reader wake scanning. Only the worker touches model and FIR state."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import numpy as np
from openwakeword.model import Model

from src.audio.ingress import IngressPacket, PrerollFrame, ScanQueue, VoiceIngress
from src.audio.processing import (
    DISCORD_FORMAT,
    OPENAI_FORMAT,
    WAKE_WORD_FORMAT,
    RealtimeAudioProcessor,
)
from src.audio.wakeword_model import (
    build_wake_word_model_kwargs,
    reset_wake_word_model,
    snapshot_wake_word_model,
)
from src.config.config import Config
from src.core.consent import ConsentGrant, ConsentRegistry
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


@dataclass(slots=True)
class _Detector:
    queue: ScanQueue
    model: Model | None = None
    window: bytearray = field(default_factory=bytearray)
    last_serial: int = 0
    ssrc: int | None = None
    callback_pending: bool = False

    @property
    def grant(self) -> ConsentGrant:
        return self.queue.grant


class WakeWordPool:
    """One worker per guild reader. Register once per persistent grant.

    add_user reserves a slot. Loading, prediction, failure and model retirement
    all run on the worker. The synchronous loop callback must validate channel,
    reader, age and grant again under the session's action lock.
    """

    # Old and replacement readers can briefly coexist for the same guild.
    # They share the guild's registry, but never a detector or scan queue.
    _budget_lock = threading.Lock()
    _slots: WeakKeyDictionary[ConsentRegistry, int] = WeakKeyDictionary()

    def __init__(
        self,
        ingress: VoiceIngress,
        on_detected: Callable[[int, int, int, float, int], None],
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        on_detector_failed: Callable[[int, int], None] | None = None,
    ):
        self.ingress = ingress
        self._loop = loop or asyncio.get_running_loop()
        self._on_detected = on_detected
        self._on_detector_failed = on_detector_failed
        self._processor = RealtimeAudioProcessor()
        self._lock = ingress.registry.publication_lock
        self._users: dict[int, _Detector] = {}
        self._retired: list[_Detector] = []
        self._closed = False
        self._thread = threading.Thread(target=self._run, name="wake-word", daemon=True)
        with self._lock:
            ingress.on_close(self.close)
            ingress.registry.subscribe(self._revoke)
        self._thread.start()

    def add_user(self, user_id: int, grant_token: int) -> bool:
        with self._lock:
            grant = self.ingress.registry.snapshot.grants.get(user_id)
            if self._closed or grant is None or grant.token != grant_token:
                return False
            if user_id in self._users:
                return True
            with self._budget_lock:
                registry = self.ingress.registry
                count = self._slots.get(registry, 0)
                if count >= Config.MAX_WAKE_WORD_DETECTORS_PER_GUILD:
                    return False
                self._users[user_id] = _Detector(self.ingress.add_scan(grant))
                self._slots[registry] = count + 1
            self.ingress.scan_ready.set()
            return True

    def has_user(self, user_id: int) -> bool:
        with self._lock:
            return user_id in self._users

    def detector_count(self) -> int:
        with self._lock:
            return len(self._users)

    def _revoke(self, grant: ConsentGrant) -> None:
        detector = self._users.get(grant.user_id)
        if detector and detector.grant is grant:
            self.remove_user(grant.user_id)

    def remove_user(self, user_id: int) -> None:
        with self._lock:
            detector = self._users.pop(user_id, None)
            if detector is not None:
                self.ingress.remove_scan(detector.queue)
                with self._budget_lock:
                    self._slots[self.ingress.registry] -= 1
                self._retired.append(detector)
                self.ingress.scan_ready.set()

    def preroll(
        self, user_id: int, grant_token: int, *, after_seq: int
    ) -> tuple[PrerollFrame, ...]:
        """Read committed history only. Use open_owner for an atomic live splice."""
        with self._lock:
            detector = self._users.get(user_id)
            if detector is None or detector.grant.token != grant_token:
                return ()
            return detector.queue.history(after_seq)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.ingress.registry.unsubscribe(self._revoke)
            self.ingress.remove_close_callback(self.close)
            for uid in tuple(self._users):
                self.remove_user(uid)
            self.ingress.scan_ready.set()

    def join(self, timeout: float | None = None) -> None:
        """Call off the event loop, after close or reader cleanup."""
        self._thread.join(timeout)

    def _reset(self, detector: _Detector) -> None:
        detector.window.clear()
        self._processor.reset_state(f"wake-{detector.grant.token}")
        self._processor.reset_state(f"ring-{detector.grant.token}")
        if detector.model is not None:
            reset_wake_word_model(detector.model)

    def _run(self) -> None:
        # Clear before inspecting all queues. Any later push sets the event
        # again, even when it races the final empty check.
        ready = self.ingress.scan_ready
        while True:
            ready.wait()
            ready.clear()
            with self._lock:
                retired, self._retired = self._retired, []
                users = tuple(self._users.values())
                closed = self._closed
            for detector in retired:
                try:
                    self._reset(detector)
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Failed to reset retired wake detector",
                        exc=exc,
                        level=logging.ERROR,
                    )
                detector.model = None
            if closed:
                return
            for detector in users:  # One frame each for fairness.
                try:
                    self._step(detector)
                except Exception as exc:
                    log_unexpected(logger, "Disabling failed wake detector", exc=exc)
                    with self._lock:
                        if not self._current(detector):
                            continue
                        grant = detector.grant
                        self.remove_user(grant.user_id)
                    if (
                        self._on_detector_failed is not None
                        and not self._loop.is_closed()
                    ):
                        try:
                            self._loop.call_soon_threadsafe(
                                self._on_detector_failed, grant.user_id, grant.token
                            )
                        except RuntimeError:
                            # Shutdown can close the loop after is_closed().
                            return

    def _current(self, detector: _Detector) -> bool:
        return self._users.get(detector.grant.user_id) is detector

    def _step(self, detector: _Detector) -> None:
        with self._lock:
            if not self._current(detector):
                return
        if detector.model is None:
            detector.model = Model(
                **build_wake_word_model_kwargs(str(Config.WAKE_WORD_MODEL_PATH))
            )
            snapshot_wake_word_model(detector.model)

        queue = detector.queue
        with self.ingress.routing_lock:
            if not queue.pending:
                return
            serial, packet = queue.pending[0]
        if serial != detector.last_serial + 1 or detector.ssrc not in (
            None,
            packet.ssrc,
        ):
            self._reset(detector)
            with self._lock, self.ingress.routing_lock:
                queue.preroll.clear()
                queue.last_pcm = b""
        detector.ssrc = packet.ssrc
        detector.last_serial = serial
        frame, hit = self._process(detector, packet, serial)
        with self._lock:
            if not self._current(detector):
                return
            with self.ingress.routing_lock:
                # Overload may have evicted this exact head during prediction.
                # A serial discontinuity resets all features before reuse.
                if not queue.pending or queue.pending[0][0] != serial:
                    detector.last_serial = -1
                    self.ingress.scan_ready.set()
                    return
                queue.pending.popleft()
                queue.preroll.append(frame)
                queue.last_pcm = packet.pcm
                if queue.pending:
                    self.ingress.scan_ready.set()
            if hit and not detector.callback_pending and not self._loop.is_closed():
                detector.callback_pending = True
                self._loop.call_soon_threadsafe(
                    self._deliver,
                    detector,
                    packet.arrival_at,
                    time.monotonic(),
                    serial,
                )

    def _deliver(
        self, detector: _Detector, arrival_at: float, detected_at: float, serial: int
    ) -> None:
        with self._lock:
            if not self._current(detector):
                return
            detector.callback_pending = False
            if serial <= detector.queue.invalid_through:
                return
            grant = detector.grant
        logger.info(
            "Wake word detected for user=%s serial=%d lag_ms=%d.",
            grant.user_id,
            serial,
            (time.monotonic() - arrival_at) * 1000,  # Since its last packet arrived.
        )
        self._on_detected(
            grant.user_id, grant.token, grant.disclosure_epoch, detected_at, serial
        )

    def _process(
        self,
        detector: _Detector,
        packet: IngressPacket,
        serial: int,
    ) -> tuple[PrerollFrame, bool]:
        token = detector.grant.token
        pcm = self._processor.convert_sync(
            packet.pcm, DISCORD_FORMAT, OPENAI_FORMAT, f"ring-{token}"
        )
        frame = PrerollFrame(serial, packet.ssrc, packet.rtp_ts, packet.arrival_at, pcm)
        detector.window.extend(
            self._processor.convert_sync(
                packet.pcm,
                DISCORD_FORMAT,
                WAKE_WORD_FORMAT,
                f"wake-{token}",
            )
        )
        if len(detector.window) < Config.WAKE_WORD_CHUNK_SIZE:
            return frame, False
        samples = np.frombuffer(bytes(detector.window), dtype="<i2")
        detector.window.clear()
        assert detector.model is not None  # Loaded by _step on this worker.
        prediction = detector.model.predict(samples)
        assert isinstance(prediction, dict)  # timing=False returns predictions only.
        hit = (
            prediction.get(Config.WAKE_WORD_MODEL_PATH.stem, 0)
            > Config.WAKE_WORD_THRESHOLD
        )
        if hit:
            self._reset(detector)
        return frame, hit
