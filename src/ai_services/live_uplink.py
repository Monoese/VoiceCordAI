"""Shared, privacy-gated PCM transport from an owner pump to one Live writer."""

import asyncio
import math
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from src.audio.contracts import CallChunk
from src.audio.mixing import VoiceMixer


class GatedPcmUplink:
    """Bounded PCM queue with a synchronous consent fence.

    The pump may push only after startup and activation, until close or settlement.
    Quarantine and settlement permanently prevent activation. The sole writer
    runs on the bound loop and consumes the opening burst before steady traffic.
    """

    STEADY_MAX = 64
    CHUNK_MS = 40
    MIN_BURST_CHUNKS = 250
    DRAIN_TIMEOUT_S = 10.0

    def __init__(
        self, loop: asyncio.AbstractEventLoop | None, *, preroll_max_ms: int
    ) -> None:
        self._loop = loop
        self._lock = threading.Lock()
        self._ready = asyncio.Event()
        self._queue: deque[bytes | CallChunk] = deque()
        self._mixer = VoiceMixer()
        self._burst = max(
            math.ceil(max(0, preroll_max_ms) / self.CHUNK_MS), self.MIN_BURST_CHUNKS
        )
        self._open = False
        self._started = False
        self._settling = False
        self._quarantined = False
        self._finished = False  # No more audio; the end is still to be sent.
        self._end_sent = False
        self._on_stall: Callable[[], object] | None = None
        self._drain: asyncio.TimerHandle | None = None

    def hold_question(self, on_stall: Callable[[], object]) -> None:
        """Before activation: keep the burst allowance for a whole press."""
        self._on_stall = on_stall

    def _expired(self) -> None:
        with self._lock:
            if not self._open or self._settling or self._end_sent:
                return
            self._open = False
            self._queue.clear()
        assert self._on_stall is not None
        self._on_stall()

    @property
    def lock(self) -> threading.Lock:
        """Protect provider handle transfers and the final gate check before a send."""
        return self._lock

    @property
    def is_open(self) -> bool:
        """Snapshot. Hold lock when coupling this check to provider state."""
        return self._open

    @property
    def quarantined(self) -> bool:
        with self._lock:
            return self._quarantined

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind a session constructed outside the event loop before activation."""
        self._loop = loop

    def mark_started(self) -> None:
        with self._lock:
            self._started = True

    def mark_settling(self) -> None:
        with self._lock:
            self._settling = True
        self.call_on_loop(self._ready.set)

    def activate(self) -> bool:
        with self._lock:
            if self._open or self._quarantined or self._settling:
                return False
            self._open = True
            return True

    def push(self, pcm: bytes | CallChunk) -> bool:
        with self._lock:
            if (
                not self._open
                or not self._started
                or self._settling
                or self._finished
                or len(self._queue) >= self.STEADY_MAX + self._burst
            ):
                return False
            wake = not self._queue
            self._queue.append(pcm)
        if wake:
            self.call_on_loop(self._ready.set)
        return True

    def drop_voice_sync(self, token: int) -> None:
        """Take one voice out of everything that was not sent yet.

        Call it on the loop: there, a chunk the writer took is sent already. Another
        thread could still see the one chunk go out that is being encoded.
        """
        with self._lock:
            self._queue = deque(
                item.without(token) if isinstance(item, CallChunk) else item
                for item in self._queue
            )

    def finish(self) -> bool:
        """End the utterance after the queued audio. Later pushes are refused."""
        with self._lock:
            if not self._open or self._settling or self._finished:
                return False
            self._finished = True
            if self._on_stall is not None:
                self._drain = asyncio.get_running_loop().call_later(
                    self.DRAIN_TIMEOUT_S, self._expired
                )
        self.call_on_loop(self._ready.set)
        return True

    def close_sync(
        self, *, quarantine: bool, under_lock: Callable[[], None] | None = None
    ) -> None:
        """Fence both directions and detach any provider output before returning."""
        with self._lock:
            self._open = False
            self._quarantined |= quarantine
            if self._drain is not None:
                self.call_on_loop(self._drain.cancel)
            self._queue.clear()
            if under_lock is not None:
                under_lock()
        self.call_on_loop(self._ready.set)

    async def next_chunk(self) -> bytes | None:
        """Return None when fenced, and b"" once after the last chunk of `finish()`.

        Only the writer coroutine touches Event.clear. It must send what it gets
        without an await in between, or a voice could be withdrawn unnoticed.
        """
        while True:
            with self._lock:
                if not self._open or self._settling:
                    return None
                # The writer may resume before the overdue timer runs.
                if (
                    self._drain is not None
                    and asyncio.get_running_loop().time() >= self._drain.when()
                ):
                    return None
                if self._queue:
                    pcm = self._queue.popleft()
                    if self._on_stall is None and len(self._queue) <= self.STEADY_MAX:
                        self._burst = 0
                    if isinstance(pcm, CallChunk):
                        # As late as possible: a voice can still leave the queue.
                        voices = [voice for _, voice in pcm.voices]
                        return self._mixer.mix(voices, pcm.size)
                    return pcm
                if self._on_stall is None:
                    self._burst = 0
                if self._finished and not self._end_sent:
                    self._end_sent = True
                    if self._drain is not None:
                        self._drain.cancel()
                        self._drain = None
                    return b""
                # Clear under the same lock as the producer's empty-to-nonempty
                # transition so a concurrent push or close cannot lose a wakeup.
                self._ready.clear()
            await self._ready.wait()

    def call_on_loop(self, callback: Callable[..., Any], *args: Any) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if current is loop:
            callback(*args)
            return
        try:
            loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:
            if not loop.is_closed():
                raise
