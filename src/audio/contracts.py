"""Audio types shared by capture, playback and the AI providers. No dependencies."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass, replace
from typing import Literal, Protocol, runtime_checkable


@dataclass(frozen=True)
class PlaybackStreamHandle:
    """Identifies one playback stream allocation.

    `token` is monotonically unique per allocation, so a handle from a
    superseded stream is rejected even if a later stream reuses `stream_id`.
    """

    stream_id: str
    token: int
    response_format: tuple[int, int]


@dataclass(frozen=True)
class OutputStateSnapshot:
    """Read-only monotonic snapshot of the output controller state."""

    state: Literal["idle", "priming", "playing", "draining"]
    active_handle: PlaybackStreamHandle | None
    queued_ms: float
    last_delta_at: float | None
    underrun_frames: int
    # False while the stream carries silence. None before the first stream.
    audible: bool | None = None

    @property
    def speech_state(self) -> str:
        """`state`, except that playing silence counts as idle."""
        return "idle" if self.audible is False else self.state


@dataclass(frozen=True)
class CaptureIdentity:
    """Immutable identity stamped on captured audio and VAD events."""

    reader_epoch: int
    user_id: int
    consent_source: Literal["wake_word", "call"]
    grant_token: int
    captured_at: float
    seq: int


@dataclass(frozen=True, slots=True)
class CallChunk:
    """40 ms of a shared call. Every voice stays apart until it is sent.

    Each voice comes with the token of the permit it was captured under. People who
    were silent are left out, so a chunk may hold no voice at all.
    """

    voices: tuple[tuple[int, bytes], ...]
    size: int  # Bytes of one voice, and of the mix.
    speaking: frozenset[int] = frozenset()  # Tokens, by the local VAD.

    # Each real 20 ms packet with both audible PCM and VAD, in playout order.
    spoken_at: tuple[tuple[int, float], ...] = ()

    def without(self, token: int) -> CallChunk:
        kept = tuple(voice for voice in self.voices if voice[0] != token)
        return replace(
            self,
            voices=kept,
            speaking=self.speaking - {token},
            spoken_at=tuple(p for p in self.spoken_at if p[0] != token),
        )


@dataclass(slots=True)
class PlaybackStats:
    max_queued_ms: float = 0
    dropped_ms: float = 0
    skipped_silence_ms: float = 0


@runtime_checkable
class OutputPort(Protocol):
    """Synchronous non-blocking audio output port injected into AI providers.

    Providers call `begin`, `enqueue`, `end_stream`, and `flush` synchronously
    inside the same coroutine step where suppression/epoch checks run, avoiding
    any `await` gap between checking suppression and queueing PCM.
    """

    def begin(
        self,
        stream_id: str,
        response_format: tuple[int, int],
    ) -> PlaybackStreamHandle: ...

    def enqueue(self, handle: PlaybackStreamHandle, pcm: bytes) -> None: ...

    def end_stream(self, handle: PlaybackStreamHandle) -> None: ...

    def flush(self, handle: PlaybackStreamHandle | None = None) -> None: ...

    def silence(self) -> None: ...

    def overlay_cue(self, cue_name: str) -> bool: ...

    def take_playback_stats(self) -> PlaybackStats: ...

    def is_playing_cue(self) -> bool: ...

    def prewarm_cue(self, cue_name: str) -> None: ...

    def snapshot(self) -> OutputStateSnapshot: ...

    def start(self) -> None: ...

    def stop(self) -> Awaitable[None]: ...
