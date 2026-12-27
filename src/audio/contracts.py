"""Audio types shared by capture, playback and the AI providers. No dependencies."""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Literal, Protocol, runtime_checkable


class OutputProfile(Enum):
    """Playback buffering and interruption profile."""

    TURN = "turn"
    LIVE = "live"


@dataclass(frozen=True)
class PlaybackStreamHandle:
    """Identifies one playback stream allocation.

    `token` is monotonically unique per allocation, so a handle from a
    superseded stream is rejected even if a later stream reuses `stream_id`.
    """

    stream_id: str
    token: int
    response_format: tuple[int, int]
    profile: OutputProfile = OutputProfile.TURN


@dataclass(frozen=True)
class OutputStateSnapshot:
    """Read-only monotonic snapshot of the output controller state."""

    state: Literal["idle", "priming", "playing", "draining"]
    active_handle: PlaybackStreamHandle | None
    queued_ms: float
    last_delta_at: float | None
    underrun_frames: int
    # Live only: False while the stream carries silence. None means unknown.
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
    consent_source: Literal["wake_word", "ptt", "call"]
    grant_token: int
    captured_at: float
    seq: int
    voice_epoch: int | None = None  # Checked on manual capture bindings.


@dataclass(frozen=True, slots=True)
class UtteranceEnd:
    """Follows the last audio chunk of a speaker who let go of push-to-talk."""

    identity: CaptureIdentity
    speech: bool  # Whether the local VAD heard any.
    complete: bool  # No local loss before chunking. identity.seq counts emitted chunks.


@dataclass(frozen=True, slots=True)
class CallChunk:
    """40 ms of a shared call. Every voice stays apart until it is sent.

    Each voice comes with the token of the permit it was captured under. People who
    were silent are left out, so a chunk may hold no voice at all.
    """

    voices: tuple[tuple[int, bytes], ...]
    size: int  # Bytes of one voice, and of the mix.
    speaking: frozenset[int] = frozenset()  # Tokens, by the local VAD.

    def without(self, token: int) -> CallChunk:
        kept = tuple(voice for voice in self.voices if voice[0] != token)
        return replace(self, voices=kept, speaking=self.speaking - {token})


@dataclass(frozen=True)
class OwnerVadChanged:
    """Monotonic VAD transition for the active window owner."""

    identity: CaptureIdentity
    speaking: bool
    observed_at: float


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
        *,
        profile: OutputProfile = OutputProfile.TURN,
    ) -> PlaybackStreamHandle: ...

    def enqueue(self, handle: PlaybackStreamHandle, pcm: bytes) -> None: ...

    def end_stream(self, handle: PlaybackStreamHandle) -> None: ...

    def flush(self, handle: PlaybackStreamHandle | None = None) -> int | None: ...

    def silence(self) -> None: ...

    def get_played_ms(self, stream_id: str) -> int | None: ...

    def stream_overflowed(self, stream_id: str) -> bool: ...

    def overlay_cue(self, cue_name: str) -> bool: ...

    def reset_owner_vad(self) -> None: ...

    def is_playing_cue(self) -> bool: ...

    def prewarm_cue(self, cue_name: str) -> None: ...

    def on_owner_vad(self, event: OwnerVadChanged) -> None: ...

    def snapshot(self) -> OutputStateSnapshot: ...

    def start(self) -> None: ...

    def stop(self) -> Awaitable[None]: ...
