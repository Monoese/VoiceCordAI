"""Shared audio contracts frozen ahead of Phase 1b (PCM output) and Phase 2 (ingress).

Keeping these types in a zero-dependency module decouples:
- AI provider adapters from concrete playback backends (FFmpeg vs in-process PCM),
- Ingress pumps/wake-word workers from OutputController and provider SDKs,
- Phase 1b and Phase 2 parallel development lanes.
"""

from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
from enum import Enum
from typing import Literal, Protocol, TypeIs, runtime_checkable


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

    guild_session_id: int
    voice_epoch: int
    reader_epoch: int
    user_id: int
    consent_source: Literal["wake_word", "ptt"]
    grant_token: int
    disclosure_epoch: int
    captured_at: float
    seq: int


@dataclass(frozen=True, slots=True)
class UtteranceEnd:
    """Follows the last audio chunk of a speaker who let go of push-to-talk."""

    identity: CaptureIdentity
    speech: bool  # Whether the local VAD heard any.


@dataclass(frozen=True)
class OwnerVadChanged:
    """Monotonic VAD transition for the active window/turn owner."""

    identity: CaptureIdentity
    speaking: bool
    observed_at: float


@dataclass(frozen=True)
class PlaybackIdentity:
    """Immutable ownership epochs for provider-emitted playback streams."""

    provider_epoch: int
    window_epoch: int
    socket_epoch: int
    stream_token: int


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

    def get_played_ms(self, stream_id: str) -> int | None: ...

    def stream_overflowed(self, stream_id: str) -> bool: ...

    def overlay_cue(self, cue_name: str) -> bool: ...

    def reset_owner_vad(self) -> None: ...

    def is_playing_cue(self) -> bool: ...

    def prewarm_cue(self, cue_name: str = "start_recording") -> None: ...

    def play_cue(self, cue_name: str) -> Awaitable[None]: ...

    def on_owner_vad(self, event: OwnerVadChanged) -> None: ...

    def snapshot(self) -> OutputStateSnapshot: ...

    def start(self) -> None: ...

    def stop(self) -> Awaitable[None]: ...


class LegacyPlayback(Protocol):
    """Async Turn playback API used by adapters without a synchronous output port."""

    async def start_new_audio_stream(
        self, stream_id: str, response_format: tuple[int, int]
    ) -> PlaybackStreamHandle | None: ...

    async def add_audio_chunk(
        self, audio_chunk: bytes, *, handle: PlaybackStreamHandle | None = None
    ) -> None: ...

    async def end_audio_stream(
        self, stream_id_override: str, *, handle: PlaybackStreamHandle | None = None
    ) -> None: ...


@runtime_checkable
class SupportsStreamClear(Protocol):
    async def clear_stream_playback(
        self, stream_id: str, *, handle: PlaybackStreamHandle | None = None
    ) -> int | None: ...


@runtime_checkable
class SupportsStreamTiming(Protocol):
    def get_stream_played_ms(self, stream_id: str) -> int | None: ...


@runtime_checkable
class SupportsPlayedMs(Protocol):
    def get_played_ms(self, stream_id: str) -> int | None: ...


type TurnOutput = OutputPort | LegacyPlayback


def is_sync_output_port(port: TurnOutput) -> TypeIs[OutputPort]:
    # Dynamically generated attributes alone do not guarantee synchronous playback.
    return isinstance(port, OutputPort) and callable(getattr(type(port), "begin", None))
