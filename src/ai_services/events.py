"""Shared Live window data models, capabilities, and epoch-tagged control events."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, NamedTuple


from src.audio.contracts import PlaybackStreamHandle

CloseReason = Literal[
    "idle",
    "no_reply",
    "user_hangup",
    "cleared",
    "member_left",
    "access",
    "consent_revoked",
    "voice_lost",
    "channel_moved",
    "disconnect",
    "handoff",
    "expired",
    "error",
    "content",
    "open_cancelled",
    "answered",
    "incomplete",
    "no_answer",
]


class ProviderCapabilities(NamedTuple):
    """Compact capability descriptor consumed by session policies and coordinator."""

    input_format: tuple[int, int]
    output_format: tuple[int, int]
    announces_results: bool = False
    typed_input: bool = False
    pi_tools: bool = False


@dataclass(frozen=True, slots=True)
class SharedCall:
    """A call that several people share. Nobody owns it."""

    guild_id: int
    channel_id: int

    @property
    def subject(self) -> int:
        return self.channel_id


@dataclass(frozen=True, slots=True)
class ContinuityMessage:
    """One line of text from an earlier call."""

    role: Literal["developer", "user", "assistant"]
    text: str


type History = tuple[ContinuityMessage, ...]


@dataclass(frozen=True, slots=True)
class WindowCloseResult:
    """Authoritative settlement outcome returned when a Live window closes."""

    session_id: str | None
    local_reason: CloseReason
    server_reason: str | None
    finalized: bool
    quarantined: bool
    usage_seconds: float | None
    error: str | None = None


class AttemptCancelSignal:
    """Cooperative two-tier cancellation flag for Live window opening.

    Unlike raw `Task.cancel()`, cancelling activation while `session.start` may
    be in flight allows the bounded socket lifecycle task to wait for
    `session.started` and send `session.close` so remote billing settles cleanly.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = asyncio.Event()
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._cancelled = False
        self.reason: CloseReason | None = None
        self.quarantine: bool = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(
        self, reason: CloseReason = "open_cancelled", *, quarantine: bool = False
    ) -> None:
        with self._lock:
            self._cancelled = True
            if self.reason is None:
                self.reason = reason
            if quarantine:
                self.quarantine = True
            loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                if asyncio.get_running_loop() is loop:
                    self._event.set()
                    return
            except RuntimeError:
                pass
            try:
                loop.call_soon_threadsafe(self._event.set)
            except RuntimeError:
                pass
        else:
            try:
                self._event.set()
            except RuntimeError:
                pass

    async def wait(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            self._loop = loop
            if self._cancelled:
                self._event.set()
                return
        await self._event.wait()


@dataclass(frozen=True, slots=True)
class WindowStartedEvent:
    window_epoch: int
    socket_epoch: int
    session_id: str
    expires_at_mono: float | None
    model: str


@dataclass(frozen=True, slots=True)
class ReplyAudio:
    window_epoch: int
    socket_epoch: int
    handle: PlaybackStreamHandle
    pcm: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class TranscriptDeltaEvent:
    window_epoch: int
    socket_epoch: int
    role: Literal["user", "assistant"]
    delta: str
    start_ms: int | None
    end_ms: int | None
    event_id: str | None = None


@dataclass(frozen=True, slots=True)
class DelegationStartedEvent:
    window_epoch: int
    socket_epoch: int
    delegation_id: str
    response_id: str | None
    target: str
    offset_ms: int | None


@dataclass(frozen=True, slots=True)
class DelegationSearchEvent:
    """Only the activity, never a query or result."""

    window_epoch: int
    socket_epoch: int
    delegation_id: str
    searching: bool


@dataclass(frozen=True, slots=True)
class DelegationFinishedEvent:
    window_epoch: int
    socket_epoch: int
    delegation_id: str | None
    response_id: str | None
    status: str


@dataclass(frozen=True, slots=True)
class ToolCall:
    call_id: str
    name: str
    arguments_json: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ToolOutput:
    call_id: str
    output: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ToolBatchRequestedEvent:
    window_epoch: int
    socket_epoch: int
    batch_id: str
    delegation_id: str | None
    response_id: str | None
    calls: tuple[ToolCall, ...]
    atomic: bool = False  # No separate delegation start: snapshot at this event.


@dataclass(frozen=True, slots=True)
class UsageUpdatedEvent:
    window_epoch: int
    socket_epoch: int
    seconds: float


@dataclass(frozen=True, slots=True)
class WindowClosingEvent:
    """The session listens no more, whoever ended it. `WindowClosedEvent` follows."""

    window_epoch: int
    socket_epoch: int
    reason: CloseReason


@dataclass(frozen=True, slots=True)
class WindowClosedEvent:
    window_epoch: int
    socket_epoch: int
    result: WindowCloseResult


@dataclass(frozen=True, slots=True)
class WindowHealthEvent:
    window_epoch: int
    socket_epoch: int
    kind: Literal["eof_without_closed", "error", "unknown_event", "open_failed"]
    detail: str = ""


ControlEvent = (
    WindowStartedEvent
    | TranscriptDeltaEvent
    | DelegationStartedEvent
    | DelegationSearchEvent
    | DelegationFinishedEvent
    | ToolBatchRequestedEvent
    | ReplyAudio
    | UsageUpdatedEvent
    | WindowClosingEvent
    | WindowClosedEvent
    | WindowHealthEvent
)

ControlEventSink = Callable[[ControlEvent], None]
