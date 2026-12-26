"""Shared Live window data models, capabilities, and epoch-tagged control events."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, NamedTuple


CloseReason = Literal[
    "idle",
    "user_hangup",
    "cleared",
    "member_left",
    "ptt_released",
    "consent_revoked",
    "voice_lost",
    "channel_moved",
    "disconnect",
    "handoff",
    "window_cap",
    "expired",
    "error",
    "content",
    "open_cancelled",
    "answered",
    "incomplete",
    "no_speech",
    "no_answer",
]


class ProviderCapabilities(NamedTuple):
    """Compact capability descriptor consumed by session policies and coordinator."""

    input_format: tuple[int, int]
    output_format: tuple[int, int]
    turn_boundaries: bool
    # Who stops an answer that somebody talks over: the vendor says when, we have to
    # notice it, or the model gives way by itself and must not be cut off.
    interruption_signal: Literal["server_event", "none", "model"]
    continuity: Literal["fork", "none"]  # Of a copy the vendor stored.
    # Push-to-talk ends the utterance and the reply follows; see ManualTurnSession.
    # Without them the model holds one call that everybody shares.
    manual_turns: bool = False
    # How long the model can wait for a task before it makes up a result.
    tool_wait_s: float | None = None


@dataclass(frozen=True, slots=True)
class WindowOwner:
    """Immutable owner identity frozen when a Live window attempt starts."""

    guild_id: int
    user_id: int
    user_name: str
    consent_source: Literal["wake_word", "ptt"]
    grant_token: int
    disclosure_epoch: int
    disclosure_version: str

    @property
    def manual(self) -> bool:
        """Push-to-talk: the speaker decides when the question ends."""
        return self.consent_source == "ptt"

    @property
    def subject(self) -> int:
        """Whose use of the vendor this is."""
        return self.user_id


@dataclass(frozen=True, slots=True)
class SharedCall:
    """A call that several people share. Nobody owns it."""

    guild_id: int
    channel_id: int
    manual: Literal[False] = False

    @property
    def subject(self) -> int:
        return self.channel_id


type Caller = WindowOwner | SharedCall


@dataclass(frozen=True, slots=True)
class ContinuityMessage:
    """One text-only historical message passed via `SessionConfigParam.input`."""

    role: Literal["developer", "user", "assistant"]
    text: str


@dataclass(frozen=True, slots=True)
class ContinuityPlan:
    """Frozen plan deciding how a new Live window restores prior context."""

    mode: Literal["fresh", "fork", "input"]
    fork_session_id: str | None = None
    initial_input: tuple[ContinuityMessage, ...] = ()
    store: bool = False
    config_fingerprint: str = ""


@dataclass(frozen=True, slots=True)
class WindowCloseResult:
    """Authoritative settlement outcome returned when a Live window closes."""

    session_id: str | None
    local_reason: CloseReason
    server_reason: str | None
    finalized: bool
    stored: bool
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
    stored: bool
    model: str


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
    background: bool = False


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


@dataclass(frozen=True, slots=True)
class UsageUpdatedEvent:
    window_epoch: int
    socket_epoch: int
    seconds: float


@dataclass(frozen=True, slots=True)
class ReplyFinishedEvent:
    """The answer to a manual turn is complete and was played.

    Sent exactly once per `end_utterance()`, also for an empty, failed or
    incomplete answer, unless the window closes first. An answer that called a
    tool is complete only after the reply to the tool's output.
    """

    window_epoch: int
    socket_epoch: int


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
    | DelegationFinishedEvent
    | ToolBatchRequestedEvent
    | UsageUpdatedEvent
    | ReplyFinishedEvent
    | WindowClosingEvent
    | WindowClosedEvent
    | WindowHealthEvent
)

ControlEventSink = Callable[[ControlEvent], None]
