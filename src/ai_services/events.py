"""Shared Live window data models, capabilities, and epoch-tagged control events.

Frozen in Phase 3a so Phase 3b (`providers/openai_live`) and Phase 3c
(`conversation_memory`, `live_window`, `guild_session` integration) can be
developed in parallel with zero interface churn.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, NamedTuple, Optional, Tuple, Union


CloseReason = Literal[
    "idle",
    "user_hangup",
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
]


class ProviderCapabilities(NamedTuple):
    """Compact capability descriptor consumed by session policies and coordinator."""

    modes: frozenset[Literal["turn", "live_window"]]
    input_format: Tuple[int, int]
    output_format: Tuple[int, int]
    billing: Literal["per_session_second", "per_token"]
    turn_boundaries: bool
    interruption_signal: Literal["server_event", "none"]
    output_pacing: Literal["server_paced", "burst"]
    continuity: Literal["fork", "resumption", "none"]
    continuity_locks_config: bool
    abort_semantics: Literal["clear_ack", "quarantine", "close"]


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


@dataclass(frozen=True, slots=True)
class ContinuityMessage:
    """One text-only historical message passed via `SessionConfigParam.input`."""

    role: Literal["developer", "user", "assistant"]
    text: str


@dataclass(frozen=True, slots=True)
class ContinuityPlan:
    """Frozen plan deciding how a new Live window restores prior context."""

    mode: Literal["fresh", "fork", "input"]
    fork_session_id: Optional[str] = None
    initial_input: Tuple[ContinuityMessage, ...] = ()
    store: bool = False
    config_fingerprint: str = ""


@dataclass(frozen=True, slots=True)
class WindowCloseResult:
    """Authoritative settlement outcome returned when a Live window closes."""

    session_id: Optional[str]
    local_reason: CloseReason
    server_reason: Optional[str]
    finalized: bool
    stored: bool
    quarantined: bool
    usage_seconds: Optional[float]
    error: Optional[str] = None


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
            self._loop: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._cancelled = False
        self.reason: Optional[CloseReason] = None
        self.quarantine: bool = False

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self, reason: CloseReason = "open_cancelled", *, quarantine: bool = False) -> None:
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
    expires_at_mono: Optional[float]
    stored: bool
    model: str


@dataclass(frozen=True, slots=True)
class TranscriptDeltaEvent:
    window_epoch: int
    socket_epoch: int
    role: Literal["user", "assistant"]
    delta: str
    start_ms: Optional[int]
    end_ms: Optional[int]


@dataclass(frozen=True, slots=True)
class DelegationStartedEvent:
    window_epoch: int
    socket_epoch: int
    delegation_id: str
    response_id: Optional[str]
    target: str
    offset_ms: Optional[int]


@dataclass(frozen=True, slots=True)
class DelegationFinishedEvent:
    window_epoch: int
    socket_epoch: int
    delegation_id: Optional[str]
    response_id: Optional[str]
    status: str
    summary_text: Optional[str] = None


@dataclass(frozen=True, slots=True)
class ToolCallRequestedEvent:
    window_epoch: int
    socket_epoch: int
    delegation_id: Optional[str]
    response_id: Optional[str]
    call_id: str
    name: str
    arguments_json: str


@dataclass(frozen=True, slots=True)
class UsageUpdatedEvent:
    window_epoch: int
    socket_epoch: int
    seconds: float


@dataclass(frozen=True, slots=True)
class WindowClosedEvent:
    window_epoch: int
    socket_epoch: int
    result: WindowCloseResult


@dataclass(frozen=True, slots=True)
class WindowHealthEvent:
    window_epoch: int
    socket_epoch: int
    kind: Literal["output_overrun", "eof_without_closed", "error", "unknown_event"]
    detail: str = ""


ControlEvent = Union[
    WindowStartedEvent,
    TranscriptDeltaEvent,
    DelegationStartedEvent,
    DelegationFinishedEvent,
    ToolCallRequestedEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowHealthEvent,
]

ControlEventSink = Callable[[ControlEvent], None]
