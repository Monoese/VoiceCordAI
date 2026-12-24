"""Immutable, vendor-independent work envelopes. Never log user content."""

from dataclasses import dataclass, field
from typing import Literal

from src.core.consent import Source
from src.exceptions import ConfigurationError

type DelegationMode = Literal["cloud", "local"]
DELEGATION_MODES: tuple[DelegationMode, ...] = ("cloud", "local")
type Urgency = Literal["silent", "when_idle", "interrupt"]
type TaskStatus = Literal[
    "completed", "failed", "timed_out", "cancelled", "denied", "busy"
]
type TaskAction = Literal["start", "steer", "follow_up"]
type TaskProgress = Literal["started", "working", "checking", "revising", "queued"]
type CancelCause = Literal[
    "user_cancel",
    "card_button",
    "consent_revoked",
    "member_left",
    "access_lost",
    "disclosure_changed",
    "control_lost",
    "voice_lost",
    "session_ended",
    "timeout",
    "runner_lost",
]


def parse_delegation_mode(value: str) -> DelegationMode:
    for mode in DELEGATION_MODES:
        if value.strip().lower() == mode:
            return mode
    raise ConfigurationError("DELEGATION_MODE must be cloud or local.")


@dataclass(frozen=True, slots=True)
class Principal:
    guild_id: int
    user_id: int
    voice_channel_id: int
    consent_source: Source
    grant_token: int
    disclosure_epoch: int
    disclosure_version: str
    role_ids: frozenset[int]


@dataclass(frozen=True, slots=True)
class TranscriptLine:
    role: Literal["user", "assistant"]
    text: str = field(repr=False)
    start_ms: int


@dataclass(frozen=True, slots=True)
class TaskOrigin:
    provider_epoch: int
    voice_epoch: int
    window_epoch: int
    socket_epoch: int


@dataclass(frozen=True, slots=True)
class TaskRequest:
    job_id: str
    principal: Principal
    provider_epoch: int
    voice_epoch: int
    window_epoch: int
    socket_epoch: int
    request_id: str
    text: str = field(repr=False)
    context: tuple[TranscriptLine, ...] = field(default=(), repr=False)
    action: TaskAction = "start"
    urgency: Urgency = "when_idle"


@dataclass(frozen=True, slots=True)
class TaskUpdate:
    job_id: str
    progress: TaskProgress
    completed_tools: int = 0
    urgency: Urgency = "silent"


# TaskResult.detail: did the request reach the runner? Actions are never repeated
# automatically, and only a task that did not start may be offered for a retry.
NOT_STARTED = "not_started"
OUTCOME_UNKNOWN = "outcome_unknown"


@dataclass(frozen=True, slots=True)
class TaskResult:
    job_id: str
    status: TaskStatus
    spoken: str | None = field(repr=False)
    card_md: str = field(repr=False)
    elapsed_s: float
    urgency: Urgency = "when_idle"
    detail: str = field(default="", repr=False)
