"""Immutable, vendor-independent work envelopes. Never log user content."""

from dataclasses import dataclass, field
from typing import Literal

from src.exceptions import ConfigurationError

type DelegationMode = Literal["cloud", "local"]
DELEGATION_MODES: tuple[DelegationMode, ...] = ("cloud", "local")
type TaskStatus = Literal["completed", "failed", "timed_out", "cancelled"]
type CancelCause = Literal["user_cancel", "session_ended", "timeout", "runner_lost"]


def parse_delegation_mode(value: str) -> DelegationMode:
    for mode in DELEGATION_MODES:
        if value.strip().lower() == mode:
            return mode
    raise ConfigurationError("DELEGATION_MODE must be cloud or local.")


# TaskResult.detail: did the request reach the runner? Actions are never repeated
# automatically, and only a task that did not start may be offered for a retry.
NOT_STARTED = "not_started"
OUTCOME_UNKNOWN = "outcome_unknown"


@dataclass(frozen=True, slots=True)
class TaskResult:
    job_id: str
    status: TaskStatus
    card_md: str = field(repr=False)
    detail: str = field(default="", repr=False)
