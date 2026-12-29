"""Immutable, vendor-independent work envelopes. Never log user content."""

from dataclasses import dataclass, field
from typing import Literal

from src.exceptions import ConfigurationError

type DelegationMode = Literal["cloud", "local"]
DELEGATION_MODES: tuple[DelegationMode, ...] = ("cloud", "local")


def parse_delegation_mode(value: str) -> DelegationMode:
    for mode in DELEGATION_MODES:
        if value.strip().lower() == mode:
            return mode
    raise ConfigurationError("DELEGATION_MODE must be cloud or local.")


# TaskResult.detail: did the request reach the runner? Actions are never repeated
# automatically, and only a task that did not start may be offered for a retry.
MEMORY_LOST = "memory_lost"
NOT_STARTED = "not_started"
OUTCOME_UNKNOWN = "outcome_unknown"

# One line about a result goes into history and to a voice model. OpenAI takes 500
# tokens at a time, and one Chinese character is three bytes and about one token.
RESULT_LINE_BYTES = 1200
RESULT_CHARS = 200_000


@dataclass(frozen=True, slots=True)
class TaskResult:
    job_id: str
    card_md: str = field(repr=False)
    detail: str = field(default="", repr=False)
    truncated: bool = False
