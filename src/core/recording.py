"""Recording state types shared by the bot state machine and the legacy Turn sink."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal, Protocol


class RecordingMethod(Enum):
    """Enumeration of methods for starting a recording."""

    PushToTalk = auto()
    WakeWord = auto()


class BotStateEnum(Enum):
    """
    Enumeration of possible operational states for the Discord bot.

    Each state represents a distinct mode of operation, influencing
    how the bot responds to commands and events.
    """

    IDLE = "idle"
    STANDBY = "standby"
    RECORDING = "recording"
    LIVE_OPENING = "live_opening"
    LIVE_ACTIVE = "live_active"
    LIVE_CLOSING = "live_closing"
    CONNECTION_ERROR = "connection_error"


@dataclass(frozen=True)
class RecordingSnapshot:
    state: BotStateEnum
    session_id: int
    authority_user_id: int | Literal["anyone"] = "anyone"
    authority_user_name: str = "anyone"
    recording_method: RecordingMethod | None = None


class RecordingStateView(Protocol):
    """Read-only view the audio thread uses; `BotState` satisfies it."""

    @property
    def snapshot(self) -> RecordingSnapshot: ...

    @property
    def current_session_id(self) -> int: ...

    def get_consent_token(self, user_id: int) -> int | None: ...

    def is_consent_token_valid(self, user_id: int, token: int | None) -> bool: ...
