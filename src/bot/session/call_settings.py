"""Shared call lifecycle and budgets."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.config.config import Config


class LiveWindowState(Enum):
    """Lifecycle of one guild's call."""

    STANDBY = "standby"
    OPENING = "opening"
    ACTIVE = "active"
    CLOSING = "closing"


@dataclass(frozen=True, slots=True)
class LiveWindowSettings:
    """Timing and budget knobs. `from_config` reads the ``LIVE_*`` settings."""

    idle_timeout_s: float = 30.0
    button_idle_s: float = 900.0  # In a shared call that was joined by button.
    no_reply_s: float = 60
    button_no_reply_s: float = 1800
    delegation_max_wait_s: float = 120.0
    preroll_max_ms: int = 10000
    expiry_margin_s: float = 15.0
    open_timeout_s: float = 30.0
    close_timeout_s: float = 20.0
    min_speech_s: float = 0.2  # A shorter sound may be a click or a key.

    @classmethod
    def from_config(cls) -> LiveWindowSettings:
        return cls(
            idle_timeout_s=Config.LIVE_WINDOW_IDLE_SECONDS,
            button_idle_s=Config.LIVE_BUTTON_IDLE_SECONDS,
            no_reply_s=Config.LIVE_NO_REPLY_SECONDS,
            button_no_reply_s=Config.LIVE_BUTTON_NO_REPLY_SECONDS,
            delegation_max_wait_s=Config.LIVE_DELEGATION_MAX_WAIT_S,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
        )
