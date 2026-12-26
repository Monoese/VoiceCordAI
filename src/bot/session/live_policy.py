"""Decisions for one guild's on-demand Live window, as a pure state machine.

`LiveWindowPolicy` performs no I/O and never reads a clock: every method takes
``now``. It decides every transition and returns explicit action directives
(`OpenWindowAction`, `CloseWindowAction`, `BusyNotice`,
`DelegationExpiredAction`), which `LiveWindowRuntime` executes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal, NamedTuple

from src.ai_services.events import (
    CloseReason,
    ControlEvent,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    ReplyFinishedEvent,
    ToolBatchRequestedEvent,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowCloseResult,
    WindowOwner,
    WindowStartedEvent,
)
from src.audio.contracts import CaptureIdentity
from src.config.config import Config
from src.core.consent import SpeakerSource


class LiveWindowState(Enum):
    """Lifecycle of one guild's Live window slot."""

    STANDBY = "standby"
    OPENING = "opening"
    ACTIVE = "active"
    CLOSING = "closing"


_OPEN_STATES = frozenset({LiveWindowState.OPENING, LiveWindowState.ACTIVE})
_SPEECH_PAUSE_S = 2.0
PTT_SILENCE_S = 30


@dataclass(frozen=True, slots=True)
class LiveWindowSettings:
    """Timing and budget knobs. `from_config` reads the ``LIVE_*`` settings."""

    idle_timeout_s: float = 30.0
    button_idle_s: float = 900.0  # In a shared call that was joined by button.
    delegation_max_wait_s: float = 120.0
    preroll_max_ms: int = 10000
    expiry_margin_s: float = 15.0
    open_timeout_s: float = 30.0
    close_timeout_s: float = 20.0
    context_ttl_s: float = 1800.0
    answer_timeout_s: float = 30.0
    min_speech_s: float = 0.2  # A shorter sound may be a click or a key.

    @classmethod
    def from_config(cls) -> LiveWindowSettings:
        return cls(
            idle_timeout_s=Config.LIVE_WINDOW_IDLE_SECONDS,
            button_idle_s=Config.LIVE_BUTTON_IDLE_SECONDS,
            delegation_max_wait_s=Config.LIVE_DELEGATION_MAX_WAIT_S,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            context_ttl_s=Config.LIVE_CONTEXT_TTL_S,
        )


class OwnerSpeech(NamedTuple):
    count: int  # Clicks do not count.
    speaking: bool


type Admission = Literal[
    "opened", "handoff", "already_owner", "busy", "denied", "no_capture", "closed"
]


@dataclass(frozen=True, slots=True)
class OpenWindowAction:
    """Start a new open attempt for `owner` under `window_epoch`."""

    window_epoch: int
    owner: WindowOwner


@dataclass(frozen=True, slots=True)
class CloseWindowAction:
    """Close (or cancel opening of) `window_epoch`."""

    window_epoch: int
    reason: CloseReason
    quarantine: bool


@dataclass(frozen=True, slots=True)
class BusyNotice:
    """Tell `user_id` the slot is busy. Never steals or mixes audio."""

    user_id: int
    active_owner_user_id: int
    source: SpeakerSource = "ptt"  # What `user_id` tried.


@dataclass(frozen=True, slots=True)
class DelegationExpiredAction:
    """A delegation outlived `delegation_max_wait_s` and was force-cleared."""

    window_epoch: int
    delegation_id: str
    waited_s: float
    background: bool = False


type PolicyAction = (
    OpenWindowAction | CloseWindowAction | BusyNotice | DelegationExpiredAction
)
type Actions = tuple[PolicyAction, ...]


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    admission: Admission
    actions: Actions = ()


@dataclass(slots=True)
class _Delegation:
    started_at: float
    response_id: str | None
    background: bool = False


class LiveWindowPolicy:
    """Deterministic single-owner window state machine.

    Every transition takes the monotonic ``now`` from the caller and returns
    the actions the runtime must perform. Instances are not thread-safe. The
    runtime serializes access with its own lock.

    A push-to-talk window is one utterance and its answer: it is held while the
    speaker is talking, and closes once the answer has played. A wake word window
    is a conversation and closes when it goes quiet.
    """

    def __init__(self, settings: LiveWindowSettings | None = None) -> None:
        self.settings = settings or LiveWindowSettings()
        self.state = LiveWindowState.STANDBY
        self.window_epoch = 0
        self.owner: WindowOwner | None = None
        self._reset_speech(0.0)
        self.stale_ptt_user_id: int | None = None
        # Outcome of the most recently settled window. Kept across `_begin_open`
        # (the UI shows it only in STANDBY; the next settlement overwrites it).
        self.last_close_reason: CloseReason | None = None
        self.last_close_opened = False
        self._reset_window(0.0)

    def _reset_window(self, now: float) -> None:
        self.attempt_started_at = now
        self.activated = False  # True once this attempt reached ACTIVE.
        self.session_id: str | None = None
        self.expires_at_mono: float | None = None
        self.usage_seconds: float | None = None
        self.last_activity_at = now
        self.output_busy = False
        self.pending_delegations: dict[str, _Delegation] = {}
        self.close_reason: CloseReason | None = None
        self.close_quarantine = False
        self.reply_done = False

    # ------------------------------------------------------------- queries
    @property
    def manual(self) -> bool:
        owner = self.owner
        return owner is not None and owner.manual

    def accepts(self, window_epoch: int) -> bool:
        """True when an event tagged `window_epoch` belongs to the live attempt."""
        return (
            self.state is not LiveWindowState.STANDBY
            and window_epoch == self.window_epoch
        )

    def is_quiet(self) -> bool:
        return (
            not self.owner_speaking
            and not self.output_busy
            and not self.pending_delegations
        )

    # ----------------------------------------------------------- floor
    def _reset_speech(self, now: float) -> None:
        self.owner_speaking = False
        self.speech_started_at = self.last_spoke_at = now
        self.speech_turns = 0
        self.awaiting_since: float | None = None  # Starts when the press is sealed.
        self.waiting_for_reply = False

    def _begin_open(self, now: float) -> Actions:
        assert self.owner is not None
        self.window_epoch += 1
        self.state = LiveWindowState.OPENING
        self._reset_window(now)
        return (OpenWindowAction(self.window_epoch, self.owner),)

    def request_open(self, owner: WindowOwner, now: float) -> AdmissionDecision:
        """Take the floor now. Only the socket waits for its predecessor."""
        current = self.owner
        if current is not None:
            held = (
                self.awaiting_since is None
                if self.manual
                else self.owner_speaking or now - self.last_spoke_at < _SPEECH_PAUSE_S
            )
            if current.user_id == owner.user_id:
                if held or owner.grant_token == current.grant_token:
                    return AdmissionDecision("already_owner")
            elif held:
                return AdmissionDecision(
                    "busy",
                    (BusyNotice(owner.user_id, current.user_id, owner.consent_source),),
                )
        actions = self.request_close("handoff", now)
        self.owner = owner
        self._reset_speech(now)
        if owner.manual and self.stale_ptt_user_id == owner.user_id:
            self.stale_ptt_user_id = None
        if self.state is LiveWindowState.STANDBY:
            return AdmissionDecision("opened", self._begin_open(now))
        return AdmissionDecision("handoff", actions)

    def answers(self, user_id: int) -> bool:
        return (
            self.owner is not None
            and self.owner.user_id == user_id
            and self.awaiting_since is not None
        )

    def forgotten_mic(self, now: float) -> int | None:
        if (
            self.manual
            and self.owner is not None
            and self.awaiting_since is None
            and not self.owner_speaking
            and now - self.last_spoke_at >= PTT_SILENCE_S
        ):
            return self.owner.user_id
        return None

    def release_manual(
        self, user_id: int, now: float, *, automatic: bool = False
    ) -> bool:
        """Seal once, even while a previous socket drains."""
        if not self.manual or self.owner is None or self.owner.user_id != user_id:
            return False
        if automatic:
            self.stale_ptt_user_id = user_id
        elif self.stale_ptt_user_id == user_id:
            self.stale_ptt_user_id = None
        if self.awaiting_since is not None:
            return False
        self.awaiting_since = now
        self.waiting_for_reply = not automatic or self.speech_turns > 0
        self.owner_speaking = False
        return True

    def answer_requested(self, now: float) -> None:
        self.awaiting_since = now
        self.waiting_for_reply = True

    def ptt_released(self, user_id: int, now: float) -> Actions:
        if self.stale_ptt_user_id == user_id:
            self.stale_ptt_user_id = None
        if self.owner is not None and self.owner.user_id == user_id and self.manual:
            return self.request_close("ptt_released", now)
        return ()

    def _drop_floor(self, reason: CloseReason | None) -> None:
        if (
            self.owner is not None
            and self.manual
            and self.awaiting_since is None
            and reason not in ("ptt_released", "consent_revoked")
        ):
            self.stale_ptt_user_id = self.owner.user_id
        self.owner = None

    def request_close(
        self, reason: CloseReason, now: float, *, quarantine: bool = False
    ) -> Actions:
        """End the recording. The connection can already be closing."""
        self._drop_floor(reason)
        if self.state in _OPEN_STATES or (
            self.state is LiveWindowState.CLOSING
            and quarantine
            and not self.close_quarantine
        ):
            self.state = LiveWindowState.CLOSING
            self.close_reason = reason
            self.close_quarantine = quarantine
            return (CloseWindowAction(self.window_epoch, reason, quarantine),)
        return ()

    # ------------------------------------------------------------- results
    def on_open_succeeded(
        self, window_epoch: int, now: float, *, session_id: str | None = None
    ) -> tuple[bool, Actions]:
        """`open_window` returned a session. Returns (activated, actions).

        If the attempt was cancelled meanwhile, the caller must close the
        returned session with the action's reason.
        """
        if window_epoch != self.window_epoch or self.state is LiveWindowState.STANDBY:
            return False, ()
        if self.state is LiveWindowState.OPENING:
            self.state = LiveWindowState.ACTIVE
            self.activated = True
            self.last_activity_at = now
            if session_id and not self.session_id:
                self.session_id = session_id
            return True, ()
        if self.state is LiveWindowState.CLOSING and not self.activated:
            if session_id and not self.session_id:
                self.session_id = session_id
            assert self.close_reason is not None
            return False, (
                CloseWindowAction(
                    window_epoch, self.close_reason, self.close_quarantine
                ),
            )
        return False, ()

    def _settle(self, now: float) -> Actions:
        if self.state in _OPEN_STATES:
            self._drop_floor(self.close_reason)
        self.last_close_reason = self.close_reason
        self.last_close_opened = self.activated
        if self.owner is not None:
            return self._begin_open(now)
        self.state = LiveWindowState.STANDBY
        self._reset_window(now)
        return ()

    def on_open_failed(self, window_epoch: int, now: float) -> tuple[bool, Actions]:
        """The open attempt raised (cancelled, refused, stale consent...)."""
        if window_epoch != self.window_epoch or self.state is LiveWindowState.STANDBY:
            return False, ()
        if self.state is LiveWindowState.ACTIVE:
            return False, ()
        if self.close_reason is None:
            self.close_reason = "error"
        return True, self._settle(now)

    def on_window_closed(
        self, window_epoch: int, result: WindowCloseResult, now: float
    ) -> tuple[bool, Actions]:
        """Authoritative settlement, from ``session.close()`` or a server close."""
        if not self.accepts(window_epoch):
            return False, ()
        if self.close_reason is None:
            self.close_reason = result.local_reason
        return True, self._settle(now)

    # -------------------------------------------------------------- inputs
    def _touch(self, now: float) -> None:
        if self.state in _OPEN_STATES and now > self.last_activity_at:
            self.last_activity_at = now

    def on_event(self, event: ControlEvent, now: float) -> bool:
        """Apply a provider control event. Stale-epoch events return False."""
        if not self.accepts(event.window_epoch):
            return False
        match event:
            case WindowStartedEvent():
                self.session_id = event.session_id
                self.expires_at_mono = event.expires_at_mono
                self._touch(now)
            case TranscriptDeltaEvent(role="assistant") | ReplyFinishedEvent():
                self.waiting_for_reply = False
                if isinstance(event, ReplyFinishedEvent):
                    self.reply_done = True
                self._touch(now)
            case TranscriptDeltaEvent() | ToolBatchRequestedEvent():
                self._touch(now)
            case DelegationStartedEvent():
                if event.background:
                    self.waiting_for_reply = False  # The card will give the result.
                self.pending_delegations[event.delegation_id] = _Delegation(
                    now, event.response_id, event.background
                )
                self._touch(now)
            case DelegationFinishedEvent():
                key = event.delegation_id
                if key not in self.pending_delegations and event.response_id:
                    key = next(
                        (
                            did
                            for did, d in self.pending_delegations.items()
                            if d.response_id == event.response_id
                        ),
                        None,
                    )
                if key is not None:
                    self.pending_delegations.pop(key, None)
                if self.awaiting_since is not None:
                    self.awaiting_since = now  # Now the model can answer.
                self._touch(now)
            case UsageUpdatedEvent():
                self.usage_seconds = event.seconds
            case _:
                pass
        return True

    def on_owner_vad(
        self,
        identity: CaptureIdentity,
        speaking: bool,
        now: float,
        *,
        heard_at: float | None = None,
    ) -> bool:
        """Owner VAD transition. Both edges count as activity.

        `heard_at` is when it was heard: a busy loop may deliver both edges at once.
        """
        heard_at = now if heard_at is None else heard_at
        owner = self.owner
        if (
            owner is None
            or self.awaiting_since is not None
            or identity.user_id != owner.user_id
            or identity.grant_token != owner.grant_token
            or identity.disclosure_epoch != owner.disclosure_epoch
        ):
            return False
        self.last_spoke_at = max(self.last_spoke_at, heard_at)
        if speaking and not self.owner_speaking:
            self.speech_started_at = heard_at
        elif self.owner_speaking and not speaking:
            if self._speaking_long_enough(heard_at):
                self.speech_turns += 1
                self.waiting_for_reply = True
        self.owner_speaking = speaking
        self._touch(now)
        return True

    def _speaking_long_enough(self, now: float) -> bool:
        return (
            self.owner_speaking
            and now - self.speech_started_at >= self.settings.min_speech_s
        )

    def speech(self, now: float) -> OwnerSpeech:
        """How often the owner has spoken in this window, and whether they do now."""
        count = self.speech_turns + self._speaking_long_enough(now)
        return OwnerSpeech(count, self.owner_speaking)

    def observe_output(self, output_state: str, playing_cue: bool, now: float) -> None:
        """Record output activity. Playback keeps the window alive."""
        if output_state == "playing" and self.state is LiveWindowState.ACTIVE:
            self.waiting_for_reply = False
        self.output_busy = output_state != "idle" or playing_cue
        if self.output_busy:
            self._touch(now)
            if self.awaiting_since is not None:
                self.awaiting_since = now

    # ---------------------------------------------------------------- tick
    def tick(self, now: float) -> Actions:
        """Evaluate the connection timers. The mic clock runs even before opening."""
        s = self.settings
        if self.state is LiveWindowState.OPENING:
            if now - self.attempt_started_at >= s.open_timeout_s:
                return self.request_close("open_cancelled", now)
            return ()
        if self.state is not LiveWindowState.ACTIVE:
            return ()
        actions: list[PolicyAction] = []
        for did, delegation in list(self.pending_delegations.items()):
            waited = now - delegation.started_at
            if waited >= s.delegation_max_wait_s:
                del self.pending_delegations[did]
                if delegation.background:
                    self.reply_done = True  # Only the card still gets the result.
                actions.append(
                    DelegationExpiredAction(
                        self.window_epoch, did, waited, delegation.background
                    )
                )
        quiet = self.is_quiet()
        expires = self.expires_at_mono
        if expires is not None and (
            now >= expires or (expires - now <= s.expiry_margin_s and quiet)
        ):
            actions.extend(self.request_close("expired", now))
        elif self.manual:
            waiting = self.awaiting_since
            if quiet and self.reply_done:
                actions.extend(self.request_close("answered", now))
            elif quiet and waiting is not None and now - waiting >= s.answer_timeout_s:
                actions.extend(self.request_close("no_answer", now))
        elif quiet and now - self.last_activity_at >= s.idle_timeout_s:
            actions.extend(self.request_close("idle", now))
        return tuple(actions)
