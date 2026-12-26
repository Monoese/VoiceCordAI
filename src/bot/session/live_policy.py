"""Decisions for one guild's on-demand Live window, as a pure state machine.

`LiveWindowPolicy` performs no I/O and never reads a clock: every method takes
``now``. It decides every transition and returns explicit action directives
(`OpenWindowAction`, `CloseWindowAction`, `RejectAction`,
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
    QUARANTINE_CLOSE = "quarantine_close"


_OPEN_STATES = frozenset({LiveWindowState.OPENING, LiveWindowState.ACTIVE})
_CLOSING_STATES = frozenset({LiveWindowState.CLOSING, LiveWindowState.QUARANTINE_CLOSE})


@dataclass(frozen=True, slots=True)
class LiveWindowSettings:
    """Timing and budget knobs. `from_config` reads the ``LIVE_*`` settings."""

    idle_timeout_s: float = 30.0
    button_idle_s: float = 900.0  # In a shared call that was joined by button.
    max_window_s: float = 900.0
    delegation_max_wait_s: float = 120.0
    handoff_idle_s: float = 8.0
    preroll_max_ms: int = 4000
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
            max_window_s=Config.LIVE_WINDOW_MAX_SECONDS,
            delegation_max_wait_s=Config.LIVE_DELEGATION_MAX_WAIT_S,
            handoff_idle_s=Config.LIVE_HANDOFF_IDLE_S,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            context_ttl_s=Config.LIVE_CONTEXT_TTL_S,
        )


# Held by a call or one question, closing, or promised to someone else already.
type BusyReason = Literal["call", "question", "ending", "queued"]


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
    after_seq: int | None = None


@dataclass(frozen=True, slots=True)
class CloseWindowAction:
    """Close (or cancel opening of) `window_epoch`."""

    window_epoch: int
    reason: CloseReason
    quarantine: bool


@dataclass(frozen=True, slots=True)
class RejectAction:
    """Tell `user_id` the slot is busy. Never steals or mixes audio."""

    user_id: int
    active_owner_user_id: int | None
    reason: BusyReason = "call"
    source: SpeakerSource = "ptt"  # What `user_id` tried.


@dataclass(frozen=True, slots=True)
class DelegationExpiredAction:
    """A delegation outlived `delegation_max_wait_s` and was force-cleared."""

    window_epoch: int
    delegation_id: str
    waited_s: float
    background: bool = False


type PolicyAction = (
    OpenWindowAction | CloseWindowAction | RejectAction | DelegationExpiredAction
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

    With `manual_ptt`, a push-to-talk window is one utterance and its answer:
    it is held while the reaction is lit, and closes once the answer has played.
    """

    def __init__(
        self, settings: LiveWindowSettings | None = None, *, manual_ptt: bool = False
    ) -> None:
        self.settings = settings or LiveWindowSettings()
        self.manual_ptt = manual_ptt
        self.state = LiveWindowState.STANDBY
        self.window_epoch = 0
        self.owner: WindowOwner | None = None
        self.after_seq: int | None = None
        self.pending_handoff: tuple[WindowOwner, int | None] | None = None
        self.stale_ptt_user_id: int | None = None
        # Outcome of the most recently settled window. Kept across `_begin_open`
        # (the UI shows it only in STANDBY; the next settlement overwrites it).
        self.last_close_reason: CloseReason | None = None
        self.last_close_opened = False
        self._reset_window(0.0)

    def _reset_window(self, now: float) -> None:
        self.attempt_started_at = now
        self.active_since: float | None = None
        self.activated = False  # True once this attempt reached ACTIVE.
        self.session_id: str | None = None
        self.stored = False
        self.expires_at_mono: float | None = None
        self.usage_seconds: float | None = None
        self.last_voice_activity_at = self.last_activity_at = now
        self.owner_speaking = False
        self.speech_started_at = now
        self.speech_turns = 0
        self.output_busy = False
        self.pending_delegations: dict[str, _Delegation] = {}
        self.close_reason: CloseReason | None = None
        self.close_quarantine = False
        self.released = False  # Manual windows: the utterance is complete.
        self.reply_done = False
        self.awaiting_since: float | None = None  # Silent since; None until asked.

    # ------------------------------------------------------------- queries
    @property
    def manual(self) -> bool:
        owner = self.owner
        return self.manual_ptt and owner is not None and owner.consent_source == "ptt"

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

    def can_handoff(self, now: float) -> bool:
        """Soft handoff: ACTIVE, idle long enough, nothing pending, output idle.

        A manual press keeps its turn until it is answered, except while it only
        waits for a background task: that one reports on its card as well.
        """
        return (
            self.state is LiveWindowState.ACTIVE
            and not self._holds_question()
            and not self.owner_speaking
            and not self.output_busy
            and not any(not d.background for d in self.pending_delegations.values())
            and now - self.last_voice_activity_at >= self.settings.handoff_idle_s
        )

    def _holds_question(self) -> bool:
        waits_for_task = self.released and any(
            d.background for d in self.pending_delegations.values()
        )
        return self.manual and not waits_for_task

    # ----------------------------------------------------------- admission
    def _refuse(self, owner: WindowOwner) -> AdmissionDecision:
        holder = self.owner
        reason: BusyReason = "call"
        if self.pending_handoff is not None:
            holder, reason = self.pending_handoff[0], "queued"
        elif self.state not in _OPEN_STATES:
            reason = "ending"
        elif self._holds_question():
            reason = "question"
        return AdmissionDecision(
            "busy",
            (
                RejectAction(
                    owner.user_id,
                    holder.user_id if holder else None,
                    reason,
                    owner.consent_source,
                ),
            ),
        )

    def _begin_open(
        self, owner: WindowOwner, now: float, after_seq: int | None
    ) -> Actions:
        self.window_epoch += 1
        self.state = LiveWindowState.OPENING
        self.owner = owner
        self.after_seq = after_seq
        if self.stale_ptt_user_id == owner.user_id:
            self.stale_ptt_user_id = None
        self._reset_window(now)
        return (OpenWindowAction(self.window_epoch, owner, after_seq),)

    def request_open(
        self, owner: WindowOwner, now: float, *, after_seq: int | None = None
    ) -> AdmissionDecision:
        """Wake word or PTT add from a consented/permitted user."""
        if self.state is LiveWindowState.STANDBY:
            return AdmissionDecision("opened", self._begin_open(owner, now, after_seq))
        current = self.owner
        if current is not None and current.user_id == owner.user_id:
            if self.state in _OPEN_STATES:
                self.last_activity_at = max(self.last_activity_at, now)
                return AdmissionDecision("already_owner")
            pending = self.pending_handoff
            if pending is not None and pending[0].user_id == owner.user_id:
                return AdmissionDecision("handoff")
            if (
                self.state is LiveWindowState.CLOSING
                and not self.close_quarantine
                and pending is None
            ):
                # Same owner re-pressed while their own window drains: reopen
                # after settlement (never two sockets at once).
                self.pending_handoff = (owner, after_seq)
                return AdmissionDecision("handoff")
            if owner.consent_source == "ptt":
                # Quarantine close, or another user's handoff is queued: the
                # lit reaction does nothing, so tell them to re-add it.
                self.stale_ptt_user_id = owner.user_id
            return self._refuse(owner)
        pending = self.pending_handoff
        if pending is not None and pending[0].user_id == owner.user_id:
            return AdmissionDecision("handoff")
        if pending is None and self.can_handoff(now):
            self.pending_handoff = (owner, after_seq)
            return AdmissionDecision("handoff", self.request_close("handoff", now))
        return self._refuse(owner)

    def answers(self, user_id: int) -> bool:
        """True while `user_id`'s released press is still to be answered."""
        return (
            self.manual
            and self.released
            and self.state in _OPEN_STATES
            and self.owner is not None
            and self.owner.user_id == user_id
        )

    def release_manual(self, user_id: int) -> bool:
        """The reaction of a manual press was removed. False if there is none."""
        if (
            not self.manual
            or self.state not in _OPEN_STATES
            or self.owner is None
            or self.owner.user_id != user_id
        ):
            return False
        self.released = True
        self.owner_speaking = False
        return True

    def answer_requested(self, now: float) -> None:
        self.awaiting_since = now

    def ptt_released(self, user_id: int, now: float) -> Actions:
        """PTT permission is gone. A stale removal after an earlier close is a no-op."""
        pending = self.pending_handoff
        if (
            pending is not None
            and pending[0].user_id == user_id
            and pending[0].consent_source == "ptt"
        ):
            self.pending_handoff = None
        if self.stale_ptt_user_id == user_id:
            self.stale_ptt_user_id = None
        owner = self.owner
        if (
            owner is not None
            and owner.user_id == user_id
            and owner.consent_source == "ptt"
            and self.state in _OPEN_STATES
        ):
            return self.request_close("ptt_released", now)
        return ()

    def drop_pending_handoff(self, user_id: int | None = None) -> None:
        pending = self.pending_handoff
        if pending is not None and user_id in (None, pending[0].user_id):
            self.pending_handoff = None

    def discard_handoff(self, *, released: bool) -> bool:
        """Drop whoever is next. A 🎙️ that is still lit then needs a new press."""
        pending, self.pending_handoff = self.pending_handoff, None
        if pending and pending[0].consent_source == "ptt" and not released:
            self.stale_ptt_user_id = pending[0].user_id
        return pending is not None

    # --------------------------------------------------------------- close
    def request_close(
        self, reason: CloseReason, now: float, *, quarantine: bool = False
    ) -> Actions:
        """Close the current attempt or upgrade an in-flight close to quarantine."""
        if self.state is LiveWindowState.STANDBY:
            return ()
        if self.state in _OPEN_STATES:
            self.state = (
                LiveWindowState.QUARANTINE_CLOSE
                if quarantine
                else LiveWindowState.CLOSING
            )
            self.close_reason = reason
            self.close_quarantine = quarantine
            if quarantine:
                self._drop_same_owner_reopen()
            return (CloseWindowAction(self.window_epoch, reason, quarantine),)
        if quarantine and not self.close_quarantine:
            self.state = LiveWindowState.QUARANTINE_CLOSE
            self.close_reason = reason
            self.close_quarantine = True
            self._drop_same_owner_reopen()
            return (CloseWindowAction(self.window_epoch, reason, True),)
        return ()

    def _drop_same_owner_reopen(self) -> None:
        """A quarantine close cancels the owner's own queued reopen.

        Another user's soft handoff keeps its semantics: `_start_open`
        re-validates its grant. A dropped PTT reopen leaves a lit reaction
        that now does nothing, so it is marked stale for the re-add hint.
        """
        pending = self.pending_handoff
        owner = self.owner
        if (
            pending is not None
            and owner is not None
            and pending[0].user_id == owner.user_id
        ):
            self.pending_handoff = None
            if pending[0].consent_source == "ptt":
                self.stale_ptt_user_id = pending[0].user_id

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
            self.active_since = now
            self.activated = True
            self.last_voice_activity_at = self.last_activity_at = now
            if session_id and not self.session_id:
                self.session_id = session_id
            return True, ()
        if self.state in _CLOSING_STATES and self.active_since is None:
            self.active_since = now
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
        owner = self.owner
        reason = self.close_reason
        if (
            owner is not None
            and owner.consent_source == "ptt"
            and reason not in ("ptt_released", "consent_revoked", None)
            and not self.released
        ):
            self.stale_ptt_user_id = owner.user_id
        self.last_close_reason = reason
        self.last_close_opened = self.activated
        self.state = LiveWindowState.STANDBY
        self.owner = None
        self.after_seq = None
        self._reset_window(now)
        handoff, self.pending_handoff = self.pending_handoff, None
        if handoff is not None:
            return self._begin_open(handoff[0], now, handoff[1])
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
        if result.quarantined:
            self.close_quarantine = True
            self._drop_same_owner_reopen()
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
                self.stored = event.stored
                self._touch(now)
            case TranscriptDeltaEvent():
                self.last_voice_activity_at = now
                self._touch(now)
            case ToolBatchRequestedEvent():
                self._touch(now)
            case DelegationStartedEvent():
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
            case ReplyFinishedEvent():
                self.reply_done = True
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
            or self.state not in _OPEN_STATES
            or self.released
            or identity.user_id != owner.user_id
            or identity.grant_token != owner.grant_token
            or identity.disclosure_epoch != owner.disclosure_epoch
        ):
            return False
        self.last_voice_activity_at = now
        if speaking and not self.owner_speaking:
            self.speech_started_at = heard_at
        elif self.owner_speaking and not speaking:
            self.speech_turns += self._speaking_long_enough(heard_at)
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
        was_busy = self.output_busy
        self.output_busy = output_state != "idle" or playing_cue
        if was_busy or self.output_busy:
            self.last_voice_activity_at = now
        if self.output_busy:
            self._touch(now)
            if self.awaiting_since is not None:
                self.awaiting_since = now

    # ---------------------------------------------------------------- tick
    def tick(self, now: float) -> Actions:
        """Evaluate timers: delegation watchdog, hard cap, expiry, idle."""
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
        active_since = self.active_since if self.active_since is not None else now
        expires = self.expires_at_mono
        if now - active_since >= s.max_window_s:
            actions.extend(self.request_close("window_cap", now))
        elif expires is not None and (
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
