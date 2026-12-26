"""LiveWindowPolicy state machine and LiveWindowRuntime coordination tests.

Deterministic: a fake monotonic clock drives every timer. The runtime's
background ticker is disabled (``tick_interval_s=None``) and tests call
``runtime.tick()`` explicitly. ``asyncio.sleep(0)`` only yields the loop.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import random
from typing import Any

import pytest

from src.ai_services.events import (
    AttemptCancelSignal,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from src.bot.session.live_policy import (
    CloseWindowAction,
    DelegationExpiredAction,
    LiveWindowPolicy,
    OpenWindowAction,
    RejectAction,
)
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.live_window import (
    BusyNotice,
    LiveHealthNotice,
)
from src.bot.session.open_errors import classify_open_error
from src.exceptions import ConfigurationError
from tests.support.live_harness import (
    ALICE,
    BOB,
    CHANNEL,
    S,
    SETTINGS,
    active_policy,
    chunk,
    closed_result,
    identity_for,
    make_harness,
    owner,
)


def test_policy_full_lifecycle_and_monotonic_epoch():
    p = LiveWindowPolicy(SETTINGS)
    assert p.state is S.STANDBY and p.window_epoch == 0
    decision = p.request_open(owner(), 0.0, after_seq=5)
    assert decision.admission == "opened"
    assert decision.actions == (OpenWindowAction(1, owner(), 5),)
    assert p.state is S.OPENING
    assert p.on_open_succeeded(1, 1.0, session_id="sess") == (True, ())
    assert p.state is S.ACTIVE and p.session_id == "sess"
    assert p.request_close("user_hangup", 2.0) == (
        CloseWindowAction(1, "user_hangup", False),
    )
    assert p.state is S.CLOSING
    assert p.request_close("idle", 2.5) == ()  # Already closing.
    accepted, actions = p.on_window_closed(1, closed_result(), 3.0)
    assert accepted and actions == ()
    assert p.state is S.STANDBY and p.owner is None
    assert p.on_window_closed(1, closed_result(), 3.1) == (False, ())  # Settles once.
    p.request_open(owner(BOB, token=12), 4.0)
    assert p.window_epoch == 2


def test_policy_discards_stale_epoch_and_standby_events():
    p = LiveWindowPolicy(SETTINGS)
    assert not p.on_event(DelegationStartedEvent(0, 1, "d", None, "t", None), 0.0)
    p.request_open(owner(), 0.0)
    p.on_open_succeeded(1, 0.0)
    p.request_close("user_hangup", 1.0)
    p.on_window_closed(1, closed_result(), 1.0)
    p.request_open(owner(), 2.0)
    p.on_open_succeeded(2, 2.0)
    stale = DelegationStartedEvent(1, 1, "old", None, "t", None)
    assert not p.on_event(stale, 3.0)
    assert p.pending_delegations == {}
    assert not p.on_event(UsageUpdatedEvent(1, 1, 99.0), 3.0)
    assert p.usage_seconds is None
    assert p.on_event(UsageUpdatedEvent(2, 1, 4.0), 3.0)
    assert p.usage_seconds == 4.0
    assert p.on_open_succeeded(1, 3.0) == (False, ())
    assert p.on_open_failed(1, 3.0) == (False, ())


def test_policy_rejects_second_user_in_every_busy_state():
    p = LiveWindowPolicy(SETTINGS)
    p.request_open(owner(), 0.0)
    bob = owner(BOB, token=12)
    assert p.request_open(bob, 0.1).actions == (
        RejectAction(BOB, ALICE, "call", "wake_word"),
    )
    p.on_open_succeeded(1, 0.2)
    decision = p.request_open(bob, 0.3)  # ACTIVE but not idle long enough.
    assert decision.admission == "busy"
    p.request_close("user_hangup", 0.4)
    assert p.request_open(bob, 100.0).admission == "busy"  # CLOSING.
    assert p.owner is not None and p.owner.user_id == ALICE
    # Own window still closing: the reopen is queued until it settles.
    d = p.request_open(owner(), 100.0)
    assert d.admission == "handoff" and d.actions == ()
    assert p.pending_handoff == (owner(), None)
    accepted, actions = p.on_window_closed(1, closed_result("user_hangup"), 101.0)
    assert accepted
    assert actions == (OpenWindowAction(2, owner(), None),)


def test_policy_same_owner_ptt_does_not_open_second_window():
    p = active_policy()
    decision = p.request_open(owner(source="ptt", token=99), 5.0)
    assert decision.admission == "already_owner" and decision.actions == ()
    assert p.window_epoch == 1
    assert p.ptt_released(ALICE, 6.0) == ()  # Wake-owned window survives.
    assert p.state is S.ACTIVE


def test_policy_soft_handoff_only_when_quiet_and_idle():
    p = active_policy()
    bob = owner(BOB, token=12)
    assert not p.can_handoff(7.9)
    assert p.can_handoff(8.0)
    p.on_event(DelegationStartedEvent(1, 1, "d1", "r1", "search", None), 8.0)
    assert not p.can_handoff(100.0)
    p.on_event(DelegationFinishedEvent(1, 1, None, "r1", "completed"), 9.0)
    assert p.pending_delegations == {}
    p.observe_output("playing", False, 9.0)
    assert not p.can_handoff(100.0)
    p.observe_output("idle", False, 9.0)
    p.on_owner_vad(identity_for(owner()), True, 9.0)
    assert not p.can_handoff(100.0)
    p.on_owner_vad(identity_for(owner()), False, 10.0)
    assert p.request_open(bob, 17.9).admission == "busy"
    decision = p.request_open(bob, 18.0)
    assert decision.admission == "handoff"
    assert decision.actions == (CloseWindowAction(1, "handoff", False),)
    assert p.request_open(bob, 18.1).admission == "handoff"  # Already queued.
    assert p.request_open(owner(3, token=13), 18.2).admission == "busy"
    accepted, actions = p.on_window_closed(1, closed_result("handoff"), 19.0)
    assert accepted
    assert actions == (OpenWindowAction(2, bob, None),)
    assert p.state is S.OPENING and p.owner == bob


def test_policy_idle_gating_requires_all_three_quiet():
    p = active_policy()
    # Output playing keeps the window alive and refreshes activity.
    p.observe_output("playing", False, 40.0)
    assert p.tick(40.0) == ()
    p.observe_output("idle", True, 50.0)  # A cue counts as playback.
    assert p.tick(85.0) == ()
    p.observe_output("idle", False, 85.0)
    # A pending delegation blocks idle.
    p.on_event(DelegationStartedEvent(1, 1, "d1", None, "search", None), 50.0)
    assert p.tick(100.0) == ()
    p.on_event(DelegationFinishedEvent(1, 1, "d1", None, "completed"), 100.0)
    # The owner speaking blocks idle, however long.
    p.on_owner_vad(identity_for(owner()), True, 101.0)
    assert p.tick(500.0) == ()
    # The silence countdown starts when the owner stops speaking.
    p.on_owner_vad(identity_for(owner()), False, 500.0)
    assert p.tick(529.9) == ()
    assert p.tick(530.0) == (CloseWindowAction(1, "idle", False),)


def test_policy_vad_from_foreign_identity_is_ignored():
    p = active_policy()
    foreign = identity_for(owner(BOB, token=12))
    assert not p.on_owner_vad(foreign, True, 1.0)
    stale = identity_for(owner(token=10))
    assert not p.on_owner_vad(stale, True, 1.0)
    assert not p.owner_speaking


def test_policy_delegation_watchdog_expires_stuck_delegation():
    p = active_policy()
    p.on_owner_vad(identity_for(owner()), True, 0.0)  # Keep idle out of the picture.
    p.on_event(DelegationStartedEvent(1, 1, "stuck", None, "search", None), 10.0)
    assert p.tick(129.9) == ()
    assert p.tick(130.0) == (DelegationExpiredAction(1, "stuck", 120.0),)
    assert p.pending_delegations == {}


def test_policy_hard_window_cap_overrides_activity():
    p = active_policy()
    p.on_owner_vad(identity_for(owner()), True, 899.0)
    p.observe_output("playing", False, 899.0)
    assert p.tick(899.9) == ()
    assert p.tick(900.0) == (CloseWindowAction(1, "window_cap", False),)


def test_policy_server_expiry_safe_point_and_forced_close():
    p = active_policy()
    p.on_event(WindowStartedEvent(1, 1, "s", 100.0, False, "m"), 0.0)
    p.on_owner_vad(identity_for(owner()), True, 80.0)
    assert p.tick(85.0) == ()  # Inside the margin but speaking: not a safe point.
    assert p.tick(99.9) == ()
    assert p.tick(100.0) == (CloseWindowAction(1, "expired", False),)

    q = active_policy()
    q.on_event(WindowStartedEvent(1, 1, "s", 100.0, False, "m"), 0.0)
    q.observe_output("playing", False, 80.0)
    assert q.tick(84.9) == ()  # Outside the 15 s margin.
    q.observe_output("idle", False, 85.0)
    assert q.tick(85.0) == (CloseWindowAction(1, "expired", False),)


def test_policy_open_timeout_cancels_attempt():
    p = LiveWindowPolicy(SETTINGS)
    p.request_open(owner(), 0.0)
    assert p.tick(29.9) == ()
    assert p.tick(30.0) == (CloseWindowAction(1, "open_cancelled", False),)
    assert p.on_open_failed(1, 31.0) == (True, ())
    assert p.state is S.STANDBY


def test_policy_ptt_release_and_stale_release_noop():
    p = LiveWindowPolicy(SETTINGS)
    ptt = owner(source="ptt", token=20)
    p.request_open(ptt, 0.0)
    p.on_open_succeeded(1, 0.0)
    assert p.ptt_released(BOB, 1.0) == ()
    assert p.ptt_released(ALICE, 1.0) == (CloseWindowAction(1, "ptt_released", False),)
    p.on_window_closed(1, closed_result("ptt_released"), 2.0)
    assert p.stale_ptt_user_id is None
    # A close by the server leaves a stale PTT reaction behind.
    p.request_open(dataclasses.replace(ptt, grant_token=21), 10.0)
    p.on_open_succeeded(2, 10.0)
    assert p.tick(40.0) == ()  # A held press never idles out.
    p.on_window_closed(2, closed_result("expired"), 40.5)
    assert p.stale_ptt_user_id == ALICE
    assert p.ptt_released(ALICE, 41.0) == ()  # Clean no-op.
    assert p.stale_ptt_user_id is None and p.state is S.STANDBY


def test_policy_quarantine_upgrades_in_flight_close():
    p = active_policy()
    p.request_close("idle", 1.0)
    actions = p.request_close("consent_revoked", 1.5, quarantine=True)
    assert actions == (CloseWindowAction(1, "consent_revoked", True),)
    assert p.state is S.QUARANTINE_CLOSE
    assert p.request_close("consent_revoked", 1.6, quarantine=True) == ()


def test_policy_open_success_after_cancel_returns_close():
    p = LiveWindowPolicy(SETTINGS)
    p.request_open(owner(), 0.0)
    assert p.request_close("consent_revoked", 0.5, quarantine=True) == (
        CloseWindowAction(1, "consent_revoked", True),
    )
    activated, actions = p.on_open_succeeded(1, 1.0, session_id="late")
    assert not activated
    assert actions == (CloseWindowAction(1, "consent_revoked", True),)
    assert p.state is S.QUARANTINE_CLOSE


def test_policy_same_owner_reopen_during_closing_queues_and_reopens():
    p = active_policy(o=owner(source="ptt", token=21))
    assert p.ptt_released(ALICE, 1.0) == (CloseWindowAction(1, "ptt_released", False),)
    assert p.state is S.CLOSING
    again = owner(source="ptt", token=22)
    d = p.request_open(again, 1.5)
    assert d.admission == "handoff" and d.actions == ()
    assert p.pending_handoff == (again, None)
    # A repeat while still queued is an idempotent no-op.
    assert p.request_open(again, 1.6) == d
    accepted, actions = p.on_window_closed(1, closed_result("ptt_released"), 2.0)
    assert accepted
    assert actions == (OpenWindowAction(2, again, None),)
    assert p.state is S.OPENING and p.owner == again
    assert p.stale_ptt_user_id is None


def test_policy_same_owner_reopen_dropped_on_release_and_quarantine():
    # (a) Releasing the re-added reaction while the old window drains drops it.
    p = active_policy(o=owner(source="ptt", token=21))
    p.ptt_released(ALICE, 1.0)
    assert p.request_open(owner(source="ptt", token=22), 1.5).admission == "handoff"
    assert p.ptt_released(ALICE, 1.6) == ()
    assert p.pending_handoff is None
    assert p.on_window_closed(1, closed_result("ptt_released"), 2.0) == (True, ())
    assert p.state is S.STANDBY and p.window_epoch == 1

    # (b) A quarantine upgrade of the draining close drops the queued reopen.
    p = active_policy()
    p.request_close("user_hangup", 1.0)
    assert p.request_open(owner(), 1.5).admission == "handoff"
    assert p.request_close("consent_revoked", 1.6, quarantine=True) == (
        CloseWindowAction(1, "consent_revoked", True),
    )
    assert p.pending_handoff is None and p.state is S.QUARANTINE_CLOSE
    assert p.on_window_closed(1, closed_result("consent_revoked"), 2.0) == (True, ())
    assert p.state is S.STANDBY


def test_policy_same_owner_during_quarantine_is_busy_and_marks_stale_ptt():
    for source, stale in (("ptt", ALICE), ("wake_word", None)):
        p = active_policy()
        p.request_close("consent_revoked", 1.0, quarantine=True)
        assert p.state is S.QUARANTINE_CLOSE
        d = p.request_open(owner(source=source, token=31), 1.5)
        assert d.admission == "busy"
        assert d.actions == (RejectAction(ALICE, ALICE, "ending", source),)
        assert p.pending_handoff is None
        assert p.stale_ptt_user_id == stale
        p.on_window_closed(1, closed_result("consent_revoked"), 2.0)
        assert p.state is S.STANDBY and p.stale_ptt_user_id == stale


def test_policy_same_owner_does_not_override_other_users_handoff():
    p = active_policy()
    bob = owner(BOB, token=12)
    d = p.request_open(bob, 8.0)
    assert d.admission == "handoff" and p.state is S.CLOSING
    d = p.request_open(owner(), 8.5)
    assert d.admission == "busy"
    assert d.actions == (RejectAction(ALICE, BOB, "queued", "wake_word"),)
    assert p.pending_handoff == (bob, None)
    accepted, actions = p.on_window_closed(1, closed_result("handoff"), 9.0)
    assert accepted and actions == (OpenWindowAction(2, bob, None),)


def test_policy_quarantined_settlement_drops_same_owner_reopen():
    p = active_policy(o=owner(source="ptt", token=21))
    p.ptt_released(ALICE, 1.0)
    assert p.request_open(owner(source="ptt", token=22), 1.5).admission == "handoff"
    accepted, actions = p.on_window_closed(
        1, closed_result("ptt_released", quarantined=True), 2.0
    )
    assert accepted and actions == ()
    assert p.state is S.STANDBY and p.pending_handoff is None and p.window_epoch == 1
    assert p.stale_ptt_user_id == ALICE


def test_policy_quarantined_settlement_keeps_other_users_handoff():
    p = active_policy()
    bob = owner(BOB, token=12)
    assert p.request_open(bob, 8.0).admission == "handoff"
    accepted, actions = p.on_window_closed(
        1, closed_result("handoff", quarantined=True), 9.0
    )
    assert accepted and actions == (OpenWindowAction(2, bob, None),)


def test_policy_settle_records_last_close_reason_and_opened():
    p = active_policy()
    assert (p.last_close_reason, p.last_close_opened) == (None, False)
    assert p.tick(30.0) == (CloseWindowAction(1, "idle", False),)
    p.on_window_closed(1, closed_result("idle"), 31.0)
    assert (p.last_close_reason, p.last_close_opened) == ("idle", True)
    # Preserved across the next `_begin_open`, overwritten by its settlement.
    p.request_open(owner(BOB, token=12), 40.0)
    assert (p.last_close_reason, p.last_close_opened) == ("idle", True)
    assert p.on_open_failed(2, 41.0) == (True, ())
    assert (p.last_close_reason, p.last_close_opened) == ("error", False)
    p.request_open(owner(), 50.0)
    p.on_open_succeeded(3, 51.0)
    p.request_close("user_hangup", 52.0)
    p.on_window_closed(3, closed_result("user_hangup"), 53.0)
    assert (p.last_close_reason, p.last_close_opened) == ("user_hangup", True)
    # Cancelled while opening, provider returned a session anyway: never ACTIVE.
    p.request_open(owner(), 60.0)
    p.request_close("consent_revoked", 60.5, quarantine=True)
    p.on_open_succeeded(4, 61.0, session_id="late")
    p.on_window_closed(4, closed_result("consent_revoked"), 62.0)
    assert (p.last_close_reason, p.last_close_opened) == ("consent_revoked", False)


class _StatusErr(Exception):
    def __init__(self, status_code: Any = None, code: Any = None, response: Any = None):
        super().__init__("401 404 429 sk-SECRET RateLimit NotFound Authentication")
        self.status_code = status_code
        self.code = code
        self.response = response


class FakeAuthenticationError(Exception):
    pass


class PermissionDeniedError(Exception):
    pass


class Boom(FakeAuthenticationError):
    pass


class ModelNotFoundError(Exception):
    pass


class RateLimitExceeded(Exception):
    pass


class _Response:
    def __init__(self, status_code: Any) -> None:
        self.status_code = status_code


class _Unprintable(Exception):
    def __str__(self) -> str:  # pragma: no cover - must never be called
        raise AssertionError("classify_open_error read str(exc)")

    __repr__ = __str__


class _WrappedFNF(FileNotFoundError):
    """A local subclass of a stdlib error whose own name carries no token."""


# A vendor-module class: name tokens still apply outside the stdlib.
_VendorNotFound = type("NotFoundError", (Exception,), {"__module__": "openai"})


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (ConfigurationError("OPENAI_API_KEY missing"), "config"),
        (TimeoutError(), "timeout"),
        (TimeoutError(), "timeout"),
        (_StatusErr(401), "auth"),
        (_StatusErr(403), "auth"),
        (_StatusErr(404), "not_found"),
        (_StatusErr(429), "rate_limited"),
        (_StatusErr(500), "connection"),
        (_StatusErr(code=429), "rate_limited"),
        (_StatusErr(code="429"), "connection"),  # Ints only.
        (_StatusErr(code=True), "connection"),  # bool is not a status.
        (_StatusErr(response=_Response(401)), "auth"),
        (_StatusErr(response=_Response(404)), "not_found"),
        (FakeAuthenticationError(), "auth"),
        (PermissionDeniedError(), "auth"),
        (Boom(), "auth"),  # Matched through the MRO.
        (ModelNotFoundError(), "not_found"),
        (RateLimitExceeded(), "rate_limited"),
        (RuntimeError("401 Unauthorized sk-SECRET"), "connection"),
        (_Unprintable(), "connection"),
        # Stdlib names never map to a provider category.
        (FileNotFoundError(), "connection"),
        (ModuleNotFoundError("x"), "connection"),
        (PermissionError(), "connection"),
        (ConnectionRefusedError(), "connection"),
        (_WrappedFNF(), "connection"),
        (_VendorNotFound(), "not_found"),
    ],
)
def test_classify_open_error_matrix(exc, expected):
    assert classify_open_error(exc) == expected


# ============================================================================
# Layer B: runtime
# ============================================================================


@pytest.mark.asyncio
async def test_wake_open_buffers_preroll_then_flushes_in_order_and_streams():
    h = await make_harness()
    grant = h.consent.grant(ALICE)
    assert (
        h.rt.on_wake_word_detected(ALICE, grant.token, user_name="alice", after_seq=3)
        == "opened"
    )
    identity, after_seq = h.pump.activations[-1]
    assert after_seq == 3
    assert (identity.user_id, identity.grant_token, identity.consent_source) == (
        ALICE,
        grant.token,
        "wake_word",
    )
    await h.settle()
    for i in range(5):
        h.pump.feed(chunk(i))
    await h.settle()
    assert h.rt.state is S.OPENING
    assert h.provider.sessions == []  # Nothing can reach the provider yet.
    h.provider.resolve_all()
    await h.settle()
    session = h.provider.sessions[-1]
    assert h.rt.state is S.ACTIVE
    assert session.pushes == [chunk(i) for i in range(5)]
    for i in range(5, 8):
        h.pump.feed(chunk(i))
    await h.settle()
    assert session.pushes == [chunk(i) for i in range(8)]
    assert h.provider.calls[-1]["continuity"].mode == "fresh"
    assert h.provider.calls[-1]["owner"].grant_token == grant.token
    assert h.provider.calls[-1]["on_ready_check"]() is True

    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "hi there", None, None))
    h.emit(
        TranscriptDeltaEvent(h.rt.window_epoch, 1, "assistant", "hello!", None, None)
    )
    assert h.rt.hangup() is True
    assert h.rt.state is S.CLOSING
    await h.settle()
    assert session.close_calls == [("user_hangup", False)]
    assert h.rt.state is S.STANDBY
    assert h.pump.identity is None
    # Memory survives a hangup and feeds the next window as input.
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    plan = h.provider.calls[-1]["continuity"]
    assert plan.mode == "input"
    assert [m.text for m in plan.initial_input] == ["hi there", "hello!"]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_preroll_is_bounded_by_max_ms():
    h = await make_harness(settings=dataclasses.replace(SETTINGS, preroll_max_ms=200))
    grant = h.consent.grant(ALICE)
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    for i in range(12):
        h.pump.feed(chunk(i))
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    assert h.provider.sessions[-1].pushes == [
        chunk(i) for i in range(7, 12)
    ]  # 5 x 40 ms.
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_invalid_wake_boundary_falls_back_to_live_capture():
    h = await make_harness()
    h.pump.reject_after_seq = True
    grant = h.consent.grant(ALICE)
    assert h.rt.on_wake_word_detected(ALICE, grant.token, after_seq=9) == "opened"
    assert h.pump.activations[-1][1] is None
    assert h.rt.state is S.OPENING
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_admission_denials():
    h = await make_harness()
    assert h.rt.on_wake_word_detected(ALICE, 123) == "denied"
    assert h.rt.on_ptt_added(ALICE) == "denied"
    grant = h.consent.grant(ALICE)
    h.rt.detach_capture()
    assert h.rt.on_wake_word_detected(ALICE, grant.token) == "no_capture"
    assert h.rt.state is S.STANDBY
    await h.rt.shutdown()
    assert h.rt.on_wake_word_detected(ALICE, grant.token) == "closed"


@pytest.mark.asyncio
async def test_consent_revoke_during_opening_is_synchronous_and_pushes_nothing():
    h = await make_harness()
    grant = h.consent.grant(ALICE)
    h.memory.current.record("user", "earlier", speakers=[ALICE], now=h.clock.now)
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    for i in range(4):
        h.pump.feed(chunk(i))
    await h.settle()
    signal: AttemptCancelSignal = h.provider.calls[-1]["cancel_signal"]
    gates_before = h.pump.gates
    flushes_before = h.output.flushes

    h.consent.revoke_sync(ALICE)

    # Everything below happened inside the revoke callback, with no awaits.
    assert signal.cancelled and signal.reason == "consent_revoked"
    assert not signal.quarantine  # What was said with consent stays.
    assert h.pump.gates > gates_before
    assert h.output.flushes > flushes_before
    assert h.rt.state is S.CLOSING
    assert h.provider.calls[-1]["on_ready_check"]() is False
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert h.provider.sessions == []
    assert [line.text for line in h.memory.current.lines] == ["earlier"]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_revoke_during_opening_when_provider_still_returns_session():
    h = await make_harness()
    h.provider.return_despite_cancel = True
    grant = h.consent.grant(ALICE)
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    h.pump.feed(chunk(1))
    await h.settle()
    h.consent.revoke_sync(ALICE)
    await h.settle()
    session = h.provider.sessions[-1]
    assert session.pushes == []
    assert session.close_calls == [("consent_revoked", False)]
    assert session.gate_calls
    assert h.rt.state is S.STANDBY
    assert h.provider.violations == []
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_consent_revoke_during_active_fences_session_and_keeps_what_was_said():
    h = await make_harness(disclosure="live_stored.v1", store=True)
    session = await h.open_active(ALICE)
    for i in range(3):
        h.pump.feed(chunk(i))
    await h.settle()
    assert len(session.pushes) == 3
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "private", None, None))
    flushes = h.output.flushes

    h.consent.revoke_sync(ALICE)

    assert session.gate_calls == [False]
    assert h.pump.identity is None
    assert h.output.flushes == flushes + 1
    assert h.rt.state is S.CLOSING
    for i in range(3):
        h.pump.feed(chunk(10 + i))  # The pump is gated: nothing to feed.
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "assistant", "late", None, None))
    await h.settle()
    assert len(session.pushes) == 3
    assert session.push_after_gate == 0
    assert session.close_calls == [("consent_revoked", False)]
    grant = h.consent.grant(ALICE)
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    said = h.provider.calls[-1]["continuity"].initial_input
    assert [message.text for message in said] == ["private"]
    assert h.provider.violations == []
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_everybody_goes_on_with_the_same_conversation():
    h = await make_harness()
    await h.open_active(ALICE)
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "Alice", None, None))
    h.rt.hangup()
    await h.settle()
    await h.open_active(BOB)
    told = h.provider.calls[-1]["continuity"].initial_input
    assert [message.text for message in told] == ["Alice"]
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "Bob", None, None))
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "assistant", "Hi", None, None))
    h.consent.revoke_sync(ALICE)  # Not in this call: it goes on.
    assert h.rt.state is S.ACTIVE
    h.consent.revoke_sync(BOB)
    await h.settle()
    assert [(line.text, line.people) for line in h.memory.current.lines] == [
        ("Alice", {ALICE}),
        ("Bob", {BOB}),
        ("Hi", {ALICE, BOB}),
    ]
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["opening", "active", "closing", "standby"])
async def test_clearing_ends_a_call_and_nothing_comes_back(state):
    h = await make_harness(disclosure="live_stored.v1", store=True)
    h.memory.current.record("user", "earlier", speakers=[ALICE], now=h.clock.now)
    grant = h.consent.grant(ALICE)
    if state == "opening":
        h.rt.on_wake_word_detected(ALICE, grant.token)
        await h.settle()
    else:
        session = await h.open_active(ALICE)
    if state in ("closing", "standby"):
        h.provider.may_close.clear()
        h.rt.hangup()
        await asyncio.sleep(0)
    if state == "standby":
        h.provider.may_close.set()
        await h.settle()
    known, ended = h.rt.forget()
    assert known and ended is (state != "standby")
    if state == "active":
        late = TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "late", None, None)
        h.emit(late)
    h.provider.may_close.set()
    await h.settle()
    if state == "active":
        assert session.close_calls == [("cleared", True)]
    assert h.rt.state is S.STANDBY and not h.memory.current
    assert ALICE in h.consent.snapshot.grants
    await h.open_active(ALICE)
    assert h.provider.calls[-1]["continuity"].mode == "fresh"
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_clearing_drops_the_call_that_waits_for_its_turn():
    h = await make_harness()
    await h.open_active(ALICE)
    h.clock.advance(SETTINGS.handoff_idle_s)
    h.provider.may_close.clear()
    bob = h.consent.grant(BOB)
    assert h.rt.on_wake_word_detected(BOB, bob.token, after_seq=1) == "handoff"
    h.rt.forget()
    h.provider.may_close.set()
    await h.settle()
    assert h.rt.state is S.STANDBY and len(h.provider.calls) == 1
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["hangup", "withdraw", "clear"])
async def test_words_transcribed_during_the_close_still_count(end):
    h = await make_harness()
    session = await h.open_active(ALICE)
    epoch = h.rt.window_epoch
    h.provider.may_close.clear()
    match end:
        case "withdraw":
            h.consent.revoke_sync(ALICE)
        case "clear":
            h.rt.forget()
        case _:
            h.rt.hangup()
    for socket, role, text in (
        (session.socket_epoch + 1, "user", "from another socket"),
        (session.socket_epoch, "assistant", "never played"),
        (session.socket_epoch, "user", "last words"),
    ):
        h.emit(TranscriptDeltaEvent(epoch, socket, role, text, None, None))
    h.provider.may_close.set()
    await h.settle()
    h.emit(TranscriptDeltaEvent(epoch, 1, "user", "after the end", None, None))
    kept = [line.text for line in h.memory.current.lines]
    assert kept == ([] if end == "clear" else ["last words"])
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_caller_who_leaves_ends_only_their_own_call():
    h = await make_harness()
    await h.open_active(ALICE)
    tail = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.LIVE)
    h.output.active_handle = tail
    h.emit(WindowClosedEvent(h.rt.window_epoch, 1, closed_result("expired")))
    await h.settle()
    await h.open_active(BOB)  # Alice's answer still plays.
    h.rt.on_member_left(BOB)
    await h.settle()
    assert h.rt.status.last_close_reason == "member_left"
    assert not h.output.flushed
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_an_old_conversation_expires_even_if_nobody_calls():
    memory = ConversationMemory()
    memory.current.record("user", "earlier", speakers=[ALICE], now=0.0)
    h = await make_harness(memory=memory, tick_interval_s=0.0)
    assert memory.current
    h.clock.advance(SETTINGS.context_ttl_s + h.clock.now + 1)
    for _ in range(5):
        await asyncio.sleep(0)
    assert not memory.current
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_long_pause_ends_the_conversation_but_a_call_keeps_it():
    h = await make_harness(settings=dataclasses.replace(SETTINGS, context_ttl_s=5))
    await h.open_active(ALICE)
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "keep", None, None))
    h.clock.advance(6)
    h.rt.tick()
    assert h.memory.current
    h.rt.hangup()
    await h.settle()
    h.clock.advance(6)
    h.rt.tick()
    assert not h.memory.current
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_stored_session_forks_after_clean_close():
    h = await make_harness(disclosure="live_stored.v1", store=True)
    session = await h.open_active(ALICE)
    h.emit(
        TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "remember 42", None, None)
    )
    h.rt.hangup()
    await h.settle()
    grant = h.consent.snapshot.grants[ALICE]
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    plan = h.provider.calls[-1]["continuity"]
    assert plan.mode == "fork"
    assert plan.fork_session_id == session.session_id
    assert [m.text for m in plan.initial_input] == ["remember 42"]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_store_requires_stored_disclosure():
    h = await make_harness(disclosure="live.v1", store=True)
    await h.open_active(ALICE)
    assert h.provider.calls[-1]["continuity"].store is False
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_ptt_add_open_release_and_stale_release_noop():
    h = await make_harness()
    session = await h.open_active(ALICE, via="ptt")
    assert h.rt.status.consent_source == "ptt"
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "ptt words", None, None))
    assert h.rt.on_ptt_removed(ALICE) is True
    h.consent.revoke_ptt_permit_sync(ALICE)  # GuildSession's follow-up: no quarantine.
    await h.settle()
    assert session.close_calls == [("ptt_released", False)]
    assert h.memory.current.lines[0].text == "ptt words"

    # Second press: the call reaches its limit while the reaction is still held.
    session2 = await h.open_active(ALICE, via="ptt")
    assert h.provider.calls[-1]["continuity"].mode == "input"
    h.clock.advance(SETTINGS.max_window_s)
    h.rt.tick()
    await h.settle()
    assert session2.close_calls == [("window_cap", False)]
    assert h.rt.state is S.STANDBY
    assert h.rt.status.stale_ptt_hint is True
    assert h.rt.on_ptt_removed(ALICE) is False  # Stale removal: clean no-op.
    h.consent.revoke_ptt_permit_sync(ALICE)
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert h.rt.status.stale_ptt_hint is False
    assert h.memory.current
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_ptt_permit_revoke_alone_releases_cleanly():
    h = await make_harness()
    session = await h.open_active(ALICE, via="ptt")
    h.pump.feed(chunk(0))
    await h.settle()
    h.consent.revoke_ptt_permit_sync(ALICE)
    assert session.gate_calls == [False]
    h.pump.feed(chunk(1))
    await h.settle()
    assert session.pushes == [chunk(0)]
    assert session.close_calls == [("ptt_released", False)]
    assert h.provider.violations == []
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_taking_the_ear_off_does_not_touch_a_call_started_with_the_mic():
    h = await make_harness()
    wake = h.consent.grant(ALICE)
    session = await h.open_active(ALICE, via="ptt")
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "still said", None, None))
    h.consent.revoke_sync(ALICE)  # Withdraw consent; the PTT permit itself stays.
    assert wake.user_id == ALICE
    assert h.rt.state is S.ACTIVE
    h.rt.hangup()
    await h.settle()
    assert session.close_calls == [("user_hangup", False)]
    assert [line.text for line in h.memory.current.lines] == ["still said"]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_owner_vad_keeps_window_alive_and_leaves_the_output_alone():
    h = await make_harness()
    await h.open_active(ALICE)
    h.clock.advance(5.0)
    h.pump.vad(True, h.clock.now)
    await h.settle()
    assert h.rt.policy.owner_speaking
    h.clock.advance(60.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE  # Speaking: never idle.
    h.pump.vad(False, h.clock.now)
    await h.settle()
    assert not h.rt.policy.owner_speaking
    assert not h.output.vad  # The server tells when somebody interrupts.
    h.clock.advance(29.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(1.0)
    h.rt.tick()
    assert h.rt.state is S.CLOSING
    await h.settle()
    assert h.rt.last_result is not None and h.rt.last_result.local_reason == "idle"
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_idle_blocked_by_output_and_delegation_at_runtime():
    h = await make_harness()
    await h.open_active(ALICE)
    epoch = h.rt.window_epoch
    h.output.state = "playing"
    h.clock.advance(45.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.output.state = "idle"
    h.emit(DelegationStartedEvent(epoch, 1, "d1", "r1", "web_search", None))
    h.clock.advance(45.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    assert h.rt.status.pending_delegations == 1
    h.emit(DelegationFinishedEvent(epoch, 1, "d1", "r1", "completed"))
    h.clock.advance(29.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(1.0)
    h.rt.tick()
    assert h.rt.state is S.CLOSING
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_streamed_silence_blocks_neither_idle_close_nor_handoff():
    h = await make_harness()
    await h.open_active(ALICE)
    h.output.state, h.output.audible = "playing", False
    for _ in range(29):
        h.clock.advance(1.0)
        h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(1.0)
    h.rt.tick()
    assert h.rt.state is S.CLOSING
    await h.settle()

    await h.open_active(ALICE)
    bob = h.consent.grant(BOB)
    h.output.audible = True
    h.clock.advance(20.0)
    h.rt.tick()
    assert h.rt.on_wake_word_detected(BOB, bob.token) == "busy"
    h.output.audible = False
    h.rt.tick()
    h.clock.advance(8.0)
    assert h.rt.on_wake_word_detected(BOB, bob.token) == "handoff"
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_delegation_timeout_emits_health_then_idle_closes():
    h = await make_harness()
    await h.open_active(ALICE)
    epoch = h.rt.window_epoch
    h.emit(DelegationStartedEvent(epoch, 1, "stuck", None, "web_search", None))
    h.clock.advance(119.0)
    h.rt.tick()
    assert h.rt.state is S.ACTIVE
    h.clock.advance(1.0)
    h.rt.tick()
    await h.settle()
    assert [n.kind for n in h.health] == ["delegation_timeout"]
    assert h.rt.last_result is not None and h.rt.last_result.local_reason == "idle"
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_window_cap_and_server_expiry_at_runtime():
    h = await make_harness()
    session = await h.open_active(ALICE)
    h.pump.vad(True, h.clock.now)
    await h.settle()
    h.clock.advance(900.0)
    h.rt.tick()
    await h.settle()
    assert session.close_calls == [("window_cap", False)]

    session2 = await h.open_active(ALICE)
    h.emit(
        WindowStartedEvent(
            h.rt.window_epoch,
            1,
            session2.session_id or "",
            h.clock.now + 60.0,
            False,
            "m",
        )
    )
    h.clock.advance(46.0)  # 14 s left, quiet: a safe point.
    h.rt.tick()
    await h.settle()
    assert session2.close_calls == [("expired", False)]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_busy_rejection_and_soft_handoff_at_runtime():
    h = await make_harness()
    alice_session = await h.open_active(ALICE)
    bob = h.consent.grant(BOB)
    assert h.rt.on_wake_word_detected(BOB, bob.token) == "busy"
    await h.settle()
    assert h.busy == [BusyNotice(BOB, ALICE, "call", "wake_word")]
    assert h.rt.status.owner_user_id == ALICE
    h.clock.advance(SETTINGS.handoff_idle_s)
    h.rt.tick()
    assert h.rt.on_wake_word_detected(BOB, bob.token, after_seq=4) == "handoff"
    await h.settle()
    assert alice_session.close_calls == [("handoff", False)]
    assert h.rt.state is S.OPENING
    assert h.rt.status.owner_user_id == BOB
    identity, _ = h.pump.activations[-1]
    assert identity.user_id == BOB and identity.grant_token == bob.token
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.ACTIVE and h.rt.window_epoch == 2
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("notify", [True, False])
async def test_departed_handoff_requester_never_opens_even_if_leave_event_lags(notify):
    present = {ALICE, BOB}
    h = await make_harness(is_member_present=present.__contains__)
    await h.open_active(ALICE)
    bob = h.consent.grant(BOB)
    h.clock.advance(SETTINGS.handoff_idle_s)
    h.rt.tick()
    assert h.rt.on_wake_word_detected(BOB, bob.token) == "handoff"
    present.remove(BOB)
    if notify:
        h.rt.on_member_left(BOB)
        assert h.rt.policy.pending_handoff is None
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert len(h.provider.calls) == len(h.pump.activations) == 1
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_stale_epoch_events_from_old_window_are_discarded():
    h = await make_harness()
    await h.open_active(ALICE)
    old_sink = h.provider.sink()
    old_epoch = h.rt.window_epoch
    h.rt.hangup()
    await h.settle()
    await h.open_active(ALICE)
    old_sink(TranscriptDeltaEvent(old_epoch, 1, "user", "ghost", None, None))
    old_sink(DelegationStartedEvent(old_epoch, 1, "ghost", None, "x", None))
    old_sink(WindowClosedEvent(old_epoch, 1, closed_result()))
    await h.settle()
    assert h.rt.state is S.ACTIVE
    assert h.rt.status.pending_delegations == 0
    assert not h.memory.current
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_server_initiated_close_settles_and_content_wipes():
    h = await make_harness(disclosure="live_stored.v1", store=True)
    session = await h.open_active(ALICE)
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "bad", None, None))
    h.emit(
        WindowClosedEvent(
            h.rt.window_epoch,
            1,
            closed_result(
                "content",
                session_id=session.session_id,
                server_reason="content",
                stored=True,
            ),
        )
    )
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert not h.memory.current
    assert session.close_calls == []
    await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,logged",
    [("connection_lost", "connection_lost"), ("he said: hi", "other"), (None, "none")],
)
async def test_settled_log_names_the_server_reason_and_counts_errors(
    reason, logged, caplog
):
    caplog.set_level(logging.INFO)
    h = await make_harness()
    await h.open_active(ALICE)
    epoch = h.rt.window_epoch
    h.emit(WindowHealthEvent(epoch, 1, "error", "server_error"))
    h.emit(WindowHealthEvent(epoch, 1, "unknown_event", "x"))
    h.clock.advance(12.5)
    h.emit(
        WindowClosedEvent(epoch, 1, closed_result("disconnect", server_reason=reason))
    )
    await h.settle()
    (line,) = [m for m in caplog.messages if "settled" in m]
    assert f"server={logged} active_s=12.5 " in line and "health_errors=1 " in line
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_health_and_usage_events_are_forwarded():
    h = await make_harness()
    await h.open_active(ALICE)
    epoch = h.rt.window_epoch
    h.emit(WindowHealthEvent(epoch, 1, "output_overrun", "late"))
    h.emit(UsageUpdatedEvent(epoch, 1, 12.5))
    await h.settle()
    assert [n.kind for n in h.health] == ["output_overrun"]
    assert h.rt.status.usage_seconds == 12.5
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_voice_lost_keeps_memory_but_channel_move_and_disconnect_clear():
    for hook, reason, keeps in (
        ("on_voice_lost", "voice_lost", True),
        ("on_channel_moved", "channel_moved", False),
        ("on_disconnect", "disconnect", False),
    ):
        h = await make_harness()
        session = await h.open_active(ALICE)
        h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "keep?", None, None))
        getattr(h.rt, hook)()
        await h.settle()
        assert session.close_calls == [(reason, False)], hook
        assert h.rt.state is S.STANDBY
        assert bool(h.memory.current) is keeps, hook
        # Capture is detached until GuildSession re-attaches the new reader.
        grant = h.consent.snapshot.grants[ALICE]
        assert h.rt.on_wake_word_detected(ALICE, grant.token) == "no_capture"
        h.rt.attach_capture(
            h.pump,
            guild_session_id=7,
            voice_epoch=2,
            reader_epoch=2,
            channel_id=CHANNEL,
        )
        assert h.rt.on_wake_word_detected(ALICE, grant.token) == "opened"
        await h.settle()
        expected = "input" if keeps else "fresh"
        assert h.provider.calls[-1]["continuity"].mode == expected, hook
        await h.rt.shutdown()


@pytest.mark.asyncio
async def test_a_new_disclosure_ends_the_call_and_keeps_the_words_for_later():
    h = await make_harness(store=True)
    session = await h.open_active(ALICE)
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "earlier", None, None))
    h.consent.advance_disclosure_epoch("live_stored.v1")
    assert session.gate_calls == [True]
    await h.settle()
    assert session.close_calls == [("consent_revoked", True)]
    assert h.rt.status.disclosure_version == "live_stored.v1"
    # Bob agreed to the new terms, Alice did not yet.
    await h.open_active(BOB)
    assert h.provider.calls[-1]["continuity"].mode == "fresh"
    h.rt.hangup()
    await h.settle()
    await h.open_active(ALICE)
    told = h.provider.calls[-1]["continuity"].initial_input
    assert [message.text for message in told] == ["earlier"]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_status_snapshots_and_callback():
    h = await make_harness()
    assert h.rt.status.state is S.STANDBY
    session = await h.open_active(ALICE)
    await h.settle()
    status = h.rt.status
    assert status.state is S.ACTIVE
    assert (status.owner_user_id, status.owner_user_name, status.consent_source) == (
        ALICE,
        "u1",
        "wake_word",
    )
    assert status.session_id == session.session_id
    assert status.disclosure_version == "live.v1"
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.state = S.STANDBY  # type: ignore[misc]
    states = [s.state for s in h.statuses]
    assert S.OPENING in states and S.ACTIVE in states
    h.rt.hangup()
    await h.settle()
    assert h.statuses[-1].state is S.STANDBY
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_open_failure_invalidates_fork_and_returns_to_standby():
    h = await make_harness(disclosure="live_stored.v1", store=True)
    await h.open_active(ALICE)
    h.rt.hangup()
    await h.settle()
    grant = h.consent.snapshot.grants[ALICE]
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    assert h.provider.calls[-1]["continuity"].mode == "fork"
    h.provider.fail_all()
    await h.settle()
    assert h.rt.state is S.STANDBY
    assert h.pump.identity is None
    assert h.memory.current.session_id is None
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_status_exposes_last_close_and_stale_user():
    h = await make_harness()
    status = h.rt.status
    assert (status.last_close_reason, status.last_close_opened) == (None, False)
    assert status.stale_ptt_user_id is None
    await h.open_active(ALICE, via="ptt")
    h.clock.advance(SETTINGS.max_window_s)
    h.rt.tick()
    await h.settle()
    status = h.rt.status
    assert status.state is S.STANDBY
    assert status.last_close_reason == "window_cap" and status.last_close_opened is True
    assert status.stale_ptt_hint is True and status.stale_ptt_user_id == ALICE
    assert h.statuses[-1] == status
    h.consent.revoke_ptt_permit_sync(ALICE)  # The 🎙️ is gone: no hint, no user.
    status = h.rt.status
    assert status.stale_ptt_hint is False and status.stale_ptt_user_id is None
    assert status.last_close_reason == "window_cap"
    await h.rt.shutdown()


class LeakyAuthError(Exception):
    status_code = 401


@pytest.mark.asyncio
async def test_open_failure_emits_sanitized_open_failed_health(caplog):
    h = await make_harness()
    grant = h.consent.grant(ALICE)
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
        assert h.rt.on_wake_word_detected(ALICE, grant.token) == "opened"
        await h.settle()
        h.provider.fail_all(LeakyAuthError("Incorrect API key provided: sk-SECRET"))
        await h.settle()
    assert h.health == [LiveHealthNotice(1, "open_failed", "auth", user_id=ALICE)]
    assert "sk-SECRET" not in caplog.text
    assert "LeakyAuthError" in caplog.text and "category=auth" in caplog.text
    status = h.rt.status
    assert status.state is S.STANDBY
    assert (status.last_close_reason, status.last_close_opened) == ("error", False)
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_cancelled_open_emits_no_health(caplog):
    h = await make_harness()
    with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
        h.consent.issue_ptt_permit(ALICE)
        assert h.rt.on_ptt_added(ALICE) == "opened"
        await h.settle()
        assert h.rt.state is S.OPENING
        assert h.rt.on_ptt_removed(ALICE) is True
        await h.settle()
        assert h.rt.state is S.STANDBY
        grant = h.consent.grant(BOB)
        assert h.rt.on_wake_word_detected(BOB, grant.token) == "opened"
        await h.settle()
        assert h.rt.hangup() is True
        await h.settle()
    assert h.rt.state is S.STANDBY
    assert [n for n in h.health if n.kind == "open_failed"] == []
    assert "failed to open" not in caplog.text
    assert h.rt.status.last_close_reason == "user_hangup"
    assert h.rt.status.last_close_opened is False
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_same_owner_ptt_readd_during_close_reopens_at_runtime():
    h = await make_harness()
    first = await h.open_active(ALICE, via="ptt")
    assert h.rt.on_ptt_removed(ALICE) is True
    h.consent.revoke_ptt_permit_sync(ALICE)
    assert h.rt.state is S.CLOSING
    permit = h.consent.issue_ptt_permit(ALICE)
    assert h.rt.on_ptt_added(ALICE, user_name="u1") == "handoff"
    assert len(h.provider.calls) == 1  # Never two sockets at once.
    await h.settle()
    assert first.close_calls == [("ptt_released", False)]
    assert len(h.provider.calls) == 2
    assert h.rt.state is S.OPENING and h.rt.window_epoch == 2
    assert h.provider.calls[-1]["owner"].grant_token == permit.token
    h.provider.resolve_all()
    await h.settle()
    assert h.rt.state is S.ACTIVE
    assert h.rt.status.owner_user_id == ALICE
    assert h.rt.status.last_close_reason == "ptt_released"
    assert h.rt.status.stale_ptt_user_id is None
    assert h.busy == []
    assert h.provider.violations == []
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_quarantined_server_close_drops_same_owner_ptt_reopen_at_runtime():
    h = await make_harness()
    first = await h.open_active(ALICE, via="ptt")
    assert h.rt.on_ptt_removed(ALICE) is True
    h.consent.revoke_ptt_permit_sync(ALICE)
    assert h.rt.state is S.CLOSING
    h.consent.issue_ptt_permit(ALICE)
    assert h.rt.on_ptt_added(ALICE, user_name="u1") == "handoff"
    h.emit(
        WindowClosedEvent(
            h.rt.window_epoch,
            1,
            closed_result(
                "ptt_released",
                session_id=first.session_id,
                server_reason="content",
                quarantined=True,
            ),
        )
    )
    await h.settle()
    assert len(h.provider.calls) == 1  # The queued reopen was dropped.
    assert h.rt.state is S.STANDBY and h.rt.window_epoch == 1
    assert h.rt.status.stale_ptt_hint is True
    assert h.rt.status.stale_ptt_user_id == ALICE
    assert h.provider.violations == []
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_health_notices_carry_owner_user_id():
    h = await make_harness()
    await h.open_active(BOB)
    h.emit(WindowHealthEvent(h.rt.window_epoch, 1, "output_overrun", "x"))
    h.emit(DelegationStartedEvent(h.rt.window_epoch, 1, "d1", None, "search", None))
    h.clock.advance(SETTINGS.delegation_max_wait_s)
    h.rt.tick()
    await h.settle()
    assert [(n.kind, n.user_id) for n in h.health] == [
        ("output_overrun", BOB),
        ("delegation_timeout", BOB),
    ]
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_shutdown_closes_window_unsubscribes_and_leaks_no_tasks():
    h = await make_harness()
    session = await h.open_active(ALICE)
    await h.rt.shutdown()
    assert session.close_calls == [("disconnect", False)]
    assert h.rt.closed
    assert h.rt._on_consent_revoked_sync not in h.consent._listeners
    assert not h.rt._tasks
    current = asyncio.current_task()
    assert [t for t in asyncio.all_tasks() if t is not current and not t.done()] == []
    await h.rt.shutdown()  # Idempotent.


@pytest.mark.asyncio
async def test_shutdown_during_opening_cancels_attempt():
    h = await make_harness()
    grant = h.consent.grant(ALICE)
    h.rt.on_wake_word_detected(ALICE, grant.token)
    await h.settle()
    signal = h.provider.calls[-1]["cancel_signal"]
    await h.rt.shutdown()
    assert signal.cancelled and signal.reason == "disconnect"
    assert h.provider.sessions == []
    current = asyncio.current_task()
    assert [t for t in asyncio.all_tasks() if t is not current and not t.done()] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("expire_before_shutdown", [True, False])
async def test_background_ticker_drives_idle_close(expire_before_shutdown):
    h = await make_harness()
    h.rt._tick_interval_s = 0.0  # Ticks on every loop pass; no wall-clock waits.
    session = await h.open_active(ALICE)
    ticker = h.rt._ticker
    assert ticker is not None and not ticker.done()
    h.emit(TranscriptDeltaEvent(h.rt.window_epoch, 1, "user", "expire", None, None))
    h.clock.advance(SETTINGS.idle_timeout_s)
    for _ in range(10):
        await asyncio.sleep(0)
    await h.settle()
    assert session.close_calls == [("idle", False)]
    assert h.rt.state is S.STANDBY
    assert h.memory.current
    assert not ticker.done()
    if expire_before_shutdown:
        h.clock.advance(SETTINGS.context_ttl_s + 1)
        for _ in range(3):
            await asyncio.sleep(0)
        assert not h.memory.current
        assert ticker.done()  # Park only once standby history is empty.
    await h.rt.shutdown()
    assert ticker.done()


@pytest.mark.asyncio
async def test_revoke_from_foreign_thread_fences_synchronously():
    h = await make_harness()
    session = await h.open_active(ALICE)
    h.pump.feed(chunk(0))
    await h.settle()
    flushes = h.output.flushes
    await asyncio.to_thread(h.consent.revoke_sync, ALICE)
    # The ingress gates ran on the revoking thread. Loop-affine work hops back.
    assert session.gate_calls == [False]
    assert h.pump.identity is None
    await h.settle()
    assert h.output.flushes > flushes
    assert session.close_calls == [("consent_revoked", False)]
    assert session.pushes == [chunk(0)]
    assert h.rt.state is S.STANDBY
    assert h.provider.violations == []
    await h.rt.shutdown()


# ============================================================================
# Seeded state-machine fuzz
# ============================================================================


OPS: dict[str, int] = {
    "wake": 6,
    "ptt_add": 2,
    "ptt_remove": 2,
    "revoke": 1,
    "grant": 2,
    "vad": 3,
    "chunk": 8,
    "resolve": 6,
    "fail_open": 1,
    "deleg_start": 2,
    "deleg_finish": 2,
    "transcript": 4,
    "stale_event": 1,
    "server_close": 1,
    "tick": 4,
    "output": 2,
    "voice_lost": 1,
    "clear": 1,
    "hangup": 2,
    "yield": 3,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stored", [True, False])
@pytest.mark.parametrize("seed", [1, 7, 42, 1337])
async def test_seeded_state_machine_invariants(seed, stored):
    rng = random.Random(seed)
    h = await make_harness(
        disclosure="live_stored.v1" if stored else "live.v1", store=stored
    )
    op_names = list(OPS)
    op_weights = list(OPS.values())
    users = (ALICE, BOB)
    voice_epoch = 1
    last_epoch = 0
    seen_calls = 0
    payload = 0
    cleared = -1

    def current_sink():
        return h.provider.sink() if h.provider.calls else None

    for step in range(600):
        op = rng.choices(op_names, op_weights)[0]
        user = rng.choice(users)
        epoch = h.rt.window_epoch
        sink = current_sink()
        match op:
            case "grant":
                h.consent.grant(user)
            case "wake":
                grant = h.consent.snapshot.grants.get(user)
                token = grant.token if grant and rng.random() < 0.9 else 99_999
                h.rt.on_wake_word_detected(user, token, after_seq=rng.choice([None, 1]))
            case "ptt_add":
                h.consent.issue_ptt_permit(user)
                h.rt.on_ptt_added(user)
            case "ptt_remove":
                h.rt.on_ptt_removed(user)
                h.consent.revoke_ptt_permit_sync(user)
            case "revoke":
                h.consent.revoke_sync(user)
            case "clear":
                h.rt.forget()
                cleared = step
                h.provider.tainted.update(x.session_id for x in h.provider.sessions)
            case "vad":
                h.pump.vad(rng.random() < 0.5, h.clock.now)
            case "chunk":
                payload += 1
                h.pump.feed(chunk(payload))
            case "resolve":
                h.provider.resolve_all()
            case "fail_open":
                h.provider.fail_all()
            case "deleg_start" if sink:
                sink(
                    DelegationStartedEvent(
                        epoch, 1, f"d{step}", f"r{step}", "search", None
                    )
                )
            case "deleg_finish" if sink:
                pending = list(h.rt.policy.pending_delegations)
                if pending:
                    sink(
                        DelegationFinishedEvent(
                            epoch, 1, rng.choice(pending), None, "done"
                        )
                    )
            case "transcript" if sink:
                sink(
                    TranscriptDeltaEvent(
                        epoch,
                        1,
                        rng.choice(["user", "assistant"]),
                        f"w{step} ",
                        None,
                        None,
                    )
                )
            case "stale_event" if sink:
                sink(TranscriptDeltaEvent(epoch - 1, 1, "user", "stale", None, None))
                sink(WindowClosedEvent(epoch - 1, 1, closed_result()))
            case "server_close" if sink and h.rt.session is not None:
                reason = rng.choice(["expired", "close_requested", "content", "error"])
                quarantined = reason == "content" and rng.random() < 0.5
                result = closed_result(
                    "expired" if reason == "expired" else "error",
                    session_id=h.rt.session.session_id,
                    server_reason=reason,
                    stored=True,
                    finalized=rng.random() < 0.7,
                    quarantined=quarantined,
                )
                if reason == "content" or quarantined or not result.finalized:
                    h.provider.tainted.add(result.session_id)
                sink(WindowClosedEvent(epoch, 1, result))
            case "tick":
                h.clock.advance(rng.choice([0.5, 5.0, 10.0, 31.0, 130.0]))
                h.rt.tick()
            case "output":
                h.output.state = rng.choice(["idle", "idle", "playing", "draining"])
            case "voice_lost":
                h.rt.on_voice_lost()
                voice_epoch += 1
                h.rt.attach_capture(
                    h.pump,
                    guild_session_id=7,
                    voice_epoch=voice_epoch,
                    reader_epoch=voice_epoch,
                    channel_id=CHANNEL,
                )
            case "hangup":
                h.rt.hangup()
            case "yield":
                await h.settle()
            case _:
                pass
        for _ in range(3):
            await asyncio.sleep(0)

        # ---- invariants after every step ----
        assert h.provider.violations == [], (seed, step, op)
        assert all(s.push_after_gate == 0 for s in h.provider.sessions), (
            seed,
            step,
            op,
        )
        live = [s for s in h.provider.sessions if not s.gated]
        assert len(live) <= 1, (seed, step, op)
        assert h.rt.window_epoch >= last_epoch, (seed, step, op)
        last_epoch = h.rt.window_epoch
        status = h.rt.status
        if status.state is S.STANDBY:
            assert status.owner_user_id is None
            assert h.rt.session is None
        else:
            assert status.owner_user_id in users
        if live:
            assert live[0].owner.user_id == status.owner_user_id, (seed, step, op)
        # Cleared, quarantined, content-closed or unfinalized sessions never fork.
        for call in h.provider.calls[seen_calls:]:
            if call["cancel_signal"].cancelled:
                continue  # Nothing is sent.
            plan = call["continuity"]
            if plan.mode == "fork":
                assert plan.fork_session_id not in h.provider.tainted, (seed, step, op)
                assert plan.initial_input is not None
            said = " ".join(message.text for message in plan.initial_input)
            told = [int(word[1:]) for word in said.split()]
            assert all(at > cleared for at in told), (seed, step, op)
        seen_calls = len(h.provider.calls)

    await h.rt.shutdown()
    assert not h.rt._tasks
    current = asyncio.current_task()
    assert [t for t in asyncio.all_tasks() if t is not current and not t.done()] == []
    assert h.provider.violations == []
    # The walk must actually exercise the interesting paths.
    modes = {call["continuity"].mode for call in h.provider.calls}
    assert len(h.provider.sessions) >= 3
    assert sum(len(x.pushes) for x in h.provider.sessions) > 0
    # A stored disclosure reaches fork. An unstored one never forks.
    assert ("fork" in modes) is stored


@pytest.mark.asyncio
async def test_unknown_health_events_only_log_at_debug(caplog):
    h = await make_harness()
    try:
        await h.open_active(ALICE)
        with caplog.at_level(logging.DEBUG, logger="src.bot.session.live_window"):
            for _ in range(10):
                h.emit(
                    WindowHealthEvent(h.rt.window_epoch, 1, "unknown_event", "new_kind")
                )
            await h.settle()
        records = [r for r in caplog.records if "unknown_event" in r.getMessage()]
        assert [r.levelno for r in records] == [logging.DEBUG] * 10
        assert len(h.health) == 10
    finally:
        await h.rt.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "stops"),
    [
        ("withdraw", True),
        ("bystander", False),
        ("disclosure", True),
        ("extra_press", False),
        ("silent_call", True),
        ("silent_bystander", False),
        ("left", True),
        ("hangup", True),
        ("clear", True),
        ("disconnect", True),
        ("nothing", False),
    ],
)
async def test_reply_after_a_server_close_stays_revocable(trigger, stops):
    h = await make_harness()
    h.consent.grant(BOB)

    async def server_closes():
        h.emit(WindowClosedEvent(h.rt.window_epoch, 1, closed_result("expired")))
        await h.settle()

    await h.open_active(ALICE)
    if trigger == "extra_press":
        h.consent.issue_ptt_permit(ALICE)
        assert h.rt.on_ptt_added(ALICE) == "already_owner"
    tail = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.LIVE)
    h.output.active_handle = tail
    await server_closes()
    assert h.rt.state is S.STANDBY and not h.output.flushed  # Allowed to finish.

    match trigger:
        case "withdraw":
            h.consent.revoke_sync(ALICE)
        case "bystander":
            h.consent.revoke_sync(BOB)
        case "disclosure":
            h.consent.advance_disclosure_epoch("live_stored.v1")
        case "extra_press":  # The wake word started this call, not the press.
            h.consent.revoke_ptt_permit_sync(ALICE)
        case "silent_call":  # Bob's call ends before it says anything.
            await h.open_active(BOB)
            await server_closes()
            h.rt.on_member_left(ALICE)
        case "silent_bystander":  # Bob withdraws before his own call says anything.
            await h.open_active(BOB)
            h.consent.revoke_sync(BOB)
        case "left":
            h.rt.on_member_left(BOB)
            assert not h.output.flushed
            h.rt.on_member_left(ALICE)
        case "hangup":
            h.rt.hangup("voice_lost")
        case "clear":
            h.rt.forget()
        case "disconnect":
            h.rt.on_disconnect()
    await h.settle()
    assert h.output.flushed == ([tail] if stops else [])
    await h.rt.shutdown()


@pytest.mark.asyncio
async def test_ptt_owner_stops_a_reply_that_outlived_its_call():
    h = await make_harness()
    h.consent.grant(ALICE)
    h.consent.issue_ptt_permit(ALICE)
    assert h.rt.on_ptt_added(ALICE) == "opened"
    await h.settle()
    h.provider.resolve_all()
    await h.settle()
    tail = PlaybackStreamHandle("reply", 7, (24000, 1), OutputProfile.LIVE)
    h.output.active_handle = tail
    h.emit(WindowClosedEvent(h.rt.window_epoch, 1, closed_result("expired")))
    await h.settle()
    h.consent.issue_ptt_permit(BOB)
    h.consent.revoke_ptt_permit_sync(BOB)  # Someone else's press changes nothing.
    assert not h.output.flushed
    h.consent.revoke_sync(ALICE)  # The press is still held.
    assert not h.output.flushed
    h.consent.revoke_ptt_permit_sync(ALICE)
    assert h.output.flushed == [tail]
    await h.rt.shutdown()
