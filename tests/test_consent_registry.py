"""Consent must survive cross-thread snapshot reads and never reuse permission."""

import threading
import time
from dataclasses import FrozenInstanceError

import pytest

from src.core.consent import ConsentRegistry


def test_monotonic_tokens_and_independent_ptt(monkeypatch):
    registry = ConsentRegistry()
    ticks = iter([1.0, 2.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr(time, "monotonic", lambda: next(ticks))
    wake = registry.grant(1)
    assert registry.grant(1) is wake
    permit = registry.issue_ptt_permit(1)
    assert registry.revoke_sync(1) is wake
    assert registry.snapshot.permits[1] is permit
    new = registry.grant(1)
    second = registry.issue_ptt_permit(1)
    assert registry.revoke_ptt_permit_sync(1) is second
    assert registry.snapshot.grants[1] is new
    registry.revoke_all_sync()
    ptt_only = registry.issue_ptt_permit(2)
    assert not registry.snapshot.grants
    for i, grant in enumerate((wake, permit, new, second, ptt_only), start=1):
        assert grant.token == i
        assert grant.granted_at == float(i)
    assert ptt_only.source == "ptt"
    assert wake.source == "wake_word"


def test_cow_old_snapshot_is_immutable_and_reader_never_waits_for_writer():
    registry = ConsentRegistry()
    original = registry.grant(1)
    old = registry.snapshot
    with pytest.raises(TypeError):
        old.grants[1] = None
    with pytest.raises(FrozenInstanceError):
        original.token = 7

    inside_revoke = threading.Event()
    release = threading.Event()

    def pause(_grant):
        inside_revoke.set()
        release.wait(3)

    registry.subscribe(pause)
    writer = threading.Thread(target=registry.revoke_sync, args=(1,))
    writer.start()
    try:
        assert inside_revoke.wait(2)
        assert registry.snapshot.get(1) is None
        assert old.get(1) is original
        assert writer.is_alive()
    finally:
        release.set()
        writer.join(3)
    assert registry.grant(1).token > original.token


def test_revoke_all_grants_sync_keeps_permits():
    registry = ConsentRegistry()
    g1 = registry.grant(1)
    g2 = registry.grant(2)
    p1 = registry.issue_ptt_permit(1)
    revoked = []
    registry.subscribe(revoked.append)

    returned = registry.revoke_all_grants_sync()

    assert set(returned) == {g1, g2}
    assert set(revoked) == {g1, g2}
    assert registry.snapshot.grants == {}
    assert registry.snapshot.permits == {1: p1}
    # Idempotent when empty
    assert registry.revoke_all_grants_sync() == ()


@pytest.mark.parametrize("handled", [True, False])
def test_a_raising_listener_never_skips_the_others(handled):
    registry = ConsentRegistry()
    wiped, fenced, errors = [], [], []

    def broken(*_):
        raise RuntimeError

    for callback in (broken, lambda: wiped.append(1), lambda: wiped.append(2)):
        registry.subscribe_clear(callback)
    for listener in (fenced.append, broken, lambda grant: fenced.append(grant)):
        registry.subscribe(listener)

    def on_error(raised):
        assert not registry.snapshot.grants and len(fenced) == 6  # Everyone first.
        errors.extend(raised)

    if handled:
        registry.on_listener_error = on_error
    grants = {registry.grant(1), registry.grant(2), registry.issue_ptt_permit(1)}
    if handled:
        registry.revoke_all_sync()
        assert len(errors) == 4  # One clear callback and one listener per grant.
    else:
        with pytest.raises(ExceptionGroup):
            registry.revoke_all_sync()
    assert sorted(wiped) == [1, 2]
    assert set(fenced) == grants and len(fenced) == 6


# ------------------------------------------------------------- the shared call
def test_a_call_permit_is_separate_from_ear_and_press():
    registry = ConsentRegistry()
    ended = []
    registry.subscribe(ended.append)
    permit = registry.join_call(1)
    assert permit.source == "call" and registry.snapshot.get(1, "call") is permit
    assert registry.join_call(1) is permit  # A second click changes nothing.
    ear, press = registry.grant(1), registry.issue_ptt_permit(1)
    registry.revoke_sync(1)
    registry.revoke_ptt_permit_sync(1)
    assert ended == [ear, press]
    assert registry.snapshot.calls[1] is permit
    assert registry.leave_call_sync(1) is permit
    assert registry.leave_call_sync(1) is None
    assert ended == [ear, press, permit]
    assert registry.join_call(1).token != permit.token  # Old audio stays stale.


@pytest.mark.parametrize("how", ["one", "all"])
def test_an_ear_takes_the_call_joined_with_it_along_in_one_step(how):
    registry = ConsentRegistry()
    ear = registry.grant(1)
    permit = registry.join_call(1, ear_token=ear.token)
    button = registry.join_call(2)
    registry.grant(2)
    seen = []
    # The first listener that runs must already see both gone.
    registry.subscribe(
        lambda grant: seen.append(
            (grant, registry.snapshot.get(1), registry.snapshot.get(1, "call"))
        )
    )
    if how == "one":
        assert registry.revoke_sync(1) is ear
    else:
        assert ear in registry.revoke_all_grants_sync()
    assert (ear, None, None) in seen and (permit, None, None) in seen
    assert dict(registry.snapshot.calls) == {2: button}


def test_the_button_frees_a_call_from_the_ear():
    registry = ConsentRegistry()
    ear = registry.grant(1)
    permit = registry.join_call(1, ear_token=ear.token, called=True)
    assert permit.granted_at == ear.granted_at  # The words after it still count.
    assert registry.join_call(1) is permit
    # Saying it again does not tie the person to the ear again.
    assert registry.join_call(1, ear_token=ear.token) is permit
    registry.revoke_sync(1)
    assert registry.snapshot.calls[1] is permit


def test_coming_back_with_the_ear_starts_now():
    registry = ConsentRegistry()
    ear = registry.grant(1)
    permit = registry.join_call(1, ear_token=ear.token)
    assert permit.granted_at > ear.granted_at
    assert registry.revoke_sync(1) is ear and not registry.snapshot.calls


def test_a_wake_word_of_an_older_ear_admits_nobody():
    registry = ConsentRegistry()
    old = registry.grant(1)
    assert registry.revoke_sync(1) is old
    assert registry.join_call(1, ear_token=old.token) is None
    registry.grant(1)
    assert registry.join_call(1, ear_token=old.token) is None
    assert not registry.snapshot.calls


def test_revoking_everything_ends_every_call_permit():
    registry = ConsentRegistry()
    ended = []
    registry.subscribe(ended.append)
    permit = registry.join_call(1)
    registry.revoke_all_sync()
    assert ended == [permit] and not registry.snapshot.calls
    # A tie to an ear must not survive either.
    registry.join_call(1)
    registry.grant(1)
    registry.revoke_sync(1)
    assert 1 in registry.snapshot.calls
    registry.revoke_all_sync()
    assert not registry.snapshot.calls
