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


def test_disclosure_epoch_atomically_replaces_both_maps():
    registry = ConsentRegistry()
    revoked = []
    registry.subscribe(revoked.append)
    for epoch, version in enumerate(
        ("live.v1", "live_stored.v1", "live.v1", "live_local.v1"), 1
    ):
        wake = registry.grant(9)
        ptt = registry.issue_ptt_permit(9)
        old = registry.snapshot
        assert registry.advance_disclosure_epoch(version) == epoch
        assert registry.snapshot.disclosure_version == version
        assert not registry.snapshot.grants and not registry.snapshot.permits
        assert revoked[-2:] == [wake, ptt]
        assert old.get(9) is wake and old.get(9, "ptt") is ptt
        assert wake.disclosure_epoch == ptt.disclosure_epoch == epoch - 1
        assert (
            wake.disclosure_version == ptt.disclosure_version == old.disclosure_version
        )
        assert ptt.token == 2 * epoch
    with pytest.raises(ValueError):
        registry.advance_disclosure_epoch("unknown")
    assert registry.disclosure_epoch == 4


def test_who_agreed_outlives_the_listening_but_not_the_terms():
    registry = ConsentRegistry()
    registry.grant(1)
    registry.issue_ptt_permit(2)
    registry.join_call(3)
    registry.revoke_sync(1)
    registry.revoke_ptt_permit_sync(2)
    registry.leave_call_sync(3)
    assert registry.snapshot.agreed == {1, 2, 3}
    registry.revoke_all_sync()
    assert registry.snapshot.agreed == {1, 2, 3}
    registry.advance_disclosure_epoch("live.v1")
    assert not registry.snapshot.agreed
    registry.grant(2)
    assert registry.snapshot.agreed == {2}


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


def test_concurrent_disclosure_snapshots_are_self_consistent():
    registry = ConsentRegistry()
    barrier = threading.Barrier(2)

    def write():
        barrier.wait()
        for i in range(500):
            registry.grant(4)
            registry.issue_ptt_permit(4)
            registry.advance_disclosure_epoch("live.v1" if i % 2 else "live_stored.v1")

    writer = threading.Thread(target=write)
    writer.start()
    barrier.wait()
    while writer.is_alive():
        snap = registry.snapshot
        for grant in (*snap.grants.values(), *snap.permits.values()):
            assert grant.disclosure_epoch == snap.disclosure_epoch
            assert grant.disclosure_version == snap.disclosure_version
    writer.join()
    assert registry.disclosure_epoch == 500


def test_revoke_all_grants_sync_keeps_permits_and_epoch():
    registry = ConsentRegistry(disclosure_version="live.v1")
    g1 = registry.grant(1)
    g2 = registry.grant(2)
    p1 = registry.issue_ptt_permit(1)
    epoch_before = registry.disclosure_epoch
    revoked = []
    registry.subscribe(revoked.append)

    returned = registry.revoke_all_grants_sync()

    assert set(returned) == {g1, g2}
    assert set(revoked) == {g1, g2}
    assert registry.snapshot.grants == {}
    assert registry.snapshot.permits == {1: p1}
    assert registry.disclosure_epoch == epoch_before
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


def test_a_new_disclosure_ends_every_call_permit():
    registry = ConsentRegistry()
    ended = []
    registry.subscribe(ended.append)
    permit = registry.join_call(1)
    registry.advance_disclosure_epoch("live_local.v1")
    assert ended == [permit] and not registry.snapshot.calls
    # A tie to an ear must not survive either.
    registry.join_call(1)
    registry.grant(1)
    registry.revoke_sync(1)
    assert 1 in registry.snapshot.calls
    registry.revoke_all_sync()
    assert not registry.snapshot.calls
