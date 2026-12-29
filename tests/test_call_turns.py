"""Credit and answer waits need no connection or real clock."""

import pytest

from src.ai_services.events import DelegationStartedEvent
from src.bot.session.call_turns import CallTurns


def test_claim_ignores_tail_late_mixed_audio_and_other_peoples_packets():
    turns = CallTurns(0.2)
    turns.wake(3, 42, 0, 100)
    turns.evidence(
        tuple((42, i) for i in range(110)) + tuple((99, i) for i in range(150))
    )
    assert turns.snapshot(1) == "missing"  # Nine eligible packets, one short.
    turns.wake(3, 42, 2, 100)
    turns.evidence(tuple((42, i) for i in range(111)))
    assert turns.snapshot(10) == (3, 42, 8)
    assert turns.snapshot(10) == "missing"


def test_a_wake_is_only_for_its_own_delegation_once():
    turns = CallTurns(0.2)
    turns.wake(1, 7, 0, 20)
    turns.evidence(tuple((7, i) for i in range(21, 31)))
    start(turns, "one")
    start(turns, "two")
    assert turns.take_claim("two", 1, 5) == "missing"
    assert turns.take_claim("one", 1, 5) == (1, 7, 0)
    assert turns.take_claim("one", 1, 5) == "missing"


def test_playback_start_settles_only_the_oldest_answer():
    turns = CallTurns(0.2)
    first = turns.announce(0, quiet=True)
    turns.expect(1, playing=False)
    turns.observe(2, playing=True)
    turns.observe(3, playing=True)
    turns.observe(4, playing=False)
    turns.refuse(first)  # Already answered.
    assert turns.busy
    turns.observe(5, playing=True)
    assert not turns.busy


@pytest.mark.parametrize("refused", [0, 1])
def test_refusal_removes_only_its_own_wait_even_at_the_same_time(refused):
    turns = CallTurns(0.2)
    answers = [turns.expect(0, playing=False) for _ in range(2)]
    turns.refuse(answers[refused])
    assert turns.busy
    turns.refuse(answers[1 - refused])
    assert not turns.busy


def test_old_playback_delays_the_deadline_until_idle():
    turns = CallTurns(0.2)
    turns.expect(0, playing=True)
    turns.observe(20, playing=True)
    turns.observe(21, playing=False)
    turns.observe(30.9, playing=False)
    assert turns.busy
    turns.observe(31, playing=False)
    assert not turns.busy


def test_announcement_gets_ten_seconds_from_delivery():
    turns = CallTurns(0.2)
    due = turns.announce(0, quiet=True)
    turns.announced(due, 2, sent=True)
    turns.observe(11, playing=False)
    assert turns.busy
    turns.observe(12, playing=False)
    assert not turns.busy


def test_only_new_voice_extends_the_commentary_wait():
    turns = CallTurns(0.2)
    due = turns.announce(0, quiet=True)
    turns.announced(due, 0, sent=True)
    for second in range(1, 21):
        turns.heard(1000)
        turns.observe(second, playing=False)
        assert turns.busy
    turns.observe(29.9, playing=False)
    assert turns.busy
    turns.observe(30, playing=False)
    assert not turns.busy and start(turns, "question").fresh


def test_a_long_answer_to_a_crossing_say_leaves_room_for_commentary():
    turns = CallTurns(0.2)
    turns.announce(0, quiet=True)
    typed = turns.typed(1, playing=False, user_id=1, token=object())
    turns.settle(typed, accepted=True)
    turns.observe(2, playing=True)
    turns.observe(21, playing=False)
    turns.observe(30, playing=False)
    assert turns.busy and start(turns, "typed").fresh


def test_overlapping_deadlines_expire_independently():
    turns = CallTurns(0.2)
    turns.expect(0, playing=False)
    turns.expect(5, playing=False)
    turns.observe(10, playing=False)
    assert turns.busy
    turns.observe(11, playing=True)
    assert not turns.busy


def test_access_loss_invalidates_pending_credit_but_preserves_delegation_timers():
    turns = CallTurns(0.2)
    turns.heard(250)
    pending = turns.typed(1, playing=False, token=object(), user_id=7)
    assert start(turns, "pending").users == {7}
    turns.invalidate()
    assert not turns.settle(pending, accepted=True)
    assert not turns.waits["pending"].fresh and not start(turns, "later").fresh
    assert turns.expire(12, 10) == ["pending", "later"]


def test_accepted_request_spends_only_speech_heard_at_its_start():
    turns = CallTurns(0.2)

    turns.typed(0, playing=False, user_id=1, token=object())
    first = start(turns, "first")
    turns.heard(199)
    turns.spend(first)
    assert not start(turns, "early").fresh
    turns.heard(1)
    second = start(turns, "second")
    assert second.fresh
    turns.spend(second)
    turns.spend(first)
    assert not start(turns, "late").fresh


def start(turns, key):
    turns.start(DelegationStartedEvent(1, 1, key, key, "responses", 0), 0, {})
    return turns.waits[key]


@pytest.mark.parametrize("after_spend", [True, False])
def test_a_refusal_withdraws_the_write_even_from_an_unfinished_delegation(after_spend):
    turns = CallTurns(0.2)
    due = turns.typed(0, playing=False, user_id=1, token=object())
    request = start(turns, "one")
    assert request.fresh
    if after_spend:
        turns.spend(request)
    turns.heard(199)
    turns.settle(due, accepted=False)
    assert not request.fresh and not start(turns, "two").fresh
    turns.heard(1)
    assert start(turns, "three").fresh


@pytest.mark.parametrize("accepted", [True, False])
def test_late_confirmation_never_spends_or_restores_another_write(accepted):
    turns = CallTurns(0.2)
    first = turns.typed(0, playing=False, user_id=1, token=object())
    one = start(turns, "one")
    second = turns.typed(0, playing=False, user_id=1, token=object())
    turns.settle(second, accepted=True)
    turns.spend(one)
    turns.settle(first, accepted=accepted)
    two = start(turns, "two")
    assert two.fresh
    turns.spend(two)
    assert not start(turns, "three").fresh
