"""Silence time per person, as a table of seconds."""

import pytest

from src.bot.session.call_roster import CallRoster

ALICE, BOB = 1, 2


@pytest.fixture
def roster():
    return CallRoster(word_idle_s=30, button_idle_s=900, min_speech_s=0.2)


class Time:
    """Seconds, with a tick in each of them."""

    def __init__(self, roster):
        self.roster, self.now = roster, 0.0
        roster.tick(0.0, paused=False)

    def until(self, now, *, paused=False):
        """Who is out by then."""
        out = []
        while self.now < now:
            self.now = min(self.now + 1.0, now)
            out = [p.user_id for p in self.roster.tick(self.now, paused=paused)]
        return out


def speak(roster, now, chunks, *people):
    for _ in range(chunks):
        roster.heard(set(people), 0.04, now)


def test_everybody_has_their_own_time(roster):
    time = Time(roster)
    assert roster.join(ALICE, "Alice", "word", 0)
    assert roster.join(BOB, "Bob", "button", 0)
    assert time.until(29) == []
    assert time.until(30) == [ALICE]
    assert roster.leave(ALICE).name == "Alice" and roster.leave(ALICE) is None
    assert time.until(899) == [] and time.until(900) == [BOB]


def test_the_button_is_the_longer_promise(roster):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    assert not roster.join(ALICE, "Alice", "button", 0)
    assert not roster.join(ALICE, "Alice", "word", 0)  # Does not take it back.
    assert time.until(100) == [] and [p.way for p in roster] == ["button"]


def test_joining_again_restarts_the_time(roster):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    time.until(25)
    roster.join(ALICE, "Alice", "word", 25)
    assert time.until(54) == [] and time.until(55) == [ALICE]


@pytest.mark.parametrize(("chunks", "counts"), [(4, False), (5, True)])
def test_only_real_speech_restarts_the_time(roster, chunks, counts):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    time.until(25)
    speak(roster, 25, chunks, ALICE)
    speak(roster, 25, 1)
    assert time.until(31) == ([] if counts else [ALICE])


@pytest.mark.parametrize(("way", "limit"), [("word", 90), ("button", 1800)])
def test_even_continuous_side_chat_ends_but_neither_clock_runs_during_answers(
    roster, way, limit
):
    time = Time(roster)
    roster.join(ALICE, "Alice", way, 0)
    for sec in range(1, limit):
        speak(roster, sec, 5, ALICE)
        assert time.until(sec) == []
    assert time.until(limit + 100, paused=True) == []
    assert time.until(limit + 101) == []
    assert time.until(limit + 102) == [ALICE]


def test_question_at_59_seconds_gets_a_pause_but_not_beyond_the_hard_limit(roster):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    speak(roster, 0, 5, ALICE)
    assert time.until(59) == []
    speak(roster, 59, 1)
    assert time.until(63.9) == []
    assert time.until(64) == [ALICE]
    speak(roster, 64, 5, ALICE)
    assert time.until(89.9) == []
    speak(roster, 89.9, 1)
    assert time.until(90) == [ALICE]


def test_nobody_pays_for_the_time_before_they_joined_or_spoke(roster):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    time.until(29)
    roster.join(BOB, "Bob", "word", 29.9)
    speak(roster, 29.9, 5, ALICE)
    speak(roster, 29.9, 1)
    time.until(30)
    assert all(p.quiet_s == pytest.approx(0.1) for p in roster)


def test_a_stuck_loop_is_nobodys_silence(roster):
    roster.tick(0, paused=False)
    roster.join(ALICE, "Alice", "word", 0)
    assert roster.tick(500, paused=False) == ()
    assert [p.quiet_s for p in roster] == [2.0]


def test_a_word_that_has_just_begun_is_heard_out(roster):
    time = Time(roster)
    roster.join(ALICE, "Alice", "word", 0)
    time.until(29.9)
    speak(roster, 29.9, 2, ALICE)
    assert time.until(30) == []  # Is it speech, or a click?
    speak(roster, 30, 1)
    assert time.until(30.5) == [ALICE]
