"""One conversation per session: what is kept, for whom, and what starts a call."""

import random
from dataclasses import replace

import pytest

from src.ai_services.events import ContinuityMessage, WindowCloseResult
from src.bot.session.conversation_memory import (
    MAX_CONTINUITY_MESSAGES,
    MAX_CONTINUITY_TOKENS,
    SEGMENT_GAP_S,
    Conversation,
    ConversationMemory,
    Line,
    bound_lines,
    estimate_tokens,
)

ALICE, BOB, CAROL = 1, 2, 3
TTL = 1800.0
CLOSED = WindowCloseResult(
    session_id="sess_1",
    local_reason="idle",
    server_reason="close_requested",
    finalized=True,
    quarantined=False,
    usage_seconds=12.0,
)


def settle(talk, now=100.0, **changes):
    talk.settle(replace(CLOSED, **changes), now=now)


def texts(talk):
    return [line.text for line in talk.lines]


def sent(talk, agreed):
    return [message.text for message in talk.begin(agreed)]


# --------------------------------------------------------------- lines
def test_a_line_ends_with_a_pause_or_another_voice():
    talk = Conversation()
    talk.record("user", "Hello", speakers=[ALICE], now=0.0)
    talk.record("user", " there,", speakers=[ALICE], now=0.5)
    talk.record("user", " ", speakers=[ALICE], now=1.0)
    talk.record(
        "user", "friend", speakers=[ALICE], now=1.0 + SEGMENT_GAP_S
    )  # Exactly on the limit.
    talk.record("assistant", "Hi.", now=2.3)
    talk.record("assistant", " Yes?", now=2.3 + SEGMENT_GAP_S + 0.001)
    assert [(line.role, line.text) for line in talk.lines] == [
        ("user", "Hello there, friend"),
        ("assistant", "Hi."),
        ("assistant", "Yes?"),
    ]


def test_spaces_alone_never_start_a_line():
    talk = Conversation()
    talk.record("user", "   ", speakers=[ALICE], now=0.0)
    talk.record("user", "", speakers=[ALICE], now=0.1)
    assert not talk
    talk.record("user", "hi", speakers=[ALICE], now=0.2)
    talk.record("assistant", "  \n", now=0.3)
    talk.record("user", " again", speakers=[ALICE], now=0.4)
    assert texts(talk) == ["hi again"]


# --------------------------------------------------------------- limits
def test_estimate_tokens_is_conservative_for_cjk():
    assert [estimate_tokens(t) for t in ("", "abc", "abcd", "你好世界")] == [1, 1, 2, 4]


def test_the_oldest_lines_go_first():
    talk = Conversation()
    for i in range(MAX_CONTINUITY_MESSAGES + 40):
        role = "user" if i % 2 == 0 else "assistant"
        talk.record(role, f"m{i}", speakers=[ALICE], now=i * 0.01)
    settle(talk)
    assert len(talk.lines) == MAX_CONTINUITY_MESSAGES
    assert texts(talk)[0] == "m40"
    assert texts(talk)[-1] == f"m{MAX_CONTINUITY_MESSAGES + 39}"


@pytest.mark.parametrize("unit", ["word ", "語"])
def test_the_token_limit_holds(unit):
    talk = Conversation()
    for i in range(60):
        role = "user" if i % 2 == 0 else "assistant"
        talk.record(role, f"{i}:" + unit * 300, speakers=[ALICE], now=i * 0.01)
    kept = texts(talk)
    assert sum(map(estimate_tokens, kept)) <= MAX_CONTINUITY_TOKENS + 400  # Open line.
    settle(talk)
    kept = texts(talk)
    assert sum(map(estimate_tokens, kept)) <= MAX_CONTINUITY_TOKENS
    assert kept[-1].startswith("59:") and not any(t.startswith("0:") for t in kept)


def test_one_line_over_the_limit_keeps_its_end_and_its_people():
    people = frozenset({ALICE})
    giant = "x" * 30000 + "TAIL"
    (kept,) = bound_lines([Line("user", "a" * 9000), Line("assistant", giant, people)])
    assert kept.text.endswith("TAIL") and kept.people == people
    assert estimate_tokens(kept.text) <= MAX_CONTINUITY_TOKENS


@pytest.mark.parametrize("delta", ["漢字漢字漢字", "漢" * 9000])
def test_a_line_that_never_ends_stays_bounded(delta):
    talk = Conversation()
    for i in range(2000 if len(delta) < 100 else 3):
        talk.record("assistant", delta, now=i * 0.001)
    assert estimate_tokens(texts(talk)[0]) <= MAX_CONTINUITY_TOKENS


# --------------------------------------------------------------- whose words
def test_an_answer_depends_on_everybody_the_model_heard():
    talk = Conversation()
    talk.heard([CAROL])  # Her words were sent, but not transcribed yet.
    talk.record("user", "I am ill", speakers=[ALICE], now=0)
    talk.record("assistant", "Get well.", now=1)
    talk.record("user", "Both", speakers=[ALICE, BOB], now=2)
    talk.record("assistant", "Sure.", now=3)
    assert [line.people for line in talk.lines] == [
        {ALICE},
        {ALICE, CAROL},
        {ALICE, BOB},
        {ALICE, BOB, CAROL},
    ]


def test_a_result_is_separate_from_speech_and_keeps_the_original_dependencies():
    talk = Conversation()
    talk.record("user", "ideas", speakers=[ALICE], now=0)
    talk.heard([BOB])  # No transcript yet.
    finish = talk.task_result_sink()
    settle(talk)
    talk.begin({CAROL})
    talk.heard([CAROL])
    talk.record("assistant", "Before.", now=101)
    finish(3, "  Ready.\r\nTwo changes.\r\n \r\nDetails only on the card.")
    talk.record("assistant", "After.", now=101.1)
    summary = "Result of task 3: Ready. Two changes."
    assert talk.lines[-2] == Line("assistant", summary, frozenset({ALICE, BOB}))
    assert sent(talk, {CAROL}) == ["Before.", "After."]
    assert sent(talk, {ALICE}) == ["ideas"]
    assert sent(talk, {BOB}) == []
    assert sent(talk, {ALICE, BOB}) == ["ideas", summary]


def test_a_long_result_is_bounded_and_does_not_extend_the_conversation():
    talk = Conversation()
    talk.heard([ALICE])
    finish = talk.task_result_sink()
    settle(talk, now=1)
    finish(41, "好" * 12000)
    (line,) = talk.lines
    assert line.text.startswith("Result of task 41: 好") and line.text.endswith("…")
    assert len(line.text) <= 420
    assert talk.expired(2 + TTL, TTL)


def test_a_line_goes_to_a_vendor_only_with_the_consent_of_all_it_depends_on():
    talk = Conversation()
    talk.record("user", "from alice", speakers=[ALICE], now=0)
    talk.record("assistant", "to alice", now=1)
    settle(talk, now=2)
    talk.begin({ALICE, BOB, CAROL})
    talk.record("user", "from bob", speakers=[BOB], now=3)
    talk.record("assistant", "to both", now=4)
    settle(talk, now=5)
    # Another vendor: everybody has to agree again.
    assert not talk.begin(set())
    assert sent(talk, {BOB}) == ["from bob"]
    assert sent(talk, {ALICE}) == ["from alice", "to alice"]
    # What waited is not lost, and nothing was reordered.
    everything = ["from alice", "to alice", "from bob", "to both"]
    assert sent(talk, {ALICE, BOB}) == everything


def test_an_answer_that_knows_the_earlier_lines_depends_on_their_people():
    talk = Conversation()
    talk.record("user", "secret", speakers=[ALICE], now=0)
    settle(talk, now=1)
    talk.begin({ALICE, BOB})
    talk.record("user", "what did she say?", speakers=[BOB], now=2)
    talk.record("assistant", "secret", now=3)
    assert talk.lines[-1].people == {ALICE, BOB}
    settle(talk, now=4)
    # A connection that never got her words does not depend on her.
    talk.begin({BOB})
    talk.record("assistant", "hello", now=5)
    assert talk.lines[-1].people == {BOB}


@pytest.mark.parametrize("finalized", [False, True])
def test_a_connection_starts_with_only_the_text_even_after_an_unclean_end(finalized):
    talk = Conversation()
    talk.heard([CAROL])  # No transcript came back from her audio.
    talk.record("user", "hello", speakers=[ALICE], now=50)
    settle(talk, finalized=finalized)
    assert talk.begin({ALICE, BOB, CAROL}) == (ContinuityMessage("user", "hello"),)
    talk.record("assistant", "Hello!", now=101)
    assert talk.lines[-1].people == {ALICE}


def test_a_line_always_has_a_speaker():
    talk = Conversation()
    with pytest.raises(ValueError):
        talk.record("user", "from nobody")
    talk.record("user", "from alice", speakers=iter([ALICE]))
    settle(talk)
    assert not sent(talk, {BOB})


@pytest.mark.parametrize("seed", range(20))
def test_no_vendor_ever_gets_words_without_consent(seed):
    """Track what each connection really knows, independently of the ledger."""
    rng = random.Random(seed)
    people = (ALICE, BOB, CAROL)
    memory = ConversationMemory()
    agreed = set()
    whose: dict[str, set[int]] = {}  # Every line, and whose words it really holds.
    for call in range(120):
        now = call * 100.0
        match rng.randrange(8):
            case 0:
                agreed.clear()
            case 1:
                memory.forget()
                whose.clear()
        speaker = rng.choice(people)
        agreed.add(speaker)
        talk = memory.current
        told = sent(talk, agreed)
        assert told == [t for t in texts(talk) if whose[t] <= agreed]
        knows = {person for t in told for person in whose[t]}
        assert knows <= agreed
        talk.heard([speaker])
        knows.add(speaker)
        if rng.random() < 0.7:  # Otherwise no transcript came.
            whose[f"u{call}"] = {speaker}
            talk.record("user", f"u{call}", speakers=[speaker], now=now)
        if rng.random() < 0.8:
            whose[f"a{call}"] = set(knows)
            talk.record("assistant", f"a{call}", now=now + 1)
        settle(talk, now=now + 2)


# --------------------------------------------------------------- forgetting
def test_nobody_can_write_into_a_forgotten_conversation():
    memory = ConversationMemory()
    old = memory.current
    old.record("user", "secret", speakers=[ALICE], now=0)
    assert memory.forget() and not memory.forget()
    old.record("assistant", "late", now=1)  # Its connection still closes.
    settle(old)
    assert not old and not old.begin({ALICE})
    assert memory.current is not old and not memory.current


@pytest.mark.parametrize("field", ["local_reason", "server_reason"])
def test_what_the_vendor_refused_for_its_content_is_not_sent_again(field):
    memory = ConversationMemory()
    talk = memory.current
    talk.record("user", "hello", speakers=[ALICE], now=0)
    settle(talk, **{field: "content"})
    assert not memory.current


def test_a_long_pause_ends_a_conversation():
    talk = Conversation()
    assert not talk.expired(10**9, TTL)  # There is nothing to expire.
    talk.record("user", "hello", speakers=[ALICE], now=50)
    settle(talk, now=100)
    assert not talk.expired(100 + TTL, TTL)
    assert talk.expired(100 + TTL + 0.01, TTL)
