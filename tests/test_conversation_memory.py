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
FP = "fp-v1"
CLOSED = WindowCloseResult(
    session_id="sess_1",
    local_reason="idle",
    server_reason="close_requested",
    finalized=True,
    stored=True,
    quarantined=False,
    usage_seconds=12.0,
)


def settle(talk, now=100.0, epoch=0, **changes):
    talk.settle(
        replace(CLOSED, **changes),
        config_fingerprint=FP,
        disclosure_epoch=epoch,
        now=now,
    )


def plan(talk, agreed=frozenset({ALICE, BOB, CAROL}), store=True, fp=FP, epoch=0):
    return talk.plan(
        agreed=frozenset(agreed),
        store=store,
        config_fingerprint=fp,
        disclosure_epoch=epoch,
    )


def texts(talk):
    return [line.text for line in talk.lines]


def sent(continuity):
    return [message.text for message in continuity.initial_input]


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


def test_a_line_goes_to_a_vendor_only_with_the_consent_of_all_it_depends_on():
    talk = Conversation()
    talk.record("user", "from alice", speakers=[ALICE], now=0)
    talk.record("assistant", "to alice", now=1)
    settle(talk, now=2)
    plan(talk)
    talk.record("user", "from bob", speakers=[BOB], now=3)
    talk.record("assistant", "to both", now=4)
    settle(talk, now=5, epoch=0)
    # Another vendor: everybody has to agree again.
    assert plan(talk, agreed=(), epoch=1).mode == "fresh"
    assert sent(plan(talk, agreed={BOB}, epoch=1)) == ["from bob"]
    assert sent(plan(talk, agreed={ALICE}, epoch=1)) == ["from alice", "to alice"]
    # What waited is not lost, and nothing was reordered.
    everything = ["from alice", "to alice", "from bob", "to both"]
    assert sent(plan(talk, agreed={ALICE, BOB}, epoch=1)) == everything


def test_an_answer_that_knows_the_earlier_lines_depends_on_their_people():
    talk = Conversation()
    talk.record("user", "secret", speakers=[ALICE], now=0)
    settle(talk, now=1)
    plan(talk, agreed={ALICE, BOB})
    talk.record("user", "what did she say?", speakers=[BOB], now=2)
    talk.record("assistant", "secret", now=3)
    assert talk.lines[-1].people == {ALICE, BOB}
    settle(talk, now=4)
    # A connection that never got her words does not depend on her.
    plan(talk, agreed={BOB}, epoch=1)
    talk.record("assistant", "hello", now=5)
    assert talk.lines[-1].people == {BOB}


# --------------------------------------------------------------- stored copies
def test_a_stored_copy_goes_on_with_the_text_as_a_fallback():
    talk = Conversation()
    talk.record("user", "remember the blue key", speakers=[ALICE], now=50)
    talk.record("assistant", "Noted.", now=51)
    settle(talk)
    assert plan(talk) == replace(
        plan(talk),
        mode="fork",
        fork_session_id="sess_1",
        store=True,
        config_fingerprint=FP,
        initial_input=(
            ContinuityMessage("user", "remember the blue key"),
            ContinuityMessage("assistant", "Noted."),
        ),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"stored": False},
        {"finalized": False},
        {"server_reason": "error"},
        {"server_reason": None},
        {"session_id": None},
        {"quarantined": True},
    ],
)
def test_after_an_unclean_end_only_the_text_goes_on(changes):
    talk = Conversation()
    talk.record("user", "hello", speakers=[ALICE], now=50)
    settle(talk, **changes)
    assert plan(talk).mode == "input" and talk.session_id is None


@pytest.mark.parametrize(
    "changes", [{"store": False}, {"fp": "other settings"}, {"epoch": 1}]
)
def test_a_stored_copy_never_crosses_other_settings_or_terms(changes):
    talk = Conversation()
    talk.record("user", "hello", speakers=[ALICE], now=50)
    settle(talk, server_reason="expired")
    assert plan(talk).mode == "fork"
    continuity = plan(talk, **changes)
    assert continuity.mode == "input" and continuity.fork_session_id is None


def test_a_refused_copy_leaves_the_text():
    talk = Conversation()
    talk.record("user", "hello", speakers=[ALICE], now=50)
    settle(talk)
    talk.drop_session_id()
    assert plan(talk).mode == "input"


def test_a_stored_copy_without_words_can_go_on():
    talk = Conversation()
    settle(talk)
    assert talk and plan(talk).mode == "fork"
    empty = Conversation()
    settle(empty, stored=False)
    assert not empty and plan(empty).mode == "fresh"


def test_an_answer_from_a_stored_copy_depends_on_everybody_it_heard():
    talk = Conversation()
    talk.heard([ALICE])  # Her audio was sent, but no transcript came back.
    settle(talk)
    assert plan(talk).mode == "fork"
    talk.heard([BOB])
    talk.record("assistant", "echo of alice", now=101)
    settle(talk)
    assert not sent(plan(talk, agreed={BOB}, epoch=1))
    assert sent(plan(talk, agreed={ALICE, BOB}, epoch=1)) == ["echo of alice"]


def test_a_stored_copy_that_misses_a_line_is_left_once_its_speaker_agrees():
    talk = Conversation()
    talk.record("user", "from alice", speakers=[ALICE], now=0)
    settle(talk, stored=False)
    assert plan(talk, agreed={BOB}, epoch=1).mode == "fresh"
    talk.record("user", "from bob", speakers=[BOB], now=10)
    settle(talk, epoch=1)
    assert plan(talk, agreed={BOB}, epoch=1).mode == "fork"
    talk.record("assistant", "to bob", now=20)  # It knows nothing of Alice.
    assert talk.lines[-1].people == {BOB}
    settle(talk, epoch=1)
    continuity = plan(talk, agreed={ALICE, BOB}, epoch=1)
    assert continuity.mode == "input"
    assert sent(continuity) == ["from alice", "from bob", "to bob"]


def test_a_line_always_has_a_speaker():
    talk = Conversation()
    with pytest.raises(ValueError):
        talk.record("user", "from nobody")
    talk.record("user", "from alice", speakers=iter([ALICE]))
    settle(talk)
    assert not sent(plan(talk, agreed={BOB}, epoch=1))


@pytest.mark.parametrize("seed", range(20))
def test_no_vendor_ever_gets_words_without_consent(seed):
    """Plays the vendor: what each connection and stored copy really knows."""
    rng = random.Random(seed)
    people = (ALICE, BOB, CAROL)
    memory, copies = ConversationMemory(), {}
    agreed, epoch, said, forks, late = set(), 0, 0, 0, 0
    whose: dict[str, set[int]] = {}  # Every line, and whose words it really holds.
    for call in range(120):
        now = call * 100.0
        match rng.randrange(8):
            case 0:
                agreed, epoch = set(), epoch + 1
            case 1:
                memory.forget()
                whose.clear()
        speaker = rng.choice(people)
        agreed.add(speaker)
        talk = memory.current
        continuity = plan(talk, agreed=agreed, epoch=epoch)
        if fork := continuity.fork_session_id:
            forks += 1
            knows, of_epoch, had = copies[fork]
            assert of_epoch == epoch
            may_know = {t for t, who in whose.items() if who <= agreed}
            assert may_know <= had | {t for t in whose if t not in texts(talk)}
            told = set(had)
        else:
            knows, told = set(), set(sent(continuity))
            assert told <= whose.keys()  # Nothing from before the last clear.
            for text in told:
                knows |= whose[text]
        assert knows <= agreed
        talk.heard([speaker])
        knows = knows | {speaker}
        if rng.random() < 0.7:  # Otherwise no transcript came.
            whose[f"u{said}"] = {speaker}
            talk.record("user", f"u{said}", speakers=[speaker], now=now)
            told.add(f"u{said}")
        if rng.random() < 0.8:
            whose[f"a{said}"] = set(knows)
            talk.record("assistant", f"a{said}", now=now + 1)
            told.add(f"a{said}")
        said += 1
        name = f"sess_{call}"
        copies[name] = (knows, epoch, told)
        settle(talk, now=now + 2, epoch=epoch, session_id=name)
        late += len(texts(talk))
    assert forks > 10 and late


# --------------------------------------------------------------- forgetting
def test_nobody_can_write_into_a_forgotten_conversation():
    memory = ConversationMemory()
    old = memory.current
    old.record("user", "secret", speakers=[ALICE], now=0)
    assert memory.forget() and not memory.forget()
    old.record("assistant", "late", now=1)  # Its connection still closes.
    settle(old)
    assert not old and old.session_id is None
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
