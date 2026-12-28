"""One conversation per session: what is kept, for whom, and what starts a call."""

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

CLOSED = WindowCloseResult(
    session_id="sess_1",
    local_reason="idle",
    server_reason="close_requested",
    finalized=True,
    quarantined=False,
    usage_seconds=12.0,
)


def settle(talk, **changes):
    talk.settle(replace(CLOSED, **changes))


def texts(talk):
    return [line.text for line in talk.lines]


# --------------------------------------------------------------- lines
def test_a_line_ends_with_a_pause_or_another_voice():
    talk = Conversation()
    talk.record("user", "Hello", now=0.0)
    talk.record("user", " there,", now=0.5)
    talk.record("user", " ", now=1.0)
    talk.record("user", "friend", now=1.0 + SEGMENT_GAP_S)  # Exactly on the limit.
    talk.record("assistant", "Hi.", now=2.3)
    talk.record("assistant", " Yes?", now=2.3 + SEGMENT_GAP_S + 0.001)
    assert [(line.role, line.text) for line in talk.lines] == [
        ("user", "Hello there, friend"),
        ("assistant", "Hi."),
        ("assistant", "Yes?"),
    ]


def test_spaces_alone_never_start_a_line():
    talk = Conversation()
    talk.record("user", "   ", now=0.0)
    talk.record("user", "", now=0.1)
    assert not talk
    talk.record("user", "hi", now=0.2)
    talk.record("assistant", "  \n", now=0.3)
    talk.record("user", " again", now=0.4)
    assert texts(talk) == ["hi again"]


# --------------------------------------------------------------- limits
def test_estimate_tokens_is_conservative_for_cjk():
    assert [estimate_tokens(t) for t in ("", "abc", "abcd", "你好世界")] == [1, 1, 2, 4]


def test_the_oldest_lines_go_first():
    talk = Conversation()
    for i in range(MAX_CONTINUITY_MESSAGES + 40):
        role = "user" if i % 2 == 0 else "assistant"
        talk.record(role, f"m{i}", now=i * 0.01)
    settle(talk)
    assert len(talk.lines) == MAX_CONTINUITY_MESSAGES
    assert texts(talk)[0] == "m40"
    assert texts(talk)[-1] == f"m{MAX_CONTINUITY_MESSAGES + 39}"


@pytest.mark.parametrize("unit", ["word ", "語"])
def test_the_token_limit_holds(unit):
    talk = Conversation()
    for i in range(60):
        role = "user" if i % 2 == 0 else "assistant"
        talk.record(role, f"{i}:" + unit * 300, now=i * 0.01)
    kept = texts(talk)
    assert sum(map(estimate_tokens, kept)) <= MAX_CONTINUITY_TOKENS + 400  # Open line.
    settle(talk)
    kept = texts(talk)
    assert sum(map(estimate_tokens, kept)) <= MAX_CONTINUITY_TOKENS
    assert kept[-1].startswith("59:") and not any(t.startswith("0:") for t in kept)


def test_one_line_over_the_limit_keeps_its_end():
    giant = "x" * 30000 + "TAIL"
    (kept,) = bound_lines([Line("user", "a" * 9000), Line("assistant", giant)])
    assert kept.text.endswith("TAIL")
    assert estimate_tokens(kept.text) <= MAX_CONTINUITY_TOKENS


@pytest.mark.parametrize("delta", ["漢字漢字漢字", "漢" * 9000])
def test_a_line_that_never_ends_stays_bounded(delta):
    talk = Conversation()
    for i in range(2000 if len(delta) < 100 else 3):
        talk.record("assistant", delta, now=i * 0.001)
    assert estimate_tokens(texts(talk)[0]) <= MAX_CONTINUITY_TOKENS


@pytest.mark.parametrize("role", ["assistant", "user"])
@pytest.mark.parametrize("confirmed", [False, True])
@pytest.mark.parametrize("sealed", [False, True])
def test_only_confirmation_can_reorder_a_result_during_speech(role, confirmed, sealed):
    talk = Conversation()
    talk.record(role, "Order AB", now=0)
    position = talk.reserve_typed()
    talk.task_result_sink()("Task result")
    talk.record(role, "123", now=0.1)
    if sealed:
        settle(talk)
    assert texts(talk) == ["Task result", "Order AB123"]
    if confirmed:
        talk.typed("Hello", position)
        assert texts(talk) == ["Order AB123", "Hello", "Task result"]
    snapshot = talk.lines
    assert talk.begin() == snapshot


def test_a_result_is_separate_from_speech():
    talk = Conversation()
    talk.record("user", "ideas", now=0)
    finish = talk.task_result_sink()
    settle(talk)
    talk.begin()
    talk.record("assistant", "It is sunny", now=101)
    summary = 'Result of task 3 ("Count files"): Four files.'
    finish(summary)
    talk.record("assistant", " and warm.", now=101.1)
    assert talk.lines[-2] == Line("assistant", summary)
    assert [m.text for m in talk.begin()] == ["ideas", summary, "It is sunny and warm."]


@pytest.mark.parametrize("finalized", [False, True])
def test_a_connection_starts_with_only_the_text_even_after_an_unclean_end(finalized):
    talk = Conversation()
    talk.record("user", "hello", now=50)
    settle(talk, finalized=finalized)
    assert talk.begin() == (ContinuityMessage("user", "hello"),)


# --------------------------------------------------------------- forgetting
def test_nobody_can_write_into_a_forgotten_conversation():
    memory = ConversationMemory()
    old = memory.current
    old.record("user", "secret", now=0)
    assert memory.forget() and not memory.forget()
    old.record("assistant", "late", now=1)  # Its connection still closes.
    settle(old)
    assert not old and not old.begin()
    assert memory.current is not old and not memory.current


@pytest.mark.parametrize("field", ["local_reason", "server_reason"])
def test_what_the_vendor_refused_for_its_content_is_not_sent_again(field):
    memory = ConversationMemory()
    talk = memory.current
    talk.record("user", "hello", now=0)
    settle(talk, **{field: "content"})
    assert not memory.current
