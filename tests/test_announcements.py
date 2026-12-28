"""A task's audience is not the roster of the current call."""

import pytest

from src.bot.session.announcements import KEEP_S, Announcements
from src.bot.session.conversation_memory import Conversation, Line
from src.core.consent import ConsentRegistry
from tests.support.live_harness import FakeClock
from tests.support.shared_call import ALICE, BOB, CAROL


@pytest.fixture
def desk():
    consent, clock = ConsentRegistry(), FakeClock()
    return consent, clock, Announcements(consent, clock)


def test_only_a_word_depends_on_the_exact_ear(desk):
    consent, _, news = desk
    ear = consent.grant(ALICE)
    consent.join_call(ALICE, ear_token=ear.token)
    consent.join_call(BOB, ear_token=consent.grant(BOB).token)
    consent.join_call(BOB)
    ticket = news.expect(Conversation())
    assert ticket.audience == {ALICE: ear.token, BOB: None}
    consent.leave_call_sync(ALICE)
    assert ALICE in ticket.audience
    consent.revoke_all_grants_sync()
    new = consent.grant(ALICE)
    assert ticket.audience == {BOB: None}
    news.joined(ALICE, new.token)
    news.ear_off(ear)
    assert ticket.audience[ALICE] == new.token
    news.joined(ALICE, None)
    news.joined(ALICE, new.token)
    consent.revoke_sync(ALICE)
    assert ticket.audience == {ALICE: None, BOB: None}


def test_only_joining_before_the_result_can_give_an_empty_ticket_an_audience(desk):
    _, _, news = desk
    talk = Conversation()
    first, second = news.expect(talk), news.expect(talk)
    first.result("Card only")
    news.close(first)
    news.joined(CAROL, None)
    second.result("Say this")
    news.close(second)
    assert [line.text for line in talk.lines] == ["Card only", "Say this"]
    item = news.peek()
    assert item.ticket is second and item.line is talk.lines[1]
    assert news.opt_out(CAROL) and not news.opt_out(CAROL)
    news.joined(CAROL, None)
    assert not news.valid(item) and news.peek() is None


def test_claim_and_return_keep_order_but_never_revive_an_expired_item(desk):
    consent, clock, news = desk
    consent.join_call(BOB)
    ticket = news.expect(Conversation())
    a = ticket.say(Line("assistant", "A"))
    clock.advance(1)
    b = ticket.say(Line("assistant", "B"))
    assert news.take(a) and not news.take(a) and news.peek() is b
    news.give_back(a)
    assert news.peek() is a and news.take(a)
    clock.advance(KEEP_S - 1)
    assert news.peek() is b and not news.valid(a)
    news.give_back(a)
    assert news.peek() is b
    news.done(b, "sent")
    assert news.peek() is None


def test_overflow_preserves_the_audience_of_a_claimed_line(desk):
    consent, _, news = desk
    consent.join_call(ALICE)
    talk = Conversation()
    ticket = news.expect(talk)
    first = ticket.say(Line("assistant", "first"))
    news.close(ticket)
    assert news.take(first)
    consent.leave_call_sync(ALICE)
    consent.join_call(BOB)
    for i in range(8):
        news.expect(talk).say(Line("assistant", str(i)))
    assert news.valid(first) and news.peek().line.text == "1"
    assert news.opt_out(ALICE) and not news.valid(first)


def test_forget_blocks_pending_claimed_and_late_lines(desk):
    consent, _, news = desk
    consent.join_call(ALICE)
    talk = Conversation()
    ticket = news.expect(talk)
    item = ticket.say(Line("assistant", "A"))
    assert news.take(item)
    ticket.result("B")
    news.forget()
    talk.forget()
    ticket.result("late")
    news.give_back(item)
    assert not news.valid(item) and not talk.lines and news.peek() is None
    assert not news.opt_out(ALICE)


def test_eight_items_at_most_and_one_safe_log_per_departure(desk, caplog):
    caplog.set_level("INFO")
    consent, clock, news = desk
    consent.join_call(ALICE)
    talk = Conversation()
    items = [news.expect(talk).say(Line("assistant", f"secret {i}")) for i in range(9)]
    assert news.peek() is items[1] and not news.valid(items[0])
    clock.advance(2)
    talk.forget()
    assert news.peek() is None
    news.done(items[1], "late")
    assert caplog.text.count("waited_s=") == 9 and "secret" not in caplog.text
