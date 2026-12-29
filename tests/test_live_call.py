"""The shared call: who is in it, whose voice is sent, and the one connection."""

import asyncio
import os
import random
import threading
import time
from contextlib import asynccontextmanager

import pytest

from src.bot.session.live_call import CallFailed, CostReminder, WakeWord
from src.bot.session.call_settings import LiveWindowState as S
from src.bot.tasks.task_board import TaskDecision
from src.ai_services.events import (
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    WindowHealthEvent,
)
from src.audio.contracts import CallChunk
from src.exceptions import AIConnectionError, ConfigurationError
from tests.support.ingress import write
from tests.support.shared_call import ALICE, BOB, CAROL, CallHarness
from tests.support.stack import VOICE

pytestmark = pytest.mark.asyncio
START = int(os.getenv("VCAI_FUZZ_START", "0"))
SEEDS = range(START, START + int(os.getenv("VCAI_FUZZ_SEEDS", "40")))


@asynccontextmanager
async def call(*, tasks=None, **kwargs):
    h = CallHarness(board=tasks, **kwargs)
    if tasks:
        tasks.h = h
    try:
        yield h
        h.check()
    finally:
        await h.close()


# ------------------------------------------------------------------ joining
@pytest.mark.parametrize("way", ["button", "word"])
async def test_nobody_is_told_they_are_in_before_they_are(way):
    async with call() as h:
        h.vendor.may_open.clear()
        outcome = h.join(ALICE, way)
        await h.talk(ALICE)
        assert h.call.state is S.OPENING and not outcome.done()
        h.vendor.may_open.set()
        await h.settle()
        assert outcome.result() == "joined" and h.call.state is S.ACTIVE
        assert h.session.voices == {ALICE}  # What was said meanwhile came along.


async def test_the_second_person_joins_the_same_connection():
    async with call() as h:
        await h.joined(ALICE, BOB)
        await h.talk(ALICE, BOB)
        assert len(h.vendor.sessions) == 1 and h.session.voices == {ALICE, BOB}


async def test_only_people_in_the_call_are_heard():
    async with call() as h:
        h.consent.grant(BOB)  # Bob's 👂 only waits for the wake word.
        await h.joined(ALICE)
        await h.talk(ALICE, BOB, CAROL)
        assert h.session.voices == {ALICE}


async def test_joining_again_changes_nothing_but_the_silence_time():
    async with call() as h:
        await h.joined(ALICE, way="word")
        permit = h.consent.snapshot.calls[ALICE]
        await h.let(20)
        assert h.join(ALICE, "word").result() == "again"
        await h.let(20)
        assert h.people == {ALICE} and h.consent.snapshot.calls[ALICE] is permit


@pytest.mark.parametrize("why", ["absent", "denied", "no_capture"])
async def test_who_cannot_be_heard_does_not_join(why):
    async with call() as h:
        word = WakeWord(99) if why == "denied" else None
        if why == "absent":
            h.present.clear()
        elif why == "no_capture":
            h.call.detach_capture()
        assert h.join(ALICE, word=word).result() == why
        await h.settle()
        assert not h.people and not h.vendor.sessions and not h.vendor.opening


@pytest.mark.parametrize(
    ("error", "retry"),
    [
        (TimeoutError(), True),
        (ConnectionResetError(), True),
        (OSError(), False),
        (AIConnectionError("no", code="insufficient_quota"), False),
        (ValueError(), False),
    ],
)
async def test_initial_retry_only_on_clear_transport_failure_preserves_reconnects(
    error, retry
):
    async with call() as h:
        opening = h.vendor.open_window
        attempts = []

        async def fail_once(**kw):
            attempts.append(kw["window_epoch"])
            if len(attempts) == 1:
                raise error
            return await opening(**kw)

        h.vendor.open_window = fail_once
        joining = h.join(ALICE)
        await h.call.wait_idle()
        assert attempts == ([1, 2] if retry else [1])
        if not retry:
            assert joining.result() == "failed"
            return
        assert joining.result() == "joined" and not h.notices
        for delay in (1, 2, 4):
            h.session.hang_up("disconnect")
            await h.let(delay)
            assert h.call.hears(ALICE)
        assert len(attempts) == 5


@pytest.mark.parametrize("remaining", [False, True])
async def test_initial_retry_requires_an_original_permit_after_cleanup(remaining):
    async with call() as h:
        opened = h.vendor.open_window
        attempts = []

        async def fail_once(**kw):
            attempts.append(kw["window_epoch"])
            if len(attempts) == 1:
                raise TimeoutError
            return await opened(**kw)

        gate = asyncio.Event()

        async def cleanup(signal):
            if attempts:
                await gate.wait()
            return True

        h.vendor.open_window = fail_once
        h.vendor.wait_for_pending_creates = cleanup
        first = h.join(ALICE)
        if remaining:
            h.join(BOB)
        await h.settle()
        assert attempts == [1] and not first.done()
        later = h.join(CAROL)
        h.call.stop_user(ALICE)
        h.join(ALICE)
        gate.set()
        await h.call.wait_idle()
        assert first.result() == "left"
        assert later.result() == ("joined" if remaining else "failed")
        assert attempts == ([1, 2] if remaining else [1])


async def test_an_unconfirmed_create_does_not_keep_callers_waiting_or_retry():
    async with call(close_timeout_s=0.05) as h:
        pending = asyncio.Event()

        async def cleanup(signal):
            if h.call.status.window_epoch == 1 and pending.is_set():
                await asyncio.Event().wait()
            return True

        async def timeout(**kw):
            pending.set()
            raise TimeoutError

        h.vendor.open_window = timeout
        h.vendor.wait_for_pending_creates = cleanup
        assert await asyncio.wait_for(h.join(ALICE), 1) == "failed"
        assert h.call.status.window_epoch == 1 and not h.people


async def test_a_call_that_cannot_open_lets_everybody_know():
    async with call() as h:
        h.vendor.may_open.clear()
        outcomes = [h.join(ALICE), h.join(BOB)]
        await h.settle()
        h.vendor.error = TimeoutError()
        h.vendor.may_open.set()
        await h.settle()
        assert [o.result() for o in outcomes] == ["failed", "failed"]
        await h.call.wait_idle()
        assert h.call.status.window_epoch == 2
        assert h.notices == [CallFailed("timeout", False)]
        assert h.call.state is S.STANDBY and not h.people
        h.vendor.error = None
        await h.joined(ALICE)


# ------------------------------------------------------------------ leaving
OUT = {
    "leave": lambda h: h.call.stop_user(ALICE),
    "ear": lambda h: h.consent.revoke_sync(ALICE),
    "all ears": lambda h: h.consent.revoke_all_grants_sync(),
    "left voice": lambda h: h.call.stop_user(ALICE, "member_left"),
}


@pytest.mark.parametrize("how", OUT)
async def test_who_leaves_is_silent_at_once_and_the_others_go_on(how):
    async with call() as h:
        await h.joined(ALICE, way="word")
        await h.joined(BOB)
        h.speak(ALICE, BOB, frames=16)  # Some of it still waits in the mixer.
        await h.settle()
        assert h.session.queue
        h.speak(ALICE, BOB, frames=4)
        OUT[how](h)
        assert h.session.voices == {BOB}
        await h.talk(ALICE, BOB)
        assert h.session.voices == {BOB} and h.people == {BOB}
        assert h.call.state is S.ACTIVE and not h.output.flushes


@pytest.mark.parametrize("how", OUT)
async def test_the_last_one_out_ends_the_connection_and_the_answer(how):
    async with call() as h:
        session = await h.joined(ALICE, way="word")
        OUT[how](h)
        assert not session.open and h.output.flushes
        await h.settle()
        assert h.call.state is S.STANDBY and not h.vendor.connected
        await h.talk(ALICE)
        assert len(h.vendor.sessions) == 1


async def test_the_button_outlives_the_ear():
    async with call() as h:
        await h.joined(ALICE, way="word")
        assert h.join(ALICE, "button").result() == "again"
        h.consent.revoke_sync(ALICE)
        await h.talk(ALICE)
        assert h.people == {ALICE} and h.session.voices == {ALICE}


async def test_leaving_while_it_connects_sends_nothing():
    async with call() as h:
        h.vendor.may_open.clear()
        outcome = h.join(ALICE)
        await h.talk(ALICE)
        h.call.stop_user(ALICE)
        assert outcome.result() == "left"
        await h.settle()
        assert h.call.state is S.STANDBY and not h.vendor.sessions
        assert not h.notices  # They know: they left.


async def test_joining_while_the_last_call_closes_opens_the_next_one_after_it():
    async with call() as h:
        first = await h.joined(ALICE)
        h.vendor.may_close.clear()
        h.call.stop_user(ALICE)
        await h.settle()
        outcome = h.join(BOB)
        await h.talk(BOB)
        assert not outcome.done() and h.vendor.connected == {first}
        h.vendor.may_close.set()
        await h.settle()
        assert outcome.result() == "joined"
        assert h.session is not first and h.session.voices == {BOB}


async def test_leaving_and_joining_again_sends_nothing_from_before():
    async with call() as h:
        await h.joined(ALICE, BOB)
        h.speak(ALICE, frames=16)
        await h.settle()
        h.call.stop_user(ALICE)
        old = set(h.vendor.whose)
        outcome = h.join(ALICE)
        await h.settle()
        assert outcome.result() == "joined"
        await h.talk(ALICE)
        sent = {t for c in h.session.queue for t, _ in c.voices}
        assert sent == {h.consent.snapshot.calls[ALICE].token} and not sent & old


# --------------------------------------------------- the old one is really gone
async def test_nobody_waits_for_ever_and_nobody_gets_a_second_connection():
    async with call(close_timeout_s=0.03) as h:
        await h.joined(ALICE)
        h.vendor.may_close.clear()
        h.call.stop_user(ALICE)
        waiting = h.join(BOB)
        assert await waiting == "failed"
        assert len(h.vendor.connected) == 1 and h.call.state is S.CLOSING
        assert await h.join(CAROL) == "ending"  # At once: it is still not gone.
        h.vendor.may_close.set()
        await h.settle()
        assert h.call.state is S.STANDBY
        await h.joined(BOB)
        assert len(h.vendor.connected) == 1


async def test_a_connection_that_comes_up_late_is_closed_and_nobody_is_in():
    async with call(open_timeout_s=0.03) as h:

        async def slow(*args, **kwargs):  # Nothing stops it, not even our signal.
            await h.vendor.may_open.wait()
            return await original(*args, **kwargs)

        original, h.vendor.open_window = h.vendor.open_window, slow
        h.vendor.may_open.clear()
        assert await h.join(ALICE) == "failed"
        await h.settle()
        assert h.notices == [CallFailed("timeout", False)] and not h.people
        assert await h.join(ALICE) == "ending" and h.call.state is S.CLOSING
        h.vendor.may_open.set()
        await h.call.wait_idle()
        assert h.call.state is S.STANDBY and not h.vendor.connected


async def test_a_vendor_that_listens_no_more_lets_nobody_believe_they_are_in():
    async with call() as h:
        session = await h.joined(ALICE)
        h.vendor.may_close.clear()
        session.hang_up()
        assert h.people == {ALICE} and h.call.state is S.CLOSING
        outcome = h.join(BOB)
        await h.settle()
        assert not outcome.done() and not any(p.connected for p in h.call.status.people)
        assert h.people == {ALICE, BOB} and not h.notices
        h.vendor.may_close.set()
        await h.settle()
        assert outcome.result() == "joined" and h.session is not session


async def test_clearing_makes_an_ordinary_end_a_hard_one():
    async with call() as h:
        session = await h.joined(ALICE)
        h.vendor.may_close.clear()
        h.call.stop_user(ALICE)
        await h.settle()
        assert not session.quarantined
        h.call.forget()
        assert session.quarantined
    async with call() as h:
        session = await h.joined(ALICE)
        h.call.on_disconnect()
        assert session.quarantined


async def test_saying_the_word_while_it_starts_over_is_answered_when_it_works():
    async with call() as h:
        await h.joined(ALICE, way="word")
        h.vendor.may_open.clear()
        h.call.forget()
        again = h.join(ALICE, "word")
        await h.settle()
        assert not again.done()
        h.vendor.may_open.set()
        await h.settle()
        assert again.result() == "again"


@pytest.mark.parametrize("why", ["storage", "cancelled"])
async def test_the_real_reason_is_told_when_it_does_not_open(why):
    async with call() as h:

        async def fail(*, events, window_epoch, **kwargs):
            if why == "storage":
                events(WindowHealthEvent(window_epoch, 1, "open_failed", "storage"))
                raise RuntimeError
            raise asyncio.CancelledError

        h.vendor.open_window = fail
        outcome = h.join(ALICE)
        await h.call.wait_idle()
        await h.settle()
        assert outcome.result() == "failed" and not h.people
        category = "storage" if why == "storage" else "connection"
        assert h.notices == [CallFailed(category, False)]
        assert h.call.state is S.STANDBY


# ------------------------------------------------------------ nobody is heard
@pytest.mark.parametrize("how", ["reader", "listening"])
async def test_without_ears_there_is_no_call(how):
    async with call() as h:
        session = await h.joined(ALICE, BOB)
        h.speak(ALICE)
        if how == "reader":
            h.mixer.close()
        else:
            h.call._roster.heard = None  # The next chunk raises.
        await h.settle()
        assert not h.people and not h.call.has_capture and not session.open
        assert {n.reason for n in h.notices} == {"voice_lost"}
        assert h.join(ALICE).result() == "no_capture"


async def test_nothing_begins_once_it_shuts_down():
    async with call() as h:
        await h.joined(ALICE)
        h.vendor.may_close.clear()
        first = asyncio.create_task(h.call.shutdown())
        await h.settle()
        h.attach()
        assert h.join(BOB).result() == "no_capture"
        first.cancel()  # Whoever asked is gone, the shutdown is not.
        await h.settle()
        second = asyncio.create_task(h.call.shutdown())
        await h.settle()
        assert not second.done()
        h.vendor.may_close.set()
        await second
        assert len(h.vendor.sessions) == 1 and not h.vendor.connected


async def test_a_call_that_ends_too_slowly_writes_nothing_afterwards():
    async with call(close_timeout_s=-4.95) as h:  # Plus the 5 s.
        session = await h.joined(ALICE)
        await h.talk(ALICE)
        h.vendor.may_close.clear()
        await h.call.shutdown()
        assert h.vendor.connected  # The provider still works on it.
        session.say("user", "late")
        h.vendor.may_close.set()
        await h.settle()
        assert not h.memory.current and h.call.state is S.STANDBY


# ------------------------------------------------------- those who are told
async def test_one_who_stops_waiting_does_not_spoil_it_for_the_other():
    async with call() as h:
        h.vendor.may_open.clear()
        first, second = h.join(ALICE), h.join(ALICE)
        first.cancel()
        h.vendor.may_open.set()
        await h.settle()
        assert second.result() == "joined"


async def test_a_listener_that_fails_changes_nothing_about_the_call():
    async with call() as h:

        def fail(_):
            raise RuntimeError

        h.call._on_notice = fail
        await h.joined(ALICE, BOB)
        h.call.stop_user(ALICE)
        await h.settle()
        assert h.people == {BOB} and h.session.open
        assert [p.user_id for p in h.statuses[-1].people] == [BOB]


async def test_the_status_says_how_somebody_joined():
    async with call() as h:
        await h.joined(ALICE, way="word")
        assert h.statuses[-1].people[0].way == "word"
        h.join(ALICE, "button")
        await h.settle()
        assert h.statuses[-1].people[0].way == "button"


async def test_every_request_for_a_tool_is_answered_once():
    async with call() as h:
        session = await h.joined(ALICE, way="word")
        ids = session.window_epoch, session.socket_epoch
        calls = ToolCall("a", "post_card", "{}"), ToolCall("b", "post_card", "{}")
        session.events(ToolBatchRequestedEvent(*ids, "batch", "d", "r", calls))
        await h.settle()
        assert session.outputs == [("batch", ["a", "b"])]
        await h.let(31)
        assert not h.people  # Nothing is awaited, so silence counts.


class Tasks:
    def __init__(self):
        from src.core.preferences import GuildSettings
        from types import SimpleNamespace

        self.settings = SimpleNamespace(current=GuildSettings())
        self.done = {}

    def targets(self):
        return {}

    admission = object()

    def remind(self, link, connection, playing):
        assert link is self.h.news

    def refresh(self, link, *, keep_audience):
        assert link is self.h.news

    def submit_tool(self, call, *, fresh_speech, targets, voice_users, link, admission):
        if not fresh_speech:
            return TaskDecision("Ask again by voice")
        if call.call_id in self.done:
            return TaskDecision("Already running")
        ticket = self.h.news.expect(self.h.memory.current)

        def finish(line):
            ticket.result(line)
            self.h.news.close(ticket)

        self.done[call.call_id] = finish
        return TaskDecision("Accepted", accepted=True, spends_speech=True)


async def test_all_tasks_for_one_utterance_share_its_speech_but_not_the_next_request():
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE, BOB)
        session.request("no-voice", "a")
        await h.talk(ALICE)
        session.request("one", "a", "b", "c")
        session.request("one", "a", batch="repeat")
        session.answered("one")
        session.request("two", "d")
        await h.settle()
        assert list(tasks.done) == ["a", "b", "c"]
        assert session.replies == [
            "Ask again by voice",
            "Accepted",
            "Accepted",
            "Accepted",
            "Already running",
            "Ask again by voice",
        ]
        await h.talk(BOB)
        session.request("three", "d")
        assert "d" in tasks.done


@pytest.mark.parametrize("overlap", [False, True], ids=["and-also", "friends-talking"])
async def test_more_speech_allows_a_second_request_without_a_gap(overlap):
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE, BOB)
        h.speak(ALICE, frames=24)
        await h.settle()
        session.request("one", "write notes")
        session.answered("one")
        if overlap:
            for _ in range(30):
                h.speak(ALICE, BOB, frames=50)
                await h.settle()
        else:
            h.speak(ALICE, frames=16)
            await h.settle()
        session.request("two", "add a reminder")
        assert list(tasks.done) == ["write notes", "add a reminder"]


async def test_a_click_and_the_vad_tail_do_not_authorize_work():
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE)
        token = h.consent.snapshot.calls[ALICE].token
        sound, vad = ((token, VOICE[0]),), frozenset({token})
        for _ in range(5):
            h.mixer.chunks.push(CallChunk(sound, len(VOICE[0])))
        h.mixer.chunks.push(CallChunk(sound, len(VOICE[0]), vad))
        for _ in range(5):
            h.mixer.chunks.push(CallChunk((), len(VOICE[0]), vad))
        await h.settle()
        session.request("noise", "write notes")
        await h.settle()
        assert not tasks.done and session.replies == ["Ask again by voice"]


@pytest.mark.parametrize("lost", ["link", "member"])
async def test_a_tool_just_after_losing_the_link_or_listener_starts_nothing(lost):
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE)
        await h.talk(ALICE)
        if lost == "link":
            h.link_ok = False
        else:
            h.present.remove(ALICE)
        session.request("one", "write notes")
        await h.settle()
        assert not tasks.done
        if lost == "link":
            assert h.people == {ALICE} and session.open
            (answer,) = session.replies
            assert "Nothing was done" in answer
            before = len(session.queue)
            await h.talk(ALICE)
            assert len(session.queue) == before
            h.link_ok = True
            await h.let(1)
            assert h.call.hears(ALICE) and not tasks.done
        else:
            assert not h.people


async def test_a_late_function_does_not_use_the_next_speakers_words():
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE, BOB)
        await h.talk(ALICE)
        session.request("one", "a")
        session.answered("one")
        session.events(
            DelegationStartedEvent(
                session.window_epoch, 1, "late", "late", "responses", 0
            )
        )
        await h.talk(BOB)
        session.request("late", "not-bobs", batch="late-batch")
        session.request("two", "b")
        assert list(tasks.done) == ["a", "b"]


async def test_results_wait_for_an_owed_answer_and_playback_then_take_turns():
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE, BOB, way="word")
        await h.talk(ALICE)
        session.request("one", "a", "b")
        h.consent.revoke_sync(ALICE)
        assert h.people == {BOB}
        tasks.done["a"]("Notes at /a/b. See card.")
        tasks.done["b"]("Done.")
        await h.let(5)
        assert not session.announcements  # The acknowledgement is still owed.
        h.output.state = "playing"
        session.answered("one")
        await h.talk(BOB)
        await h.let(5)
        assert not session.announcements
        h.output.state = "idle"
        await h.let(4)
        assert session.announcements == ["Notes at /a/b. See card."]
        await h.let(9)
        assert len(session.announcements) == 1
        await h.let(1)
        assert session.announcements[1:] == ["Done."]
        session.request("unasked", "c")
        assert "c" not in tasks.done


async def test_announcement_does_not_spend_the_first_40ms_after_a_pause():
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE)
        ticket = h.news.expect(h.memory.current)
        session.may_announce.clear()
        ticket.result("Ready")
        await h.let(5)
        token = h.consent.snapshot.calls[ALICE].token
        chunk = CallChunk(((token, VOICE[0]),), len(VOICE[0]), frozenset({token}))
        h.mixer.chunks.push(chunk)
        await h.settle()
        session.may_announce.set()
        await h.settle()
        assert session.announcements == ["Ready"]
        for _ in range(4):
            h.mixer.chunks.push(chunk)
        await h.settle()
        session.request("more", "exactly 200 ms")
        assert "exactly 200 ms" in tasks.done


@pytest.mark.parametrize("interrupt", ["speech", "search", "playback", "link"])
async def test_an_announcement_rechecks_the_call_and_speech_credit_at_write(interrupt):
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        session = await h.joined(ALICE)
        await h.talk(ALICE)
        session.request("one", "a")
        session.answered("one")
        session.may_announce.clear()
        tasks.done["a"]("Ready")
        await h.let(5)
        if interrupt == "speech":
            h.speak(ALICE, frames=20)
        elif interrupt == "link":
            h.link_ok = False
        elif interrupt == "search":
            session.request("search")
        else:
            h.output.state = "playing"
        await h.settle()
        session.may_announce.set()
        await h.settle()
        if interrupt == "speech":
            assert session.announcements == ["Ready"]
            session.request("more", "b")
            assert "b" in tasks.done
            return
        assert not session.announcements
        if interrupt == "link":
            assert h.people == {ALICE} and session.open
            h.link_ok = True
        if interrupt == "search":
            session.answered("search")
        h.output.state = "idle"
        await h.talk()
        await h.let(4)
        assert session.announcements == ["Ready"]


async def test_a_failed_write_is_not_repeated_or_logged_as_sent(caplog):
    caplog.set_level("INFO")
    attempts = []

    async def fail(text, *, can_publish):
        assert can_publish()
        attempts.append(text)
        raise OSError("SECRET")

    tasks = Tasks()
    async with call(tasks=tasks) as h:
        first = await h.joined(ALICE)
        await h.talk(ALICE)
        first.request("one", "SECRET")
        first.answered("one")
        first.announce = fail
        tasks.done["SECRET"]("SECRET result")
        await h.let(5)
        await h.let(5)
        first.hang_up("disconnect")
        await h.let(2)
        await h.let(5)
        assert attempts == ["SECRET result"] and not h.session.announcements
        assert caplog.text.count("task result unknown") == 1
        assert "task result sent" not in caplog.text and "SECRET" not in caplog.text


@pytest.mark.parametrize("when", ["waiting", "sending", "sent"])
async def test_results_cross_a_reconnect_once_and_history_is_not_fresh_speech(when):
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        first = await h.joined(ALICE)
        await h.talk(ALICE)
        first.request("one", "a")
        first.answered("one")
        if when != "waiting":
            if when == "sending":
                first.may_announce.clear()
            tasks.done["a"]("Finished.")
            await h.let(5)
        first.hang_up("disconnect")
        if when == "waiting":
            tasks.done["a"]("Finished.")
        first.may_announce.set()
        await h.let(2)
        await h.let(5)
        second = h.session
        assert first is not second
        assert first.announcements + second.announcements == ["Finished."]
        assert bool(first.announcements) == (when == "sent")
        second.request("new", "again")
        assert "again" not in tasks.done


@pytest.mark.parametrize("end", ["clear", "leave"])
async def test_clear_forgets_and_leave_opts_out_until_a_new_join(end, caplog):
    caplog.set_level("INFO")
    tasks = Tasks()
    async with call(tasks=tasks) as h:
        first = await h.joined(ALICE)
        await h.talk(ALICE)
        first.request("one", "a", "b", "c")
        first.answered("one")
        first.may_announce.clear()
        tasks.done["a"]("In flight")
        tasks.done["c"]("Queued")
        await h.let(5)
        if end == "clear":
            h.call.forget()
        else:
            h.news.opt_out(ALICE)
            h.call.stop_user(ALICE)
        first.may_announce.set()
        await h.let(5)
        if end == "leave":
            assert not h.vendor.connected and len(h.vendor.sessions) == 1
            await h.joined(BOB)
        tasks.done["b"]("Late")
        await h.let(5)
        assert not first.announcements
        assert h.session.announcements == ([] if end == "clear" else ["Late"])
        assert caplog.text.count("waited_s=") == (2 if end == "clear" else 3)


# ------------------------------------------------------------------ silence
async def test_everybody_has_silence_time_of_their_own():
    async with call() as h:
        await h.joined(ALICE, way="word")
        await h.joined(BOB)
        await h.let(25)
        await h.talk(ALICE)
        for _ in range(5):  # A click is no speech.
            h.speak(ALICE, frames=2)
            h.speak(frames=40)
        await h.settle()
        await h.let(24)
        assert h.people == {ALICE, BOB}
        await h.let(3)
        assert h.people == {BOB} and h.notices[-1].reason == "idle"
        await h.let(840)
        assert h.people == {BOB}
        await h.let(10)
        assert not h.people and h.call.state is S.STANDBY


async def test_no_time_passes_while_the_ai_speaks_or_connects():
    async with call() as h:
        h.vendor.may_open.clear()
        h.join(ALICE, "word")
        await h.let(60)
        h.vendor.may_open.set()
        await h.settle()
        h.output.state = "playing"
        await h.let(60)
        assert h.people == {ALICE}
        h.output.state = "idle"
        await h.let(31)
        assert not h.people


# ------------------------------------------------------- the connection ends
async def test_only_unsent_voices_still_permitted_follow_the_conversation():
    async with call() as h:
        first = await h.joined(ALICE, BOB, way="word")
        await h.talk(ALICE)
        first.send()
        first.say("user", "our question")
        first.say("assistant", "an answer")
        first.hang_up("disconnect")
        first.say("assistant", "never played")
        h.vendor.may_open.clear()
        h.speak(ALICE, BOB, frames=16)
        await h.settle()
        assert not h.vendor.opening
        h.consent.revoke_sync(ALICE)
        again = h.join(ALICE, "word")
        await h.let(1)
        assert h.people == {ALICE, BOB} and not again.done()
        h.vendor.may_open.set()
        await h.settle()
        assert again.result() == "joined" and h.session.voices == {BOB}
        assert [line.text for line in h.session.history] == [
            "our question",
            "an answer",
        ]
        await h.talk(ALICE)
        assert h.session.voices == {ALICE, BOB}


@pytest.mark.parametrize("when", ["before ready", "after ready"])
async def test_three_rapid_open_drop_cycles_end_the_call(when):
    async with call() as h:
        first = await h.joined(ALICE)
        if when == "before ready":
            original = h.vendor.open_window

            async def drop(**kwargs):
                session = await original(**kwargs)
                session.hang_up("disconnect")
                return session

            h.vendor.open_window = drop
        first.hang_up("disconnect")
        for attempt, delay in enumerate([1, 2, 4], 1):
            await h.settle()
            assert h.call.state is S.OPENING and ALICE in h.people
            await h.let(delay - 0.25)
            h.call.forget()
            button = h.join(BOB)
            word = h.join(CAROL, "word")
            await h.settle()
            assert not button.done() and not word.done()
            assert len(h.vendor.sessions) == attempt
            await h.let(0.25)
            assert len(h.vendor.sessions) == attempt + 1
            if when == "after ready":
                assert button.done() and word.done()
                await h.let(1)
                h.session.hang_up("disconnect")
        await h.let(60)
        assert len(h.vendor.sessions) == 4 and not h.people and not h.vendor.connected
        assert isinstance(h.notices[-1], CallFailed)
        assert h.notices[-1].category == "disconnect"
        if when == "after ready":
            await h.joined(ALICE)


async def test_only_thirty_unbroken_seconds_restore_all_three_tries():
    async with call() as h:
        first = await h.joined(ALICE)
        first.hang_up("disconnect")
        await h.let(1)
        second = h.session
        await h.let(29)
        second.hang_up("disconnect")
        await h.let(1)
        assert h.session is second
        await h.let(1)
        third = h.session
        assert third is not second
        await h.let(30)
        third.hang_up("disconnect")
        await h.let(1)
        assert len(h.vendor.sessions) == 4


@pytest.mark.parametrize(
    "failure,category",
    [
        (401, "auth"),
        (403, "auth"),
        (404, "not_found"),
        (429, "rate_limited"),
        (400, "config"),
        (ConfigurationError("bad setting"), "config"),
        (AIConnectionError("refused", code="invalid_model"), "connection"),
        (AIConnectionError("refused", code="insufficient_quota"), "connection"),
    ],
)
async def test_a_refused_replacement_is_not_retried(failure, category):
    async with call() as h:
        first = await h.joined(ALICE)
        if isinstance(failure, int):
            error = AIConnectionError("refused")
            error.status_code = failure
            failure = error
        h.vendor.error = failure
        first.hang_up("disconnect")
        await h.let(1)
        await h.let(60)
        assert not h.people and h.call.status.window_epoch == 2
        assert h.notices[-1].category == category


async def test_a_failed_connection_after_clear_retries_and_can_be_cleared_again():
    async with call() as h:
        await h.joined(ALICE)
        h.vendor.error = OSError()
        h.call.forget()
        await h.settle()
        for delay in (1, 2):
            await h.let(delay)
        h.vendor.error = None
        h.vendor.may_open.clear()
        await h.let(4)
        assert h.vendor.opening == 1  # Last retry.
        h.call.forget()
        h.vendor.may_open.set()
        await h.settle()
        assert h.call.hears(ALICE) and not h.notices


async def test_leaving_during_backoff_gives_the_next_call_its_own_retries():
    async with call() as h:
        session = await h.joined(ALICE)
        session.hang_up("disconnect")
        h.vendor.error = OSError()
        await h.let(1)
        await h.let(2)
        assert h.call.stop_user(ALICE)
        h.vendor.error = None
        fresh = await h.joined(BOB)
        fresh.hang_up("disconnect")
        await h.let(1)
        assert h.call.hears(BOB) and h.session is not fresh


async def test_silence_does_not_push_words_out_of_a_full_queue():
    async with call(preroll_max_ms=320) as h:
        session = await h.joined(ALICE)
        session.hang_up("disconnect")
        await h.talk(ALICE, frames=8)
        await h.let(1)
        assert h.session.voices == {ALICE} and not h.notices


async def test_do_not_pay_for_a_retry_if_the_channel_emptied_during_the_pause():
    async with call() as h:
        session = await h.joined(ALICE)
        session.hang_up("disconnect")
        h.present.clear()
        await h.let(1)
        assert not h.people and len(h.vendor.sessions) == 1


async def test_do_not_send_kept_speech_if_someone_left_while_opening():
    async with call() as h:
        session = await h.joined(ALICE, BOB)
        session.hang_up("disconnect")
        h.vendor.may_open.clear()
        await h.let(1)
        await h.talk(ALICE, BOB)
        h.present.remove(ALICE)
        h.vendor.may_open.set()
        await h.settle()
        assert h.people == h.session.voices == {BOB}


async def test_a_refusal_is_not_hidden_by_the_socket_breaking_after_it():
    async with call() as h:
        session = await h.joined(ALICE)
        for detail in ("insufficient_quota", "ConnectionResetError"):
            session.events(WindowHealthEvent(session.window_epoch, 1, "error", detail))
        session.hang_up("disconnect")
        await h.let(10)
        assert not h.people and len(h.vendor.sessions) == 1
        assert h.notices[-1].category == "insufficient_quota"


async def test_a_stalled_uplink_recovers_and_keeps_the_following_speech():
    async with call() as h:
        session = await h.joined(ALICE)
        session.accepts = False
        await h.talk(ALICE)
        await h.let(2)
        assert h.session is not session and h.session.voices == {ALICE}


async def test_waiting_does_not_count_as_silence_or_reset_it():
    async with call() as h:
        session = await h.joined(ALICE, way="word")
        await h.let(26)
        h.vendor.may_open.clear()
        session.hang_up("disconnect")
        await h.let(1)
        await h.let(40)
        h.vendor.may_open.set()
        await h.settle()
        await h.let(4)
        assert h.people == {ALICE} and h.session is not session
        await h.let(3)
        assert not h.people


async def test_clearing_in_a_pause_forgets_both_the_conversation_and_kept_speech():
    async with call() as h:
        first = await h.joined(ALICE, BOB)
        first.say("assistant", "forgotten")
        first.hang_up("disconnect")
        h.speak(ALICE)
        await h.settle()
        assert h.call.forget() == (True, True)
        h.speak(BOB)
        await h.settle()
        assert len(h.vendor.sessions) == 1
        await h.let(1)
        assert not h.session.history and h.session.voices == {BOB}


@pytest.mark.parametrize("how", ["lost", "moved", "disconnect"])
async def test_without_the_voice_channel_there_is_no_call(how):
    async with call() as h:
        await h.joined(ALICE, BOB)
        h.memory.current.record("user", "earlier")
        match how:
            case "lost":
                h.call.on_voice_lost()
            case "moved":
                h.call.on_channel_moved()
            case "disconnect":
                h.call.on_disconnect()
        assert not h.people and not h.consent.snapshot.calls
        await h.settle()
        assert h.call.state is S.STANDBY
        assert bool(h.memory.current) is (how == "lost")
        h.attach()
        await h.joined(ALICE)


# ------------------------------------------------------------- conversation
@pytest.mark.parametrize("state", ["opening", "active", "closing"])
async def test_clearing_starts_over_and_nobody_has_to_join_again(state):
    async with call() as h:
        h.memory.current.record("user", "earlier", now=h.clock.now)
        if state == "opening":
            h.vendor.may_open.clear()
            h.join(ALICE)
            await h.settle()
        else:
            session = await h.joined(ALICE)
            session.say("assistant", "of the first call")
        if state == "closing":
            h.vendor.may_close.clear()
            h.call.stop_user(ALICE)
            await h.settle()
            h.join(ALICE)
        h.speak(ALICE, frames=16)  # Said before, still on its way.
        old = h.consent.snapshot.calls[ALICE].token
        before = time.monotonic()
        assert h.call.forget() == (True, True)
        assert h.people == {ALICE}
        if state != "opening":
            session.say("user", "late")
        h.vendor.may_open.set()
        h.vendor.may_close.set()
        await h.settle()
        assert h.call.state is S.ACTIVE and not h.memory.current
        assert not h.session.history
        # Nothing said before comes out later, not even a packet that was late.
        write(h.ingress, h.seq + 1, uid=ALICE, ssrc=ALICE, sound=VOICE[0], at=before)
        h.speak(frames=40)
        await h.settle()
        assert h.session.queue and not h.session.voices
        await h.talk(ALICE)
        assert h.session.voices == {ALICE}
        assert h.consent.snapshot.calls[ALICE].token == old


async def test_last_words_stay_after_everybody_leaves_but_not_unplayed_answers():
    async with call() as h:
        session = await h.joined(ALICE, BOB, CAROL)
        await h.talk(ALICE)
        await h.talk(BOB)
        session.say("user", "one of us")  # Carol was there, but said nothing.
        session.say("assistant", "I see")
        h.vendor.may_close.clear()
        h.call.hangup()
        session.say("user", "last words")
        session.say("assistant", "never played")
        h.vendor.may_close.set()
        await h.settle()
        assert [line.text for line in h.memory.current.begin()] == [
            "one of us",
            "I see",
            "last words",
        ]


async def test_a_word_said_before_clearing_calls_nobody():
    async with call() as h:
        ear = h.consent.grant(ALICE)
        scan = h.ingress.add_scan(ear)
        h.speak(ALICE)
        word = WakeWord(ear.token, scan.serial - 2)
        h.call.forget()
        assert h.join(ALICE, "word", word=word).result() == "denied"
        assert not h.people and not h.consent.snapshot.calls
        h.speak(ALICE)
        h.join(ALICE, "word", word=WakeWord(ear.token, scan.serial - 2))
        await h.settle()
        assert h.people == {ALICE} and not h.session.history


async def test_a_withdrawal_from_another_thread_is_an_error_not_a_delay():
    async with call() as h:
        await h.joined(ALICE)
        errors = []
        h.consent.on_listener_error = errors.extend
        thread = threading.Thread(target=h.consent.leave_call_sync, args=(ALICE,))
        thread.start()
        thread.join(2)
        assert [type(e) for e in errors] == [RuntimeError]
        h.consent.on_listener_error = None
        h.call.on_disconnect()  # What the session does about it.
        h.call._roster.leave(ALICE)


# --------------------------------------------------------------- everything
@pytest.mark.parametrize("seed", SEEDS)
async def test_whatever_happens_the_call_stays_consistent(seed):
    rng = random.Random(seed)
    async with call() as h:
        joins = []
        for _ in range(150):
            uid = rng.choice((ALICE, BOB, CAROL))
            match rng.randrange(15):
                case 0 | 1:
                    joins.append(h.join(uid))
                case 2 | 3:
                    joins.append(h.join(uid, "word"))
                case 4:
                    h.call.stop_user(uid)
                case 5:
                    h.consent.revoke_sync(uid)
                case 6:
                    h.speak(*rng.sample((ALICE, BOB, CAROL), 2))
                case 7:
                    h.vendor.may_open.set()
                case 8:
                    h.vendor.may_close.set()
                case 9 if rng.random() < 0.5:
                    h.vendor.may_open.clear()
                case 10 if rng.random() < 0.5:
                    h.vendor.may_close.clear()
                case 11:
                    h.call.forget()
                case 12 if h.vendor.connected and rng.random() < 0.3:
                    next(iter(h.vendor.connected)).hang_up()
                case 13:
                    await h.let(rng.choice((1, 10, 61, 91, 1801)))
                case 14 if rng.random() < 0.2:
                    h.call.on_voice_lost()
                    h.attach()
            if h.vendor.sessions and h.session.open and rng.random() < 0.5:
                h.session.send()
            h.check()
            if rng.random() < 0.6:
                await h.settle()
                h.check()
        h.vendor.may_open.set()
        h.vendor.may_close.set()
        await h.settle()
        await h.settle()
        await h.let(5)  # Any pending reconnect is due.
        h.check()
        assert all(join.done() for join in joins)
        assert bool(h.vendor.connected) == bool(h.people)
        assert h.call.state is (S.ACTIVE if h.people else S.STANDBY)
        assert h.vendor.sessions


async def test_speaking_again_does_not_restart_the_cost_reminder():
    async with call() as h:
        await h.joined(ALICE)
        await h.let(605)
        await h.talk(ALICE)
        await h.let(605)
        assert h.people == {ALICE}
        assert [n.seconds for n in h.notices if isinstance(n, CostReminder)] == [900]


@pytest.mark.parametrize("reply", ["silent", "brief", "voice", "delegate"])
async def test_only_an_answer_to_real_recent_speech_buys_time(reply):
    async with call(no_reply_s=12) as h:
        session = await h.joined(ALICE, BOB, way="word")
        await h.let(8)
        await h.talk(ALICE)
        if reply == "delegate":
            session.request("one")
            session.answered("one")
        else:
            session.audio(380 if reply == "brief" else 400, silent=reply == "silent")
        await h.let(6)
        assert h.people == ({ALICE} if reply in ("voice", "delegate") else set())
        assert h.notices[-1].reason == "no_reply"


async def test_same_stream_multiple_answers_and_mid_answer_pause():
    async with call(no_reply_s=13) as h:
        session = await h.joined(ALICE, way="word")
        for i in range(3):
            await h.let(6)
            await h.talk(ALICE)
            session.audio(400)
            if i == 1:
                await h.joined(BOB, way="word")
                session.audio(800, silent=True)
                session.audio(400)
            await h.let(5)
            assert ALICE in h.people
        assert h.people == {ALICE}


async def test_commentary_and_its_delegation_pause_but_do_not_buy_time():
    async with call(no_reply_s=12) as h:
        session = await h.joined(ALICE, way="word")
        await h.let(5)
        await h.talk(ALICE)
        await h.let(3)
        ticket = h.news.expect(h.memory.current)
        ticket.result("Ready")
        await h.let(1)
        assert session.announcements
        session.audio(400)
        h.output.state = "playing"
        h.call.tick()
        session.request("update")
        h.output.state = "idle"
        await h.let(30)
        assert h.people == {ALICE}
        session.answered("update")
        await h.let(6)
        assert not h.people and h.notices[-1].reason == "no_reply"


async def test_cost_clock_excludes_initial_wait_and_reconnect():
    async with call() as h:
        h.vendor.may_open.clear()
        joining = h.join(ALICE)
        await h.let(500)
        h.vendor.may_open.set()
        await joining
        await h.let(600)
        h.session.hang_up("disconnect")
        await h.settle()
        h.vendor.may_open.clear()
        await h.let(400)
        h.vendor.may_open.set()
        await h.settle()
        await h.join(ALICE)
        await h.let(299)
        assert not h.call.reminder
        await h.let(1)
        assert h.call.reminder and h.call.reminder.seconds == 900


async def test_no_reply_only_counts_the_typists_own_confirmed_message():
    async with call(button_no_reply_s=10) as h:
        await h.joined(ALICE, BOB)
        await h.let(8)
        assert "Sent to" in await h.call.say(ALICE, "Question")
        await h.let(11)
        assert h.people == {ALICE, BOB}
        await h.let(3)
        assert h.people == {ALICE} and h.notices[-1].reason == "no_reply"


async def test_old_speech_and_fresh_join_are_not_evidence_of_a_reply():
    async with call(no_reply_s=18) as h:
        session = await h.joined(ALICE, BOB, way="word")
        await h.talk(ALICE)
        await h.let(12)
        session.audio(400)
        await h.let(7)
        assert not h.people and all(note.reason == "no_reply" for note in h.notices)


async def test_first_sound_freezes_speakers():
    async with call(no_reply_s=13) as h:
        session = await h.joined(ALICE, BOB, way="word")
        await h.let(7)
        await h.talk(ALICE)
        session.audio(200)
        h.speak(BOB, frames=16)
        await h.settle()
        session.audio(200)
        await h.talk()
        await h.let(7)
        assert h.people == {ALICE}
