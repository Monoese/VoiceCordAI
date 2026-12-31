"""Join, Leave, the wake word and /hangup: who gets in and out, and what they learn."""

import asyncio
import re
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.ai_services.events import (
    AttemptCancelSignal,
    DelegationFinishedEvent,
    DelegationSearchEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.registry import PROVIDERS
from src.audio.contracts import CallChunk
from src.bot.session import link_recovery, provider_switcher
from src.bot.tasks import task_board
from src.bot.session.call_card import CallCard
from src.bot.session.live_call import CallStatus, Participant
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.state import BotState, BotStateEnum
from tests.support.settings import Scenario
from src.config.config import Config
from src.core.consent import ConsentRegistry
from src.core.tasks import RESULT_LINE_BYTES, TaskResult
from src.exceptions import AIConnectionError
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import FakeRunner
from tests.support.live_sessions import Card
from tests.support.sessions import wait_until
from tests.support.providers import spec
from tests.support.sessions import Click
from tests.support.shared_call import ALICE, BOB, CAROL
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def room(monkeypatch):
    room = await Room.open(monkeypatch)
    yield room
    await room.close()


@pytest_asyncio.fixture
async def local(room, monkeypatch, request):
    """Switch a real session to local work. Only Pi itself is a stand-in."""
    session = room.session
    room.clock.now = float(int(time.monotonic()))
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({ALICE, BOB}))
    monkeypatch.setattr(session.board, "preflight", AsyncMock(return_value=object()))
    monkeypatch.setattr(task_board, "PiSupervisor", FakeRunner)
    old = room.cards[-1]
    await room.ear(ALICE)
    notice = await room.command(
        ALICE, lambda ctx: session.switcher.set_brain(ctx, "local")
    )
    assert "Pi on" in notice and not old.view.is_finished()
    assert ALICE in session.consent_registry.snapshot.grants
    assert "Pi can run host commands" in room.card and "**Pi on**" in room.card
    assert "aloud" in room.card and "here" in room.card
    if getattr(request, "param", None) == "wake":
        await room.say_alexa(ALICE)
        assert ALICE in room.inside
    else:
        assert "You’re in" in (await room.click(ALICE)).answer
    await room.talk(ALICE, frames=24)
    call = room.vendor.sessions[-1]
    call.request("first", "Take notes")
    job = await session.board.runner.started()
    assert "posting card" in call.replies[0] and job.request.text == "Take notes"
    call.answered("first")
    return call, job


async def test_say_does_not_join_and_keeps_the_question_separate(room, caplog):
    caplog.set_level("INFO")
    bot = await command_bot(session=room.session)
    await room.click(BOB)
    (call,) = room.vendor.sessions
    call.say("user", "Before")
    menu = Menu(room.people[ALICE])
    await menu.invoke(
        bot, room.session.guild, "say", text="PrivateMarker\r\nOne\tTwo\rThree"
    )
    assert menu.answer == "Sent to the call. Listen for the answer."
    assert menu.response.defer.await_args.kwargs["ephemeral"]
    call.say("user", " and after")
    lines = room.session.conversation_memory.current.lines
    assert [(m.role, m.text) for m in lines] == [
        ("user", "Before and after"),
        ("user", "PrivateMarker\nOne Two\nThree"),
    ]
    await room.talk(ALICE, BOB)
    assert room.inside == call.voices == {BOB}
    assert call.messages == ["PrivateMarker\nOne Two\nThree"]
    assert "PrivateMarker" not in caplog.text + room.card
    call.hang_up("disconnect")
    await room.let(1)
    assert room.vendor.sessions[-1].history == lines


@pytest.mark.parametrize("outcome", ["refused", "stopped", "unknown"])
async def test_undelivered_say_does_not_split_another_speaker(room, outcome):
    await room.click(ALICE)
    call = room.vendor.sessions[-1]

    async def write(text, *, can_publish, on_result):
        assert can_publish()
        if outcome == "unknown":
            return None
        if outcome == "stopped":
            room.call.stop_user(BOB)
        on_result(outcome == "stopped")
        return outcome == "stopped"

    call.typed = write
    call.say("user", "Order AB")
    await room.call.say(BOB, "Hi")
    call.say("user", "123")
    assert [m.text for m in room.session.conversation_memory.current.begin()] == [
        "Order AB123"
    ]


async def test_say_requires_people_and_a_connected_call(room, waiting):
    bot = await command_bot(session=room.session)
    user = room.people[ALICE]

    async def say():
        reply = await text_command(bot, room.session.guild, user, "say", "Hello")
        return reply.await_args.args[0]

    assert "**Join**" in await say()
    assert not room.vendor.connected
    visit = await _visit(room, waiting)
    assert "**Join**" in await say()
    assert not visit.messages and not room.inside
    await room.click(BOB)
    await room.leave_voice(ALICE)
    assert "voice channel" in await say()
    await room.leave_voice(ALICE, back=True)
    room.vendor.may_open.clear()
    visit.hang_up("disconnect")
    await room.let(1)
    assert "Wait" in await say() and not visit.messages
    room.vendor.may_open.set()
    await room.settle()
    assert not room.vendor.sessions[-1].messages


async def test_say_refuses_controls_credentials_and_overlong_utf8(room, monkeypatch):
    bot = await command_bot(session=room.session)
    await room.click(ALICE)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "configured-key")
    for text in (
        "a\x00b",
        "x\u202ey",
        "sk-" + "x" * 20,
        "a configured-key",
        "🐙" * 250 + "!",
    ):
        menu = Menu(room.people[ALICE])
        await menu.invoke(bot, room.session.guild, "say", text=text)
        assert "Sent" not in menu.answer and text not in menu.answer
        if text.endswith("!"):
            assert "1,000 bytes" in menu.answer

    assert not room.session.conversation_memory.current.lines
    reply = await text_command(
        bot, room.session.guild, room.people[ALICE], "say", "🐙" * 250
    )
    assert "Sent to the call" in reply.await_args.args[0]
    assert room.vendor.sessions[-1].messages == ["🐙" * 250]


@pytest.mark.parametrize(
    "stop",
    [
        "leave",
        "ear",
        "listener_leave",
        "defer",
        "hangup",
        "move",
        "lost_access",
        "gateway",
        "presence",
        "switch",
        "clear",
        "reconnect",
        "conversation",
        "other",
    ],
)
async def test_say_rechecks_the_sender_and_call_at_the_write(room, monkeypatch, stop):
    session = room.session
    bot = await command_bot(session=session)
    await room.click(BOB)
    if stop == "leave":
        await room.click(ALICE)
    if stop == "ear":
        await room.ear(ALICE)
        await room.say_alexa(ALICE)
    (call,) = room.vendor.sessions
    original = call.typed
    release = asyncio.Event()

    async def delayed(text, **kwargs):
        await release.wait()
        return await original(text, **kwargs)

    call.typed = delayed
    menu = Menu(room.people[ALICE])
    if stop == "defer":

        async def acknowledge(**_):
            await release.wait()

        menu.response.defer.side_effect = acknowledge
    pending = asyncio.create_task(
        menu.invoke(bot, session.guild, "say", text="Pending")
    )
    await room.settle()
    assert menu.response.defer.called and not pending.done()
    match stop:
        case "leave" | "listener_leave":
            await room.click(ALICE, "Leave")
            await room.click(ALICE)
        case "ear":
            await room.ear(ALICE, False)
            await room.ear(ALICE)
            await room.say_alexa(ALICE)
        case "defer" | "hangup":
            await room.command(ALICE, session.live.hangup_live_window)
        case "move":
            await room.leave_voice(ALICE)
            await room.leave_voice(ALICE, back=True)
        case "lost_access":
            monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
        case "gateway":
            session.links.gateway_lost()
        case "presence":
            room.channel.voice_states.pop(ALICE)
        case "switch":
            session.flags.switching_provider = True
        case "clear":
            await room.command(BOB, session.live.clear_history)
        case "reconnect":
            call.hang_up()
            await room.let(1)
        case "conversation":
            session.conversation_memory.forget()
        case "other":
            await room.click(CAROL, "Leave")
    release.set()
    await pending
    if stop == "other":
        assert call.messages == ["Pending"] and "Sent to the call" in menu.answer
    else:
        assert "Not sent" in menu.answer
        assert not any(s.messages for s in room.vendor.sessions)
        assert not session.conversation_memory.current.lines


@pytest.mark.parametrize("outcome", ["stopped", "unknown", "success"])
async def test_only_a_current_confirmation_keeps_unused_credit(room, local, outcome):
    call, job = local
    await room.talk(frames=40)
    await room.let(5)
    await _finish(room, job)
    release = asyncio.Event()

    async def writing(text, *, can_publish, on_result):
        assert can_publish()
        call.messages.append(text)
        await release.wait()
        if outcome == "unknown":
            return None
        on_result(True)
        return True

    call.typed = writing
    pending = asyncio.create_task(room.call.say(BOB, "Read it"))
    await room.settle()
    await room.let(1)
    assert call.messages == ["Read it"] and not call.announcements
    if outcome == "stopped":
        await room.click(BOB, "Leave")
        await room.click(BOB)
        call.request("early", "After leaving")
        call.answered("early")
        await room.settle()
        assert "new speech" in call.replies[-1]
    release.set()
    answer = await pending
    if outcome == "success":
        assert answer == "Sent to the call. Listen for the answer."
    elif outcome == "unknown":
        assert answer == "I can’t confirm delivery. I won’t resend it."
    else:
        assert answer == "Sent. You may not hear an answer now."
    delivered = outcome == "success"
    assert (
        any(m.text == "Read it" for m in room.session.conversation_memory.current.lines)
        is delivered
    )
    await room.let(8)
    assert not call.announcements
    call.request("next", "First")
    call.answered("next")
    await room.settle()
    assert ("posting card" in call.replies[-1]) is delivered
    call.request("again", "Second")
    call.answered("again")
    await room.settle()
    assert "new speech" in call.replies[-1]
    await room.let(1)
    assert call.announcements and call.messages == ["Read it"]


@pytest.mark.parametrize("new_speech", [True, False])
async def test_older_playback_cannot_spend_a_typed_requests_credit(
    room, local, new_speech
):
    call, job = local
    await room.talk(frames=40)
    await room.let(6)
    output = room.session.audio_playback_manager
    output.state = "playing"
    await room.let(1)
    await _finish(room, job)
    assert "Sent to the call" in await room.call.say(BOB, "Read the notes")
    await room.let(15)
    output.state = "idle"
    await room.let(1 if new_speech else 9)
    assert not call.announcements
    call.request("after", "Read the notes")
    call.answered("after")
    await room.settle()
    assert "posting card" in call.replies[-1]
    if new_speech:
        output.state = "playing"
        await room.let(1)
        output.state = "idle"
    await room.let(2)
    assert len(call.announcements) == 1


@pytest.mark.parametrize("overlap", ["refusal", "commentary"])
async def test_announcement_cannot_spend_an_unanswered_say(room, local, overlap):
    call, job = local
    await room.talk(frames=40)
    await room.let(5)
    await _finish(room, job)
    if overlap == "commentary":
        await room.let(1)
        assert len(call.announcements) == 1
        news = room.session.deps.news
        ticket = news.expect(room.session.conversation_memory.current)
        ticket.result("Another result")
        news.close(ticket)
    assert "Sent to the call" in await room.call.say(BOB, "Count items")
    if overlap == "refusal":

        async def refuse(text, *, can_publish, on_result):
            assert can_publish()
            return False

        call.typed = refuse
        assert "Not sent" in await room.call.say(ALICE, "Second")
    else:
        room.session.audio_playback_manager.state = "playing"
        await room.let(2)
        room.session.audio_playback_manager.state = "idle"
    await room.let(1)
    assert len(call.announcements) == (1 if overlap == "commentary" else 0)
    call.request("next", "Count items")
    call.answered("next")
    await room.settle()
    assert "posting card" in call.replies[-1]


async def test_say_only_restarts_the_typists_own_silence_time(room):
    for uid in (ALICE, BOB):
        await room.ear(uid)
        await room.say_alexa(uid)
    await room.talk(frames=40)
    await room.let(28)
    assert "Sent to the call" in await room.call.say(ALICE, "Hello")
    await room.let(5)
    assert room.inside == {ALICE, BOB}
    room.session.audio_playback_manager.state = "playing"
    await room.let(1)
    room.session.audio_playback_manager.state = "idle"
    await room.let(4)
    assert room.inside == {ALICE}


async def test_tasks_in_a_shared_call_speak_the_same_line_as_history(room, local):
    call, job = local
    await room.talk(frames=40)
    job.result = TaskResult(job.job_id, "Saved /notes. token=private\n\nMore details.")
    job.finish()
    await room.session.board.wait_settled()
    await room.let(5)
    started, line = room.session.conversation_memory.current.lines
    assert started.text == 'Task 1 accepted: "Take notes"'
    assert "Saved /notes. [redacted]" in line.text and "More details" not in line.text
    assert call.announcements == [line.text]
    assert (
        "More details" in room.tasks[-1].content
        and "private" not in room.tasks[-1].content
    )


async def test_constant_talk_does_not_starve_a_result_or_lose_the_next_request(
    room, local
):
    call, job = local
    job.finish()
    await room.session.board.wait_settled()
    await room.talk(frames=40)
    await room.talk(ALICE, frames=50)
    room.call.tick()
    await room.settle()
    assert len(call.announcements) == 1 and "Done" in call.announcements[0]
    news = room.session.deps.news
    ticket = news.expect(room.session.conversation_memory.current)
    ticket.result("Another result")
    news.close(ticket)
    for _ in range(20):
        await room.talk(ALICE, frames=50)
        room.call.tick()
        await room.settle()
        assert len(call.announcements) == 1
    await room.talk(frames=40)
    # This start could be Alice's answer, not the commentary. Even a long
    # playback must not unblock a second result or use up Alice's speech.
    output = room.session.audio_playback_manager
    output.state = "playing"
    await room.let(12)
    output.state = "idle"
    await room.let(5)
    assert len(call.announcements) == 1
    call.request("second", "Read notes")
    call.answered("second")
    await room.settle()
    assert "posting card" in call.replies[-1]
    output.state = "playing"
    await room.let(1)
    output.state = "idle"
    await room.let(1)
    assert call.announcements[1:] == ["Another result"]


async def test_leave_then_rejoin_cannot_authorize_a_result_waiting_to_write(
    room, local
):
    call, job = local
    call.may_announce.clear()
    await _finish(room, job)
    await room.talk(ALICE, frames=30)
    await room.let(0.5)
    await room.click(ALICE, "Leave")
    await room.click(ALICE)
    call.may_announce.set()
    await room.let(2)
    assert not any(s.announcements for s in room.vendor.sessions)


async def test_short_delegation_never_edits_the_card(room):
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    before = room.cards[-1].edit.await_count
    call.request("fast")
    await room.let(1.99)
    call.answered("fast")
    await room.let(1)
    assert room.cards[-1].edit.await_count == before


@pytest.mark.parametrize("end", ["success", "failed", "expired", "disconnect"])
async def test_only_current_activity_on_the_card_until_work_ends(room, end):
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    call.request("private")
    await room.let(2)
    assert "Checking…" in room.card and "private" not in room.card
    card = room.cards[-1]
    before = card.edit.await_count
    call.request("second")
    for searching in (True, False, True):
        call.events(DelegationSearchEvent(call.window_epoch, 1, "second", searching))
        await room.settle()
    assert card.edit.await_count == before
    # Neither a mic nor a consent update should have to wait for the throttle.
    await room.click(BOB)
    assert "Bob" in room.listed and "Searching the web…" in room.card
    await room.ear(CAROL)
    await room.settle()
    assert "Carol" in room.card
    call.answered("private")
    await room.settle()
    assert "Searching the web…" in room.card and "Checking…" not in room.card
    if end == "disconnect":
        call.hang_up("disconnect")
    elif end == "failed":
        call.events(
            DelegationFinishedEvent(call.window_epoch, 1, "second", None, "failed")
        )
    elif end == "expired":
        await room.let(room.call.settings.delegation_max_wait_s)
        assert "second" in call.finished
    else:
        call.events(DelegationSearchEvent(call.window_epoch, 1, "second", False))
        await room.let(2)
        assert "Checking…" in room.card and "Searching the web…" not in room.card
        call.answered("second")
    await room.settle()
    assert "Searching the web…" not in room.card and "Checking…" not in room.card


async def test_a_rate_limited_activity_edit_is_never_the_last_after_disconnect(room):
    await room.click(ALICE)
    call = room.vendor.sessions[-1]
    card = room.cards[-1]
    edit = card.edit.side_effect
    release = asyncio.Event()

    async def delayed(**kwargs):
        await release.wait()
        await edit(**kwargs)

    card.edit.side_effect = delayed
    call.request("slow")
    await room.let(2)
    assert "Checking…" in card.edit.await_args.kwargs["content"]
    call.hang_up("disconnect")
    await room.settle()
    release.set()
    await room.settle()
    assert "Checking…" not in room.card and "Reconnecting" in room.card


async def test_lost_access_in_the_mix_refuses_new_work_not_the_original_job(
    room, local, monkeypatch
):
    call, job = local
    await room.click(BOB)
    await room.talk(frames=40)
    await room.talk(BOB, frames=24)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({ALICE}))
    call.request("two", "New notes")
    await room.settle()
    assert "not available" in call.replies[-1]
    assert room.inside == {ALICE}
    assert room.session.board.runner.jobs == [job] and not job.abort
    await room.talk(ALICE, frames=24)
    call.request("three", "New work")
    await room.settle()
    assert "posting card" in call.replies[-1]


@pytest.mark.parametrize("at", ["chunk", "replay", "gateway"])
async def test_role_loss_fences_kept_audio_and_does_not_remove_the_ear(
    room, monkeypatch, at
):
    session = room.session
    role = SimpleNamespace(id=7)
    monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", {7})
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    room.people[ALICE].roles = [role]
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    await room.click(BOB)
    old = session.consent_registry.snapshot.calls[ALICE]
    vendor = room.vendor
    if at == "replay":
        vendor.may_open.clear()
        vendor.sessions[-1].hang_up("disconnect")
        await room.let(1)
    await room.talk(ALICE, BOB)
    if at == "gateway":
        message = session.ui_manager.standby_message
        card = Card(session, ear=[ALICE])
        session.ui_manager.standby_message = message
        session.links.gateway_lost()
        card.release.clear()
        read = asyncio.create_task(session.reconcile_after_gateway_reset())
        await card.reading.wait()
    room.people[ALICE].roles.clear()
    if at == "gateway":
        try:
            session.live.recheck_access()
            assert room.inside == {BOB}
            room.people[ALICE].roles.append(role)
        finally:
            card.release.set()
            await read
    elif at == "replay":
        vendor.may_open.set()
        await room.settle()
    else:
        await room.talk(ALICE, BOB)
    assert room.inside == {BOB} and ALICE in session.consent_registry.snapshot.grants
    assert vendor.sessions[-1].voices == {BOB} and not vendor.violations
    room.people[ALICE].roles = [role]
    await room.say_alexa(ALICE)
    assert session.consent_registry.snapshot.calls[ALICE].token != old.token


@pytest.mark.parametrize("microphone", [True, False])
async def test_revocation_invalidates_inflight_delegation_even_after_regrant(
    room, local, monkeypatch, microphone
):
    call, job = local
    if microphone:
        await room.click(BOB)
        await room.talk(BOB, frames=24)
    else:
        assert "Sent" in await room.call.say(BOB, "More")
    call.request("started")
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    room.session.live.recheck_access()
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE, BOB})
    call.request("started", "Late", batch="later")
    call.request("after", "No new speech")
    await room.settle()
    assert all("new speech" in line for line in call.replies[-2:])
    assert room.session.board.runner.jobs == [job] and not job.abort


async def test_a_late_result_still_waits_for_an_answer_and_playback(room, local):
    call, job = local
    job.finish()
    await room.session.board.wait_settled()
    call.request("search")
    await room.let(18)
    assert not call.announcements
    output = room.session.voice_connection.audio_playback_manager
    output.state = "playing"
    call.answered("search")
    await room.let(3)
    assert not call.announcements
    output.state = "idle"
    await room.let(1)
    assert len(call.announcements) == 1 and "Done" in call.announcements[0]


async def test_result_after_clear_reaches_the_new_conversation_and_card(room, local):
    first, job = local
    await room.command(ALICE, room.session.live.clear_history)
    job.finish()
    await room.session.board.wait_settled()
    await room.let(18)
    second = room.vendor.sessions[-1]
    assert "Done" in room.tasks[-1].content
    assert (
        first is not second
        and not first.announcements
        and len(second.announcements) == 1
    )
    assert "Done" in room.session.conversation_memory.current.lines[-1].text


async def test_replacement_knows_the_task_started_without_saying_it(room, local):
    first, job = local
    first.hang_up("disconnect")
    await room.let(1)
    second = room.vendor.sessions[-1]
    (started,) = second.history
    assert started.text == 'Task 1 accepted: "Take notes"'
    await room.let(5)
    assert not first.announcements and not second.announcements
    job.finish()


async def _time_out(room):
    await room.talk(frames=40)
    await room.let(Scenario.LIVE_BUTTON_IDLE_SECONDS + 2)
    await room.session.wait_quiescent()
    assert not room.inside and not room.vendor.connected
    room.session.notices.send_notice.reset_mock()
    room.cues.clear()


async def _finish(room, job):
    job.finish()
    await room.session.board.wait_settled()


@pytest_asyncio.fixture
async def waiting(room, local):
    _, job = local
    await _time_out(room)
    return job


async def _visit(room, job):
    await _finish(room, job)
    await room.let(1)
    assert room.call.status.announcing and not room.inside
    return room.vendor.sessions[-1]


async def test_after_timeout_a_visit_sends_only_silence_and_ends_after_speech(
    room, waiting
):
    visit = await _visit(room, waiting)
    # Even a chunk from a mixer tick before the timeout is just silence now.
    (old,) = room.vendor.whose
    room.session.live.mixer.chunks.push(CallChunk(((old, b"voice"),), 5))
    await room.talk(ALICE, BOB)
    visit.send()
    assert visit.sent and not visit.voices
    assert (
        "Pi update" in room.card
        and "no mics sent" in room.card
        and "<t:" not in room.card
    )
    output = room.session.audio_playback_manager
    output.state, output.audible = "playing", False  # Continuous silence.
    await room.let(1)
    assert visit.announcements == [
        room.session.conversation_memory.current.lines[-1].text
    ]
    output.audible = True
    await room.let(11)
    assert visit.open
    output.audible = False
    room.call.tick()
    await room.let(2.9)
    assert visit.open
    await room.let(0.2)
    assert not visit.open and not room.call.status.announcing
    await room.let(60)
    assert len(room.vendor.sessions) == 2 and len(visit.announcements) == 1
    assert not room.cues and not room.told and "no mics sent" in room.card


@pytest.mark.parametrize("stop", ["Leave", "hangup", "clear"])
@pytest.mark.parametrize("when", ["working", "queued", "opening", "sending", "playing"])
async def test_stop_fences_even_a_pending_visit(room, waiting, stop, when):
    job = waiting
    vendor = room.vendor
    if when == "opening":
        vendor.may_open.clear()
    if when != "working":
        await _finish(room, job)
    if when in ("opening", "sending", "playing"):
        await room.let(1)
        assert room.call.status.announcing
    if when == "opening":
        assert vendor.opening
    if when in ("sending", "playing"):
        visit = vendor.sessions[-1]
        if when == "sending":
            visit.may_announce.clear()
        await room.let(1)
        if when == "playing":
            assert visit.announcements
            room.session.audio_playback_manager.state = "playing"
    flushed = room.session.audio_playback_manager.flushes
    if stop == "Leave":
        reply = (await room.click(ALICE, stop)).answer
    elif stop == "hangup":
        reply = await room.command(ALICE, room.session.live.hangup_live_window)
    else:
        reply = await room.command(ALICE, room.session.live.clear_history)
    if stop != "clear":
        assert "opted out of spoken updates" in reply
    assert not room.call.status.announcing
    if when in ("sending", "playing"):
        assert not visit.open and room.session.audio_playback_manager.flushes > flushed
        visit.may_announce.set()
    vendor.may_open.set()
    await _finish(room, job)
    await room.session.wait_quiescent()
    renewed = stop == "clear" and when == "working"
    if renewed:
        await room.let(1)
        await room.let(1)
        assert not vendor.sessions[-1].voices
    await room.let(60)
    assert not vendor.connected and len(vendor.sessions) == 1 + (
        when in ("sending", "playing") or renewed
    )
    assert sum(len(s.announcements) for s in vendor.sessions) == (
        when == "playing" or renewed
    )
    assert bool(room.session.conversation_memory.current.lines) == (
        stop != "clear" or renewed
    )
    assert "Done" in room.tasks[-1].content


async def test_leave_gates_the_visit_before_answering_discord(room, waiting):
    visit = await _visit(room, waiting)
    await room.let(1)
    click = room.new_click(ALICE)
    answered = []

    async def answer(*args, **kwargs):
        answered.append((visit.open, room.call.status.announcing))

    click.response.send_message.side_effect = answer
    await click.press(room.cards[-1], "Leave")
    assert answered == [(False, False)]


@pytest.mark.parametrize("back", [False, True])
async def test_a_voice_departure_is_not_an_opt_out(room, local, back):
    _, job = local
    await room.leave_voice(ALICE)
    if back:
        await room.leave_voice(ALICE, back=True)
    await _finish(room, job)
    await room.let(1)
    await room.let(1)
    assert bool(room.vendor.sessions[-1].announcements) is back
    if not back:
        await room.leave_voice(ALICE, back=True)
        await room.let(1)
        assert len(room.vendor.sessions) == 1


@pytest.mark.parametrize("when", ["before", "during"])
async def test_only_the_last_eligible_listener_ends_a_visit(
    room, local, when, monkeypatch
):
    _, job = local
    await room.click(BOB)
    await _time_out(room)
    if when == "before":
        await room.click(ALICE, "Leave")
    visit = await _visit(room, job)
    if when == "during":
        await room.click(ALICE, "Leave")
    await room.let(1)
    assert visit.open and visit.announcements
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    room.call.tick()
    assert not visit.open


@pytest.mark.parametrize("how", ["access", "hangup", "switching"])
async def test_timed_out_without_access_can_still_opt_out(
    room, waiting, monkeypatch, how
):
    await room.ear(ALICE, False)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    if how != "access":
        room.session.flags.switching_provider = how == "switching"
        bot = await command_bot(session=room.session)
        answer = await text_command(
            bot, room.session.guild, room.people[ALICE], "hangup"
        )
        assert "opted out of spoken updates" in answer.await_args.args[0]
        room.session.flags.switching_provider = False
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE, BOB})
    await _finish(room, waiting)
    await room.let(2)
    assert len(room.vendor.sessions) == 1


@pytest.mark.parametrize("how", ["word", "button"])
async def test_ear_withdrawal_during_playback_after_timeout(room, local, how):
    _, job = local
    await room.ear(BOB)
    await room.say_alexa(BOB)
    if how == "button":
        await room.click(BOB)
    await room.click(ALICE, "Leave")
    await _time_out(room)
    visit = await _visit(room, job)
    await room.let(1)
    assert visit.announcements
    output = room.session.audio_playback_manager
    output.state = "playing"
    before = output.flushes
    await room.ear(BOB, False)
    await room.ear(BOB)
    assert visit.open is (how == "button")
    assert (output.flushes > before) is (how != "button")
    if how == "button":
        await room.leave_voice(BOB)
        assert not visit.open


@pytest.mark.parametrize("when", ["opening", "sending", "playing"])
async def test_join_adopts_the_visit_but_never_repeats_its_result(room, waiting, when):
    if when == "opening":
        room.vendor.may_open.clear()
    await _finish(room, waiting)
    await room.let(1)
    await room.talk(ALICE, BOB)
    if when != "opening":
        visit = room.vendor.sessions[-1]
        assert visit.queue and not visit.voices
        if when == "sending":
            visit.may_announce.clear()
        await room.let(1)
        if when == "playing":
            assert visit.announcements
            room.session.audio_playback_manager.state = "playing"
    click = await room.click(BOB)
    assert not room.call.status.announcing and room.inside == {BOB}
    await room.talk(ALICE, BOB)
    room.vendor.may_open.set()
    await click.task
    assert "You’re in" in click.answer
    visit = room.vendor.sessions[-1]
    visit.may_announce.set()
    await room.settle()
    room.session.audio_playback_manager.state = "idle"
    await room.talk(frames=40)
    await room.let(5)
    await room.let(31)
    assert len(room.vendor.sessions) == 2 and visit.open and visit.voices == {BOB}
    assert len(visit.announcements) == 1


async def test_an_uncertain_write_after_adoption_is_final(room, waiting):
    visit = await _visit(room, waiting)
    started, finish = asyncio.Event(), asyncio.Event()
    attempts = []

    async def send(text, *, can_publish):
        assert can_publish()
        attempts.append(text)
        started.set()
        await finish.wait()
        raise OSError

    visit.announce = send
    await room.let(1)
    assert started.is_set()
    await room.click(BOB)
    finish.set()
    await room.settle()
    await room.let(10)
    assert len(attempts) == 1 and visit.open


async def test_a_failed_join_does_not_adopt_a_visit(room, waiting, monkeypatch):
    visit = await _visit(room, waiting)

    def no_lane(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setattr(room.session.live.mixer, "add", no_lane)
    await room.click(BOB)
    assert not room.inside and room.call.status.announcing
    await room.let(1)
    assert visit.announcements
    await room.let(9)
    assert visit.open
    await room.let(1)
    assert not visit.open


@pytest.mark.parametrize("how", ["open", "drop", "expiry", "error", "stalled", "tool"])
async def test_a_visit_never_retries_renews_or_posts_notices(room, waiting, how):
    vendor = room.vendor
    if how == "open":
        vendor.error = OSError("private")
        await _finish(room, waiting)
        await room.let(1)
        vendor.error = None
    else:
        visit = await _visit(room, waiting)
        if how == "tool":
            visit.request("tool", "Start again")
            visit.events(
                DelegationFinishedEvent(visit.window_epoch, 1, "tool", "tool", "failed")
            )
            await room.settle()
            assert (
                "not available" in visit.replies[-1] and not room.session.board.jobs()
            )
        elif how == "error":
            visit.events(
                WindowHealthEvent(visit.window_epoch, 1, "error", "server_error")
            )
            await room.let(2)
            visit.hang_up("error")
        elif how == "expiry":
            visit.events(
                WindowStartedEvent(visit.window_epoch, 1, "s", room.clock() + 1, "m")
            )
        elif how == "stalled":
            visit.accepts = False
            await room.talk()
        else:
            visit.hang_up("disconnect")
    await room.let(60)
    await room.let(60)
    assert not room.told and not room.cues and room.call.status.window_epoch == 2
    assert not vendor.connected and not room.call.status.announcing


@pytest.mark.parametrize("speaks", [False, True])
async def test_a_result_just_before_timeout_gets_time_to_speak(room, speaks):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    news = room.session.deps.news
    ticket = news.expect(room.session.conversation_memory.current)
    await room.talk(frames=40)
    room.call.tick()
    await room.let(29)
    ticket.result("Count = 42")
    news.close(ticket)
    await room.let(0.5)
    (call,) = room.vendor.sessions
    assert call.announcements == ["Count = 42"]
    await room.let(1)
    assert call.open and room.inside == {ALICE}
    if speaks:
        output = room.session.audio_playback_manager
        output.state = "playing"
        await room.let(1)
        output.state = "idle"
    else:
        await room.let(8)
    assert call.open
    await room.let(2)
    assert not call.open and not room.inside


@pytest.mark.parametrize("answer", ["before", "during", "after"])
async def test_a_question_and_result_share_the_ticket_not_the_attempt(
    room, waiting, answer
):
    board, news = room.session.board, room.session.deps.news
    pending = waiting.tool(question="Which file? token=private")
    await room.settle()
    item = news.peek()
    line = room.session.conversation_memory.current.lines[-1]
    assert item.line == line and line.text == 'Task 1 asks: "Which file? [redacted]"'
    await room.let(1)
    visit = room.vendor.sessions[-1]
    assert room.call.status.announcing and "Pi update" in room.card
    if answer == "during":
        visit.may_announce.clear()
    if answer != "before":
        await room.let(1)
        assert item.claimed
    assert board.tell(1, "Notes", by=room.people[ALICE], source_id=1).accepted
    assert await pending == "Notes"
    assert not news.valid(item)
    visit.may_announce.set()
    await room.settle()
    await room.let(11)
    prompt = (
        "The agent working on task 1 needs an answer from the people in this call. "
        'Don\'t answer it yourself. Ask them: "Which file? [redacted]" '
        "Tell them to say Alexa to answer. When somebody answers, delegate, so that the backend sends the answer with tell_task."
    )
    assert visit.announcements == ([prompt] if answer == "after" else [])
    assert line in room.session.conversation_memory.current.lines
    assert all(
        "tell_task" not in m.text
        for m in room.session.conversation_memory.current.lines
    )
    assert all("tell_task" not in m.content for m in room.tasks)
    assert not visit.voices and not visit.open
    await _finish(room, waiting)
    result = news.peek()
    assert result.ticket is item.ticket
    await room.let(1)
    await room.let(1)
    assert room.vendor.sessions[-1].announcements == [result.line.text]
    assert "Result of task 1" in result.line.text


@pytest.mark.parametrize("cloud", [False, True])
async def test_question_retry_keeps_quoted_data_and_only_local_voice_gets_instructions(
    room, local, cloud
):
    call, job = local
    await room.talk(frames=40)
    await room.let(5)
    job.tool(question='Which "file"? ' + "🌊" * 1200)
    await room.settle()
    history = room.session.conversation_memory.current
    line = history.lines[-1].text
    assert line.startswith('Task 1 asks: "Which \\"file\\"? ') and line.endswith('…"')
    assert len(line.encode()) <= RESULT_LINE_BYTES
    if cloud:
        await room.session.switcher.set_brain(room.ctx, "cloud")
        await room.settle()
        call = room.vendor.sessions[-1]
    announce = call.announce
    attempts = []

    async def refuse_once(text, *, can_publish):
        attempts.append(text)
        if len(attempts) == 1:
            return False
        return await announce(text, can_publish=can_publish)

    call.announce = refuse_once
    await room.let(16)
    await room.let(1)
    (spoken,) = call.announcements
    assert attempts == [spoken, spoken]
    assert len(spoken.encode()) <= RESULT_LINE_BYTES
    if cloud:
        assert spoken.startswith('Task 1 asks: "Which \\"file\\"? ')
        assert (
            '…" Ask them to answer on Discord' in spoken and "tell_task" not in spoken
        )
    else:
        assert 'Ask them: "Which \\"file\\"? ' in spoken
        assert '…" When somebody answers' in spoken and spoken.endswith("tell_task.")
    assert history.lines[-1].text == line


async def test_join_adopting_a_question_does_not_need_another_wake(room, waiting):
    waiting.tool(question="Choose", options=["Blue", "Black"])
    await room.settle()
    await room.let(1)
    visit = room.vendor.sessions[-1]
    visit.may_announce.clear()
    await room.let(1)
    await room.click(BOB)
    visit.may_announce.set()
    await room.settle()
    await room.let(2)
    (spoken,) = visit.announcements
    assert "Blue" in spoken and "Alexa" not in spoken
    assert room.cues.count("task_ask") == 1


async def test_join_during_question_playback_merges_instead_of_repeating(room, local):
    call, job = local
    job.tool(question="Which?")
    await room.settle()
    await room.let(1)
    output = room.session.audio_playback_manager
    output.state = "playing"
    await room.let(61)
    await room.click(BOB)
    output.state = "idle"
    await room.let(1)
    assert len(call.announcements) == 1 and not room.session.deps.news.pending


async def test_question_only_repeats_on_new_connected_permits(room, local):
    call, job = local
    job.tool(question="Which?", options=["Blue", "Green"])
    await room.settle()
    await room.let(1)
    assert len(call.announcements) == 1
    spoken = call.announcements[0]
    assert "Blue" in spoken and "Green" in spoken and "Alexa" not in spoken
    await room.let(59)
    await room.click(BOB)
    await room.let(1)
    await room.click(BOB)
    await room.let(1)
    assert len(call.announcements) == 1
    for times in (2, 3, 3):
        await room.click(BOB, "Leave")
        await room.click(BOB)
        await room.let(1)
        assert call.announcements == [spoken] * times
        assert room.cues.count("task_ask") == times
        await room.let(60)
    history = room.session.conversation_memory.current.lines
    assert sum("asks:" in line.text for line in history) == 1


@pytest.mark.parametrize("case", ["answer", "last", "drop", "switch"])
async def test_queued_reminder_cannot_visit_or_follow_a_connection(room, local, case):
    call, job = local
    pending = job.tool(question="Which?")
    board = room.session.board
    await room.settle()
    await room.let(1)
    await room.let(61)
    call.may_announce.clear()
    await room.click(BOB)
    await room.let(1)
    news = room.session.deps.news
    try:
        assert news.pending
        if case == "answer":
            assert board.tell(1, "One", by=room.people[ALICE], source_id=1).accepted
            assert not news.pending and await pending == "One"
        elif case == "last":
            await room.click(BOB, "Leave")
            # Silence keeps Alice on the audience list but permits no reminder visit.
            assert room.call.stop_user(ALICE, "idle")
            assert not news.pending
        elif case == "drop":
            call.hang_up("disconnect")
        else:
            await room.session.switcher.set_brain(room.ctx, "cloud")
    finally:
        call.may_announce.set()
    await room.settle()
    await room.let(4)
    await room.let(3)
    assert not news.pending and not room.call.status.announcing
    assert sum(len(c.announcements) for v in room.vendors for c in v.sessions) == 1
    if case == "last":
        assert len(room.vendor.sessions) == 1


@pytest.mark.parametrize("cue", ["off", "fail", "on"])
async def test_question_cue_is_best_effort_even_after_uncertain_write(
    room, local, monkeypatch, cue
):
    call, job = local
    monkeypatch.setattr(Scenario, "LIVE_READY_CUE", cue != "off")
    seen = []

    def overlay(sound):
        seen.append(sound)
        if cue == "fail":
            raise ValueError("hidden")
        return True

    room.session.audio_playback_manager.overlay_cue = overlay
    announced = call.announce

    async def unknown(text, *, can_publish):
        assert await announced(text, can_publish=can_publish)
        raise TimeoutError

    call.announce = unknown
    job.tool(question="Which?" + "中" * 500, options=["a" * 80, "b" * 80])
    await room.settle()
    await room.let(1)
    await room.let(4)
    (spoken,) = call.announcements
    assert "Which?" in spoken and "Discord" in spoken and "aaaa" not in spoken
    assert len(spoken.encode()) <= RESULT_LINE_BYTES
    assert seen == ([] if cue == "off" else ["task_ask"])
    await room.click(BOB)
    await room.let(11)
    assert len(call.announcements) == 1


async def test_missed_first_announcement_does_not_spend_a_write(room, local):
    _, job = local
    await room.click(ALICE, "Leave")
    job.tool(question="Which?")
    await room.settle()
    await room.let(3)
    assert not room.vendor.connected
    room.vendor.may_open.clear()
    click = await room.click(BOB)
    assert not room.session.deps.news.pending
    room.vendor.may_open.set()
    await click.task
    await room.let(1)
    call = room.vendor.sessions[-1]
    for times in (1, 2, 3):
        if times > 1:
            await room.let(60)
            await room.click(ALICE)
            await room.let(1)
            await room.click(ALICE, "Leave")
        assert len(call.announcements) == times


async def test_two_results_share_one_visit_with_fresh_timers(room, local):
    _, first = local
    board = room.session.board
    assert board.submit("second", "Summarize", fresh_speech=True)[0]
    await room.settle()
    second = await board.runner.started()
    await _time_out(room)
    first.finish()
    await room.settle()
    visit = await _visit(room, second)
    await room.let(1)
    assert len(visit.announcements) == 1
    flushed = room.session.audio_playback_manager.flushes
    room.session.audio_playback_manager.state = "playing"
    await room.let(53)
    room.session.audio_playback_manager.state = "idle"
    await room.let(4)
    assert len(visit.announcements) == 2
    assert (
        room.session.audio_playback_manager.flushes == flushed
    )  # Still the same output stream.
    await room.let(9)
    assert visit.open
    await room.let(1)
    assert not visit.open and len(room.vendor.sessions) == 2


async def test_a_speaking_visit_at_its_deadline_cannot_consume_the_next_result(room):
    news = room.session.deps.news
    conversation = room.session.conversation_memory.current
    await room.click(BOB)
    second = news.expect(conversation)
    await _time_out(room)
    await room.click(ALICE)
    first = news.expect(conversation)
    await _time_out(room)
    assert set(first.audience) == {ALICE} and set(second.audience) == {ALICE, BOB}
    first.result("one")
    news.close(first)
    second.result("two")
    news.close(second)
    await room.let(1)
    await room.let(1)
    visit = room.vendor.sessions[-1]
    assert visit.announcements == ["one"]
    output = room.session.audio_playback_manager
    flushed = output.flushes
    output.state = "playing"
    await room.let(58)
    assert visit.open and output.flushes == flushed

    room.vendor.may_close.clear()
    try:
        await room.let(1)
        assert not visit.open and output.flushes > flushed
        await room.click(ALICE, "Leave")
        output.state = "idle"
        await room.let(1)
        assert room.vendor.connected == {visit} and visit.announcements == ["one"]
        pending = news.peek()
        assert pending is not None and pending.ticket is second and not pending.tried
        assert set(second.audience) == {BOB}
    finally:
        room.vendor.may_close.set()
    await room.settle()
    await room.let(1)
    await room.let(1)
    assert room.vendor.sessions[-1].announcements == ["two"]


async def test_an_expired_write_cannot_take_or_requeue_the_next_result(room, local):
    _, first = local
    board = room.session.board
    assert board.submit("second", "Summarize", fresh_speech=True)[0]
    await room.settle()
    second = await board.runner.started()
    await _time_out(room)
    first.finish()
    await room.settle()
    room.clock.advance(116)
    visit = await _visit(room, second)
    visit.may_announce.clear()
    await room.let(1)
    room.clock.advance(3)
    room.call.tick()
    assert not visit.open
    await room.settle()
    await room.let(1)
    await room.let(1)
    current = room.vendor.sessions[-1]
    visit.may_announce.set()
    await room.settle()
    await room.let(20)
    assert not visit.announcements and not current.open
    assert current.announcements == ['Result of task 2 ("Summarize"): Done']
    assert len(room.vendor.sessions) == 3


async def test_a_gateway_loss_during_a_visit_write_spends_the_attempt(room, waiting):
    visit = await _visit(room, waiting)
    visit.may_announce.clear()
    await room.let(1)
    room.session.links.gateway_lost()
    visit.may_announce.set()
    await room.settle()
    assert not visit.announcements and not visit.open
    message = room.session.ui_manager.standby_message
    Card(room.session, ear=[ALICE])
    room.session.ui_manager.standby_message = message
    await room.session.reconcile_after_gateway_reset()
    await room.let(60)
    assert len(room.vendor.sessions) == 2 and not room.told


async def test_join_while_a_visit_closes_waits_for_its_slot(room, waiting):
    visit = await _visit(room, waiting)
    room.vendor.may_close.clear()
    await room.click(ALICE, "Leave")
    click = await room.click(BOB)
    await room.let(45)
    assert not visit.open and room.vendor.connected == {visit} and not click.task.done()
    room.vendor.may_close.set()
    await click.task
    assert room.inside == {BOB} and len(room.vendor.sessions) == 3


@pytest.mark.parametrize("when", ["reserved", "connecting", "active"])
async def test_a_lost_link_does_not_strand_a_visit_or_its_mixer(
    room, waiting, when, monkeypatch
):
    session = room.session
    await _finish(room, waiting)
    vendor = room.vendor
    if when == "connecting":
        vendor.may_open.clear()
    room.call.tick()
    assert room.call.status.announcing
    if when != "reserved":
        await room.settle()
    voice = session.voice_connection.is_connected
    voice.return_value = False
    if when == "active":
        await session.handle_voice_connection_update(7, None)
    vendor.may_open.set()
    await room.settle()
    assert not room.call.status.announcing and not vendor.connected
    if when == "reserved":
        assert len(vendor.sessions) == 1
    voice.return_value = True
    if when == "active":
        await session.handle_voice_connection_update(None, 7)
    await room.let(60)
    assert room.call.status.window_epoch == 2 and not room.told
    pushed = []
    monkeypatch.setattr(session.live.mixer.chunks, "push", pushed.append)
    await room.talk(ALICE)
    assert not pushed


@pytest.mark.parametrize("when", ["sending", "speaking", "opening"])
async def test_a_visit_has_a_hard_deadline_even_if_blocked(room, waiting, when):
    if when == "opening":
        room.vendor.may_open.clear()
    visit = await _visit(room, waiting)
    if when == "sending":
        visit.may_announce.clear()
    await room.let(1)
    if when == "speaking":
        room.session.audio_playback_manager.state = "playing"
    await room.let(58)
    assert room.call.status.announcing
    await room.let(1)
    assert not room.call.status.announcing
    visit.may_announce.set()
    room.vendor.may_open.set()
    await room.session.wait_quiescent()
    await room.let(30)
    assert not room.vendor.connected and room.call.status.window_epoch == 2
    assert bool(visit.announcements) is (when == "speaking")


@pytest.mark.parametrize("delay", [15, 121])
async def test_only_a_verified_gateway_can_start_a_visit(room, waiting, delay):
    session = room.session
    message = session.ui_manager.standby_message
    card = Card(session, ear=[ALICE])
    session.ui_manager.standby_message = message
    session.links.gateway_lost()
    card.release.clear()
    read = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    session.links.gateway_lost()
    await _finish(room, waiting)
    await room.let(1)
    assert not room.vendor.connected
    card.release.set()
    await read
    await room.let(delay)
    assert not room.vendor.connected
    await session.reconcile_after_gateway_reset()
    await room.let(1)
    await room.let(1)
    assert bool(room.vendor.sessions[-1].announcements) is (delay < 120)


@pytest.mark.parametrize("issue", ["gateway", "mute", "unknown", "access"])
async def test_automatic_write_rechecks_discord_even_in_a_normal_call(
    room, local, issue, monkeypatch
):
    call, job = local
    call.may_announce.clear()
    await room.talk(frames=40)
    await _finish(room, job)
    await room.let(5)
    session = room.session
    me = session.guild.me
    if issue == "gateway":
        session.links.gateway_lost()
    elif issue == "access":
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    else:
        me.voice = None if issue == "unknown" else SimpleNamespace(mute=True)
    call.may_announce.set()
    await room.settle()
    assert not call.announcements
    if issue == "gateway":
        message = session.ui_manager.standby_message
        Card(session, ear=[ALICE])
        session.ui_manager.standby_message = message
        await session.reconcile_after_gateway_reset()
    me.voice = SimpleNamespace(mute=False)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE, BOB})
    if issue == "access":
        assert not room.inside and not call.open
        await room.click(ALICE)
        call = room.vendor.sessions[-1]
    await room.let(1)
    assert len(call.announcements) == 1


@pytest.mark.parametrize("target", ["gemini-live", "cloud"])
async def test_a_committed_switch_stops_a_visit(room, waiting, target):
    visit = await _visit(room, waiting)
    old = room.vendor
    session = room.session
    if target == "cloud":
        await session.switcher.set_brain(room.ctx, target)
    else:
        await session.set_provider(room.ctx, target)
    await room.let(5)
    assert not visit.open and not visit.announcements and not old.connected
    assert not room.vendor.connected and not room.cues


async def test_a_shared_model_without_announcements_drops_ready_results(room, waiting):
    session = room.session
    await session.set_provider(room.ctx, "gemini-live")
    await _finish(room, waiting)
    await room.let(1)
    assert not room.vendor.sessions and session.deps.news.peek() is None
    await session.set_provider(room.ctx, "openai-live")
    await room.let(1)
    assert not room.vendor.sessions


async def test_a_job_finishing_during_disposal_cannot_reopen_the_old_model(
    room, waiting
):
    old = room.vendor
    session = room.session
    disposing, release = asyncio.Event(), asyncio.Event()

    async def dispose():
        disposing.set()
        await release.wait()

    old.aclose = dispose
    switch = asyncio.create_task(session.set_provider(room.ctx, "gemini-live"))
    try:
        await asyncio.wait_for(disposing.wait(), 1)
        await _finish(room, waiting)
        await room.let(2)
        assert not old.connected and len(old.sessions) == 1
    finally:
        release.set()
        await switch
    assert "Done" in session.conversation_memory.current.lines[-1].text


@pytest.mark.parametrize("join_before_result", [True, False])
async def test_a_task_without_listeners_can_gain_an_audience_before_it_ends(
    room, local, join_before_result
):
    _, job = local
    session = room.session
    await room.click(ALICE, "Leave")
    await _finish(room, job)
    assert session.board.submit("second", "Summarize", fresh_speech=True)[0]
    second = await session.board.runner.started()
    if not join_before_result:
        await _finish(room, second)
    await room.click(BOB)
    if join_before_result:
        await _finish(room, second)
    await room.let(5)
    line = session.conversation_memory.current.lines[-1]
    assert "Summarize" in line.text
    assert room.vendor.sessions[-1].announcements == (
        [line.text] if join_before_result else []
    )


async def test_leave_opts_out_even_if_you_rejoin_after_the_task_ends(room, local):
    first, job = local
    await room.click(ALICE, "Leave")
    assert not job.abort and not room.inside
    job.finish()
    await room.session.board.wait_settled()
    await room.let(20)
    assert len(room.vendor.sessions) == 1 and not first.announcements
    await room.click(ALICE)
    second = room.vendor.sessions[-1]
    started, result = second.history
    assert "accepted" in started.text and "Done" in result.text
    await room.let(20)
    assert not second.announcements


async def test_after_switching_models_the_next_question_can_ask_if_it_is_done(
    room, local
):
    first, job = local
    session = room.session
    await room.click(ALICE, "Leave")
    await session.wait_quiescent()
    notice = await room.command(
        ALICE, lambda ctx: session.set_provider(ctx, "gemini-live")
    )
    assert "Gemini" in notice and not job.abort
    job.finish()
    await session.board.wait_settled()
    assert not first.announcements
    assert session.conversation_memory.current.begin()
    await room.click(ALICE)
    window = room.vendor.sessions[-1]
    started, line = window.history
    assert started.text == 'Task 1 accepted: "Take notes"'
    assert "Done" in line.text
    window.say("user", "Is it done?")
    assert session.conversation_memory.current.lines[-1].text == "Is it done?"


async def test_join_answers_in_private_with_one_sound_per_person_and_the_card_shows_it(
    room,
):
    assert "nobody" in room.card and "no mics sent" in room.card
    assert "You’re in" in (await room.click(ALICE)).answer
    assert "You’re in" in (await room.click(BOB)).answer
    assert room.listed.endswith("Alice, Bob")
    assert re.search(r"🟢 .*connected <t:\d+:R> · silence costs", room.card)
    assert "Still in" in (await room.click(ALICE)).answer
    await room.talk(ALICE, BOB, CAROL)
    assert room.vendor.sessions[-1].voices == {ALICE, BOB}
    assert len(room.vendor.sessions) == 1
    assert room.cues == ["live_start"] * 2 and not room.told


async def test_only_the_private_receipt_expires_even_if_deletion_fails(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    reply = SimpleNamespace(delete=AsyncMock(side_effect=OSError()))
    click.followup.send.side_effect = None
    click.followup.send.return_value = reply
    room.vendor.may_open.set()
    await click.task
    assert "You’re in" in click.answer and not room.told
    reply.delete.assert_awaited_once_with(delay=60)
    room.cards[0].delete.assert_not_called()
    assert "delete_after" not in room.text.send.await_args.kwargs
    leave = await room.click(ALICE, "Leave")
    assert leave.response.send_message.await_args.kwargs["delete_after"] == 60


async def test_nobody_reads_joined_before_the_call_is_connected(room):
    room.vendor.may_open.clear()
    clicks = [await room.click(ALICE) for _ in range(2)]
    await room.talk(ALICE)
    for click in clicks:
        click.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        assert not click.task.done() and not click.followup.send.await_args_list
    assert "**Waiting:** Alice" in room.card and "🟢 **" not in room.card
    room.vendor.may_open.set()
    await asyncio.gather(*(click.task for click in clicks))
    assert all("You’re in" in click.answer for click in clicks)
    assert room.cues == ["live_start"]
    assert ALICE in room.vendor.sessions[-1].voices  # Said while connecting.
    assert len(room.vendor.sessions) == 1


async def test_a_call_that_cannot_open_says_why_and_takes_nobody_in(room):
    room.vendor.error = PermissionError("sk-secret")
    click = await room.click(ALICE)
    await room.settle()
    assert "not connected" in click.answer
    assert room.cues == ["live_fail"]
    (reason,) = room.told
    assert "couldn't reach OpenAI" in reason and "secret" not in reason
    assert not room.inside and "Couldn’t start the call" in room.card
    room.vendor.error = None
    assert "You’re in" in (await room.click(ALICE)).answer
    assert "Last call" not in room.card


@pytest.mark.parametrize("success", [True, False])
async def test_no_intermediate_failure_on_initial_retry(room, success):
    opening = room.vendor.open_window
    retry = asyncio.Event()
    go = asyncio.Event()
    attempts = []

    async def start(**kw):
        attempts.append(kw["window_epoch"])
        if len(attempts) == 1:
            raise ConnectionRefusedError
        retry.set()
        await go.wait()
        if not success:
            raise TimeoutError
        return await opening(**kw)

    room.vendor.open_window = start
    click = await room.click(ALICE)
    await wait_until(retry.is_set)
    assert not room.cues and not room.told and not click.task.done()
    go.set()
    await click.task
    await room.settle()
    assert room.cues == (["live_start"] if success else ["live_fail"])
    assert len(room.told) == int(not success)
    assert attempts == [1, 2]


async def test_a_refusal_to_open_is_named(room):
    room.vendor.error = AIConnectionError("rejected", code="insufficient_quota")
    await room.click(ALICE)
    await room.settle()
    assert "Couldn’t start the call" in room.told[0] and "out of quota" in room.told[0]


async def test_a_lost_answer_leaves_the_person_in_and_is_said_in_the_channel(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    click.followup.send = AsyncMock(side_effect=RuntimeError("Unknown interaction"))
    room.vendor.may_open.set()
    await click.task
    await room.settle()
    assert room.inside == {ALICE}
    (text,) = room.told
    assert "Alice" in text and "check the card" in text


@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        ("switching_provider", "After the switch"),
        ("control_link_down", "Discord reconnects"),
        ("reader", "can’t receive audio"),
        ("deafened", "server-deafened"),
        ("elsewhere", "Join my voice channel"),
        ("stranger", "restricted"),
        ("closed", "Session ended"),
    ],
)
async def test_join_says_in_private_why_it_does_nothing(
    room, monkeypatch, trouble, why
):
    flags = room.session.flags
    if trouble == "reader":
        flags.reader_ok = False
    elif trouble == "elsewhere":
        del room.channel.voice_states[ALICE]
    elif trouble == "stranger":
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    else:
        setattr(flags, trouble, True)
    assert why in (await room.click(ALICE)).answer
    assert not room.inside and not room.vendor.sessions and not room.told
    if trouble == "closed":
        flags.closed = False  # For the cleanup.


async def test_the_wake_word_is_answered_by_a_sound_once_they_are_heard(room):
    await room.ear(ALICE)
    room.vendor.may_open.clear()
    await room.say_alexa(ALICE)
    assert room.inside == {ALICE} and not room.cues
    room.vendor.may_open.set()
    await room.settle()
    assert room.cues == ["live_start"]
    await room.say_alexa(ALICE)  # Already in: it restarts the time.
    assert room.cues == ["live_start"]
    assert not room.told


async def test_only_one_ready_sound_if_the_first_connection_dies_before_join(room):
    open_window = room.vendor.open_window

    async def drop_first(**kwargs):
        session = await open_window(**kwargs)
        if len(room.vendor.sessions) == 1:
            session.hang_up("disconnect")
        return session

    room.vendor.open_window = drop_first
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    await room.let(1)
    assert room.cues == ["live_start"]


async def test_no_sound_for_somebody_who_left_before_the_call_was_ready(room):
    await room.click(BOB)
    await room.click(BOB, "Leave")
    await room.settle()
    room.vendor.may_open.clear()
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    assert "mic is out" in (await room.click(ALICE, "Leave")).answer
    await room.click(BOB)
    room.vendor.may_open.set()
    await room.settle()
    assert room.inside == {BOB} and room.cues == [
        "live_start",
        "live_end",
        "live_start",
    ]


async def test_no_sound_for_somebody_who_leaves_in_the_same_moment(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    scan = room.session.live.wake_pool.scans[ALICE]
    await room.talk(ALICE, frames=2)
    room.session.live.on_wake_detected(ALICE, scan.grant.token, scan.serial)
    assert room.call.stop_user(ALICE)  # Before the loop comes to the answer.
    await room.settle()
    assert room.cues == ["live_start", "live_end"]


def leave_request(session, key="bye", *, args="{}", siblings=()):
    calls = (*siblings, ToolCall("leave-" + str(key), "leave_call", args))
    session.events(
        ToolBatchRequestedEvent(
            session.window_epoch, session.socket_epoch, "batch", key, key, calls
        )
    )


async def test_join_uses_one_scanner_and_keeps_its_own_timer_and_permit(room):
    await room.click(ALICE)
    pool = room.session.live.wake_pool
    permit = room.session.consent_registry.snapshot.calls[ALICE]
    old = pool.scans[ALICE]
    assert old.grant is permit
    await room.ear(ALICE)
    assert pool.scans[ALICE].grant.source == "wake_word"
    await room.session.handle_reactions_cleared(None)
    assert pool.scans[ALICE].grant is permit and pool.scans[ALICE] is not old
    await room.let(890)
    await room.say_alexa(ALICE)
    await room.talk(frames=10)
    await room.let(100)
    assert room.inside == {ALICE} and room.cues == ["live_start"]
    assert not room.session.consent_registry.snapshot.grants
    assert room.call.status.people[0].way == "button"
    await room.click(ALICE, "Leave")
    assert not pool.has_user(ALICE)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "other",
        "both",
        "expired",
        "answered",
        "delegated",
        "rejoin",
        "late",
        "finished",
        "disconnect",
        "args",
        "no_key",
        "too_short",
        "role",
    ],
)
async def test_voice_leave_requires_one_fresh_speaker_and_one_matching_delegation(
    room, case, monkeypatch
):
    await room.click(ALICE)
    await room.click(BOB)
    session = room.vendor.sessions[-1]
    await room.say_alexa(ALICE)
    if case == "both":
        await room.say_alexa(BOB)
    await room.talk(
        BOB if case == "other" else ALICE, frames=4 if case == "too_short" else 24
    )
    if case == "expired":
        await room.let(8)
    if case == "answered":
        session.audio(10)
    if case == "delegated":
        session.request("other")
    session.request("bye")
    if case == "rejoin":
        await room.click(ALICE, "Leave")
        await room.click(ALICE)
    if case == "late":
        await room.let(121)
    if case == "finished":
        session.answered("bye")
    if case == "disconnect":
        session.hang_up("disconnect")
        await room.let(1)
    if case == "role":
        monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    if case == "ok":
        await room.let(9)  # Eight seconds constrain the snapshot, not its use.
    leave_request(
        session,
        None if case == "no_key" else "bye",
        args='{"target":1}' if case == "args" else "{}",
    )
    left = case in ("ok", "role")
    assert room.inside == ({BOB} if left else {ALICE, BOB})
    await room.settle()
    if left:
        assert "Alice" in session.replies[-1] and room.cues == ["live_start"] * 2
        await room.click(BOB, "Leave")
        assert room.cues[-1] == "live_end"
    elif case != "disconnect":
        assert "Leave" in session.replies[-1]


async def test_last_voice_leave_preempts_every_sibling_and_opts_out(room, local):
    session, job = local
    before = tuple(room.tasks)
    ticket = room.session.deps.news.expect(room.session.conversation_memory.current)
    await room.say_alexa(ALICE)
    await room.talk(ALICE, frames=24)
    session.request("bye")
    leave_request(
        session,
        siblings=(
            ToolCall("task", "run_task", '{"text":"Work"}'),
            ToolCall("post", "show_text", '{"title":"A","text":"B"}'),
        ),
    )
    assert not room.inside and not ticket.audience
    await room.settle()
    assert tuple(room.tasks) == before and len(room.session.board.jobs()) == 1
    assert not job.abort and room.cues == ["live_start", "live_end"]


@pytest.mark.parametrize("stop", ["leave", "switch", "drop", "clear"])
async def test_a_delayed_detection_cannot_name_a_speaker_on_a_new_connection(
    room, stop
):
    await room.click(ALICE)
    await room.click(BOB)
    recognized = await room.said_alexa(ALICE)
    if stop == "leave":
        await room.click(ALICE, "Leave")
        await room.click(ALICE)
    elif stop == "switch":
        await room.command(ALICE, lambda c: room.session.set_provider(c, "gemini-live"))
    elif stop == "drop":
        room.vendor.sessions[-1].hang_up("disconnect")
        await room.let(1)
    else:
        room.call.forget()
    await room.settle()
    await recognized()
    await room.talk(ALICE, frames=30)
    session = room.vendor.sessions[-1]
    session.request("bye")
    leave_request(session)
    await room.settle()
    assert "Leave" in session.replies[-1] and room.inside == {ALICE, BOB}


async def test_even_a_new_wake_cannot_be_spent_by_a_duplicate_tool(room):
    await room.click(ALICE)
    await room.click(BOB)
    session = room.vendor.sessions[-1]
    for uid in (ALICE, BOB):
        await room.say_alexa(uid)
        await room.talk(uid, frames=24)
        key = str(uid)
        session.events(
            ToolBatchRequestedEvent(
                session.window_epoch,
                1,
                key,
                None,
                None,
                (ToolCall("same", "leave_call", "{}"),),
                atomic=True,
            )
        )
        await room.settle()
        assert room.inside == {BOB}
    assert "Alice" in session.replies[0] and "Leave" in session.replies[-1]


async def test_call_only_detector_ends_with_the_permit_not_the_reaction(room):
    await room.click(ALICE)
    live = room.session.live
    permit = live.wake_pool.scans[ALICE].grant
    await room.ear(ALICE)
    await room.talk(ALICE)
    await room.ear(ALICE, False)
    assert live.wake_pool.scans[ALICE].grant is permit
    await room.talk(ALICE)
    assert room.vendor.sessions[-1].voices == {ALICE}
    await room.click(ALICE, "Leave")
    assert not live.wake_pool.has_user(ALICE)
    await room.talk(ALICE)
    assert not room.inside


async def test_an_old_wake_word_calls_nobody(room):
    await room.ear(ALICE)
    old = room.session.consent_registry.snapshot.grants[ALICE]
    await room.ear(ALICE, False)
    await room.ear(ALICE)
    room.session.live.on_wake_detected(ALICE, old.token, 0)
    await room.settle()
    assert not room.inside and not room.cues


async def test_hangup_takes_out_only_whoever_sends_it(room):
    hangup = room.session.live.hangup_live_window
    assert "not in the call" in await room.command(ALICE, hangup)
    await room.click(ALICE)
    await room.click(BOB)
    assert "not in the call" in await room.command(CAROL, hangup)
    assert "mic is out" in await room.command(ALICE, hangup)
    assert room.inside == {BOB} and len(room.vendor.connected) == 1
    assert "mic is out" in await room.command(BOB, hangup)
    await room.settle()
    assert not room.vendor.connected and "no mics sent" in room.card
    assert "not in the call" in (await room.click(BOB, "Leave")).answer


@pytest.mark.parametrize("cleared", [None, "consent", "one"])
async def test_the_ear_ends_a_call_by_word_but_not_one_by_button(room, cleared):
    for uid in (ALICE, BOB, CAROL):
        await room.ear(uid)
    await room.say_alexa(ALICE)
    await room.say_alexa(BOB)
    await room.click(BOB)  # The longer promise wins.
    await room.click(CAROL)
    if cleared == "one":
        for uid in (ALICE, BOB, CAROL):
            await room.ear(uid, False)
    else:
        await room.session.handle_reactions_cleared(cleared)
    assert room.inside == {BOB, CAROL}
    await room.talk(ALICE, BOB, CAROL)
    assert room.vendor.sessions[-1].voices == {BOB, CAROL}


async def test_losing_a_role_blocks_join_but_not_leave(room, monkeypatch):
    monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", {42})
    room.people[ALICE].roles = [SimpleNamespace(id=42)]
    await room.click(ALICE)
    room.people[ALICE].roles.clear()
    assert "restricted" in (await room.click(ALICE)).answer
    assert room.inside == {ALICE}
    assert "mic is out" in (await room.click(ALICE, "Leave")).answer
    assert not room.inside


async def test_idle_exit_wins_over_a_simultaneous_cost_reminder(room):
    await room.click(ALICE)
    room.call.tick()
    await room.let(899)
    assert not room.told and not room.tasks
    await room.let(1)
    assert not room.inside and not room.tasks
    assert room.cues == ["live_start", "live_end"]
    assert "15 min of silence" in room.told[-1] and len(room.told) == 1


async def test_last_word_caller_gets_an_end_even_when_someone_joins_at_once(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    await room.let(33)
    assert not room.inside and not room.told and room.cues == ["live_start", "live_end"]
    await room.click(ALICE)
    room.call.stop_user(ALICE)
    room.call.join(BOB, "Bob")
    await room.settle()
    assert room.cues == ["live_start", "live_end"] * 2 + ["live_start"]


@pytest.mark.parametrize(
    ("reason", "code", "text"),
    [
        ("content", None, "content"),
        ("disconnect", "invalid_request_error", "rejected a command"),
        ("error", "invalid_model", "invalid_model"),
        ("error", "insufficient_quota", "out of quota"),
        ("disconnect", "insufficient_quota", "out of quota"),  # As the readers end.
        ("error", "INVALID_ARGUMENT", "INVALID_ARGUMENT"),
        ("disconnect", "PERMISSION_DENIED", "PERMISSION_DENIED"),
        ("disconnect", "RESOURCE_EXHAUSTED", "RESOURCE_EXHAUSTED"),
    ],
)
async def test_a_refusal_ends_the_call_for_everybody(room, reason, code, text):
    await room.click(ALICE)
    await room.click(BOB)
    session = room.vendor.sessions[-1]
    if code:
        session.events(WindowHealthEvent(session.window_epoch, 1, "error", code))
    session.hang_up(reason)
    await room.settle()
    (told,) = room.told
    assert "ended for everyone" in told and text in told
    assert room.cues == ["live_start"] * 2 + ["live_end"]
    assert not room.inside and text in room.card
    assert "You’re in" in (await room.click(ALICE)).answer


@pytest.mark.parametrize(
    "code", ["INTERNAL", "UNAVAILABLE", "deadline_exceeded", "secret words!"]
)
async def test_unfamiliar_errors_get_the_same_three_tries(room, code, caplog):
    await room.click(ALICE)
    for delay in (1, 2, 4, 8):
        session = room.vendor.sessions[-1]
        session.events(WindowHealthEvent(session.window_epoch, 1, "error", code))
        session.hang_up("disconnect")
        await room.let(delay)
    assert len(room.vendor.sessions) == 4 and not room.inside
    assert "3 tries" in room.card
    assert "secret" not in caplog.text + room.card + room.told[-1]


async def test_two_connected_calls_with_the_same_failure_each_report_it(room):
    for _ in range(2):
        await room.click(ALICE)
        room.vendor.sessions[-1].hang_up("content")
        await room.settle()
    assert len(room.told) == 2 and room.cues == ["live_start", "live_end"] * 2


async def test_switching_during_reconnect_keeps_the_retry_delay_and_the_participants(
    room,
):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    assert "Reconnecting" in room.card and "Alice" in room.listed
    assert room.cues == ["live_start", "live_end"]
    message = await room.command(
        ALICE, lambda ctx: room.session.set_provider(ctx, "gemini-live")
    )
    assert "Google Gemini Live" in message and room.inside == {ALICE}
    await room.ear(BOB)
    await room.say_alexa(BOB)
    assert room.cues == ["live_start", "live_end"] and not room.vendor.sessions
    await room.let(1)
    assert room.inside == {ALICE, BOB} and room.cues == [
        "live_start",
        "live_end",
        "live_start",
    ]
    assert "🟢 **" in room.card and "Reconnecting" not in room.card


async def test_switching_models_does_not_buy_another_retry(room):
    await room.click(ALICE)
    for delay in (1, 2, 4):
        room.vendor.sessions[-1].hang_up("disconnect")
        await room.settle()
        target = "gemini-live" if delay != 2 else "openai-live"
        await room.session.set_provider(room.ctx, target)
        await room.settle()
        assert not room.vendor.sessions and room.inside == {ALICE}
        await room.let(delay)
        assert room.vendor.connected
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    assert not room.inside and "3 tries" in room.card


async def test_three_failed_retries_leave_a_reason_and_join_works_again(room):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    room.vendor.error = OSError("no route")
    for pause in (1, 2, 4):
        await room.let(pause)
    assert room.call.status.window_epoch == 4 and not room.inside
    assert room.cues == ["live_start", "live_end"] and len(room.told) == 1
    assert "3 tries" in room.card and "couldn't reach" in room.card
    assert "Press **Join**" in room.told[-1]
    room.vendor.error = None
    assert "You’re in" in (await room.click(ALICE)).answer


@pytest.mark.parametrize("stop", ["leave", "gateway", "voice", "shutdown"])
async def test_a_stop_while_waiting_cancels_the_retry(room, stop, monkeypatch):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    assert room.inside == {ALICE}
    call = room.call
    match stop:
        case "leave":
            await room.click(ALICE, "Leave")
        case "gateway":
            monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
            room.session.links.gateway_lost()
            await room.settle()
        case "voice":
            await room.session.handle_voice_connection_update(7, None)
        case "shutdown":
            await call.shutdown()
    await room.let(60)
    assert not call.status.people and len(room.vendor.sessions) == 1
    assert room.cues == ["live_start", "live_end"]


@pytest.mark.parametrize("loss", ["left", "link", "deafened"])
async def test_reconnection_never_claims_to_hear_a_missing_voice(room, loss):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    room.vendor.may_open.clear()
    await room.let(1)
    click = await room.click(ALICE)
    assert not click.task.done()
    if loss == "left":
        room.channel.voice_states.pop(ALICE)
    elif loss == "link":
        room.session.voice_connection.is_connected.return_value = False
    else:
        room.session.notices.server_restricted(SimpleNamespace(mute=False, deaf=True))
    room.vendor.may_open.set()
    await room.settle()
    assert room.cues == ["live_start", "live_end"]
    if loss == "link":
        assert not click.task.done() and not room.call.hears(ALICE)
        room.session.voice_connection.is_connected.return_value = True
        await room.let(1)
        assert room.call.hears(ALICE) and "Still in" in click.answer
        assert room.cues == ["live_start", "live_end", "live_start"]
    else:
        assert click.task.done() and "You’re in" not in click.answer


async def test_a_mixer_lost_after_reconnecting_cannot_confirm_a_delayed_click(room):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    room.discord.clear()
    click = await room.click(BOB)
    await room.let(1)
    room.session.live.mixer.remove_sync(BOB)
    room.discord.set()
    await click.task
    assert "You’re in" not in click.answer


async def test_lost_speech_is_reported_once_per_outage(room):
    await room.click(ALICE)
    for outage in (1, 2):
        room.vendor.sessions[-1].hang_up("disconnect")
        await room.settle()
        for _ in range(Config.LIVE_PREROLL_MAX_MS // 1000 + 2):
            await room.talk(ALICE, frames=50)  # One second at a time.
        await room.let(1)
        assert sum("missed" in text for text in room.told) == outage
        assert len(room.vendor.sessions[-1].queue) == Config.LIVE_PREROLL_MAX_MS // 40


@pytest.mark.parametrize("loss", ["voice", "reconnecting", "reader_first"])
async def test_a_lost_voice_link_reports_the_end_once_on_return(room, loss):
    await room.click(ALICE)
    await room.click(BOB)
    if loss == "reconnecting":
        room.vendor.sessions[-1].hang_up("disconnect")
        await room.settle()
    session = room.session
    session.voice_connection.is_connected.return_value = False
    if loss == "reader_first":
        session.deps.on_reader_stopped()
    await session.handle_voice_connection_update(7, None)
    await room.settle()
    assert not room.inside and not room.told
    assert room.cues == ["live_start"] * 2 + (
        ["live_end"] if loss == "reconnecting" else []
    )
    session.voice_connection.is_connected.return_value = True
    await session.handle_voice_connection_update(None, 7)
    await room.settle()
    (post,) = room.told
    assert "Call ended. Press **Join**" in post
    assert room.cues == ["live_start"] * 2 + ["live_end"]


async def test_a_voice_blink_does_not_leave_connecting_on_the_card(room):
    await room.click(ALICE)
    await room.click(BOB)
    room.session.voice_connection.is_connected.return_value = False
    await room.click(BOB, "Leave")
    assert "**Waiting:** Alice" in room.listed
    room.session.voice_connection.is_connected.return_value = True
    await room.let(1)
    assert "(connecting)" not in room.listed and room.call.hears(ALICE)
    assert room.cues == ["live_start"] * 2 and not room.told


async def test_a_lost_gateway_ends_the_call_and_says_how_to_go_on(room, monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
    await room.click(ALICE)
    room.session.links.gateway_lost()
    await asyncio.sleep(0.01)
    await room.settle()
    assert not room.inside and not room.vendor.connected
    assert room.cues == ["live_start", "live_end"]
    assert "Discord reconnects" in (await room.click(ALICE)).answer
    message = room.session.ui_manager.standby_message
    Card(room.session)
    room.session.ui_manager.standby_message = message
    assert await room.session.reconcile_after_gateway_reset()
    assert "Press **Join**" in room.told[-1]
    await room.settle()
    assert "connection to Discord dropped" in room.card
    assert room.cues == ["live_start", "live_end"] and len(room.told) == 1


async def test_a_switch_keeps_the_card_and_only_a_shared_call_stays_open(
    room, monkeypatch
):
    monkeypatch.setattr(Config, "WAKE_WORD_MODEL_PATH", "jasper_v1.onnx")
    target = "gemini-live"
    assert room.cards[-1].reactions == [Config.REACTION_GRANT_CONSENT]
    session, old = room.session, room.cards[-1]
    await room.click(ALICE)
    await room.ear(BOB)
    await room.say_alexa(BOB)
    previous = room.vendor.sessions[-1]
    await room.talk(BOB)
    previous.say("user", "Bob spoke")
    room.cues.clear()
    said = await room.command(ALICE, lambda ctx: session.set_provider(ctx, target))
    assert PROVIDERS[target].label in said
    await room.settle()
    assert BOB in session.consent_registry.snapshot.grants
    assert room.cards == [old]
    assert old.view is not None and old.reactions == [Config.REACTION_GRANT_CONSENT]
    assert not previous.open
    assert room.inside == {ALICE, BOB}
    assert "Reconnecting everyone" in said
    assert room.cues == ["live_end", "live_start"]
    current = room.vendor.sessions[-1]
    assert [m.text for m in current.history] == ["Bob spoke"]
    await room.ear(BOB, False)
    await room.talk(ALICE, BOB)
    assert room.inside == {ALICE} and current.voices == {ALICE}


async def test_switch_discards_buffered_speech_at_a_different_rate(room):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    await room.talk(ALICE)

    await room.session.set_provider(room.ctx, "gemini-live")
    await room.let(1)
    current = room.vendor.sessions[-1]
    assert not current.voices
    await room.talk(ALICE)
    assert current.voices == {ALICE} and {c.size for c in current.queue} == {1280}


async def test_a_change_at_the_same_rate_sends_buffered_speech(room):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    await room.talk(ALICE)
    session = room.session
    session.board.runner = FakeRunner()
    await session.switcher.set_brain(room.ctx, "cloud")
    await room.let(1)
    assert room.vendor.sessions[-1].voices == {ALICE}


async def test_new_model_waits_for_disposal_of_a_late_opening(room):
    # The client abandons a create, but it can still succeed at the old vendor.
    old = room.vendor
    old.may_open.clear()
    opening = old.open_window
    disposing = asyncio.Event()
    pending = None

    async def abandon(*, cancel_signal, **kwargs):
        nonlocal pending
        pending = asyncio.create_task(
            opening(cancel_signal=AttemptCancelSignal(), **kwargs)
        )
        await cancel_signal.wait()
        raise OSError("abandoned")

    async def dispose():
        disposing.set()
        late = await pending
        await late.close("disconnect")

    old.open_window, old.aclose = abandon, dispose
    click = await room.click(ALICE)
    assert old.opening and not click.task.done()
    switch = asyncio.create_task(room.session.set_provider(room.ctx, "gemini-live"))
    try:
        await asyncio.wait_for(disposing.wait(), 1)
        await room.settle()
        assert room.vendor is not old and not room.vendor.sessions
        assert not switch.done() and not click.task.done()
    finally:
        old.may_open.set()
        await switch
    await room.settle()
    assert old.sessions and not old.connected
    assert "You’re in" in click.answer and room.inside == {ALICE}


async def test_a_stuck_close_cannot_hold_the_switch_or_allow_two_connections(
    room, monkeypatch
):
    monkeypatch.setattr(provider_switcher, "SWITCH_CLOSE_S", 0.02)
    await room.click(ALICE)
    old = room.vendor
    old.may_close.clear()
    old.aclose = AsyncMock()
    try:
        await asyncio.wait_for(room.session.set_provider(room.ctx, "gemini-live"), 1)
        old.aclose.assert_awaited_once()
        assert old.connected and not room.vendor.sessions
    finally:
        old.may_close.set()
    await room.settle()
    assert not old.connected and room.vendor.connected


async def test_switch_cancels_a_pending_post_but_an_individual_departure_does_not(room):
    await room.click(ALICE)
    await room.click(BOB)
    old = room.vendor.sessions[-1]
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def post(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    room.text.send.side_effect = post
    tool = ToolCall("p", "show_text", '{"title":"Steps","text":"Details"}')
    old.events(ToolBatchRequestedEvent(old.window_epoch, 1, "batch", "d", "r", (tool,)))
    await asyncio.wait_for(started.wait(), 1)
    await room.click(ALICE, "Leave")
    assert not cancelled.is_set()
    await asyncio.wait_for(room.session.set_provider(room.ctx, "gemini-live"), 1)
    await room.settle()
    assert cancelled.is_set() and not old.outputs
    assert room.inside == {BOB} and not room.vendor.sessions[-1].history


async def test_a_delegation_outlives_a_switch_but_the_old_connection_cannot_start_another(
    room, local
):
    first, job = local
    await room.talk(
        ALICE, frames=24
    )  # Enough for another request if the old socket were live.
    old = room.vendor
    old.may_close.clear()
    switch = asyncio.create_task(room.session.set_provider(room.ctx, "gemini-live"))
    try:
        await room.settle()
        assert not first.open
        first.request("late", "Start another")
        await room.settle()
        assert not job.abort and len(room.session.board.jobs()) == 1
    finally:
        old.may_close.set()
        await switch
    await room.session.set_provider(room.ctx, "openai-live")
    await room.settle()
    job.finish()
    await room.session.board.wait_settled()
    await room.let(20)
    started, line = room.session.conversation_memory.current.lines
    assert started.text == 'Task 1 accepted: "Take notes"'
    assert "Done" in line.text and not first.announcements
    assert room.vendor.sessions[-1].announcements == [line.text]


async def test_switch_while_opening_finishes_the_join_on_the_next_model(room):
    old = room.vendor
    old.may_open.clear()
    click = await room.click(ALICE)
    assert old.opening and not click.task.done()
    await room.session.set_provider(room.ctx, "gemini-live")
    await room.settle()
    assert room.vendor is not old and not old.connected and not old.opening
    assert "You’re in" in click.answer and room.inside == {ALICE}


async def test_switch_cancellation_and_regrant_during_close_cannot_revive_a_lane(
    room,
):
    await room.click(ALICE)
    await room.ear(BOB)
    await room.say_alexa(BOB)
    old = room.vendor
    old.may_close.clear()
    entered, release = asyncio.Event(), asyncio.Event()

    async def closing():
        entered.set()
        await release.wait()

    old.aclose = closing
    switch = asyncio.create_task(room.session.set_provider(room.ctx, "gemini-live"))
    try:
        await room.settle()
        assert old.connected and not entered.is_set()
        switch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await switch
        await room.talk(ALICE, BOB)
        await room.ear(BOB, False)
        await room.ear(BOB)
        assert room.inside == {ALICE} and not room.vendor.sessions
        assert BOB in room.session.consent_registry.snapshot.grants
        old.may_close.set()
        await asyncio.wait_for(entered.wait(), 1)
        assert not old.connected and not room.vendor.sessions
        assert "in progress" in await room.command(
            ALICE, lambda ctx: room.session.set_provider(ctx, "openai-live")
        )
    finally:
        old.may_close.set()
        release.set()
    await room.session.wait_quiescent()
    await room.talk(ALICE, BOB)
    assert room.vendor.sessions[-1].voices == {ALICE} and not old.connected
    assert not room.vendor.violations


async def test_unready_replacement_leaves_the_call_untouched(room):
    await room.click(ALICE)
    current = room.vendor.sessions[-1]

    def broken(**_):
        raise RuntimeError("not ready")

    room.session.ai_coordinator.provider_specs["gemini-live"] = spec(
        "gemini-live", broken
    )
    await room.session.set_provider(room.ctx, "gemini-live")
    assert "Finish the current call" not in room.ctx.send.await_args.args[0]
    await room.talk(ALICE)
    assert current.open and current.voices == {ALICE} and room.inside == {ALICE}


async def test_switch_gates_old_jobs_before_unhealthy_capture_teardown(room, local):
    old, job = local
    session = room.session
    session.flags.reader_ok = False
    original = session.bot_state.set_active_ai_provider_name

    async def notify(name):
        assert not old.open and not session.board.runner
        assert not session.board.tell(
            1, "More", by=room.people[ALICE], source_id=99
        ).accepted
        assert not job.abort
        await original(name)

    session.bot_state.set_active_ai_provider_name = notify
    await session.switcher.set_brain(room.ctx, "cloud")
    assert not job.abort
    job.finish()


async def test_cloud_reconnects_and_discloses_old_work_through_its_announcement(
    room, local, monkeypatch
):
    monkeypatch.setattr(Scenario, "TASK_CARD_CHANNEL", None)
    old, job = local
    await room.session.switcher.set_brain(room.ctx, "cloud")
    await room.settle()
    assert not job.abort and not old.open and room.inside == {ALICE}
    assert room.session.board.runner is None and "**New Pi tasks off**" in room.card
    assert "host commands" in room.card and "Pi and its services" in room.card
    assert "public here" in room.card
    job.finish()
    await room.session.board.wait_settled()
    assert "Done" in room.session.conversation_memory.current.lines[-1].text
    await room.settle()
    assert room.session.deps.news.pending and "Tasks continue" in room.card
    await room.let(16)
    assert len(room.vendor.sessions[-1].announcements) == 1
    assert not room.session.deps.news.pending and not room.session.board.jobs()
    assert "Tasks continue" not in room.card and "**Pi off**" in room.card
    assert room.card == room.session.ui_manager.get_message_content()


async def test_a_deleted_card_ends_everything_at_once(room):
    await room.click(ALICE)
    view = room.cards[-1].view
    assert await room.session.handle_status_message_deleted()
    assert not room.inside and view.is_finished()
    await room.settle()


@pytest.mark.parametrize("name", PROVIDERS)
async def test_the_card_of_a_shared_call_is_plain_and_fits(name, monkeypatch):
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {1})
    monkeypatch.setattr(Config, "COMMAND_PREFIX", "😀" * 32)
    monkeypatch.setattr(Config, "WAKE_WORD_MODEL_PATH", Path("🤝" * 32 + "_abc.onnx"))
    monkeypatch.setattr(Scenario, "TASK_CARD_CHANNEL", 10**19)
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    model = PROVIDERS[name]
    consent = ConsentRegistry()
    state = BotState(consent)
    await state.set_state(BotStateEnum.STANDBY)
    members = {n: SimpleNamespace(display_name=f"🐙{n}_" * 8) for n in range(40)}
    guild = SimpleNamespace(id=1, get_member=members.get)
    ui = SessionUIManager(
        guild,
        state,
        spec_lookup=lambda: model,
        local_tasks_on=lambda: model.local_tasks,
    )
    for uid in members:
        consent.grant(uid)
    people = tuple(
        Participant(uid, m.display_name, "button", False) for uid, m in members.items()
    )
    status = CallStatus(LiveWindowState.OPENING, people, 1)
    ui.call_card = CallCard(status, 1_800_000_000, "x" * 100)
    card = ui.get_message_content()
    assert (
        len(card.encode("utf-16-le")) <= 2 * 2000
        and card.count("more") == 2
        and "help" in card
    )
    assert f"mics in the call go to {model.vendor_label}" in card
    assert "Everyone in voice hears replies" in card
    assert "share one conversation" in card and "Leaving stops your mic." in card
    assert ("**Pi on**" in card) is model.local_tasks


async def test_the_buttons_reach_the_call_that_there_is_now(room):
    """Repairing a dead reader replaces the call but not the controls."""
    session, card = room.session, room.cards[-1]
    session.deps.on_reader_stopped()
    await room.settle()
    assert room.card.startswith("⚠️ I can’t receive audio")
    await room.command(ALICE, lambda c: session.set_provider(c, "openai-live"))
    assert room.cards[-1] is card and "no mics sent" in room.card
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    assert room.inside == {ALICE}
    assert "mic is out" in (await room.click(ALICE, "Leave")).answer
    room.vendor.sessions[-1].sent.clear()
    await room.talk(ALICE)
    assert not room.inside and not room.vendor.sessions[-1].voices
    assert "You’re in" in (await room.click(BOB)).answer
    assert room.inside == {BOB}


async def test_the_same_buttons_still_work_after_changing_vendors(room):
    old = room.cards[-1].view
    await room.command(ALICE, lambda c: room.session.set_provider(c, "gemini-live"))
    assert old is room.cards[-1].view and not old.is_finished()
    assert "You’re in" in (await room.click(ALICE)).answer
    assert "mic is out" in (await room.click(ALICE, "Leave")).answer


@pytest.mark.parametrize("then", ["out", "back", "by word", "new call", "new model"])
async def test_a_late_answer_never_speaks_for_another_stay_in_the_call(room, then):
    session = room.session
    room.discord.clear()
    late = await room.click(ALICE)
    assert room.inside == {ALICE} and not late.task.done()
    if then == "new call":
        session.deps.on_reader_stopped()
        await room.settle()
        await room.command(BOB, lambda c: session.set_provider(c, "openai-live"))
    else:
        await room.click(ALICE, "Leave")
        await room.settle()
    if then == "new model":
        await room.command(BOB, lambda c: session.set_provider(c, "gemini-live"))
    if then == "by word":
        await room.ear(ALICE)
        await room.say_alexa(ALICE)
    elif then != "out":
        await room.click(ALICE)
    assert room.inside == (set() if then == "out" else {ALICE})
    room.discord.set()
    await late.task
    assert "earlier click" in late.answer


async def test_a_late_answer_still_counts_for_the_same_stay(room):
    room.discord.clear()
    late = await room.click(ALICE)
    room.discord.set()
    await late.task
    assert "You’re in" in late.answer


async def test_an_answer_that_discord_lost_never_says_what_is_no_longer_true(room):
    await room.click(ALICE)
    lost = Click(room.people[ALICE])
    release = asyncio.Event()

    async def send_message(*_, **__):
        await release.wait()
        raise TimeoutError

    lost.response.send_message = send_message
    task = asyncio.create_task(lost.press(room.cards[-1], "Leave"))
    await room.settle()
    assert not room.inside
    await room.click(ALICE)
    release.set()
    await task
    await room.settle()
    (text,) = room.told
    assert "check the card" in text and "not in the call" not in text


async def test_the_card_does_not_call_anybody_heard_while_it_connects_again(room):
    await room.click(ALICE)
    room.vendor.may_open.clear()
    said = await room.command(ALICE, room.session.live.clear_history)
    assert "Reconnecting" in said
    assert "Alice" in room.listed and "🟡" in room.card
    assert "<t:" not in room.card
    room.vendor.may_open.set()
    await room.settle()
    assert room.listed.endswith("Alice") and "connected <t:" in room.card


async def test_a_missing_cue_is_replaced_by_words(room):
    room.cue_plays = False
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    assert room.told == ["Alice, you can speak now."]


async def test_a_stuck_end_is_named_to_whoever_wants_in(room):
    await room.click(ALICE)
    room.vendor.may_close.clear()
    room.call.settings = replace(room.call.settings, close_timeout_s=0)
    await room.click(ALICE, "Leave")
    await asyncio.sleep(0.01)
    assert "closing" in (await room.click(BOB)).answer
    await room.ear(CAROL)
    await room.say_alexa(CAROL)
    assert "closing" in room.told[-1] and "say 'Alexa' again" in room.told[-1]
    room.vendor.may_close.set()
    await room.settle()
    assert "You’re in" in (await room.click(BOB)).answer


async def test_an_error_that_does_not_end_the_call_is_told_once(room):
    await room.click(ALICE)
    session = room.vendor.sessions[-1]
    error = WindowHealthEvent(session.window_epoch, 1, "error", "server_error")
    session.events(error)
    await room.let(0.5)
    assert not room.told  # It may still end the call, which says it too.
    await room.let(2)
    session.events(error)
    await room.let(20)
    (told,) = room.told
    assert "Call continues" in told and "server problem" in told
    session.hang_up("disconnect")  # Much later, so for another reason.
    await room.settle()
    assert "Reconnecting" in room.card and len(room.told) == 1


async def test_cost_reminders_span_clear_and_replace_each_other_until_last_exit(room):
    await room.click(ALICE)
    await room.let(600)
    await room.talk(ALICE)
    await room.command(ALICE, room.session.live.clear_history)
    await room.settle()
    await room.let(301)
    (first,) = room.tasks
    assert (
        "15 min" in first.content
        and "cost" in first.content
        and "Leave" in first.content
    )
    assert "delete_after" not in room.text.send.await_args.kwargs
    await room.click(ALICE)
    await room.let(800)
    first.delete.assert_not_called()
    await room.click(ALICE)
    await room.let(100)
    first.delete.assert_awaited_once()
    assert "30 min" in room.tasks[1].content
    await room.click(ALICE, "Leave")
    await room.settle()
    room.tasks[1].delete.assert_awaited_once()


async def test_cost_clock_survives_provider_change_and_deletion_failure(room):
    await room.click(ALICE)
    await room.let(600)
    await room.click(ALICE)
    await room.command(ALICE, lambda ctx: room.session.set_provider(ctx, "gemini-live"))
    await room.settle()
    await room.let(300)
    (hint,) = room.tasks
    assert "Google" in hint.content and "15 min" in hint.content
    hint.delete.side_effect = OSError
    await room.click(ALICE, "Leave")
    await room.settle()
    await room.click(BOB)
    hint.delete.assert_awaited_once()
    assert room.inside == {BOB}


async def test_cleanup_owns_the_last_reminder_deletion(room):
    await room.click(ALICE)
    await room.let(600)
    await room.click(ALICE)
    await room.let(300)
    (hint,) = room.tasks
    release = asyncio.Event()
    deleted = asyncio.Event()

    async def slow():
        await release.wait()
        deleted.set()

    hint.delete.side_effect = slow
    ending = room.session.start_cleanup()
    await room.settle()
    release.set()
    await ending
    assert deleted.is_set()
    hint.delete.assert_awaited_once()


async def test_late_cost_reminder_does_not_survive_another_call(room):
    await room.click(ALICE)
    await room.let(800)
    await room.click(ALICE)
    gate = asyncio.Event()

    async def slow(*args, **kwargs):
        await gate.wait()
        return await room.post(*args, **kwargs)

    room.text.send.side_effect = slow
    await room.let(101)
    await room.click(ALICE, "Leave")
    await room.click(ALICE)
    gate.set()
    await room.settle()
    (old,) = room.tasks
    old.delete.assert_awaited_once()


@pytest.mark.parametrize("opted_in", [False, True])
async def test_a_failed_check_of_the_reactions_tells_the_truth_about_the_call(
    room, opted_in
):
    await room.click(ALICE)
    await room.ear(BOB)
    await room.ear(CAROL)
    if opted_in:
        await room.say_alexa(CAROL)
    room.session.links.gateway_lost()
    room.session.ui_manager.fetch_status_message = AsyncMock(side_effect=OSError())
    assert await room.session.reconcile_after_gateway_reset()
    assert room.inside == {ALICE}
    (told,) = room.told
    assert "still in" in told and "ended" not in told and "Add 👂" in told


async def test_a_failed_check_says_when_it_took_the_last_ones_out(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    room.session.links.gateway_lost()
    room.session.ui_manager.fetch_status_message = AsyncMock(side_effect=OSError())
    assert await room.session.reconcile_after_gateway_reset()
    assert not room.inside and "Call ended" in room.told[-1]


async def test_a_clock_that_stops_counts_as_a_stopped_reader(room):
    await room.click(ALICE)
    room.session.live.mixer.close()
    await room.settle()
    assert not room.inside and not room.vendor.connected
    assert "can’t receive audio" in room.card
    assert "can’t receive audio" in (await room.click(ALICE)).answer
    await room.command(ALICE, lambda c: room.session.set_provider(c, "openai-live"))
    assert "You’re in" in (await room.click(ALICE)).answer


async def test_the_same_card_catches_up_if_the_reader_dies_during_an_edit(room):
    posting, release = asyncio.Event(), asyncio.Event()
    card = room.cards[-1]
    edit = card.edit

    async def slow(**kwargs):
        posting.set()
        await release.wait()
        await edit(**kwargs)

    card.edit = slow
    await room.session.set_provider(room.ctx, "gemini-live")
    await asyncio.wait_for(posting.wait(), 1)
    room.session.deps.on_reader_stopped()
    release.set()
    await room.settle()
    assert room.cards == [card] and "can’t receive audio" in room.card


async def test_deafened_call_still_shows_time_and_cost(room):
    await room.click(ALICE)
    room.session.notices.server_restricted(SimpleNamespace(mute=False, deaf=True))
    await room.settle()
    assert (
        "server-deafened" in room.card
        and "connected <t:" in room.card
        and "silence costs" in room.card
    )


async def test_typing_is_not_advertised_or_sent_on_gemini(room):
    await room.session.set_provider(room.ctx, "gemini-live")
    await room.click(ALICE)
    bot = await command_bot(session=room.session)
    answer = await text_command(
        bot, room.session.guild, room.people[ALICE], "say", "My question"
    )
    assert "/say" not in room.card and "doesn’t support" in answer.await_args.args[0]
    assert not room.vendor.sessions[-1].messages


@pytest.mark.parametrize("cloud", [False, True])
async def test_new_approval_does_not_change_a_round_already_running(
    room, local, monkeypatch, cloud
):
    call, job = local
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    if cloud:
        await room.session.switcher.set_brain(room.ctx, "cloud")
        await room.settle()
        call = room.vendor.sessions[-1]
    await room.talk(frames=40)
    job.tool(question="Which one?")
    await room.settle()
    await room.let(16)
    (prompt,) = call.announcements
    assert "Which one?" in prompt and "bot owner" not in prompt
    assert ("tell_task" in prompt) is not cloud
    assert ("Discord" in prompt) is cloud


async def test_the_card_says_that_the_bot_is_deaf_until_it_is_not(room):
    notices = room.session.notices
    notices.server_restricted(SimpleNamespace(mute=False, deaf=True))
    await room.settle()
    assert "server-deafened" in room.card and "server-deafened" in room.told[-1]
    assert "server-deafened" in (await room.click(ALICE)).answer
    notices.server_restricted(SimpleNamespace(mute=False, deaf=False))
    await room.settle()
    assert "server-deafened" not in room.card
    assert "You’re in" in (await room.click(ALICE)).answer


async def test_deafened_before_the_call_is_ready_gives_no_all_clear(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    deaf = SimpleNamespace(mute=False, deaf=True)
    room.session.notices.server_restricted(deaf)
    room.vendor.may_open.set()
    await click.task
    assert "server-deafened" in click.answer


async def test_a_word_from_before_the_bot_was_deafened_opens_nothing(room):
    await room.ear(ALICE)
    deaf = SimpleNamespace(mute=False, deaf=True)
    room.session.notices.server_restricted(deaf)
    await room.say_alexa(ALICE)
    assert not room.inside and not room.vendor.sessions and not room.cues
    assert "server-deafened" in room.told[-1] and "Alice" in room.told[-1]


async def test_every_error_of_a_call_is_told_even_if_it_keeps_coming(room):
    await room.click(ALICE)
    session = room.vendor.sessions[-1]

    async def report(code):
        epoch = session.window_epoch
        session.events(WindowHealthEvent(epoch, 1, "error", code))
        await room.let(0.5)

    for _ in range(8):
        await report("server_error")
    await report("insufficient_quota")
    await room.let(3)
    first, second = room.told
    assert "server problem" in first and "out of quota" in second


async def test_every_call_has_a_reminder_of_its_own_after_a_switch(room):
    await room.click(ALICE)
    await room.let(605)
    await room.click(ALICE)
    await room.let(296)
    await room.click(ALICE, "Leave")
    await room.settle()
    await room.command(ALICE, lambda c: room.session.set_provider(c, "gemini-live"))
    await room.click(ALICE)
    await room.let(605)
    await room.click(ALICE)
    await room.let(296)
    assert ["OpenAI" in t for t in (c.content for c in room.tasks)] == [True, False]


@pytest.mark.parametrize("menu", [True, False])
async def test_whoever_is_in_the_call_may_hang_up_without_access(
    room, monkeypatch, menu
):
    monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", {42})
    for uid in (ALICE, BOB):
        room.people[uid].roles = [SimpleNamespace(id=42)]
        await room.click(uid)
    assert room.inside == {ALICE, BOB}
    room.people[ALICE].roles.clear()
    bot = await command_bot(session=room.session)
    user = room.people[ALICE]

    async def hangup():
        if menu:
            request = Menu(user)
            await request.invoke(bot, room.session.guild, "hangup")
            return request.answer
        reply = await text_command(bot, room.session.guild, user, "hangup")
        return reply.await_args.args[0] if reply.called else ""

    assert "mic is out" in await hangup()
    assert room.inside == {BOB}
    assert "not in the call" in await hangup()
    assert room.inside == {BOB}


@pytest.mark.parametrize("issue", ["control", "voice", "reader"])
@pytest.mark.parametrize("name", list(PROVIDERS))
async def test_the_card_of_a_broken_link_fits(monkeypatch, name, issue):
    monkeypatch.setattr(Config, "COMMAND_PREFIX", "p" * 32)
    state = BotState(ConsentRegistry())
    await state.set_state(BotStateEnum.STANDBY)
    await state.enter_connection_error_state()
    model = PROVIDERS[name]
    ui = SessionUIManager(SimpleNamespace(id=1), state, spec_lookup=lambda: model)
    ui.connection_issue = issue
    assert len(ui.get_message_content()) <= 2000


@pytest.mark.parametrize("local", ["wake"], indirect=True)
@pytest.mark.parametrize(
    "event", ["hangup", "leave", "withdraw", "voice", "gateway", "reader"]
)
async def test_losing_a_speaker_does_not_cancel_accepted_work(
    room, local, event, monkeypatch
):
    call, job = local
    session = room.session
    if event == "hangup":
        await room.command(ALICE, session.live.hangup_live_window)
    elif event == "leave":
        await room.leave_voice(ALICE)
    elif event == "withdraw":
        await room.ear(ALICE, False)
        assert ALICE not in room.inside
    elif event == "voice":
        await session.handle_voice_connection_update(7, None)
    elif event == "gateway":
        monkeypatch.setattr("src.bot.session.link_recovery.GATEWAY_GRACE_S", 0)
        session.links.gateway_lost()
        await wait_until(lambda: session.flags.control_link_down)
    else:
        session.deps.on_reader_stopped()
    await session.wait_quiescent()
    assert not call.open and not job.abort and session.board.running_count == 1
    job.finish()
    await session.board.wait_settled()
    assert "Done" in room.tasks[0].reply.await_args.args[0]
