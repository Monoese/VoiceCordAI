"""Join, Leave, the wake word and /hangup: who gets in and out, and what they learn."""

import asyncio
import re
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.ai_services.events import (
    AttemptCancelSignal,
    ToolBatchRequestedEvent,
    ToolCall,
    TranscriptDeltaEvent,
    WindowHealthEvent,
)
from src.ai_services.registry import PROVIDERS
from src.bot.session import link_recovery, live_controller, provider_switcher
from src.bot.session.call_card import CallCard
from src.bot.session.live_call import CallStatus, Participant
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.exceptions import AIConnectionError
from src.core.preferences import SessionPreferences
from src.core.consent import ConsentRegistry
from src.core.tasks import TaskResult
from tests.support.commands import Menu, command_bot, text_command
from tests.support.fake_runner import FakeRunner
from tests.support.live_harness import MANUAL_CAPS, FakeProvider
from tests.support.live_sessions import Card, open_call, ask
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
async def local(room, monkeypatch):
    """Switch a real session to local work. Only Pi itself is a stand-in."""
    session = room.session
    room.clock.now = time.monotonic()
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({ALICE, BOB}))
    monkeypatch.setattr(
        session.ai_coordinator,
        "preflight",
        AsyncMock(
            side_effect=lambda prefs: (
                object() if prefs.delegation_mode == "local" else None
            )
        ),
    )
    monkeypatch.setattr(live_controller, "PiSupervisor", lambda _: FakeRunner())
    old = room.cards[-1]
    await room.ear(ALICE)
    notice = await room.command(
        ALICE, lambda ctx: session.switcher.set_brain(ctx, "local")
    )
    assert "local" in notice and not old.view.is_finished()
    assert ALICE in session.consent_registry.snapshot.grants
    assert (
        "Pi can execute commands on the host" in room.card and "(now on)" in room.card
    )
    assert "aloud" in room.card and "this channel" in room.card
    assert "You're in" in (await room.click(ALICE)).answer
    await room.talk(ALICE, frames=24)
    call = room.vendor.sessions[-1]
    call.request("first", "Take notes")
    job = await session.board.runner.started()
    assert "Accepted" in call.replies[0] and job.request.text == "Take notes"
    call.answered("first")
    return call, job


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
        "More details" in room.tasks[0].content
        and "private" not in room.tasks[0].content
    )


async def test_constant_talk_does_not_starve_a_result_or_lose_the_next_request(
    room, local
):
    call, job = local
    job.finish()
    await room.session.board.wait_settled()
    await room.talk(frames=40)
    for _ in range(14):
        await room.talk(ALICE, frames=50)
        room.call.tick()
        await room.settle()
        assert not call.announcements
    await room.talk(ALICE, frames=50)
    room.call.tick()
    await room.settle()
    assert len(call.announcements) == 1 and "Done" in call.announcements[0]
    call.request("second", "Read notes")
    await room.settle()
    assert "Accepted" in call.replies[-1]


async def test_lost_access_in_the_mix_refuses_new_work_not_the_original_job(
    room, local, monkeypatch
):
    call, job = local
    await room.click(BOB)
    await room.talk(frames=40)
    await room.talk(BOB, frames=24)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({ALICE}))
    call.request("two", "New notes")
    await room.settle()
    assert "not available" in call.replies[-1]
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


async def test_result_after_clear_reaches_only_the_card(room, local):
    first, job = local
    await room.command(ALICE, room.session.live.clear_history)
    job.finish()
    await room.session.board.wait_settled()
    await room.let(18)
    second = room.vendor.sessions[-1]
    assert "Done" in room.tasks[0].content
    assert first is not second and not first.announcements and not second.announcements
    assert not room.session.conversation_memory.current.lines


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


async def test_returning_after_a_task_ended_gets_history_not_an_announcement(
    room, local
):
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


async def test_after_switching_to_turns_the_next_question_can_ask_if_it_is_done(
    room, local
):
    first, job = local
    session = room.session
    manual = FakeProvider(session.consent_registry)
    manual.capabilities = MANUAL_CAPS
    session.ai_coordinator.provider_specs["openai"] = spec(
        "openai", factory=lambda **_: manual
    )
    await room.click(ALICE, "Leave")
    await session.wait_quiescent()
    notice = await room.command(ALICE, lambda ctx: session.set_provider(ctx, "openai"))
    assert "OPENAI" in notice and not job.abort
    job.finish()
    await session.board.wait_settled()
    assert not first.announcements
    assert session.conversation_memory.current.begin()
    window = await open_call(session, manual, uid=ALICE)
    started, line = manual.calls[0]["history"]
    assert started.text == 'Task 1 accepted: "Take notes"'
    assert "Done" in line.text
    await ask(session, window, uid=ALICE)
    manual.sink()(
        TranscriptDeltaEvent(window.window_epoch, 1, "user", "Is it done?", None, None)
    )
    assert session.conversation_memory.current.lines[-1].text == "Is it done?"


async def test_join_answers_in_private_without_a_sound_and_the_card_shows_it(room):
    assert "nobody" in room.card and "Not connected" in room.card
    assert "You're in" in (await room.click(ALICE)).answer
    assert "You're in" in (await room.click(BOB)).answer
    assert room.listed.endswith(": Alice, Bob")
    assert re.search(r"🟢 Connected <t:\d+:R>\. Connected time costs", room.card)
    assert "already in the call" in (await room.click(ALICE)).answer
    await room.talk(ALICE, BOB, CAROL)
    assert room.vendor.sessions[-1].voices == {ALICE, BOB}
    assert len(room.vendor.sessions) == 1
    assert not room.cues and not room.told


async def test_nobody_reads_joined_before_the_call_is_connected(room):
    room.vendor.may_open.clear()
    clicks = [await room.click(ALICE) for _ in range(2)]
    await room.talk(ALICE)
    for click in clicks:
        click.response.defer.assert_awaited_once_with(ephemeral=True, thinking=True)
        assert not click.task.done() and not click.followup.send.await_args_list
    assert "Alice (connecting)" in room.card and "You can speak now" in room.card
    room.vendor.may_open.set()
    await asyncio.gather(*(click.task for click in clicks))
    assert all("You're in" in click.answer for click in clicks)
    assert ALICE in room.vendor.sessions[-1].voices  # Said while connecting.
    assert len(room.vendor.sessions) == 1


async def test_a_call_that_cannot_open_says_why_and_takes_nobody_in(room):
    room.vendor.error = PermissionError("sk-secret")
    click = await room.click(ALICE)
    await room.settle()
    assert "didn't work" in click.answer
    (reason,) = room.told
    assert "couldn't reach OpenAI" in reason and "secret" not in reason
    assert not room.inside and "Couldn't start the call" in room.card
    room.vendor.error = None
    assert "You're in" in (await room.click(ALICE)).answer
    assert "Last call" not in room.card


async def test_a_refusal_to_open_is_named(room):
    room.vendor.error = AIConnectionError("rejected", code="insufficient_quota")
    await room.click(ALICE)
    await room.settle()
    assert "Couldn't start the call" in room.told[0] and "out of quota" in room.told[0]


async def test_a_lost_answer_leaves_the_person_in_and_is_said_in_the_channel(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    click.followup.send = AsyncMock(side_effect=RuntimeError("Unknown interaction"))
    room.vendor.may_open.set()
    await click.task
    await room.settle()
    assert room.inside == {ALICE}
    (text,) = room.told
    assert "Alice: I couldn't answer your click" in text and "card shows" in text


@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        ("switching_provider", "switching to another model"),
        ("control_link_down", "reconnecting to Discord"),
        ("reader", "stopped receiving audio"),
        ("deafened", "server-deafened"),
        ("elsewhere", "not in my voice channel"),
        ("stranger", "not on the list"),
        ("closed", "session is over"),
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
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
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
    assert room.cues == ["live_start"] * 2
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
    assert "You left" in (await room.click(ALICE, "Leave")).answer
    await room.click(BOB)
    room.vendor.may_open.set()
    await room.settle()
    assert room.inside == {BOB} and not room.cues


async def test_no_sound_for_somebody_who_leaves_in_the_same_moment(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    scan = room.session.live.wake_pool.scans[ALICE]
    await room.talk(ALICE, frames=2)
    room.session.live.on_wake_detected(ALICE, scan.grant.token, scan.serial)
    assert room.call.stop_user(ALICE)  # Before the loop comes to the answer.
    await room.settle()
    assert room.cues == ["live_start"]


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
    assert "no call" in await room.command(ALICE, hangup)
    await room.click(ALICE)
    await room.click(BOB)
    assert "not in the call" in await room.command(CAROL, hangup)
    assert "others go on" in await room.command(ALICE, hangup)
    assert room.inside == {BOB} and len(room.vendor.connected) == 1
    assert "it ends" in await room.command(BOB, hangup)
    await room.settle()
    assert not room.vendor.connected and "Not connected" in room.card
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
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", {42})
    room.people[ALICE].roles = [SimpleNamespace(id=42)]
    await room.click(ALICE)
    room.people[ALICE].roles.clear()
    assert "not on the list" in (await room.click(ALICE)).answer
    assert room.inside == {ALICE}
    assert "You left" in (await room.click(ALICE, "Leave")).answer
    assert not room.inside


async def test_the_mic_reaction_points_to_the_button(room):
    assert room.cards[-1].reactions == [Config.REACTION_GRANT_CONSENT]
    await room.session.handle_pushtotalk_reaction(ALICE, True, room.people[ALICE])
    await room.session.handle_pushtotalk_reaction(ALICE, False, room.people[ALICE])
    await room.settle()
    (text,) = room.told
    assert "press **Join**" in text and not room.inside


async def test_cost_reminder_at_ten_minutes_and_idle_exit_at_fifteen(room):
    await room.click(ALICE)
    room.call.tick()
    await room.let(599)
    assert not room.told
    await room.let(1)
    (hint,) = room.told
    assert "10 min" in hint and "connected to OpenAI" in hint
    assert "cost" in hint and "Leave" in hint
    await room.let(300)
    assert not room.inside
    assert not room.cues
    assert "said nothing for 15 min" in room.told[-1] and len(room.told) == 2


async def test_a_call_by_word_ends_quietly_after_30_s(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    await room.let(33)
    assert not room.inside and not room.told and room.cues == ["live_start"]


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
    assert "ended for everybody" in told and text in told
    assert room.cues == ["live_end"]
    assert not room.inside and text in room.card
    assert "You're in" in (await room.click(ALICE)).answer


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
    assert len(room.told) == 2 and room.cues == ["live_end"] * 2


async def test_switching_during_reconnect_keeps_the_retry_delay_and_the_participants(
    room,
):
    await room.click(ALICE)
    room.vendor.sessions[-1].hang_up("disconnect")
    await room.settle()
    assert "Reconnecting" in room.card and "Alice (connecting)" in room.listed
    assert room.cues == ["live_end"]
    message = await room.command(
        ALICE, lambda ctx: room.session.set_provider(ctx, "gemini-live")
    )
    assert "GEMINI-LIVE" in message and room.inside == {ALICE}
    await room.ear(BOB)
    await room.say_alexa(BOB)
    assert room.cues == ["live_end"] and not room.vendor.sessions
    await room.let(1)
    assert room.inside == {ALICE, BOB} and room.cues == ["live_end", "live_start"]
    assert "🟢 Connected" in room.card and "Reconnecting" not in room.card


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
    assert room.cues == ["live_end"] and len(room.told) == 1
    assert "3 tries" in room.card and "couldn't reach" in room.card
    assert "Press **Join**" in room.told[-1]
    room.vendor.error = None
    assert "I hear you" in (await room.click(ALICE)).answer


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
    assert room.cues == ["live_end"]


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
    assert room.cues == ["live_end"]
    if loss == "link":
        assert not click.task.done() and not room.call.hears(ALICE)
        room.session.voice_connection.is_connected.return_value = True
        await room.let(1)
        assert room.call.hears(ALICE) and "I hear you" in click.answer
        assert room.cues == ["live_end", "live_start"]
    else:
        assert click.task.done() and "I hear you" not in click.answer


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
    assert "I hear you" not in click.answer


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
    assert room.cues == (["live_end"] if loss == "reconnecting" else [])
    session.voice_connection.is_connected.return_value = True
    await session.handle_voice_connection_update(None, 7)
    await room.settle()
    (post,) = room.told
    assert "The call has ended. Press **Join**" in post
    assert room.cues == ["live_end"]


async def test_a_voice_blink_does_not_leave_connecting_on_the_card(room):
    await room.click(ALICE)
    await room.click(BOB)
    room.session.voice_connection.is_connected.return_value = False
    await room.click(BOB, "Leave")
    assert "(connecting)" in room.listed
    room.session.voice_connection.is_connected.return_value = True
    await room.let(1)
    assert "(connecting)" not in room.listed and room.call.hears(ALICE)
    assert not room.cues and not room.told


async def test_a_lost_gateway_ends_the_call_and_says_how_to_go_on(room, monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
    await room.click(ALICE)
    room.session.links.gateway_lost()
    await asyncio.sleep(0.01)
    await room.settle()
    assert not room.inside and not room.vendor.connected
    assert room.cues == ["live_end"]
    assert "reconnecting to Discord" in (await room.click(ALICE)).answer
    message = room.session.ui_manager.standby_message
    Card(room.session)
    room.session.ui_manager.standby_message = message
    assert await room.session.reconcile_after_gateway_reset()
    assert "Press **Join**" in room.told[-1]
    await room.settle()
    assert "connection to Discord dropped" in room.card
    assert room.cues == ["live_end"] and len(room.told) == 1


@pytest.mark.parametrize("target", ["gemini-live", "openai"])
async def test_a_switch_keeps_the_card_and_only_a_shared_call_stays_open(
    room, target, monkeypatch
):
    monkeypatch.setattr(Config, "WAKE_WORD_MODEL_PATH", "jasper_v1.onnx")
    mic = Config.REACTION_TRIGGER_PTT
    assert mic not in room.cards[-1].reactions

    def turn_based(**_):
        provider = FakeProvider(room.session.consent_registry)
        provider.capabilities = MANUAL_CAPS
        return provider

    session, old = room.session, room.cards[-1]
    session.ai_coordinator.provider_specs["openai"] = spec("openai", turn_based)
    await room.click(ALICE)
    await room.ear(BOB)
    await room.say_alexa(BOB)
    previous = room.vendor.sessions[-1]
    await room.talk(BOB)
    previous.say("user", "Bob spoke")
    old_view = old.view
    room.cues.clear()
    said = await room.command(ALICE, lambda ctx: session.set_provider(ctx, target))
    assert target.upper() in said
    await room.settle()
    assert BOB in session.consent_registry.snapshot.grants
    assert room.cards == [old]
    assert (old.view is None) is (target == "openai")
    assert not previous.open
    if target == "gemini-live":
        assert room.inside == {ALICE, BOB}
        assert "Everybody stays in the call" in said and "connecting again" in said
        assert room.cues == ["live_end", "live_start"]
        current = room.vendor.sessions[-1]
        assert [m.text for m in current.history] == ["Bob spoke"]
        await room.ear(BOB, False)
        await room.talk(ALICE, BOB)
        assert room.inside == {ALICE} and current.voices == {ALICE}
    else:
        assert room.cues == ["live_end"]
        assert "ended" in said and "Jasper" in said and "Alexa" not in room.card
        assert mic in old.reactions
        assert not session.consent_registry.snapshot.calls
        assert old_view.is_finished() and not session.live.runtime.provider.calls
        await open_call(session, session.live.runtime.provider, uid=ALICE)
        answer = await room.command(
            BOB, lambda ctx: session.set_provider(ctx, "openai-live")
        )
        await room.settle()
        assert "ended" in answer and "Join" in answer
        assert (
            mic not in old.reactions and Config.REACTION_GRANT_CONSENT in old.reactions
        )
        assert not room.inside and not room.vendor.sessions
        assert not session.consent_registry.snapshot.permits
        assert BOB in session.consent_registry.snapshot.grants
        late = Click(room.people[ALICE])
        await old_view.children[0].callback(late)
        assert not room.inside
        await room.say_alexa(BOB)
        assert room.inside == {BOB}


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
    session.ai_coordinator.preferences = SessionPreferences("openai-live", "local")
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
    assert "I hear you" in click.answer and room.inside == {ALICE}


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
    assert "I hear you" in click.answer and room.inside == {ALICE}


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


async def test_brain_cloud_reconnects_without_ending_the_task_or_the_call(room, local):
    old, job = local
    await room.session.switcher.set_brain(room.ctx, "cloud")
    await room.settle()
    assert not job.abort and not old.open and room.inside == {ALICE}
    assert room.session.board.runner is None and "**Local tasks** (off)" in room.card
    job.finish()
    await room.session.board.wait_settled()
    assert "Done" in room.session.conversation_memory.current.lines[-1].text


async def test_a_deleted_card_ends_everything_at_once(room):
    await room.click(ALICE)
    view = room.cards[-1].view
    assert await room.session.handle_status_message_deleted()
    assert not room.inside and view.is_finished()
    await room.settle()


@pytest.mark.parametrize(
    "name", [n for n, s in PROVIDERS.items() if not s.manual_turns]
)
async def test_the_card_of_a_shared_call_is_plain_and_fits(name, monkeypatch):
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {1})
    model = PROVIDERS[name]
    consent = ConsentRegistry()
    state = BotState(consent)
    await state.set_state(BotStateEnum.STANDBY)
    members = {n: SimpleNamespace(display_name=f"🐙{n}_" * 8) for n in range(40)}
    guild = SimpleNamespace(id=1, get_member=members.get)
    ui = SessionUIManager(
        guild, state, spec_lookup=lambda: model, local_tasks_on=lambda: True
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
        and "Use `" in card
    )
    assert f"microphones of people in the call go to {model.vendor_label}" in card
    assert "the whole channel hears the answers" in card
    assert (
        "share one conversation" in card
        and "If you withdraw or leave, I stop listening." in card
    )
    assert ("Pi can execute commands on the host" in card) is model.local_tasks


async def test_the_buttons_reach_the_call_that_there_is_now(room):
    """Repairing a dead reader replaces the call but not the controls."""
    session, card = room.session, room.cards[-1]
    session.deps.on_reader_stopped()
    await room.settle()
    assert "stopped receiving audio" in room.card
    await room.command(ALICE, lambda c: session.set_provider(c, "openai-live"))
    assert room.cards[-1] is card and "nobody" in room.listed
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    assert room.inside == {ALICE}
    assert "You left" in (await room.click(ALICE, "Leave")).answer
    room.vendor.sessions[-1].sent.clear()
    await room.talk(ALICE)
    assert not room.inside and not room.vendor.sessions[-1].voices
    assert "You're in" in (await room.click(BOB)).answer
    assert room.inside == {BOB}


async def test_the_same_buttons_still_work_after_changing_vendors(room):
    old = room.cards[-1].view
    await room.command(ALICE, lambda c: room.session.set_provider(c, "gemini-live"))
    assert old is room.cards[-1].view and not old.is_finished()
    assert "You're in" in (await room.click(ALICE)).answer
    assert "You left" in (await room.click(ALICE, "Leave")).answer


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
    assert "You're in" in late.answer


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
    assert "couldn't answer" in text and "not in the call" not in text


async def test_the_card_does_not_call_anybody_heard_while_it_connects_again(room):
    await room.click(ALICE)
    room.vendor.may_open.clear()
    said = await room.command(ALICE, room.session.live.clear_history)
    assert "connecting again" in said
    assert "Alice (connecting)" in room.listed and "🟡" in room.card
    assert "<t:" not in room.card
    room.vendor.may_open.set()
    await room.settle()
    assert room.listed.endswith(": Alice") and "🟢 Connected <t:" in room.card


async def test_a_missing_cue_is_replaced_by_words(room):
    room.cue_plays = False
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    assert room.told == ["Alice: you're in the call, and I hear you."]


async def test_a_stuck_end_is_named_to_whoever_wants_in(room):
    await room.click(ALICE)
    room.vendor.may_close.clear()
    room.call.settings = replace(room.call.settings, close_timeout_s=0)
    await room.click(ALICE, "Leave")
    await asyncio.sleep(0.01)
    assert "still ending" in (await room.click(BOB)).answer
    await room.ear(CAROL)
    await room.say_alexa(CAROL)
    assert "still ending" in room.told[-1] and "say 'Alexa' again" in room.told[-1]
    room.vendor.may_close.set()
    await room.settle()
    assert "You're in" in (await room.click(BOB)).answer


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
    assert "call goes on" in told and "server problem" in told
    session.hang_up("disconnect")  # Much later, so for another reason.
    await room.settle()
    assert "Reconnecting" in room.card and len(room.told) == 1


async def test_remind_once_per_call_after_everyone_is_quiet(room):
    await room.click(ALICE)
    await room.click(BOB)
    await room.let(400)
    await room.talk(BOB)
    await room.click(BOB, "Leave")
    await room.let(400)
    assert not room.told  # Bob left, but his speech still counts.
    await room.click(ALICE)  # Renew her time, not the call's silence.
    await room.let(201)
    assert len(room.told) == 1
    await room.talk(ALICE)
    await room.command(ALICE, room.session.live.clear_history)
    await room.let(605)
    assert len(room.told) == 1  # A new connection in the same call.
    await room.click(ALICE, "Leave")
    await room.settle()
    await room.click(CAROL)
    await room.let(605)
    assert len(room.told) == 2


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
    assert "goes on" in told and "ended" not in told and "Re-add" in told


async def test_a_failed_check_says_when_it_took_the_last_ones_out(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    room.session.links.gateway_lost()
    room.session.ui_manager.fetch_status_message = AsyncMock(side_effect=OSError())
    assert await room.session.reconcile_after_gateway_reset()
    assert not room.inside and "The call has ended" in room.told[-1]


async def test_a_clock_that_stops_counts_as_a_stopped_reader(room):
    await room.click(ALICE)
    room.session.live.mixer.close()
    await room.settle()
    assert not room.inside and not room.vendor.connected
    assert "stopped receiving audio" in room.card
    assert "stopped receiving audio" in (await room.click(ALICE)).answer
    await room.command(ALICE, lambda c: room.session.set_provider(c, "openai-live"))
    assert "You're in" in (await room.click(ALICE)).answer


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
    assert room.cards == [card] and "stopped receiving audio" in room.card


async def test_the_card_says_that_the_bot_is_deaf_until_it_is_not(room):
    notices = room.session.notices
    notices.server_restricted(SimpleNamespace(mute=False, deaf=True))
    await room.settle()
    assert "server-deafened" in room.card and "server-deafened" in room.told[-1]
    assert "server-deafened" in (await room.click(ALICE)).answer
    notices.server_restricted(SimpleNamespace(mute=False, deaf=False))
    await room.settle()
    assert "server-deafened" not in room.card
    assert "You're in" in (await room.click(ALICE)).answer


async def test_deafened_before_the_call_is_ready_gives_no_all_clear(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    deaf = SimpleNamespace(mute=False, deaf=True)
    room.session.notices.server_restricted(deaf)
    room.vendor.may_open.set()
    await click.task
    assert "can't hear you" in click.answer


async def test_a_word_from_before_the_bot_was_deafened_opens_nothing(room):
    await room.ear(ALICE)
    deaf = SimpleNamespace(mute=False, deaf=True)
    room.session.notices.server_restricted(deaf)
    await room.say_alexa(ALICE)
    assert not room.inside and not room.vendor.sessions and not room.cues
    assert "server-deafened" in room.told[-1] and "'Alexa'" in room.told[-1]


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
    await room.click(ALICE, "Leave")
    await room.settle()
    await room.command(ALICE, lambda c: room.session.set_provider(c, "gemini-live"))
    await room.click(ALICE)
    await room.let(605)
    assert ["OpenAI" in t for t in room.told] == [True, False]


@pytest.mark.parametrize("menu", [True, False])
async def test_whoever_is_in_the_call_may_hang_up_without_access(
    room, monkeypatch, menu
):
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", {42})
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

    assert "You left" in await hangup()
    assert room.inside == {BOB}
    denied = await hangup()
    assert ("not allowed" in denied) if menu else not denied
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
