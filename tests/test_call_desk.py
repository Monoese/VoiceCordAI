"""Join, Leave, the wake word and /hangup: who gets in and out, and what they learn."""

import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from src.ai_services.events import WindowHealthEvent
from src.ai_services.registry import PROVIDERS
from src.bot.session import link_recovery
from src.bot.session.call_card import CallCard
from src.bot.session.live_call import CallStatus, Participant
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.core.consent import ConsentRegistry, shared_disclosure
from tests.support.live_harness import MANUAL_CAPS, FakeProvider
from tests.support.live_sessions import Card
from tests.support.providers import spec
from tests.support.shared_call import ALICE, BOB, CAROL
from tests.support.shared_room import Room

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def room(monkeypatch):
    room = await Room.open(monkeypatch)
    yield room
    await room.close()


async def test_join_answers_in_private_without_a_sound_and_the_card_shows_it(room):
    assert "nobody" in room.card and "Not connected" in room.card
    assert "You're in" in (await room.click(ALICE)).answer
    assert "You're in" in (await room.click(BOB)).answer
    assert "heard by the AI**: Alice, Bob" in room.card
    assert re.search(r"🟢 Connected <t:\d+:R>\. Every connected minute", room.card)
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


async def test_a_lost_answer_leaves_the_person_in_and_is_said_in_the_channel(room):
    room.vendor.may_open.clear()
    click = await room.click(ALICE)
    click.followup.send = AsyncMock(side_effect=RuntimeError("Unknown interaction"))
    room.vendor.may_open.set()
    await click.task
    await room.settle()
    assert room.inside == {ALICE}
    (text,) = room.told
    assert text.startswith("Alice: You're in")


@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        ("switching_provider", "switching to another model"),
        ("control_link_down", "reconnecting to Discord"),
        ("deaf", "stopped receiving audio"),
        ("elsewhere", "not in my voice channel"),
        ("stranger", "not on the list"),
        ("closed", "session is over"),
    ],
)
async def test_join_says_in_private_why_it_does_nothing(
    room, monkeypatch, trouble, why
):
    flags = room.session.flags
    if trouble == "deaf":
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
    room.session.live.on_wake_detected(
        ALICE, scan.grant.token, scan.grant.disclosure_epoch, scan.serial
    )
    assert room.call.leave(ALICE)  # Before the loop comes to the answer.
    await room.settle()
    assert room.cues == ["live_start"]


async def test_an_old_wake_word_calls_nobody(room):
    await room.ear(ALICE)
    old = room.session.consent_registry.snapshot.grants[ALICE]
    await room.ear(ALICE, False)
    await room.ear(ALICE)
    room.session.live.on_wake_detected(ALICE, old.token, old.disclosure_epoch, 0)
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


async def test_leaving_never_needs_access_and_losing_it_ends_the_call(
    room, monkeypatch
):
    for uid in (ALICE, BOB):
        await room.click(uid)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {CAROL})
    assert "You left" in (await room.click(ALICE, "Leave")).answer
    room.session.live.revoke_access(BOB)
    assert not room.inside


async def test_the_mic_reaction_points_to_the_button(room):
    assert room.cards[-1].reactions == [Config.REACTION_GRANT_CONSENT]
    await room.session.handle_pushtotalk_reaction(ALICE, True, room.people[ALICE])
    await room.session.handle_pushtotalk_reaction(ALICE, False, room.people[ALICE])
    await room.settle()
    (text,) = room.told
    assert "press **Join**" in text and not room.inside


async def test_a_long_silence_is_mentioned_once_and_ends_with_a_word(room):
    await room.click(ALICE)
    await room.let(119)
    assert not room.told
    await room.let(300)
    (hint,) = room.told
    assert "2 min" in hint and "OpenAI still charges" in hint
    await room.let(500)
    assert not room.inside
    assert "said nothing for 15 min" in room.told[-1] and len(room.told) == 2


async def test_a_call_by_word_ends_quietly_after_30_s(room):
    await room.ear(ALICE)
    await room.say_alexa(ALICE)
    await room.let(33)
    assert not room.inside and not room.told and room.cues == ["live_start"]


@pytest.mark.parametrize(
    ("reason", "code", "text"),
    [
        ("expired", None, "time limit"),
        ("error", "insufficient_quota", "out of quota"),
        ("error", None, "gave no error code"),
        ("error", "secret words!", "gave no error code"),
    ],
)
async def test_a_call_that_breaks_off_is_over_for_everybody(room, reason, code, text):
    await room.click(ALICE)
    await room.click(BOB)
    session = room.vendor.sessions[-1]
    if code:
        session.events(WindowHealthEvent(session.window_epoch, 1, "error", code))
    session.hang_up(reason)
    await room.settle()
    (told,) = room.told
    assert "ended for everybody" in told and text in told and "secret" not in told
    assert not room.inside and text in room.card
    assert "You're in" in (await room.click(ALICE)).answer


async def test_a_lost_gateway_ends_the_call_and_says_how_to_go_on(room, monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0)
    await room.click(ALICE)
    room.session.links.gateway_lost()
    await asyncio.sleep(0.01)
    await room.settle()
    assert not room.inside and not room.vendor.connected
    assert "reconnecting to Discord" in (await room.click(ALICE)).answer
    Card(room.session)
    assert await room.session.reconcile_after_gateway_reset()
    assert "Press **Join**" in room.told[-1]
    assert "connection to Discord dropped" in room.card


@pytest.mark.parametrize("target", ["gemini-live", "openai"])
async def test_a_switch_kills_the_old_buttons_and_asks_for_consent_again(room, target):
    def turn_based(**_):
        provider = FakeProvider(room.session.consent_registry)
        provider.capabilities = MANUAL_CAPS
        return provider

    session, old = room.session, room.cards[-1]
    session.ai_coordinator.provider_specs["openai"] = spec("openai", turn_based)
    await room.click(ALICE)
    await room.command(ALICE, lambda ctx: session.set_provider(ctx, target))
    assert room.inside == {ALICE}  # Refused during a call.
    await room.click(ALICE, "Leave")
    await room.settle()
    await room.ear(BOB)
    said = await room.command(ALICE, lambda ctx: session.set_provider(ctx, target))
    assert "Privacy terms changed" in said
    assert ("**Join**" in said) is (target == "gemini-live")
    assert old.view.is_finished() and not session.consent_registry.snapshot.grants
    new = room.cards[-1]
    assert (new.view is None) is (target == "openai")
    assert len(new.reactions) == (2 if target == "openai" else 1)
    if target == "gemini-live":
        assert "You're in" in (await room.click(ALICE)).answer


async def test_a_deleted_card_ends_everything_at_once(room):
    await room.click(ALICE)
    view = room.cards[-1].view
    assert await room.session.handle_status_message_deleted()
    assert not room.inside and view.is_finished()
    await room.settle()


@pytest.mark.parametrize(
    "name", [n for n, s in PROVIDERS.items() if not s.manual_turns]
)
async def test_the_card_of_a_shared_call_is_plain_and_fits(name):
    model = PROVIDERS[name]
    consent = ConsentRegistry()
    state = BotState(consent)
    await state.set_state(BotStateEnum.STANDBY)
    members = {n: SimpleNamespace(display_name=f"_{n}_" * 8) for n in range(40)}
    guild = SimpleNamespace(id=1, get_member=members.get)
    ui = SessionUIManager(guild, state, spec_lookup=lambda: model)
    stores = model.stored_retention_notice
    ui.disclosure_version = shared_disclosure(stored=bool(stores))
    for uid in members:
        consent.grant(uid)
    people = tuple(
        Participant(uid, m.display_name, "button", False) for uid, m in members.items()
    )
    status = CallStatus(LiveWindowState.OPENING, people, 1, False, "v")
    ui.call_card = CallCard(status, 1_800_000_000, "x" * 100)
    card = ui.get_message_content()
    assert len(card) <= 2000 and card.count("more") == 2 and "Use `" in card
    assert f"microphones of people in the call go to {model.vendor_label}" in card
    assert "the whole channel hears the answers" in card
    assert (stores or "storage there is off") in card
    assert "what you said here earlier" in card
    assert "Pi" not in card and Config.REACTION_TRIGGER_PTT not in card.split("---")[1]
    assert ui.disclosure_version not in card
