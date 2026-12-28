"""Whoever clicks, speaks or types in vain is told why, and the card is truthful."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.bot.session.live_policy import LiveWindowState
from src.config.config import Config
from tests.support.commands import command_bot, text_command
from tests.support.live_harness import MANUAL_CAPS
from tests.support.live_sessions import EAR, MIC, Card, ask, live_session, open_call
from tests.support.sessions import wait_until
from tests.support.providers import spec

ALICE, BOB = 1, 2


async def room(capabilities=MANUAL_CAPS):
    """Alice and Bob share the bot's voice channel."""
    session, provider = await live_session(capabilities)
    session.voice_connection.current_channel().voice_states[BOB] = None
    return session, provider


async def call_by_word(session, provider, uid):
    await session.handle_consent_reaction(uid, True)
    grant = session.consent_registry.snapshot.grants[uid]
    session.live.on_wake_detected(uid, grant.token, 0)
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.ACTIVE)


async def told(session) -> list[str]:
    await session.wait_quiescent()
    return [call.args[0] for call in session.notices.send_notice.await_args_list]


def switching(session):
    session.flags.switching_provider = True


def reconnecting(session):
    session.flags.control_link_down = True


def deaf(session):
    session.flags.reader_ok = False


def without_voice(session):
    session.voice_connection.is_connected.return_value = False
    session.voice_connection.current_channel.return_value = None


def elsewhere(session):
    del session.voice_connection.current_channel().voice_states[ALICE]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trouble", "why"),
    [
        (switching, "After the switch"),
        (reconnecting, "Discord reconnects"),
        (deaf, "can’t receive audio"),
        (without_voice, "Discord reconnects"),
        (elsewhere, "Join my voice channel"),
    ],
)
async def test_a_mic_that_does_nothing_says_why_once(trouble, why):
    session, provider = await room()
    trouble(session)
    for _ in range(3):
        await session.handle_pushtotalk_reaction(ALICE, True)
        await session.handle_pushtotalk_reaction(ALICE, False)
    [text] = await told(session)
    assert why in text and (MIC in text or trouble is deaf)
    assert not provider.calls and not session.consent_registry.snapshot.permits
    await session.cleanup()


@pytest.mark.asyncio
async def test_an_ear_during_a_switch_counts_but_does_not_start_a_call():
    session, _ = await room()
    switching(session)
    await session.handle_consent_reaction(ALICE, True)
    assert ALICE in session.consent_registry.snapshot.grants
    assert session.live.runtime.state is LiveWindowState.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
async def test_someone_without_access_is_told_once_for_both_reactions(monkeypatch):
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {ALICE})
    session, _ = await room()
    session.guild.get_member = lambda uid: None
    for _ in range(2):
        await session.handle_consent_reaction(BOB, True)
        await session.handle_pushtotalk_reaction(BOB, True)
    [text] = await told(session)
    assert "restricted" in text
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_removal_is_never_refused(monkeypatch):
    session, _ = await room()
    await session.handle_consent_reaction(ALICE, True)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
    switching(session)
    await session.handle_consent_reaction(ALICE, False)
    assert not session.consent_registry.snapshot.grants
    assert not await told(session)
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("one_question", [True, False])
async def test_the_next_person_hears_when_to_try_again(one_question):
    session, provider = await room()
    if one_question:
        await open_call(session, provider, ALICE)
    else:
        await call_by_word(session, provider, ALICE)
    await session.handle_pushtotalk_reaction(BOB, True)
    [text] = await told(session)
    assert "has the mic" in text and "remove" in text
    assert "answer" not in text and "quiet" not in text
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_takeover_before_the_answer_names_the_lost_question_and_new_speaker():
    session, provider = await room()
    session.guild.get_member = lambda uid: SimpleNamespace(
        id=uid, display_name="Alice" if uid == ALICE else "Bob"
    )
    call = await open_call(session, provider, ALICE)
    await ask(session, call, ALICE)
    provider.may_close.clear()
    try:
        await session.handle_pushtotalk_reaction(BOB, True)
        card = session.ui_manager.get_message_content
        await wait_until(lambda: "capturing Bob" in card())
        await session.handle_pushtotalk_reaction(BOB, False)
        await wait_until(lambda: "Bob’s question is waiting" in card())
    finally:
        provider.may_close.set()
    [text] = await told(session)
    assert "Alice" in text and "took over before your answer" in text
    assert "Ask again if needed." in text
    await session.cleanup()


@pytest.mark.asyncio
async def test_the_wake_word_during_ones_own_answer_starts_a_call():
    session, provider = await room(MANUAL_CAPS)
    await session.handle_consent_reaction(ALICE, True)
    token = session.consent_registry.snapshot.grants[ALICE].token
    call = await open_call(session, provider, ALICE)

    session.live.on_wake_detected(ALICE, token, 1)
    assert not await told(session)  # Still recording: the word is part of it.
    await ask(session, call, ALICE)
    session.live.on_wake_detected(ALICE, token, 2)
    await wait_until(lambda: provider.pending)
    assert not await told(session)
    assert session.live.runtime.status.consent_source == "wake_word"
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [False, True])
async def test_every_broken_card_keeps_the_privacy_text(local, monkeypatch):
    session, _ = await room()
    ui = session.ui_manager
    session.ai_coordinator.provider_specs["openai"] = spec("openai")
    monkeypatch.setattr(
        Config, "ALLOWED_USER_IDS", frozenset({1}) if local else frozenset()
    )
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset())
    session.ai_coordinator.active_pi_launch = object() if local else None

    async def card():
        async with session.deps.lock:
            await session.deps.reconcile_under_lock()
        text = ui.get_message_content()
        assert len(text) <= 2000
        assert "share one conversation" in text and "Pi can run host commands" in text
        assert ("**Pi on**" in text) is local
        if "🟡" in text:
            assert "Add 🎙" not in text
        return text

    session.flags.control_link_down = True
    assert "Listening paused" in await card()
    session.flags.control_link_down = False
    session.flags.voice_ok = False
    assert "Voice lost" in await card()
    # Nothing restarts a dead reader while the voice link is healthy.
    session.flags.voice_ok, session.flags.reader_ok = True, False
    text = await card()
    assert "Reconnecting" not in text and "can’t receive audio" in text
    session.flags.reader_ok = True
    assert "connection problem" not in await card()
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_stage_channel_is_refused_before_anything_starts():
    session, _ = await room()
    session.ai_coordinator.ensure_ready = AsyncMock()
    stage = MagicMock(spec=discord.StageChannel)
    author = SimpleNamespace(voice=SimpleNamespace(channel=stage))
    ctx = MagicMock(author=author, send=AsyncMock())
    assert await session.initialize_session(ctx) is False
    assert "Stage" in ctx.send.await_args.args[0]
    session.ai_coordinator.ensure_ready.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("connected", [True, False])
async def test_cancel_without_a_task_says_so(connected, monkeypatch):
    session, _ = await room()
    bot = await command_bot(session=session if connected else None)
    alice = SimpleNamespace(id=ALICE)
    sent = await text_command(bot, session.guild, alice, "cancel")
    sent.assert_awaited_once()
    assert (
        "no active tasks" in sent.await_args.args[0]
        and sent.await_args.kwargs["delete_after"] == 60
    )
    # The prefix may belong to another bot, so outsiders get no reply.
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {BOB})
    sent = await text_command(bot, session.guild, alice, "cancel")
    sent.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_the_card_is_edited_when_only_the_cause_changes():
    session, _ = await room()
    message = MagicMock(id=5, edit=AsyncMock())
    session.ui_manager.standby_message = message
    session.ui_manager.start()

    async def shows(text):
        async with session.deps.lock:
            await session.deps.reconcile_under_lock()
        await wait_until(
            lambda: (
                message.edit.await_count
                and text in message.edit.await_args.kwargs["content"]
            )
        )

    session.flags.control_link_down = True
    await shows("checking Discord reactions")
    session.deps.on_reader_stopped()
    await session.handle_pushtotalk_reaction(ALICE, True)  # Same cause as the card.
    session.flags.control_link_down = False
    await shows("can’t receive audio")
    texts = await told(session)
    assert any("Discord reconnects" in text for text in texts)
    message.delete = AsyncMock()
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_click_right_after_the_reader_died_names_the_reader():
    session, _ = await room()
    session.deps.on_reader_stopped()
    await session.handle_pushtotalk_reaction(ALICE, True)
    assert any("can’t receive" in t for t in await told(session))
    await session.cleanup()


@pytest.mark.asyncio
async def test_the_wake_word_during_a_switch_opens_nothing_and_says_why():
    session, provider = await room()
    await session.handle_consent_reaction(ALICE, True)
    token = session.consent_registry.snapshot.grants[ALICE].token
    switching(session)
    session.live.on_wake_detected(ALICE, token, 1)
    [text] = await told(session)
    assert "After the switch" in text and "say 'Alexa' again" in text
    assert not provider.calls
    await session.cleanup()


@pytest.mark.asyncio
async def test_an_ear_added_while_discord_was_unreachable_must_be_added_again():
    session, _ = await room()
    Card(session, ear={ALICE, 3})  # The third person is not in the voice channel.
    assert await session.reconcile_after_gateway_reset()
    [text] = await told(session)
    assert EAR in text and "add it again" in text
    assert not session.consent_registry.snapshot.grants
    await session.cleanup()


@pytest.mark.asyncio
async def test_the_card_does_not_ask_for_more_speech_after_the_release():
    session, provider = await room(MANUAL_CAPS)
    await session.handle_pushtotalk_reaction(ALICE, True)
    await wait_until(lambda: provider.pending)
    await session.wait_quiescent()
    assert "capturing" in session.ui_manager.get_message_content()
    await session.handle_pushtotalk_reaction(ALICE, False)
    await session.wait_quiescent()
    card = session.ui_manager.get_message_content()
    assert "capturing" not in card and "question is waiting" in card
    provider.resolve_all()
    await session.cleanup()
