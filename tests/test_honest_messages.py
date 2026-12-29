"""Whoever clicks, speaks or types in vain is told why, and the card is truthful."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.bot.session.call_settings import LiveWindowState
from tests.support.settings import Scenario
from tests.support.commands import command_bot, text_command
from tests.support.live_harness import LIVE_CAPS
from tests.support.live_sessions import EAR, Card, live_session
from tests.support.providers import spec
from tests.support.sessions import Click, wait_until

ALICE, BOB = 1, 2


async def room(capabilities=LIVE_CAPS):
    """Alice and Bob share the bot's voice channel."""
    session, provider = await live_session(capabilities)
    session.voice_connection.current_channel().voice_states[BOB] = None
    return session, provider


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
    click = Click(SimpleNamespace(id=ALICE, roles=[], bot=False))
    await session.live.desk.join_clicked(click)
    assert why in click.answer
    assert not provider.calls and not session.consent_registry.snapshot.calls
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
async def test_someone_without_access_is_told_once_for_repeated_reactions(monkeypatch):
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    session, _ = await room()
    session.guild.get_member = lambda uid: None
    for _ in range(2):
        await session.handle_consent_reaction(BOB, True)
    [text] = await told(session)
    assert "restricted" in text
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_removal_is_never_refused(monkeypatch):
    session, _ = await room()
    await session.handle_consent_reaction(ALICE, True)
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
    switching(session)
    await session.handle_consent_reaction(ALICE, False)
    assert not session.consent_registry.snapshot.grants
    assert not await told(session)
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [False, True])
async def test_every_broken_card_keeps_the_privacy_text(local, monkeypatch):
    session, _ = await room()
    ui = session.ui_manager
    session.ai_coordinator.provider_specs["openai-live"] = spec("openai-live")
    monkeypatch.setattr(
        Scenario, "ALLOWED_USER_IDS", frozenset({1}) if local else frozenset()
    )
    monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", frozenset())
    session.board.runner = object() if local else None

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
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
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
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {BOB})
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
    click = Click(SimpleNamespace(id=ALICE, roles=[], bot=False))
    await session.live.desk.join_clicked(click)
    session.flags.control_link_down = False
    await shows("can’t receive audio")
    assert "Discord reconnects" in click.answer
    message.delete = AsyncMock()
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_click_right_after_the_reader_died_names_the_reader():
    session, _ = await room()
    session.deps.on_reader_stopped()
    click = Click(SimpleNamespace(id=ALICE, roles=[], bot=False))
    await session.live.desk.join_clicked(click)
    assert "can’t receive" in click.answer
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
