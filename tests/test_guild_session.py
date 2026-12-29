"""GuildSession ownership of its voice client, initialization and raw reactions."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import pytest_asyncio
from discord.voice_state import ConnectionFlowState

from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.guild_session import GuildSession
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState
from src.config.config import Config
from src.core.preferences import SessionPreferences
from tests.support.ingress import write
from tests.support.live_harness import FakeOutput, FakeProvider
from tests.support.live_sessions import live_session, open_call
from tests.support.sessions import wait_until

STATUS_ID = 77
BOT_ID = 999


@pytest.mark.asyncio
@pytest.mark.parametrize("connected", [False, True])
async def test_teardown_releases_the_registered_client(connected):
    """A half-connected one is unregistered without waiting for Discord's reply."""
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    client = MagicMock(_connection=idle, disconnect=AsyncMock())
    client.is_connected.return_value = connected
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=client), AsyncMock())
    manager._owned_client = client
    assert await manager.disconnect()
    assert client.disconnect.await_count == int(connected)
    assert client.cleanup.call_count == int(not connected)


@pytest.mark.asyncio
async def test_client_replaced_while_playback_stops_is_left_alone():
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    ours = MagicMock(_connection=idle, disconnect=AsyncMock())
    guild, playback = SimpleNamespace(voice_client=ours), AsyncMock()

    async def replaced():
        guild.voice_client = MagicMock()

    playback.stop.side_effect = replaced
    manager = VoiceConnectionManager(guild, playback)
    manager._owned_client = ours
    assert await manager.disconnect()
    ours.disconnect.assert_not_awaited()
    ours.cleanup.assert_not_called()


@pytest.mark.asyncio
async def test_disconnect_never_touches_a_client_this_session_does_not_own():
    """X04: a superseded session's teardown stops its own client, not its successor."""
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    ours, theirs = MagicMock(_connection=idle), MagicMock()
    ours.disconnect = AsyncMock()
    theirs.disconnect = AsyncMock()
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=theirs), AsyncMock())
    assert await manager.disconnect()
    manager._owned_client = ours
    assert await manager.disconnect()
    ours.disconnect.assert_not_awaited()
    ours.stop.assert_called_once_with()
    theirs.disconnect.assert_not_awaited()
    theirs.stop.assert_not_called()
    assert manager._get_voice_client() is None


@pytest.mark.parametrize("failure", ["left", "listen", "exception"])
@pytest.mark.asyncio
async def test_failed_initialization_rolls_back(failure):
    ctx = MagicMock()
    ctx.guild.id = 5
    ctx.send = AsyncMock()
    cog = VoiceCog(MagicMock(), {})
    with patch.multiple(
        "src.bot.session.guild_session",
        VoiceConnectionManager=MagicMock(
            return_value=MagicMock(spec=VoiceConnectionManager)
        ),
        AIServiceCoordinator=MagicMock(
            return_value=MagicMock(spec=AIServiceCoordinator)
        ),
        SessionUIManager=MagicMock(return_value=MagicMock(spec=SessionUIManager)),
    ):
        session = GuildSession(ctx.guild, cog.bot, {})
    session.ai_coordinator.active_ai_service_manager = FakeProvider(
        session.consent_registry
    )
    session.ai_coordinator.active_pi_launch = None
    session.ai_coordinator.preferences = SessionPreferences("openai-live")
    session.voice_connection.audio_playback_manager = FakeOutput()

    async def connect(*args, **kwargs):
        if failure == "left":
            ctx.author.voice = None
        return True

    session.ai_coordinator.ensure_ready.side_effect = connect
    session.voice_connection.start_listening.return_value = False
    if failure == "exception":
        session.voice_connection.start_listening.side_effect = RuntimeError("listen")
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        await cog._handle_connect_command(ctx)
    assert not cog._sessions and session.flags.closed
    session.ai_coordinator.shutdown.assert_awaited_once()
    session.voice_connection.disconnect.assert_awaited_once()
    if failure == "left":
        session.voice_connection.connect_to_channel.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("leaver", [1, 2])
async def test_only_the_last_participant_leaving_ends_a_call(leaver):
    session, provider = await live_session()
    call = await open_call(session, provider)
    channel = session.voice_connection.current_channel()
    await session.handle_member_voice_update(
        SimpleNamespace(id=leaver),
        SimpleNamespace(channel=channel),
        SimpleNamespace(channel=None),
    )
    assert call.gated is (leaver == 1)
    await session.cleanup()


@pytest.mark.asyncio
async def test_wake_word_from_outside_the_channel_or_an_old_grant_opens_nothing():
    session, provider = await live_session()
    consent = session.consent_registry
    old, outside = consent.grant(1), consent.grant(3)
    consent.revoke_sync(1)
    await session.handle_consent_reaction(1, True)
    grant = consent.snapshot.grants[1]
    write(session.live.ingress, 1)
    for heard in (old, outside):
        session.live.on_wake_detected(heard.user_id, heard.token, 1)
    assert session.live.runtime.state is LiveWindowState.STANDBY
    session.live.on_wake_detected(1, grant.token, 1)
    await wait_until(lambda: provider.pending)
    await session.cleanup()


@pytest_asyncio.fixture
async def ui_session():
    session, provider = await live_session()
    session.bot.user = SimpleNamespace(id=BOT_ID)
    session.voice_connection.current_channel.return_value.voice_states[2] = None
    message = MagicMock(id=STATUS_ID, delete=AsyncMock())
    message.add_reaction = AsyncMock()
    session.ui_manager.standby_message = message
    session.ui_manager.schedule_update = MagicMock()
    yield session, provider
    await session.cleanup()


def raw(user_id, emoji, *, message_id=STATUS_ID, guild_id=1, member=None):
    return SimpleNamespace(
        guild_id=guild_id,
        message_id=message_id,
        user_id=user_id,
        emoji=discord.PartialEmoji(name=emoji),
        member=member,
    )


@pytest.mark.asyncio
async def test_raw_remove_works_for_uncached_member(ui_session):
    session, provider = ui_session
    handler, consent = session.interaction_handler, session.consent_registry
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT), True)
    assert set(consent.snapshot.grants) == {1}

    await handler.handle_raw_reaction(
        raw(1, Config.REACTION_GRANT_CONSENT, member=None), False
    )
    assert not consent.snapshot.grants


@pytest.mark.asyncio
async def test_raw_reactions_ignore_bot_other_messages_and_guilds(ui_session):
    session, provider = ui_session
    handler = session.interaction_handler
    ear = Config.REACTION_GRANT_CONSENT
    for event in (
        raw(BOT_ID, ear),
        raw(1, ear, message_id=1),
        raw(1, ear, guild_id=2),
        raw(1, "👍"),
    ):
        await handler.handle_raw_reaction(event, True)
    snapshot = session.consent_registry.snapshot
    assert not snapshot.grants and not snapshot.calls and not provider.calls


@pytest.mark.asyncio
async def test_clear_emoji_and_clear_revoke_and_restore_reactions(ui_session):
    session, provider = ui_session
    handler, consent = session.interaction_handler, session.consent_registry
    message = session.ui_manager.standby_message
    for uid in (1, 2):
        await handler.handle_raw_reaction(raw(uid, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction_clear_emoji(raw(0, Config.REACTION_GRANT_CONSENT))
    assert not consent.snapshot.grants
    assert session.live.wake_pool.detector_count() == 0
    message.add_reaction.assert_awaited_once_with(Config.REACTION_GRANT_CONSENT)

    call = await open_call(session, provider)
    await handler.handle_raw_reaction_clear(
        SimpleNamespace(guild_id=1, message_id=STATUS_ID)
    )
    assert not call.gated and set(consent.snapshot.calls) == {1}
    assert message.add_reaction.await_count == 2


@pytest.mark.asyncio
async def test_status_message_delete_fails_closed_and_ignores_own_cleanup(ui_session):
    session, provider = ui_session
    handler = session.interaction_handler
    session.consent_registry.grant(2)
    call = await open_call(session, provider)

    assert not await handler.handle_raw_message_delete(1, {1, 2})
    assert not call.gated
    assert await handler.handle_raw_message_delete(1, {STATUS_ID, 3})
    assert call.gated
    snapshot = session.consent_registry.snapshot
    assert not snapshot.grants and not snapshot.calls
    assert session.ui_manager.get_message_id() is None

    session.ui_manager.standby_message = MagicMock(id=STATUS_ID, delete=AsyncMock())
    session.flags.closed = True
    assert not await handler.handle_raw_message_delete(1, {STATUS_ID})


def test_status_message_never_shows_an_empty_state():
    state = BotState()
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=lambda _id: None), state)
    assert "Starting" in ui.get_message_content()


@pytest.mark.asyncio
@pytest.mark.parametrize("emoji", ["🎙", "🎙️"])
async def test_old_microphone_is_an_ordinary_reaction(ui_session, emoji):
    session, provider = ui_session
    handler = session.interaction_handler
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT), True)
    before = session.consent_registry.snapshot
    session.ui_manager.schedule_update.reset_mock()
    for added in (True, False):
        await handler.handle_raw_reaction(raw(1, emoji), added)
        assert session.consent_registry.snapshot is before
    await handler.handle_raw_reaction_clear_emoji(raw(0, emoji))
    reaction = SimpleNamespace(
        emoji=emoji, burst_count=0, users=MagicMock(side_effect=AssertionError)
    )
    await handler.read_reactions(SimpleNamespace(reactions=[reaction]))
    await session.wait_quiescent()
    assert session.consent_registry.snapshot is before and 1 in before.grants
    assert not provider.sessions
    session.ui_manager.schedule_update.assert_not_called()
    session.notices.send_notice.assert_not_awaited()
