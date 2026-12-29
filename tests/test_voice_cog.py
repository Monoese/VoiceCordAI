"""
Tests for VoiceCog - The main Discord command dispatcher.

These tests verify that VoiceCog correctly handles Discord commands and events,
manages guild sessions, and provides proper error handling and cleanup.
"""

import asyncio
import gc
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
from discord.ext import commands

from src.ai_services.registry import PROVIDERS
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from tests.support.sessions import session_with_board
from tests.support.settings import OfflineGuild, Scenario
from src.config.config import Config
from src.exceptions import StateTransitionError
from tests.support import probe
from tests.support.providers import spec, specs
from tests.support.sessions import make_guild_and_channel, wait_until


def session_mock():
    mock = AsyncMock()
    mock.fence_cleanup = MagicMock()
    mock.start_cleanup = MagicMock()
    mock.voice_ok = mock.is_closed = False
    mock.end_notice = None
    mock.notices = MagicMock()
    mock.board = MagicMock(running_count=0)
    mock.board.jobs.return_value = ()
    mock.board.settings = OfflineGuild(789, lambda gid: None, None)
    mock.voice_connection = MagicMock()
    return mock


def _in_session(mode, provider="openai-live"):
    session = session_mock()
    session.ai_coordinator = MagicMock(active_spec=PROVIDERS[provider])
    session.board.runner = MagicMock() if mode == "local" else None
    session.guild.id = 789
    session.board.sleeping.return_value = ()
    session.live = MagicMock()
    cog = VoiceCog(MagicMock(), PROVIDERS)
    probe.register_session(cog, session)
    ctx = AsyncMock(guild=SimpleNamespace(id=789), author=SimpleNamespace(id=1))
    return cog, session, ctx


@pytest.mark.asyncio
async def test_brain_shows_or_switches_where_tasks_run():
    cog, session, ctx = _in_session("cloud")
    await cog.brain_command.callback(cog, ctx)
    assert "Pi off" in ctx.send.await_args.args[0]
    session.switcher.set_brain.assert_not_awaited()
    await cog.brain_command.callback(cog, ctx, "local")
    session.switcher.set_brain.assert_awaited_once_with(ctx, "local", acknowledge=None)

    probe.cog_sessions(cog).clear()
    await cog.brain_command.callback(cog, ctx)
    assert (
        "Pi off" in ctx.send.await_args.args[0]
        and "Voice disconnected" in ctx.send.await_args.args[0]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cloud", "local"])
async def test_settings_show_profile_only_when_pi_is_used(mode):
    cog, _session, ctx = _in_session(mode)
    await cog.settings_command.callback(cog, ctx)
    text = ctx.send.await_args.args[0]
    assert ("Pi on" if mode == "local" else "Pi off") in text
    assert "Live storage" not in text
    assert ("Pi profile" in text) == (mode == "local")


@pytest.mark.asyncio
async def test_settings_show_approval_and_job_limit(monkeypatch):
    cog, session, ctx = _in_session("local")
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    session.board.owner_known = False
    await cog.settings_command.callback(cog, ctx)
    assert "15 min after Join · 30s after Alexa" in ctx.send.await_args.args[0]
    text = ctx.send.await_args.args[0]
    assert "3 slots" in text and "Pi unavailable" in text


@pytest.mark.asyncio
async def test_settings_show_both_silence_limits_of_a_shared_call():
    cog, _session, ctx = _in_session("cloud", "openai-live")
    await cog.settings_command.callback(cog, ctx)
    text = ctx.send.await_args.args[0]
    assert "15 min after Join · 30s after Alexa" in text
    assert "Handoff" not in text


@pytest.mark.asyncio
async def test_clear_forgets_the_calls_of_the_caller():
    cog, session, ctx = _in_session("cloud")
    session.live.clear_history = AsyncMock()
    await cog.clear_command.callback(cog, ctx)
    session.live.clear_history.assert_awaited_once_with(ctx)
    probe.cog_sessions(cog).clear()
    await cog.clear_command.callback(cog, ctx)
    assert "connect` first" in ctx.send.await_args.args[0]


@pytest.mark.asyncio
async def test_connect_refuses_fast_when_voice_preflight_failed():
    cog = VoiceCog(MagicMock(), {}, voice_preflight_error="libopus")
    ctx = AsyncMock()
    await cog.connect_command.callback(cog, ctx)
    reply = ctx.send.await_args.args[0]
    assert "libopus" in reply and "brew install opus" in reply
    assert not probe.cog_sessions(cog) and not cog._session_locks


@pytest.mark.asyncio
@pytest.mark.parametrize("notice_error", [None, RuntimeError("send failed")])
async def test_disconnect_grace_expiry_posts_notice(monkeypatch, notice_error):
    monkeypatch.setattr(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.01)
    cog = VoiceCog(MagicMock(), {})
    guild = MagicMock(id=123)
    session = session_mock()
    session.send_notice.side_effect = notice_error
    probe.cog_sessions(cog)[guild.id] = session
    cog._start_disconnect_timer(guild, session)
    await asyncio.wait_for(probe.cog_disconnect_timers(cog)[guild.id], 1)
    session.send_notice.assert_awaited_once()
    notice = session.send_notice.await_args.args[0]
    assert "0.01s" in notice and f"{Config.COMMAND_PREFIX}connect" in notice
    session.cleanup.assert_awaited_once()
    calls = [call[0] for call in session.mock_calls]
    assert [name for name in calls if "voice_connection" not in name] == [
        "fence_cleanup",
        "send_notice",
        "start_cleanup",
        "cleanup",
    ]
    assert guild.id not in probe.cog_sessions(cog)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["join", "status"])
@pytest.mark.parametrize("unload", [False, True])
async def test_teardown_waits_for_initial_acquisition(stage, unload):
    guild, voice, text, member, client = make_guild_and_channel()
    guild.voice_client = None
    client.disconnect = AsyncMock()
    cog = VoiceCog(MagicMock(), {})
    session = session_with_board(guild, cog.bot, {})
    ctx = SimpleNamespace(guild=guild, author=member, channel=text, send=AsyncMock())
    session.notices.check_permissions = AsyncMock(return_value=True)
    session.ai_coordinator.ensure_ready = AsyncMock(return_value=True)
    session.audio_playback_manager.start = MagicMock()
    session.switcher.initialize_capture = AsyncMock(return_value=True)
    session.ui_manager.get_message_content = MagicMock(return_value="status")
    entered, release = asyncio.Event(), asyncio.Event()
    card = MagicMock(add_reaction=AsyncMock(), delete=AsyncMock())

    async def join(**kwargs):
        guild.voice_client = client
        if stage == "join":
            entered.set()
            await release.wait()
        return client

    async def send(content):
        entered.set()
        await release.wait()
        return card

    voice.connect = join
    text.send = AsyncMock(side_effect=send)
    with (
        patch("src.bot.cogs.voice_cog.GuildSession", return_value=session),
        patch("src.bot.session.voice_connection_manager.install_dave_receive_adapter"),
        patch.object(
            session.ui_manager, "start", wraps=session.ui_manager.start
        ) as start,
    ):
        connect = asyncio.create_task(cog.connect_command.callback(cog, ctx))
        await asyncio.wait_for(entered.wait(), 2)
        end = asyncio.create_task(
            cog.cog_unload() if unload else cog.disconnect_command.callback(cog, ctx)
        )
        try:
            await wait_until(lambda: session.is_closed, limit_s=1)
            assert not end.done() and session.cleanup_task is None
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(connect, end), 2)

    assert guild.id not in probe.cog_sessions(cog) and session.is_cleaned_up
    client.disconnect.assert_awaited_once_with(force=True)
    # The fake remains registered and reports connected if still owned.
    assert not session.voice_connection.is_connected()
    assert session.ui_manager.standby_message is None
    start.assert_not_called()
    if stage == "status":
        card.delete.assert_awaited_once()
    else:
        text.send.assert_not_awaited()


class TestVoiceCogInitialization:
    """Test VoiceCog initialization and basic functionality."""

    @pytest.fixture
    def mock_bot(self):
        """Create a mock Discord bot."""
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 12345
        return bot

    @pytest.fixture
    def provider_specs(self):
        """Create provider specs with fake factories."""
        return specs(
            spec("openai-live", factory=MagicMock()),
            spec("gemini-live", factory=MagicMock()),
        )

    @pytest.fixture
    def voice_cog(self, mock_bot, provider_specs):
        """Create a VoiceCog instance for testing."""
        return VoiceCog(mock_bot, provider_specs)

    @pytest.mark.asyncio
    async def test_session_lock_reused_while_held_and_pruned_when_idle(self, voice_cog):
        """P2-11: per-guild locks are shared while in use and never accumulate."""
        lock = voice_cog._session_lock(789)
        async with lock:
            gc.collect()
            assert voice_cog._session_lock(789) is lock
            assert voice_cog._session_lock(790) is not lock
        del lock
        gc.collect()
        assert len(voice_cog._session_locks) == 0

    @pytest.mark.asyncio
    async def test_cog_unload_with_no_sessions(self, voice_cog):
        """Test that cog unloading works with no active sessions."""
        await voice_cog.cog_unload()
        assert len(probe.cog_sessions(voice_cog)) == 0

    @pytest.mark.asyncio
    async def test_cog_unload_with_active_sessions(self, voice_cog):
        """Test that cog unloading properly cleans up active sessions."""
        # Create mock sessions
        mock_session1 = session_mock()
        mock_session2 = session_mock()
        probe.cog_sessions(voice_cog)[123] = mock_session1
        probe.cog_sessions(voice_cog)[456] = mock_session2

        await voice_cog.cog_unload()

        # Verify cleanup was called on all sessions
        mock_session1.cleanup.assert_called_once()
        mock_session2.cleanup.assert_called_once()
        assert len(probe.cog_sessions(voice_cog)) == 0

    @pytest.mark.asyncio
    async def test_cog_unload_handles_cleanup_exceptions(self, voice_cog):
        """Test that cog unloading handles exceptions during cleanup gracefully."""
        # Create mock session that raises exception during cleanup
        mock_session = session_mock()
        mock_session.cleanup.side_effect = Exception("Cleanup failed")
        probe.cog_sessions(voice_cog)[123] = mock_session

        # Should not raise exception
        await voice_cog.cog_unload()
        assert len(probe.cog_sessions(voice_cog)) == 0


class TestVoiceCogSessionManagement:
    """Test session creation and management functionality."""

    @pytest.fixture
    def mock_bot(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 12345
        return bot

    @pytest.fixture
    def provider_specs(self):
        return specs(spec("openai-live", factory=MagicMock()))

    @pytest.fixture
    def voice_cog(self, mock_bot, provider_specs):
        return VoiceCog(mock_bot, provider_specs)

    @pytest.fixture
    def mock_guild(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 789
        guild.name = "Test Guild"
        return guild

    @patch("src.bot.cogs.voice_cog.GuildSession")
    @pytest.mark.asyncio
    async def test_get_or_create_session_creates_new(
        self, mock_guild_session_class, voice_cog, mock_guild
    ):
        """Test that _get_or_create_session creates a new session when none exists."""
        mock_session = MagicMock()
        mock_guild_session_class.return_value = mock_session
        voice_cog.task_owner_id = 12345

        result = voice_cog._get_or_create_session(mock_guild)

        assert result == mock_session
        assert voice_cog.session_for(SimpleNamespace(guild=mock_guild)) is mock_session
        mock_guild_session_class.assert_called_once_with(
            guild=mock_guild,
            bot=voice_cog.bot,
            provider_specs=voice_cog.provider_specs,
            board=voice_cog.board_for(mock_guild.id),
        )


class TestVoiceCogCommands:
    """Test Discord command handling."""

    @pytest.fixture
    def mock_bot(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 12345
        return bot

    @pytest.fixture
    def provider_specs(self):
        return specs(spec("openai-live", factory=MagicMock()))

    @pytest.fixture
    def voice_cog(self, mock_bot, provider_specs):
        return VoiceCog(mock_bot, provider_specs)

    @pytest.fixture
    def mock_ctx(self):
        ctx = AsyncMock(spec=commands.Context)
        ctx.guild = MagicMock(spec=discord.Guild)
        ctx.guild.id = 789
        ctx.guild.name = "Test Guild"
        return ctx

    @pytest.mark.asyncio
    async def test_connect_command_success(self, voice_cog, mock_ctx):
        """Test successful connect command."""
        with patch.object(voice_cog, "_handle_connect_command") as mock_handle:
            # Call the actual callback method, not the command wrapper
            await voice_cog.connect_command.callback(voice_cog, mock_ctx)
            mock_handle.assert_called_once_with(mock_ctx)

    @pytest.mark.asyncio
    async def test_handle_connect_command_already_connected(self, voice_cog, mock_ctx):
        """Test connect command when already connected."""
        # Add existing session
        mock_session = MagicMock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog._handle_connect_command(mock_ctx)

        mock_ctx.send.assert_awaited_once()
        assert "Already in voice" in mock_ctx.send.await_args.args[0]

    @pytest.mark.asyncio
    @patch("src.bot.cogs.voice_cog.GuildSession")
    async def test_handle_connect_command_success(
        self, mock_guild_session_class, voice_cog, mock_ctx
    ):
        """Test successful connect command."""
        mock_session = session_mock()
        mock_session.initialize_session.return_value = True
        mock_guild_session_class.return_value = mock_session

        await voice_cog._handle_connect_command(mock_ctx)

        mock_session.initialize_session.assert_called_once_with(mock_ctx)
        assert voice_cog.session_for(mock_ctx) is mock_session

    @pytest.mark.asyncio
    @patch("src.bot.cogs.voice_cog.GuildSession")
    async def test_handle_connect_command_initialization_fails(
        self, mock_guild_session_class, voice_cog, mock_ctx
    ):
        """Test connect command when session initialization fails."""
        mock_session = session_mock()
        mock_session.initialize_session.return_value = False
        mock_guild_session_class.return_value = mock_session

        await voice_cog._handle_connect_command(mock_ctx)

        # A partially connected session must release voice/AI resources
        mock_session.cleanup.assert_awaited_once()
        # Session should be removed from sessions dict
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    @patch("src.bot.cogs.voice_cog.GuildSession")
    async def test_handle_connect_command_failed_cleanup_still_removes_session(
        self, mock_guild_session_class, voice_cog, mock_ctx
    ):
        """A failing cleanup after a failed connect must not leave the session behind."""
        mock_session = session_mock()
        mock_session.initialize_session.return_value = False
        mock_session.cleanup.side_effect = Exception("cleanup failed")
        mock_guild_session_class.return_value = mock_session

        await voice_cog._handle_connect_command(mock_ctx)

        mock_session.cleanup.assert_awaited_once()
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    @patch("src.bot.cogs.voice_cog.GuildSession")
    async def test_handle_connect_command_state_transition_error(
        self, mock_guild_session_class, voice_cog, mock_ctx
    ):
        """Test connect command when StateTransitionError occurs."""
        mock_session = session_mock()
        mock_session.initialize_session.side_effect = StateTransitionError("Test error")
        mock_guild_session_class.return_value = mock_session

        await voice_cog._handle_connect_command(mock_ctx)

        mock_ctx.send.assert_awaited_once()
        assert "couldn’t finish" in mock_ctx.send.await_args.args[0]

        mock_session.cleanup.assert_called_once()
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    async def test_set_provider_command_no_session(self, voice_cog, mock_ctx):
        """Test set provider command when no session exists."""
        await voice_cog.set_provider_command.callback(
            voice_cog, mock_ctx, "openai-live"
        )

        mock_ctx.send.assert_awaited_once()
        assert "available model" in mock_ctx.send.await_args.args[0]

    @pytest.mark.asyncio
    async def test_set_provider_command_success(self, voice_cog, mock_ctx):
        """Test successful set provider command."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.set_provider_command.callback(
            voice_cog, mock_ctx, "openai-live"
        )

        mock_session.set_provider.assert_called_once_with(
            mock_ctx, "openai-live", None, acknowledge=None
        )

    @pytest.mark.asyncio
    async def test_set_provider_command_state_transition_error(
        self, voice_cog, mock_ctx
    ):
        """Test set provider command when StateTransitionError occurs."""
        mock_session = session_mock()
        mock_session.set_provider.side_effect = StateTransitionError("Test error")
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.set_provider_command.callback(
            voice_cog, mock_ctx, "openai-live"
        )

        mock_ctx.send.assert_awaited_once()
        assert "couldn’t recover" in mock_ctx.send.await_args.args[0]

        mock_session.cleanup.assert_called_once()
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    async def test_disconnect_command_no_session(self, voice_cog, mock_ctx):
        """Test disconnect command when no session exists."""
        await voice_cog.disconnect_command.callback(voice_cog, mock_ctx)

        mock_ctx.send.assert_awaited_once()
        assert "No active session" in mock_ctx.send.await_args.args[0]

    @pytest.mark.asyncio
    async def test_disconnect_command_success(self, voice_cog, mock_ctx):
        """Test successful disconnect command."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.disconnect_command.callback(voice_cog, mock_ctx)

        mock_session.cleanup.assert_called_once()
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    async def test_disconnect_command_state_transition_error(self, voice_cog, mock_ctx):
        """Test disconnect command when StateTransitionError occurs during cleanup."""
        mock_session = session_mock()
        mock_session.cleanup.side_effect = StateTransitionError("Test error")
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.disconnect_command.callback(voice_cog, mock_ctx)

        mock_ctx.send.assert_awaited_once()
        assert "couldn’t confirm cleanup" in mock_ctx.send.await_args.args[0]

        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    async def test_disconnect_command_generic_exception(self, voice_cog, mock_ctx):
        """Test disconnect command when generic exception occurs during cleanup."""
        mock_session = session_mock()
        mock_session.cleanup.side_effect = Exception("Unexpected error")
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.disconnect_command.callback(voice_cog, mock_ctx)

        mock_ctx.send.assert_awaited_once()
        assert "couldn’t confirm cleanup" in mock_ctx.send.await_args.args[0]

        assert 789 not in probe.cog_sessions(voice_cog)


class TestVoiceCogEventHandlers:
    """Test Discord event handling."""

    @pytest.fixture
    def mock_bot(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 12345
        return bot

    @pytest.fixture
    def provider_specs(self):
        return specs(spec("openai-live", factory=MagicMock()))

    @pytest.fixture
    def voice_cog(self, mock_bot, provider_specs):
        return VoiceCog(mock_bot, provider_specs)

    @pytest.fixture
    def mock_member(self, mock_bot):
        member = MagicMock(spec=discord.Member)
        member.id = mock_bot.user.id  # Bot member
        member.guild = MagicMock(spec=discord.Guild)
        member.guild.id = 789
        return member

    @pytest.fixture
    def mock_voice_state(self):
        return MagicMock(spec=discord.VoiceState)

    @pytest.mark.asyncio
    async def test_on_voice_state_update_ignores_other_members(self, voice_cog):
        """Test that voice state updates for other members are ignored."""
        other_member = MagicMock(spec=discord.Member)
        other_member.id = 99999  # Different from bot ID
        voice_state = MagicMock(spec=discord.VoiceState)

        await voice_cog.on_voice_state_update(other_member, voice_state, voice_state)

        # Should do nothing - no session interaction

    @pytest.mark.asyncio
    async def test_on_voice_state_update_routes_other_members_to_session(
        self, voice_cog, mock_member
    ):
        """Other members' changes reach the session so it can stop their recording."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session
        other_member = MagicMock(spec=discord.Member)
        other_member.id = 99999
        other_member.guild = mock_member.guild
        before = MagicMock(spec=discord.VoiceState)
        after = MagicMock(spec=discord.VoiceState)

        await voice_cog.on_voice_state_update(other_member, before, after)

        mock_session.handle_member_voice_update.assert_awaited_once_with(
            other_member, before, after
        )
        mock_session.handle_voice_connection_update.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_voice_state_update_ignores_same_channel(
        self, voice_cog, mock_member, mock_voice_state
    ):
        """Test that voice state updates with same channel are ignored."""
        mock_voice_state.channel = MagicMock()

        await voice_cog.on_voice_state_update(
            mock_member, mock_voice_state, mock_voice_state
        )

        # Should do nothing - no session interaction

    @pytest.mark.asyncio
    async def test_on_voice_state_update_no_session(self, voice_cog, mock_member):
        """Test voice state update when no session exists."""
        before = MagicMock(spec=discord.VoiceState)
        before.channel = MagicMock()
        after = MagicMock(spec=discord.VoiceState)
        after.channel = None

        await voice_cog.on_voice_state_update(mock_member, before, after)

        # Should do nothing - no session exists

    @pytest.mark.asyncio
    async def test_on_voice_state_update_with_session_connect(
        self, voice_cog, mock_member
    ):
        """Test voice state update with session - bot connects."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        before = MagicMock(spec=discord.VoiceState)
        before.channel = None
        after = MagicMock(spec=discord.VoiceState)
        after.channel = MagicMock()

        await voice_cog.on_voice_state_update(mock_member, before, after)

        mock_session.handle_voice_connection_update.assert_called_once_with(
            None, after.channel.id
        )

    @pytest.mark.asyncio
    async def test_on_voice_state_update_with_session_disconnect(
        self, voice_cog, mock_member
    ):
        """Test voice state update with session - bot disconnects."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        before = MagicMock(spec=discord.VoiceState)
        before.channel = MagicMock()
        after = MagicMock(spec=discord.VoiceState)
        after.channel = None

        await voice_cog.on_voice_state_update(mock_member, before, after)

        mock_session.handle_voice_connection_update.assert_called_once_with(
            before.channel.id, None
        )

    @staticmethod
    def _payload(guild_id=789, user_id=1, emoji="👂", member=None):
        return MagicMock(
            guild_id=guild_id,
            message_id=55,
            channel_id=66,
            user_id=user_id,
            emoji=emoji,
            member=member,
        )

    def test_legacy_reaction_listeners_removed(self, voice_cog):
        """Only raw listeners exist, so a reaction is never dispatched twice."""
        listeners = {name for name, _ in voice_cog.get_listeners()}
        assert "on_reaction_add" not in listeners
        assert "on_reaction_remove" not in listeners
        assert {
            "on_raw_reaction_add",
            "on_raw_reaction_remove",
            "on_raw_reaction_clear",
            "on_raw_reaction_clear_emoji",
            "on_raw_message_delete",
            "on_raw_bulk_message_delete",
            "on_guild_remove",
        } <= listeners

    @pytest.mark.asyncio
    async def test_on_raw_reaction_no_guild_or_session(self, voice_cog):
        await voice_cog.on_raw_reaction_add(self._payload(guild_id=None))
        await voice_cog.on_raw_reaction_remove(self._payload(guild_id=999))

    @pytest.mark.asyncio
    async def test_on_raw_reaction_add_and_remove_route_payload(self, voice_cog):
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session
        payload = self._payload()

        await voice_cog.on_raw_reaction_add(payload)
        await voice_cog.on_raw_reaction_remove(payload)

        assert mock_session.interaction_handler.handle_raw_reaction.await_args_list == [
            ((payload, True),),
            ((payload, False),),
        ]

    @pytest.mark.asyncio
    async def test_on_raw_reaction_state_transition_error_ends_session(self, voice_cog):
        mock_session = session_mock()
        mock_session.interaction_handler.handle_raw_reaction.side_effect = (
            StateTransitionError("Test error")
        )
        probe.cog_sessions(voice_cog)[789] = mock_session

        await voice_cog.on_raw_reaction_remove(self._payload())

        mock_session.cleanup.assert_called_once()
        assert 789 not in probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    async def test_raw_clear_events_route_payload(self, voice_cog):
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session
        payload = self._payload()

        await voice_cog.on_raw_reaction_clear(payload)
        await voice_cog.on_raw_reaction_clear_emoji(payload)

        mock_session.interaction_handler.handle_raw_reaction_clear.assert_awaited_once_with(
            payload
        )
        mock_session.interaction_handler.handle_raw_reaction_clear_emoji.assert_awaited_once_with(
            payload
        )

    @pytest.mark.asyncio
    async def test_status_message_delete_ends_session(self, voice_cog):
        mock_session = session_mock()
        mock_session.is_closed = False
        mock_session.interaction_handler.handle_raw_message_delete.return_value = True
        probe.cog_sessions(voice_cog)[789] = mock_session
        channel = AsyncMock(spec=discord.TextChannel)
        voice_cog.bot.get_channel = MagicMock(return_value=channel)

        await voice_cog.on_raw_message_delete(self._payload())

        mock_session.interaction_handler.handle_raw_message_delete.assert_awaited_once_with(
            789, {55}
        )
        mock_session.cleanup.assert_awaited_once()
        assert 789 not in probe.cog_sessions(voice_cog)
        channel.send.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_unrelated_or_closing_message_delete_is_ignored(self, voice_cog):
        mock_session = session_mock()
        mock_session.is_closed = False
        mock_session.interaction_handler.handle_raw_message_delete.return_value = False
        probe.cog_sessions(voice_cog)[789] = mock_session
        bulk = MagicMock(guild_id=789, channel_id=66, message_ids={1, 2})

        await voice_cog.on_raw_bulk_message_delete(bulk)
        mock_session.interaction_handler.handle_raw_message_delete.assert_awaited_once_with(
            789, {1, 2}
        )

        mock_session.is_closed = True
        await voice_cog.on_raw_message_delete(self._payload())
        assert (
            mock_session.interaction_handler.handle_raw_message_delete.await_count == 1
        )
        mock_session.cleanup.assert_not_called()
        assert 789 in probe.cog_sessions(voice_cog)


class TestVoiceCogConcurrency:
    """Test concurrency and threading safety."""

    @pytest.fixture
    def mock_bot(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 12345
        return bot

    @pytest.fixture
    def provider_specs(self):
        return specs(spec("openai-live", factory=MagicMock()))

    @pytest.fixture
    def voice_cog(self, mock_bot, provider_specs):
        return VoiceCog(mock_bot, provider_specs)

    @pytest.fixture
    def mock_ctx(self):
        ctx = AsyncMock(spec=commands.Context)
        ctx.guild = MagicMock(spec=discord.Guild)
        ctx.guild.id = 789
        return ctx

    @pytest.mark.asyncio
    async def test_concurrent_connect_commands(self, voice_cog, mock_ctx):
        """A second /connect does not wait behind the first; it is refused."""
        entered = asyncio.Event()
        release = asyncio.Event()
        init_calls = 0

        async def _gated_init(self, ctx):
            nonlocal init_calls
            init_calls += 1
            entered.set()
            await release.wait()
            return True

        with patch.object(GuildSession, "initialize_session", _gated_init):
            task1 = asyncio.create_task(voice_cog._handle_connect_command(mock_ctx))
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            task2 = asyncio.create_task(voice_cog._handle_connect_command(mock_ctx))
            await asyncio.sleep(0)
            release.set()
            await asyncio.gather(task1, task2)

        assert init_calls == 1
        assert list(probe.cog_sessions(voice_cog).keys()) == [789]
        mock_ctx.send.assert_awaited_once()
        assert "Still connecting" in mock_ctx.send.await_args.args[0]

    @pytest.mark.asyncio
    async def test_concurrent_disconnect_commands(self, voice_cog, mock_ctx):
        """Test that concurrent disconnect commands are properly serialized."""
        mock_session = session_mock()
        probe.cog_sessions(voice_cog)[789] = mock_session

        # Start two concurrent disconnect tasks
        task1 = asyncio.create_task(
            voice_cog.disconnect_command.callback(voice_cog, mock_ctx)
        )
        task2 = asyncio.create_task(
            voice_cog.disconnect_command.callback(voice_cog, mock_ctx)
        )

        # Wait for both to complete
        await asyncio.gather(task1, task2)

        # Only one cleanup should occur; the second caller gets the exact "not in session" notice.
        assert mock_session.cleanup.call_count == 1
        sent = [call.args[0] for call in mock_ctx.send.await_args_list]
        assert sorted(sent) == ["No active session.", "Session ended."]
        del task1, task2
        gc.collect()
        assert len(voice_cog._session_locks) == 0  # session ended: lock pruned


class TestVoiceCogAutoLeave:
    """The bot leaves a voice channel that has had no humans for a while."""

    BOT_ID = 12345
    GUILD_ID = 789

    @pytest.fixture
    def voice_cog(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = self.BOT_ID
        return VoiceCog(bot, specs(spec("openai-live", factory=MagicMock())))

    @pytest.fixture
    def guild(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = self.GUILD_ID
        guild.me = MagicMock(id=self.BOT_ID)
        guild.voice_client = MagicMock()
        guild.voice_client.channel = MagicMock()
        self.members = {}
        guild.get_member = lambda uid: self.members.get(uid)
        return guild

    def _set_channel(self, guild, humans=0, bots=0):
        states = {self.BOT_ID: MagicMock()}
        self.members.clear()
        for i in range(humans):
            uid = 1000 + i
            states[uid] = MagicMock()
            self.members[uid] = MagicMock(bot=False)
        for i in range(bots):
            uid = 2000 + i
            states[uid] = MagicMock()
            self.members[uid] = MagicMock(bot=True)
        guild.voice_client.channel.voice_states = states

    def test_bot_is_alone_ignores_other_bots(self, guild):
        self._set_channel(guild, humans=0, bots=2)
        assert VoiceCog._bot_is_alone(guild) is True

    def test_bot_is_not_alone_with_a_human(self, guild):
        self._set_channel(guild, humans=1, bots=1)
        assert VoiceCog._bot_is_alone(guild) is False

    def test_uncached_member_counts_as_human(self, guild):
        self._set_channel(guild)
        guild.voice_client.channel.voice_states[3000] = MagicMock()
        assert VoiceCog._bot_is_alone(guild) is False

    @pytest.mark.asyncio
    async def test_leaves_after_timeout_when_alone(self, voice_cog, guild):
        session = session_mock()
        probe.cog_sessions(voice_cog)[self.GUILD_ID] = session
        self._set_channel(guild, humans=0)

        with patch.object(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.01):
            voice_cog._update_empty_channel_timer(guild)
            await asyncio.sleep(0.05)

        session.send_notice.assert_not_awaited()
        session.cleanup.assert_awaited_once()
        assert self.GUILD_ID not in probe.cog_sessions(voice_cog)
        assert self.GUILD_ID not in voice_cog._empty_channel_timers

    @pytest.mark.asyncio
    async def test_someone_rejoining_cancels_leave(self, voice_cog, guild):
        session = session_mock()
        probe.cog_sessions(voice_cog)[self.GUILD_ID] = session
        self._set_channel(guild, humans=0)

        with patch.object(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.05):
            voice_cog._update_empty_channel_timer(guild)
            self._set_channel(guild, humans=1)
            voice_cog._update_empty_channel_timer(guild)
            await asyncio.sleep(0.1)

        session.cleanup.assert_not_called()
        assert probe.cog_sessions(voice_cog)[self.GUILD_ID] is session
        assert self.GUILD_ID not in voice_cog._empty_channel_timers

    @pytest.mark.asyncio
    async def test_member_leaving_starts_countdown(self, voice_cog, guild):
        session = session_mock()
        probe.cog_sessions(voice_cog)[self.GUILD_ID] = session
        self._set_channel(guild, humans=0)
        member = MagicMock(spec=discord.Member)
        member.id = 1000
        member.guild = guild

        with patch.object(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 60):
            await voice_cog.on_voice_state_update(member, MagicMock(), MagicMock())

        assert self.GUILD_ID in voice_cog._empty_channel_timers
        voice_cog._cancel_empty_channel_timer(self.GUILD_ID)

    @pytest.mark.asyncio
    async def test_cleanup_survives_member_join(self, voice_cog, guild):
        session = session_mock()
        probe.cog_sessions(voice_cog)[guild.id] = session
        self._set_channel(guild)
        started, release = asyncio.Event(), asyncio.Event()

        async def cleanup():
            started.set()
            await release.wait()

        session.cleanup.side_effect = cleanup
        with patch.object(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0):
            timer = probe.start_empty_channel_timer(voice_cog, guild)
            await asyncio.wait_for(started.wait(), 1)
            self._set_channel(guild, humans=1)
            voice_cog._update_empty_channel_timer(guild)
            release.set()
            await asyncio.wait_for(timer, 1)
        assert not probe.cog_sessions(voice_cog)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reconnect", [False, True])
    async def test_voice_kick_grace(self, voice_cog, guild, reconnect):
        session = session_mock()
        probe.cog_sessions(voice_cog)[guild.id] = session
        self._set_channel(guild, humans=1)
        bot = MagicMock(id=self.BOT_ID, guild=guild)
        connected = MagicMock(channel=guild.voice_client.channel)
        gone = MagicMock(channel=None)
        with patch.object(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0.05):
            await voice_cog.on_voice_state_update(bot, connected, gone)
            timer = probe.cog_disconnect_timers(voice_cog)[guild.id]
            if reconnect:
                await voice_cog.on_voice_state_update(bot, gone, connected)
                session.voice_ok = True
            await asyncio.gather(timer, return_exceptions=True)
        assert (guild.id in probe.cog_sessions(voice_cog)) == reconnect
        assert session.cleanup.await_count == int(not reconnect)
        await voice_cog.on_guild_remove(guild)
        session.cleanup.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_command_errors_use_prefix(self, voice_cog):
        ctx = AsyncMock()
        ctx.command = MagicMock(qualified_name="set", signature="<provider_name>")
        with patch.object(Config, "COMMAND_PREFIX", "!"):
            await voice_cog.cog_command_error(
                ctx, commands.MissingRequiredArgument(MagicMock())
            )
            assert "!set" in ctx.send.await_args.args[0]
            await voice_cog.cog_command_error(ctx, commands.NoPrivateMessage())
            assert "server" in ctx.send.await_args.args[0]
