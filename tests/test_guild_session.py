"""
Tests for GuildSession - The main session orchestrator.

These tests verify that GuildSession correctly manages per-guild state,
coordinates between components, handles user interactions, and provides
proper cleanup and error handling.
"""

import asyncio
from types import SimpleNamespace
from src.audio.sinks import ManualControlSink
from unittest.mock import AsyncMock, MagicMock, patch, call
import pytest
import pytest_asyncio
import discord
from discord.ext import commands

from src.audio.playback import AudioPlaybackManager
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.guild_session import GuildSession
from src.bot.session.interaction_handler import InteractionHandler
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState
from src.config.config import Config
from src.bot.state import BotStateEnum, RecordingMethod


class TestGuildSessionInitialization:
    """Test GuildSession initialization and basic functionality."""

    @pytest.fixture
    def mock_guild(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        guild.name = "Test Guild"
        return guild

    @pytest.fixture
    def mock_bot(self):
        bot = AsyncMock(spec=commands.Bot)
        bot.user = MagicMock()
        bot.user.id = 456
        return bot

    @pytest.fixture
    def ai_service_factories(self):
        return {
            "openai": ("OpenAIServiceManager", {"api_key": "test_key"}),
            "gemini": ("GeminiServiceManager", {"api_key": "test_key"}),
        }

    @patch("src.bot.session.guild_session.SessionUIManager")
    @patch("src.bot.session.guild_session.AudioPlaybackManager")
    @patch("src.bot.session.guild_session.VoiceConnectionManager")
    @patch("src.bot.session.guild_session.AIServiceCoordinator")
    @patch("src.bot.session.guild_session.InteractionHandler")
    @patch("src.bot.session.guild_session.UnifiedAudioProcessor")
    @patch("src.bot.session.guild_session.BotState")
    def test_initialization(
        self,
        mock_bot_state,
        mock_audio_processor,
        mock_interaction_handler,
        mock_ai_coordinator,
        mock_voice_connection,
        mock_audio_playback,
        mock_ui_manager,
        mock_guild,
        mock_bot,
        ai_service_factories,
    ):
        """Test that GuildSession initializes all components correctly."""
        session = GuildSession(mock_guild, mock_bot, ai_service_factories)

        assert session.guild == mock_guild
        assert session.bot == mock_bot
        assert session._audio_sink is None
        assert isinstance(session._background_tasks, set)
        assert len(session._background_tasks) == 0

    @patch("src.bot.session.guild_session.SessionUIManager")
    @patch("src.bot.session.guild_session.AudioPlaybackManager")
    @patch("src.bot.session.guild_session.VoiceConnectionManager")
    @patch("src.bot.session.guild_session.AIServiceCoordinator")
    @patch("src.bot.session.guild_session.InteractionHandler")
    @patch("src.bot.session.guild_session.UnifiedAudioProcessor")
    @patch("src.bot.session.guild_session.BotState")
    def test_component_initialization_order(
        self,
        mock_bot_state,
        mock_audio_processor,
        mock_interaction_handler,
        mock_ai_coordinator,
        mock_voice_connection,
        mock_audio_playback,
        mock_ui_manager,
        mock_guild,
        mock_bot,
        ai_service_factories,
    ):
        """Test that components are initialized in the correct order."""
        session = GuildSession(mock_guild, mock_bot, ai_service_factories)

        # Verify InteractionHandler was initialized last with fully initialized GuildSession
        mock_interaction_handler.assert_called_once()
        call_args = mock_interaction_handler.call_args
        assert call_args[1]["guild_session"] == session


class TestGuildSessionLifecycle:
    """Test session lifecycle methods."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        """Create a GuildSession with mocked dependencies."""
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)

            # Set up commonly used mocks
            session.ui_manager = AsyncMock(spec=SessionUIManager)
            session.interaction_handler = AsyncMock(spec=InteractionHandler)
            session.ai_coordinator = AsyncMock(spec=AIServiceCoordinator)
            session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
            session.audio_playback_manager = AsyncMock(spec=AudioPlaybackManager)
            session.bot_state = AsyncMock(spec=BotState)

            return session

    @pytest.mark.asyncio
    async def test_start_background_tasks(self, guild_session_with_mocks):
        """Test that background tasks are started correctly."""
        session = guild_session_with_mocks

        await session.start_background_tasks()

        session.ui_manager.start.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_success(self, guild_session_with_mocks):
        """Test successful cleanup of all resources."""
        session = guild_session_with_mocks

        # Add some background tasks (create proper async task mocks)
        async def mock_coroutine():
            pass

        mock_task1 = asyncio.create_task(mock_coroutine())
        mock_task2 = asyncio.create_task(mock_coroutine())
        session._background_tasks.add(mock_task1)
        session._background_tasks.add(mock_task2)

        # Add an audio sink
        mock_audio_sink = MagicMock()
        session._audio_sink = mock_audio_sink

        session.voice_connection.is_connected.return_value = True

        await session.cleanup()

        # Verify cleanup sequence (tasks are cancelled but we can't easily mock the cancel calls)
        session.ui_manager.cleanup.assert_called_once()
        session.interaction_handler.cleanup.assert_called_once()
        mock_audio_sink.cleanup.assert_called_once()
        session.ai_coordinator.shutdown.assert_called_once()
        session.voice_connection.disconnect.assert_called_once()
        session.bot_state.reset_to_idle.assert_called_once()

        # Audio sink should be cleared
        assert session._audio_sink is None

    @pytest.mark.asyncio
    async def test_cleanup_handles_ai_coordinator_exception(
        self, guild_session_with_mocks
    ):
        """Test cleanup handles AI coordinator shutdown exceptions."""
        session = guild_session_with_mocks

        session.ai_coordinator.shutdown.side_effect = Exception("AI shutdown failed")
        session.voice_connection.is_connected.return_value = False

        # Should not raise exception
        await session.cleanup()

        session.audio_playback_manager.stop.assert_awaited_once()
        session.bot_state.reset_to_idle.assert_called_once()

    @pytest.mark.asyncio
    async def test_cleanup_handles_voice_disconnect_exception(
        self, guild_session_with_mocks
    ):
        """Test cleanup handles voice disconnect exceptions."""
        session = guild_session_with_mocks

        session.voice_connection.is_connected.return_value = True
        session.voice_connection.disconnect.side_effect = Exception("Disconnect failed")

        # Should not raise exception
        await session.cleanup()

        session.audio_playback_manager.stop.assert_awaited_once()
        session.bot_state.reset_to_idle.assert_called_once()


class TestGuildSessionEventHandlers:
    """Test event handling methods."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.interaction_handler = AsyncMock(spec=InteractionHandler)
            session.ai_coordinator = AsyncMock(spec=AIServiceCoordinator)
            session.bot_state = AsyncMock(spec=BotState)
            return session

    @pytest.mark.asyncio
    async def test_handle_voice_connection_update_connected_ai_connected(
        self, guild_session_with_mocks
    ):
        """Test voice connection update when both voice and AI are connected."""
        session = guild_session_with_mocks
        session.ai_coordinator.is_connected.return_value = True

        await session.handle_voice_connection_update(None, 7)

        session.bot_state.recover_to_standby.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_voice_connection_update_connected_ai_disconnected(
        self, guild_session_with_mocks
    ):
        """Test voice connection update when voice connected but AI disconnected."""
        session = guild_session_with_mocks
        # Fix: Make is_connected a sync method that returns False
        session.ai_coordinator.is_healthy = MagicMock(return_value=False)

        await session.handle_voice_connection_update(None, 7)

        # Should not call recover_to_standby when AI is not connected
        session.bot_state.recover_to_standby.assert_not_called()
        session.bot_state.enter_connection_error_state.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handle_voice_connection_update_disconnected(
        self, guild_session_with_mocks
    ):
        """Test voice connection update when voice disconnected."""
        session = guild_session_with_mocks

        await session.handle_voice_connection_update(7, None)

        session.bot_state.enter_connection_error_state.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_ai_connect(self, guild_session_with_mocks):
        """Test AI connect callback."""
        session = guild_session_with_mocks
        session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
        session.voice_connection.is_connected.return_value = True

        await session._on_ai_connect()

        session.bot_state.recover_to_standby.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_ai_connect_no_voice(self, guild_session_with_mocks):
        """Test AI connect callback when voice not connected."""
        session = guild_session_with_mocks
        session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
        # Fix: Make is_connected a sync method that returns False
        session.voice_connection.is_connected = MagicMock(return_value=False)

        await session._on_ai_connect()

        session.bot_state.recover_to_standby.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_ai_disconnect(self, guild_session_with_mocks):
        """Test AI disconnect callback."""
        session = guild_session_with_mocks

        await session._on_ai_disconnect()

        session.bot_state.enter_connection_error_state.assert_called_once()


class TestGuildSessionUserInteractions:
    """Test user interaction handling methods."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            session.ui_manager = AsyncMock(spec=SessionUIManager)
            return session

    @pytest.mark.asyncio
    async def test_handle_consent_reaction_added(self, guild_session_with_mocks):
        """Test handling consent reaction when added."""
        session = guild_session_with_mocks
        user = MagicMock(spec=discord.User)
        user.id = 789

        # Mock audio sink
        mock_audio_sink = MagicMock()
        session._audio_sink = mock_audio_sink

        await session.handle_consent_reaction(user.id, added=True)

        session.bot_state.grant_consent.assert_called_once_with(user.id)
        session.ui_manager.schedule_update.assert_called_once()

    @pytest.mark.asyncio
    async def test_handle_consent_reaction_removed(self, guild_session_with_mocks):
        """Test handling consent reaction when removed."""
        session = guild_session_with_mocks
        user = MagicMock(spec=discord.User)
        user.id = 789

        # Mock audio sink
        mock_audio_sink = MagicMock()
        session._audio_sink = mock_audio_sink

        await session.handle_consent_reaction(user.id, added=False)

        session.bot_state.revoke_consent_sync.assert_called_once_with(user.id)
        mock_audio_sink.remove_user.assert_called_once_with(user.id)
        session.ui_manager.schedule_update.assert_called_once()


class TestGuildSessionPushToTalkInteractions:
    """Test push-to-talk interaction handling."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
            ManualControlSink=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
            session.ai_coordinator = AsyncMock(spec=AIServiceCoordinator)
            return session

    @pytest.mark.asyncio
    async def test_handle_pushtotalk_reaction_stop_recording(
        self, guild_session_with_mocks
    ):
        """Test push-to-talk reaction to stop recording."""
        session = guild_session_with_mocks
        user = MagicMock(spec=discord.User)

        # Set up conditions for stopping recording
        session.bot_state.current_state = BotStateEnum.RECORDING
        session.bot_state.recording_method = RecordingMethod.PushToTalk
        session.bot_state.authority_user_id = user.id

        # Mock audio sink
        mock_audio_sink = MagicMock()
        mock_audio_sink.stop_and_get_audio.return_value = b"audio_data"
        session._audio_sink = mock_audio_sink

        # Mock handle finished recording
        session._handle_finished_recording = MagicMock()

        await session.handle_pushtotalk_reaction(user.id, added=False)

        mock_audio_sink.stop_and_get_audio.assert_called_once()
        assert session._handle_finished_recording.call_args.args[0] == b"audio_data"
        session.bot_state.stop_recording.assert_called_once()

    @pytest.mark.asyncio
    async def test_interrupt_ongoing_playback(self, guild_session_with_mocks):
        """Interruption suppresses synchronously; the network cancel runs off-lock."""
        session = guild_session_with_mocks
        manager = session.ai_coordinator.active_ai_service_manager
        gate = asyncio.Event()
        control = asyncio.create_task(gate.wait())
        session.ai_coordinator.cancel_for_manager = MagicMock(return_value=control)

        assert session._interrupt_ongoing_playback() is None

        session.ai_coordinator.cancel_for_manager.assert_called_once_with(manager)
        session.voice_connection.stop_playback.assert_called_once()
        session.ai_coordinator.cancel_ongoing_response.assert_not_called()
        assert control in session._control_tasks and not control.done()
        gate.set()
        await control
        assert control not in session._control_tasks

    @pytest.mark.asyncio
    async def test_interrupt_ongoing_playback_without_response(
        self, guild_session_with_mocks
    ):
        session = guild_session_with_mocks
        session.ai_coordinator.cancel_for_manager = MagicMock(return_value=None)

        session._interrupt_ongoing_playback()

        session.voice_connection.stop_playback.assert_called_once()
        assert not session._control_tasks


class TestGuildSessionWakeWordInteractions:
    """Test wake word detection interaction handling."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
            ManualControlSink=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            session.audio_playback_manager = AsyncMock(spec=AudioPlaybackManager)
            return session

    @pytest.mark.asyncio
    async def test_on_wake_word_detected_wrong_state(self, guild_session_with_mocks):
        """Test wake word detection in wrong state."""
        session = guild_session_with_mocks
        user = MagicMock(spec=discord.User)

        # Wrong state - already recording
        session.bot_state.current_state = BotStateEnum.RECORDING

        await session.on_wake_word_detected(user, 1)

        # Should not start recording
        session.bot_state.start_recording.assert_not_called()

    @pytest.mark.asyncio
    async def test_on_vad_speech_end_valid_conditions(self, guild_session_with_mocks):
        """Test VAD speech end with valid conditions."""
        session = guild_session_with_mocks
        audio_data = b"test_audio_data"

        session._audio_sink = MagicMock()
        session._audio_sink.stop_and_get_audio.return_value = audio_data
        session.bot_state.current_session_id = 1
        # Set up valid conditions
        session.bot_state.current_state = BotStateEnum.RECORDING
        session.bot_state.recording_method = RecordingMethod.WakeWord

        # Mock handle finished recording
        session._handle_finished_recording = MagicMock()

        await session.on_vad_speech_end(1)

        assert session._handle_finished_recording.call_args.args[0] == audio_data
        session.bot_state.stop_recording.assert_called_once()

    @pytest.mark.asyncio
    async def test_on_vad_speech_end_wrong_state(self, guild_session_with_mocks):
        """Test VAD speech end in wrong state."""
        session = guild_session_with_mocks

        # Wrong state
        session.bot_state.current_state = BotStateEnum.STANDBY
        session.bot_state.recording_method = RecordingMethod.WakeWord

        session._handle_finished_recording = MagicMock()

        await session.on_vad_speech_end(1)

        # Should not handle recording
        session._handle_finished_recording.assert_not_called()


class TestGuildSessionSessionManagement:
    """Test session management operations."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            session.ai_coordinator = AsyncMock(spec=AIServiceCoordinator)
            session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
            session.ui_manager = AsyncMock(spec=SessionUIManager)
            return session

    @pytest.mark.asyncio
    async def test_set_provider_success(self, guild_session_with_mocks):
        """Test successful AI provider change."""
        session = guild_session_with_mocks

        mock_ctx = AsyncMock(spec=commands.Context)
        session.ai_coordinator.prepare_candidate_provider.return_value = MagicMock()
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.ai_coordinator.ai_service_factories = {
            "openai": ("test", {}),
            "gemini": ("test", {}),
        }

        await session.set_provider(mock_ctx, "openai")

        session.ai_coordinator.promote_candidate_provider.assert_awaited_once()
        mock_ctx.send.assert_called_once_with("AI provider switched to 'OPENAI'.")

    @pytest.mark.asyncio
    async def test_set_provider_invalid(self, guild_session_with_mocks):
        """Test AI provider change with invalid provider."""
        session = guild_session_with_mocks

        mock_ctx = AsyncMock(spec=commands.Context)
        session.ai_coordinator.ai_service_factories = {
            "openai": ("test", {}),
            "gemini": ("test", {}),
        }

        await session.set_provider(mock_ctx, "invalid_provider")

        mock_ctx.send.assert_called_once_with(
            "Invalid provider name 'invalid_provider'. Valid options are: openai, gemini."
        )


class TestGuildSessionConcurrency:
    """Test concurrency and action lock behavior."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            session.ui_manager = AsyncMock(spec=SessionUIManager)
            return session

    @pytest.mark.asyncio
    async def test_concurrent_consent_reactions(self, guild_session_with_mocks):
        """Test that concurrent consent reactions are properly serialized."""
        session = guild_session_with_mocks

        user1 = MagicMock(spec=discord.User)
        user1.id = 111
        user2 = MagicMock(spec=discord.User)
        user2.id = 222

        # Start both tasks concurrently
        task1 = asyncio.create_task(session.handle_consent_reaction(user1.id, True))
        task2 = asyncio.create_task(session.handle_consent_reaction(user2.id, True))

        # Wait for both to complete
        await asyncio.gather(task1, task2)

        # Both should have been processed
        assert session.bot_state.grant_consent.call_count == 2
        session.bot_state.grant_consent.assert_has_calls(
            [call(111), call(222)], any_order=True
        )

    @pytest.mark.asyncio
    async def test_concurrent_pushtotalk_reactions(self, guild_session_with_mocks):
        """Test that concurrent push-to-talk reactions are properly serialized."""
        session = guild_session_with_mocks

        user = MagicMock(spec=discord.User)
        session.bot_state.current_state = BotStateEnum.STANDBY
        session.voice_connection.current_channel.return_value.voice_states = {user.id: None}

        # Mock interrupt method
        session._interrupt_ongoing_playback = MagicMock()

        # Start concurrent push-to-talk events
        task1 = asyncio.create_task(session.handle_pushtotalk_reaction(user.id, True))
        task2 = asyncio.create_task(session.handle_pushtotalk_reaction(user.id, True))

        # Wait for both to complete
        await asyncio.gather(task1, task2)

        # Should be properly serialized - exact behavior depends on timing
        # but both tasks should complete without race conditions
        assert session._interrupt_ongoing_playback.call_count >= 1


class TestGuildSessionErrorHandling:
    """Test error handling and edge cases."""

    @pytest.fixture
    def guild_session_with_mocks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        ai_service_factories = {"openai": ("OpenAIServiceManager", {"api_key": "test"})}

        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
            BotState=MagicMock(),
        ):
            session = GuildSession(guild, bot, ai_service_factories)
            session.bot_state = AsyncMock(spec=BotState)
            return session

    @pytest.mark.asyncio
    async def test_handle_finished_recording_creates_background_task(
        self, guild_session_with_mocks
    ):
        """Test that _handle_finished_recording creates a background task."""
        session = guild_session_with_mocks

        audio_data = b"test_audio"

        session._handle_finished_recording(audio_data)

        # Should have created a background task
        assert len(session._background_tasks) == 1

    @pytest.mark.asyncio
    async def test_stale_submission_ignores_mismatched_session_id(self, guild_session_with_mocks):
        session = guild_session_with_mocks
        session.bot_state.current_session_id = 123
        stale = session._freeze_submission()
        session.bot_state.current_session_id = 456
        await session._process_manual_audio_task(b"stale", stale)
        session.bot_state.enter_connection_error_state.assert_not_called()


class TestGuildSessionRecordingLimits:
    """Recordings must not get stuck in RECORDING."""

    @pytest.fixture
    def session(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(),
            AIServiceCoordinator=MagicMock(),
            InteractionHandler=MagicMock(),
            UnifiedAudioProcessor=MagicMock(),
        ):
            session = GuildSession(guild, bot, {"openai": ("Manager", {})})
        session.voice_connection = AsyncMock(spec=VoiceConnectionManager)
        session.ai_coordinator = AsyncMock(spec=AIServiceCoordinator)
        session._audio_sink = MagicMock()
        session._audio_sink.stop_and_get_audio.return_value = b"captured"
        session._handle_finished_recording = MagicMock()
        return session

    @pytest.fixture
    def user(self):
        user = MagicMock(spec=discord.Member)
        user.id = 42
        return user

    async def _start_ptt(self, session, user):
        session.voice_connection.current_channel.return_value.voice_states = {user.id: None}
        await session.bot_state.set_state(BotStateEnum.STANDBY)
        await session.handle_pushtotalk_reaction(user.id, added=True, member=user)
        assert session.bot_state.current_state == BotStateEnum.RECORDING

    @pytest.mark.asyncio
    async def test_recording_is_sent_when_time_limit_is_reached(self, session, user):
        with patch.object(Config, "MAX_RECORDING_SECONDS", 0.01):
            await self._start_ptt(session, user)
            await asyncio.sleep(0.05)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        session._handle_finished_recording.assert_called_once()
        assert session._handle_finished_recording.call_args.args[0] == b"captured"

    @pytest.mark.asyncio
    async def test_time_limit_does_not_touch_a_finished_recording(self, session, user):
        with patch.object(Config, "MAX_RECORDING_SECONDS", 0.05):
            await self._start_ptt(session, user)
            await session.handle_pushtotalk_reaction(user.id, added=False)
            await asyncio.sleep(0.1)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        # Only the manual release sent audio; the timer was cancelled.
        session._handle_finished_recording.assert_called_once()
        assert session._recording_timer is None

    @pytest.mark.asyncio
    async def test_recording_is_discarded_when_speaker_leaves_channel(
        self, session, user
    ):
        channel = MagicMock()
        session.voice_connection.current_channel = MagicMock(return_value=channel)
        await self._start_ptt(session, user)

        before = MagicMock(channel=channel)
        after = MagicMock(channel=None)
        await session.handle_member_voice_update(user, before, after)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        session._audio_sink.abort_recording.assert_called_once_with(1)
        session._handle_finished_recording.assert_not_called()

    @pytest.mark.asyncio
    async def test_other_member_leaving_does_not_stop_recording(self, session, user):
        channel = MagicMock()
        session.voice_connection.current_channel = MagicMock(return_value=channel)
        await self._start_ptt(session, user)

        other = MagicMock(spec=discord.Member)
        other.id = 7
        await session.handle_member_voice_update(
            other, MagicMock(channel=channel), MagicMock(channel=None)
        )

        assert session.bot_state.current_state == BotStateEnum.RECORDING


@pytest_asyncio.fixture
async def live_session(monkeypatch):
    # These tests use tiny marker payloads; the 100 ms guard has its own tests.
    monkeypatch.setattr(Config, "MIN_OPENAI_TURN_DURATION_MS", 0, raising=False)
    guild = SimpleNamespace(id=55, voice_client=None)
    session = GuildSession(guild, MagicMock(), {})
    session.voice_connection = MagicMock(spec=VoiceConnectionManager)
    session.voice_connection.current_channel.return_value = SimpleNamespace(id=7, voice_states={1: None, 2: None})
    session.audio_playback_manager = MagicMock(spec=AudioPlaybackManager)
    session.ai_coordinator = MagicMock(spec=AIServiceCoordinator)
    session.ai_coordinator.active_ai_service_manager = MagicMock()
    session.ai_coordinator.get_processing_audio_format.return_value = (24000, 1)
    session._audio_processor.convert = AsyncMock(side_effect=lambda **kw: kw["audio_data"])
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    session._audio_sink = ManualControlSink(session.bot_state, set(), session.on_wake_word_detected, session.on_vad_speech_end)
    yield session
    await session.cleanup()


async def start_wake(session, uid=1):
    token = await session.bot_state.grant_consent(uid)
    user = SimpleNamespace(id=uid, name=str(uid))
    await session.on_wake_word_detected(user, token)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    return user


@pytest.mark.parametrize("reason", ["ai", "voice"])
@pytest.mark.asyncio
async def test_interrupted_recording_isolated(live_session, reason):
    session = live_session
    sink = session._audio_sink
    a = await start_wake(session)
    sink.write(a, SimpleNamespace(pcm=b"A"))
    if reason == "ai":
        await session._on_ai_disconnect()
        await session._on_ai_connect()
    elif reason == "voice":
        await session.handle_voice_connection_update(7, None)
        await session.handle_voice_connection_update(None, 7)
    assert session._recording_timer is None and sink._vad_monitor_task is None
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    b = await start_wake(session, 2)
    await session.on_vad_speech_end(1)
    sink.write(b, SimpleNamespace(pcm=b"B"))
    await session.on_vad_speech_end(2)
    await asyncio.gather(*tuple(session._background_tasks), return_exceptions=True)
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"B"


@pytest.mark.asyncio
async def test_vad_empty_and_off_channel_users(live_session):
    session = live_session
    await session.handle_pushtotalk_reaction(3, True)
    await session.on_wake_word_detected(SimpleNamespace(id=3), await session.bot_state.grant_consent(3))
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await start_wake(session)
    await session.on_vad_speech_end(1)
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session._recording_timer is None
    session.ai_coordinator.send_audio_turn.assert_not_called()


@pytest.mark.asyncio
async def test_force_disconnect_stale_voice_client():
    client = MagicMock()
    client.is_connected.return_value = False
    client.disconnect = AsyncMock()
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=client), AsyncMock())
    manager._owned_client = client
    assert await manager.disconnect()
    client.disconnect.assert_awaited_once_with(force=True)


@pytest.mark.asyncio
async def test_disconnect_never_touches_a_client_this_session_does_not_own():
    """X04: a superseded session's teardown must not disconnect its successor."""
    ours, theirs = MagicMock(), MagicMock()
    ours.disconnect = AsyncMock()
    theirs.disconnect = AsyncMock()
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=theirs), AsyncMock())
    assert await manager.disconnect()
    manager._owned_client = ours
    assert await manager.disconnect()
    ours.disconnect.assert_not_awaited()
    theirs.disconnect.assert_not_awaited()
    assert manager._get_voice_client() is None


@pytest.mark.parametrize("failure", ["left", "listen", "exception"])
@pytest.mark.asyncio
async def test_failed_initialization_rolls_back(failure):
    from src.bot.cogs.voice_cog import VoiceCog
    ctx = MagicMock()
    ctx.guild.id = 5
    ctx.send = AsyncMock()
    cog = VoiceCog(MagicMock(), {})
    session = GuildSession(ctx.guild, cog.bot, {})
    session.ui_manager = MagicMock(spec=SessionUIManager)
    session.voice_connection = MagicMock(spec=VoiceConnectionManager)
    session.ai_coordinator = MagicMock(spec=AIServiceCoordinator)
    session.audio_playback_manager = MagicMock(spec=AudioPlaybackManager)
    async def connect(*args, **kwargs):
        if failure == "left":
            ctx.author.voice = None
        return True
    session.ai_coordinator.ensure_connected.side_effect = connect
    session.voice_connection.start_listening.return_value = False
    if failure == "exception":
        session.voice_connection.start_listening.side_effect = RuntimeError("listen")
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        await cog._handle_connect_command(ctx)
    assert not cog._sessions and session._closed
    session.ai_coordinator.shutdown.assert_awaited_once()
    session.voice_connection.disconnect.assert_awaited_once()
    if failure == "left":
        session.voice_connection.connect_to_channel.assert_not_called()


# --- P0-3: per-grant consent revocation through upload ---

from src.ai_services.interface import TurnSendResult  # noqa: E402


async def drain_turns(session):
    tasks = [task for _, task in session._turn_tasks.values()]
    await asyncio.gather(*tasks, return_exceptions=True)


async def finish_wake(session, user, pcm):
    session._audio_sink.write(user, SimpleNamespace(pcm=pcm))
    await session.on_vad_speech_end(session.bot_state.current_session_id)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


def gate_conversion(session):
    started, release = asyncio.Event(), asyncio.Event()

    async def convert(**kwargs):
        started.set()
        await release.wait()
        return kwargs["audio_data"]

    session._audio_processor.convert = AsyncMock(side_effect=convert)
    return started, release


def gate_upload(session, result=TurnSendResult.SENT):
    started, release = asyncio.Event(), asyncio.Event()
    seen = {}

    async def send(pcm, expected_format=None, *, should_abort=None, manager=None, owner_key=None):
        seen["pcm"] = pcm
        started.set()
        await release.wait()
        seen["aborted"] = should_abort()
        return TurnSendResult.ABORTED if seen["aborted"] else result

    session.ai_coordinator.send_audio_turn = AsyncMock(side_effect=send)
    return started, release, seen


@pytest.mark.asyncio
async def test_revoke_during_active_wake_recording_discards_it(live_session):
    session = live_session
    a = await start_wake(session, 1)
    session._audio_sink.write(a, SimpleNamespace(pcm=b"A"))

    await session.handle_consent_reaction(1, added=False)

    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session._recording_timer is None
    assert session._audio_sink._vad_monitor_task is None
    assert not session._audio_sink._authority_buffer
    assert not session._turn_tasks
    session.ai_coordinator.send_audio_turn.assert_not_called()


@pytest.mark.asyncio
async def test_other_users_revoke_does_not_touch_active_recording(live_session):
    session = live_session
    await session.bot_state.grant_consent(2)
    a = await start_wake(session, 1)

    await session.handle_consent_reaction(2, added=False)

    assert session.bot_state.current_state == BotStateEnum.RECORDING
    assert session.bot_state.authority_user_id == 1
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"A"


@pytest.mark.asyncio
async def test_revoking_wake_consent_keeps_own_push_to_talk(live_session):
    session = live_session
    await session.bot_state.grant_consent(1)
    await session.handle_pushtotalk_reaction(1, added=True)
    session._audio_sink.write(SimpleNamespace(id=1), SimpleNamespace(pcm=b"P"))

    await session.handle_consent_reaction(1, added=False)

    assert session.bot_state.current_state == BotStateEnum.RECORDING
    await session.handle_pushtotalk_reaction(1, added=False)
    await drain_turns(session)
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"P"


@pytest.mark.asyncio
async def test_queued_wake_word_from_revoked_grant_is_rejected_after_regrant(live_session):
    session = live_session
    user = SimpleNamespace(id=1, name="a")
    with patch("src.audio.sinks.Model"):
        await session.handle_consent_reaction(1, added=True)
        old_token = session.bot_state.get_consent_token(1)
        assert session._audio_sink._detector_tokens[1] == old_token
        await session.handle_consent_reaction(1, added=False)
        await session.handle_consent_reaction(1, added=True)
    new_token = session.bot_state.get_consent_token(1)
    assert new_token != old_token
    assert session._audio_sink._detector_tokens[1] == new_token

    await session.on_wake_word_detected(user, old_token)
    assert session.bot_state.current_state == BotStateEnum.STANDBY

    await session.on_wake_word_detected(user, new_token)
    assert session.bot_state.current_state == BotStateEnum.RECORDING


@pytest.mark.parametrize("interruption", ["revoke", "cleanup"])
@pytest.mark.asyncio
async def test_slow_model_load_cannot_install_revoked_grant(live_session, interruption):
    import threading

    session = live_session
    sink = session._audio_sink
    loading, gate = threading.Event(), threading.Event()

    def slow_model(**kwargs):
        loading.set()
        gate.wait(5)
        return MagicMock()

    with patch("src.audio.sinks.Model", side_effect=slow_model):
        grant = asyncio.create_task(session.handle_consent_reaction(1, added=True))
        assert await asyncio.to_thread(loading.wait, 5)
        assert not session._action_lock.locked()  # model loads outside the lock
        if interruption == "revoke":
            await session.handle_consent_reaction(1, added=False)
        else:
            await session.cleanup()
        gate.set()
        await asyncio.wait_for(grant, 5)

    assert 1 not in sink._detectors and 1 not in sink._detector_tokens


@pytest.mark.asyncio
async def test_revoke_during_conversion_cancels_turn(live_session):
    session = live_session
    started, release = gate_conversion(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)
    (_, task), = session._turn_tasks.values()

    await session.handle_consent_reaction(1, added=False)
    # No release: the turn must be cancelled while still converting.
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)
    release.set()

    assert task.done() and not session._turn_tasks
    session.ai_coordinator.send_audio_turn.assert_not_called()
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_revoke_mid_upload_aborts_without_connection_error(live_session):
    session = live_session
    started, release, seen = gate_upload(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)

    await session.handle_consent_reaction(1, added=False)
    assert session._turn_tasks  # uploading turns are not cancelled mid-write
    release.set()
    await drain_turns(session)

    assert seen == {"pcm": b"A", "aborted": True}
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session._last_sent_turn is None


@pytest.mark.asyncio
async def test_failed_upload_preserves_healthy_connection(live_session):
    session = live_session
    session.ai_coordinator.send_audio_turn = AsyncMock(return_value=TurnSendResult.FAILED)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_revoke_after_send_cancels_reply_only_for_that_user(live_session):
    session = live_session
    session.ai_coordinator.send_audio_turn = AsyncMock(return_value=TurnSendResult.SENT)
    await session.bot_state.grant_consent(2)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    session.ai_coordinator.cancel_for_manager.reset_mock()
    session.voice_connection.stop_playback.reset_mock()

    await session.handle_consent_reaction(2, added=False)
    session.ai_coordinator.cancel_for_manager.assert_not_called()

    await session.handle_consent_reaction(1, added=False)
    session.ai_coordinator.cancel_for_manager.assert_called_once()
    session.voice_connection.stop_playback.assert_called_once()


@pytest.mark.asyncio
async def test_revoke_racing_send_completion_cancels_reply(live_session):
    """Revoke lands after the last wire write but before send returns."""
    session = live_session

    async def send(*args, **kwargs):
        await session.bot_state.revoke_consent(1)
        return TurnSendResult.SENT

    session.ai_coordinator.send_audio_turn = AsyncMock(side_effect=send)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    session.ai_coordinator.cancel_for_manager.reset_mock()
    await drain_turns(session)

    session.ai_coordinator.cancel_for_manager.assert_called_once()
    assert session._last_sent_turn is None


# --- P0-2: latest turn wins ---


@pytest.mark.asyncio
async def test_new_recording_supersedes_converting_turn(live_session):
    session = live_session
    started, release = gate_conversion(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)
    (_, old_task), = session._turn_tasks.values()

    await session.handle_pushtotalk_reaction(2, added=True)
    await asyncio.wait_for(asyncio.gather(old_task, return_exceptions=True), 1)
    assert old_task.done() and not session._turn_tasks  # cancelled while converting

    session._audio_processor.convert = AsyncMock(side_effect=lambda **kw: kw["audio_data"])
    session._audio_sink.write(SimpleNamespace(id=2), SimpleNamespace(pcm=b"B"))
    await session.handle_pushtotalk_reaction(2, added=False)
    await drain_turns(session)
    release.set()
    assert [c.args[0] for c in session.ai_coordinator.send_audio_turn.await_args_list] == [b"B"]


@pytest.mark.asyncio
async def test_new_recording_aborts_uploading_turn(live_session):
    session = live_session
    started, release, seen = gate_upload(session)
    await session.handle_pushtotalk_reaction(1, added=True)
    session._audio_sink.write(SimpleNamespace(id=1), SimpleNamespace(pcm=b"A"))
    await session.handle_pushtotalk_reaction(1, added=False)
    await asyncio.wait_for(started.wait(), 1)

    await session.handle_pushtotalk_reaction(2, added=True)
    release.set()
    await drain_turns(session)

    assert seen["aborted"] is True
    assert session.bot_state.current_state == BotStateEnum.RECORDING


# --- P0-3b: raw reaction events through InteractionHandler ---

STATUS_ID = 77
BOT_ID = 999


@pytest_asyncio.fixture
async def ui_session(live_session):
    session = live_session
    session.bot.user = SimpleNamespace(id=BOT_ID)
    message = MagicMock(id=STATUS_ID)
    message.add_reaction = AsyncMock()
    session.ui_manager.standby_message = message
    session.ui_manager.schedule_update = MagicMock()
    with patch("src.audio.sinks.Model"):
        yield session


def raw(user_id, emoji, *, message_id=STATUS_ID, guild_id=55, member=None):
    return SimpleNamespace(
        guild_id=guild_id,
        message_id=message_id,
        user_id=user_id,
        emoji=discord.PartialEmoji(name=emoji),
        member=member,
    )


@pytest.mark.asyncio
async def test_raw_remove_works_for_uncached_member(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT), True)
    assert session.bot_state.get_consent_token(1) is not None

    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT, member=None), False)
    assert session.bot_state.get_consent_token(1) is None

    # PTT emoji without the variation selector still matches.
    await handler.handle_raw_reaction(raw(1, "🎙"), True)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    await handler.handle_raw_reaction(raw(1, "🎙", member=None), False)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_raw_reactions_ignore_bot_other_messages_and_guilds(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    await handler.handle_raw_reaction(raw(BOT_ID, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT, message_id=1), True)
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT, guild_id=1), True)
    await handler.handle_raw_reaction(raw(1, "👍"), True)
    assert not session.bot_state.get_consented_user_ids()
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_clear_emoji_and_clear_revoke_and_restore_reactions(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    message = session.ui_manager.standby_message
    for uid in (1, 2):
        await handler.handle_raw_reaction(raw(uid, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(raw(1, Config.REACTION_TRIGGER_PTT), True)

    await handler.handle_raw_reaction_clear_emoji(raw(0, Config.REACTION_GRANT_CONSENT))
    assert not session.bot_state.get_consented_user_ids()
    assert not session._audio_sink._detectors
    assert session.bot_state.current_state == BotStateEnum.RECORDING  # PTT untouched
    assert message.add_reaction.await_count == 2

    session._audio_sink.write(SimpleNamespace(id=1), SimpleNamespace(pcm=b"P"))
    await handler.handle_raw_reaction_clear(SimpleNamespace(guild_id=55, message_id=STATUS_ID))
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await drain_turns(session)
    session.ai_coordinator.send_audio_turn.assert_not_called()
    assert message.add_reaction.await_count == 4


@pytest.mark.asyncio
async def test_status_message_delete_fails_closed_and_ignores_own_cleanup(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    a = await start_wake(session, 1)
    session._audio_sink.write(a, SimpleNamespace(pcm=b"A"))

    assert not await handler.handle_raw_message_delete(55, {1, 2})
    assert await handler.handle_raw_message_delete(55, {STATUS_ID, 3})
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert not session.bot_state.get_consented_user_ids()
    assert session.ui_manager.get_message_id() is None
    session.ai_coordinator.send_audio_turn.assert_not_called()

    session.ui_manager.standby_message = MagicMock(id=STATUS_ID)
    session._closed = True
    assert not await handler.handle_raw_message_delete(55, {STATUS_ID})


def test_status_message_never_shows_an_empty_state():
    state = BotState()
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=lambda _id: None), state)
    assert "`Initializing...`" in ui.get_message_content()
    state._snapshot = state.snapshot.__class__(
        BotStateEnum.RECORDING, 1, 42, "", RecordingMethod.PushToTalk
    )
    assert "Recording 42" in ui.get_message_content()
