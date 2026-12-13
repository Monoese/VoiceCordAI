"""
Guild Session module for managing per-guild bot state and interactions.

This module defines the GuildSession class, which encapsulates all the logic,
state, and resources for the bot's operation within a single Discord guild. This
ensures that the bot can operate in multiple guilds simultaneously without any
state conflicts.
"""

import asyncio
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Set

import discord
import openai
from discord.ext import commands
from google.genai import errors as gemini_errors

from src.ai_services.interface import IRealtimeAIServiceManager, TurnSendResult
from src.audio.playback import AudioPlaybackManager
from src.audio.processing import (
    UnifiedAudioProcessor,
    AudioFormat,
    ProcessingStrategy,
    DISCORD_FORMAT,
)
from src.audio.sinks import ManualControlSink
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.interaction_handler import InteractionHandler
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from src.config.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class TurnSubmission:
    """Everything a finished turn is bound to, frozen before any await.

    A background turn task may only reach the AI provider while all of these
    still hold: the session was not superseded by a newer recording, the same
    provider manager is active, and (for wake-word turns) the exact consent
    grant that started the recording is still live.
    """

    session_id: int
    user_id: object
    method: Optional[RecordingMethod]
    grant_token: Optional[int]
    manager: Optional[IRealtimeAIServiceManager]
    processing_format: Optional[tuple[int, int]]


class GuildSession:
    """
    Manages all state and logic for the bot's interaction within a single guild.

    This class encapsulates all components required for a voice session, including
    state management, audio playback, voice connection, and AI service interaction.
    Each guild will have its own instance of this class, ensuring complete isolation.

    Every state mutation runs under ``_action_lock``. Recordings are ended only
    through ``_finish_recording_locked``; finished turns are frozen into a
    ``TurnSubmission`` before their background task starts.
    """

    def __init__(
        self,
        guild: discord.Guild,
        bot: commands.Bot,
        ai_service_factories: Dict[str, tuple],
    ):
        """
        Initializes a new session for a specific guild.

        Args:
            guild: The Discord guild this session belongs to.
            bot: The Discord bot instance.
            ai_service_factories: A dictionary of factories for creating AI service managers.
        """
        self.guild = guild
        self.bot = bot
        self._action_lock = asyncio.Lock()
        self._closed = False
        self._active_grant_token: int | None = None
        self._background_tasks: Set[asyncio.Task] = set()
        self._audio_sink: Optional[ManualControlSink] = None
        self._recording_timer: Optional[asyncio.Task] = None

        # Turn bookkeeping: latest-turn-wins and per-grant consent revocation.
        self._turn_tasks: Dict[int, tuple[TurnSubmission, asyncio.Task]] = {}
        self._uploading_sessions: Set[int] = set()
        self._aborted_sessions: Set[int] = set()
        self._last_sent_turn: Optional[TurnSubmission] = None

        # Cached audio processor instance for efficient reuse
        self._audio_processor = UnifiedAudioProcessor()

        self.bot_state = BotState()
        self.ui_manager = SessionUIManager(self.guild, self.bot_state)
        self.audio_playback_manager = AudioPlaybackManager(self.guild)
        self.voice_connection = VoiceConnectionManager(
            self.guild, self.audio_playback_manager
        )
        self.ai_coordinator = AIServiceCoordinator(
            bot_state=self.bot_state,
            audio_playback_manager=self.audio_playback_manager,
            ai_service_factories=ai_service_factories,
            guild_id=self.guild.id,
        )
        # InteractionHandler must be created last, as it requires a reference to the fully initialized GuildSession
        self.interaction_handler = InteractionHandler(
            guild_id=self.guild.id,
            bot=self.bot,
            ui_manager=self.ui_manager,
            guild_session=self,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def start_background_tasks(self) -> None:
        """Starts all persistent background tasks for the session."""
        self.ui_manager.start()
        logger.info(f"Background tasks started for guild {self.guild.id}.")

    async def cleanup(self) -> None:
        """
        Gracefully shuts down the session, ensuring each cleanup step is attempted.

        `_closed` is set before waiting for the lock so in-flight operations
        (provider switch, consent grant, turn upload) stop promoting new state.
        """
        if self._closed:
            return
        self._closed = True
        logger.info(f"Cleaning up session for guild {self.guild.id}")
        tasks: tuple[asyncio.Task, ...] = ()
        try:
            async with self._action_lock:
                self._abort_turns_locked(lambda _sub: True, cancel_uploads=True)
                tasks = tuple(self._background_tasks)
                for task in tasks:
                    task.cancel()
                for step in (
                    lambda: self._finish_recording_locked(
                        self.bot_state.current_session_id,
                        send_audio=False,
                        target_state=BotStateEnum.IDLE,
                    ),
                    self.bot_state.reset_to_idle,
                ):
                    try:
                        await step()
                    except Exception:
                        logger.exception(
                            "Session state reset failed for guild %s", self.guild.id
                        )
                if self._audio_sink:
                    self._audio_sink.cleanup()
                    self._audio_sink = None
        finally:
            # Always release external resources, even if the locked part failed.
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for teardown in (
                self.ui_manager.cleanup,
                self.interaction_handler.cleanup,
                self.ai_coordinator.shutdown,
                self.voice_connection.disconnect,
                self.audio_playback_manager.stop,
            ):
                try:
                    await teardown()
                except Exception:
                    logger.exception(
                        "Session cleanup failed for guild %s", self.guild.id
                    )
        logger.info(f"Session for guild {self.guild.id} cleaned up.")

    async def send_notice(self, text: str) -> None:
        """Posts a message next to the session's status message."""
        await self.ui_manager.send_notice(text)

    # --- AI / voice connection lifecycle ---

    async def _recover_to_standby_locked(self) -> None:
        if self.voice_connection.is_connected() and self.ai_coordinator.is_connected():
            await self.bot_state.recover_to_standby()

    def _is_current_manager(self, manager: IRealtimeAIServiceManager | None) -> bool:
        return manager is None or manager is self.ai_coordinator.active_ai_service_manager

    async def _on_ai_connect(
        self, manager: IRealtimeAIServiceManager | None = None
    ) -> None:
        """Provider (re)connected. Re-verified against the active manager under the lock."""
        async with self._action_lock:
            if self._closed or not self._is_current_manager(manager):
                return
            logger.info(f"AI service connected for guild {self.guild.id}.")
            await self._recover_to_standby_locked()

    async def _on_ai_disconnect(
        self, manager: IRealtimeAIServiceManager | None = None
    ) -> None:
        """Provider socket lost. Stale managers replaced by `/set` are ignored."""
        async with self._action_lock:
            if self._closed or not self._is_current_manager(manager):
                return
            logger.warning(f"AI service disconnected for guild {self.guild.id}.")
            await self._connection_lost_locked()

    async def _connection_lost_locked(self) -> None:
        if self.bot_state.current_state == BotStateEnum.RECORDING:
            await self._finish_recording_locked(
                self.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.CONNECTION_ERROR,
            )
        else:
            await self.bot_state.enter_connection_error_state()

    async def handle_voice_connection_update(
        self,
        before_channel_id: int | None,
        after_channel_id: int | None,
    ) -> None:
        """Bot's own voice channel changed: disconnect, reconnect or move.

        Any active recording is discarded on loss *and* on a move, since the
        speaker is no longer in the channel the bot is listening to.
        """
        async with self._action_lock:
            if self._closed or before_channel_id == after_channel_id:
                return
            if after_channel_id is None:
                logger.warning(f"Voice connection lost for guild {self.guild.id}.")
                await self._connection_lost_locked()
                return
            if before_channel_id is not None:
                logger.info(
                    f"Bot moved voice channels in guild {self.guild.id}; "
                    "discarding any active recording."
                )
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            if self.ai_coordinator.is_connected():
                await self.bot_state.recover_to_standby()

    # --- Consent ---

    def _revoke_consent_locked(self, user_id: int) -> bool:
        """Synchronous part of a revoke; returns True if a reply must be cancelled.

        Caller holds `_action_lock` and must still finish any active
        wake-word recording by this user (see `_abort_wake_recording_locked`).
        """
        if self._audio_sink:
            self._audio_sink.remove_user(user_id)
        self._abort_turns_locked(
            lambda sub: sub.method == RecordingMethod.WakeWord and sub.user_id == user_id
        )
        last = self._last_sent_turn
        if (
            last is not None
            and last.method == RecordingMethod.WakeWord
            and last.user_id == user_id
        ):
            self._last_sent_turn = None
            return True
        return False

    async def _abort_wake_recording_locked(self, user_id: int) -> None:
        if (
            self.bot_state.current_state == BotStateEnum.RECORDING
            and self.bot_state.recording_method == RecordingMethod.WakeWord
            and self.bot_state.authority_user_id == user_id
        ):
            await self._finish_recording_locked(
                self.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.STANDBY,
            )

    async def handle_consent_reaction(self, user_id: int, added: bool) -> None:
        """Grants or revokes wake-word consent for `user_id`.

        A grant issues a fresh token under the lock; the wake-word model is
        loaded off the event loop *without* the lock and only installed if that
        exact token is still live. A revoke takes effect immediately: the
        detector is removed, the user's active wake-word recording and any
        pending wake-word turns are aborted, and a reply to their last turn is
        cancelled.
        """
        token: int | None = None
        cancel_reply = False
        async with self._action_lock:
            if self._closed:
                return
            sink = self._audio_sink
            if added:
                logger.info(f"User {user_id} granted consent.")
                token = await self.bot_state.grant_consent(user_id)
            else:
                logger.info(f"User {user_id} revoked consent.")
                await self.bot_state.revoke_consent(user_id)
                cancel_reply = self._revoke_consent_locked(user_id)
                await self._abort_wake_recording_locked(user_id)
            self.ui_manager.schedule_update()

        if cancel_reply:
            await self._interrupt_ongoing_playback()
        if added and sink is not None:
            await asyncio.to_thread(sink.add_user, user_id, token)

    async def _revoke_all_consent_locked(self) -> bool:
        cancel_reply = False
        for user_id in sorted(self.bot_state.get_consented_user_ids()):
            await self.bot_state.revoke_consent(user_id)
            cancel_reply = self._revoke_consent_locked(user_id) or cancel_reply
            await self._abort_wake_recording_locked(user_id)
        return cancel_reply

    async def handle_reactions_cleared(self, kind: str | None) -> None:
        """All reactions (kind=None) or all of one kind ("consent"/"ptt") were cleared.

        Consent and push-to-talk state cannot be trusted any more, so consents
        are revoked / PTT is aborted, then the bot's own reactions are restored.
        """
        cancel_reply = False
        async with self._action_lock:
            if self._closed:
                return
            if kind is None or kind == "consent":
                cancel_reply = await self._revoke_all_consent_locked()
            if (
                (kind is None or kind == "ptt")
                and self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            self.ui_manager.schedule_update()
        if cancel_reply:
            await self._interrupt_ongoing_playback()
        await self.ui_manager.restore_reactions()

    async def handle_status_message_deleted(self) -> bool:
        """The status message is gone; fail closed.

        Returns False if the session is already closing (the deletion was our
        own cleanup), True if the caller should tear the session down.
        """
        cancel_reply = False
        async with self._action_lock:
            if self._closed:
                return False
            self.ui_manager.forget_message()
            if self.bot_state.current_state == BotStateEnum.RECORDING:
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            cancel_reply = await self._revoke_all_consent_locked()
        if cancel_reply:
            await self._interrupt_ongoing_playback()
        return True

    # --- Recording start ---

    async def _interrupt_ongoing_playback(self) -> None:
        """Interrupts any ongoing audio playback and AI response generation.

        This method stops audio playback without affecting the audio sink/reception,
        and cancels any AI responses being generated to ensure clean state for recording.
        """
        # Stop voice client playback immediately
        self.voice_connection.stop_playback()

        # Cancel any ongoing AI response generation
        if not await self.ai_coordinator.cancel_ongoing_response():
            logger.warning(
                f"Failed to cancel ongoing AI response for guild {self.guild.id}"
            )

    def _in_voice_channel(self, user_id: int, member: discord.Member | None) -> bool:
        """True if `user_id` is in the bot's current voice channel."""
        channel = self.voice_connection.current_channel()
        if channel is None:
            return False
        states = getattr(channel, "voice_states", None)
        if isinstance(states, dict):
            return user_id in states
        voice = getattr(member, "voice", None)
        return voice is not None and getattr(voice, "channel", None) == channel

    async def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | None = None,
    ) -> None:
        async with self._action_lock:
            if self._closed:
                return
            if added:
                await self._start_recording_locked(
                    user_id, member, RecordingMethod.PushToTalk
                )
            elif (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
                and self.bot_state.authority_user_id == user_id
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=True,
                    target_state=BotStateEnum.STANDBY,
                )

    async def on_wake_word_detected(
        self, user: discord.Member, grant_token: int | None = None
    ) -> None:
        """Sink callback. Starts a wake-word recording only under the live grant."""
        logger.info(f"Wake word event for user {user.id} in guild {self.guild.id}")
        async with self._action_lock:
            if self._closed or not self.bot_state.is_consent_token_valid(
                user.id, grant_token
            ):
                return
            await self._start_recording_locked(
                user.id, user, RecordingMethod.WakeWord, grant_token
            )

    async def _start_recording_locked(
        self,
        user_id: int,
        member: discord.Member | None,
        method: RecordingMethod,
        grant_token: int | None = None,
    ) -> None:
        if (
            self.bot_state.current_state != BotStateEnum.STANDBY
            or not self._in_voice_channel(user_id, member)
        ):
            return
        await self._interrupt_ongoing_playback()
        if (
            self._closed
            or self.bot_state.current_state != BotStateEnum.STANDBY
            or not self._in_voice_channel(user_id, member)
            or (
                method == RecordingMethod.WakeWord
                and not self.bot_state.is_consent_token_valid(user_id, grant_token)
            )
        ):
            return
        # Latest turn wins: anything still converting/uploading is superseded.
        self._abort_turns_locked(lambda _sub: True)
        self._last_sent_turn = None
        self._active_grant_token = grant_token
        await self.bot_state.start_recording(
            method=method,
            user_id=user_id,
            user_name=getattr(member, "name", None),
        )
        if self._audio_sink:
            self._audio_sink.enable_vad(method == RecordingMethod.WakeWord)
        self._start_recording_timer()
        if method == RecordingMethod.WakeWord:
            await self.audio_playback_manager.play_cue("start_recording")

    # --- Recording end ---

    async def on_vad_speech_end(self, session_id: int) -> None:
        """Sink callback: VAD ended `session_id`. Drains only that exact session."""
        async with self._action_lock:
            if (
                self._closed
                or self.bot_state.current_state != BotStateEnum.RECORDING
                or self.bot_state.recording_method != RecordingMethod.WakeWord
                or self.bot_state.current_session_id != session_id
            ):
                return
            logger.info("VAD detected end of speech. Transitioning to STANDBY.")
            await self._finish_recording_locked(
                session_id, send_audio=True, target_state=BotStateEnum.STANDBY
            )

    def _freeze_submission(self) -> TurnSubmission:
        state = self.bot_state
        return TurnSubmission(
            session_id=state.current_session_id,
            user_id=state.authority_user_id,
            method=state.recording_method,
            grant_token=self._active_grant_token,
            manager=self.ai_coordinator.active_ai_service_manager,
            processing_format=self.ai_coordinator.get_processing_audio_format(),
        )

    async def _finish_recording_locked(
        self,
        expected_session_id: int,
        *,
        send_audio: bool,
        target_state: BotStateEnum,
    ) -> None:
        """The sole owner of recording drain, discard, and timer cancellation.

        Every way a recording can end (PTT release, VAD, time limit, speaker
        leaving, consent revoke, AI/voice loss, channel move, cleanup) goes
        through here. Caller holds `_action_lock`.
        """
        state = self.bot_state
        if (
            state.current_state != BotStateEnum.RECORDING
            or state.current_session_id != expected_session_id
        ):
            return
        self._cancel_recording_timer()
        if state.recording_method == RecordingMethod.WakeWord:
            send_audio = send_audio and state.is_consent_token_valid(
                state.authority_user_id, self._active_grant_token
            )
        send_audio = send_audio and not self._closed
        submission = self._freeze_submission() if send_audio else None
        if self._audio_sink:
            if send_audio:
                audio = self._audio_sink.stop_and_get_audio(expected_session_id)
                if audio:
                    self._handle_finished_recording(audio, submission)
            else:
                self._audio_sink.abort_recording(expected_session_id)
        self._active_grant_token = None
        if target_state == BotStateEnum.STANDBY:
            await state.stop_recording()
        else:
            await state.set_state(target_state)

    def _start_recording_timer(self) -> None:
        """Ends the recording automatically once it reaches MAX_RECORDING_SECONDS."""
        self._cancel_recording_timer()
        task = asyncio.create_task(
            self._enforce_recording_limit(self.bot_state.current_session_id)
        )
        self._recording_timer = task
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _cancel_recording_timer(self) -> None:
        task = self._recording_timer
        self._recording_timer = None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _enforce_recording_limit(self, session_id: int) -> None:
        await asyncio.sleep(Config.MAX_RECORDING_SECONDS)
        async with self._action_lock:
            if (
                self.bot_state.current_state != BotStateEnum.RECORDING
                or self.bot_state.current_session_id != session_id
            ):
                return
            logger.warning(
                f"Recording in guild {self.guild.id} reached the "
                f"{Config.MAX_RECORDING_SECONDS:g}s limit; sending what was captured."
            )
            await self._finish_recording_locked(
                session_id, send_audio=True, target_state=BotStateEnum.STANDBY
            )

    async def handle_member_voice_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Discards the recording if the person speaking leaves the bot's channel."""
        bot_channel = self.voice_connection.current_channel()
        if bot_channel is None or before.channel != bot_channel:
            return
        if after.channel == bot_channel:
            return
        async with self._action_lock:
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.authority_user_id == member.id
            ):
                logger.info(
                    f"User {member.id} left the voice channel while recording; "
                    "discarding the recording."
                )
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )

    # --- Turn submission ---

    def _turn_aborted(self, submission: TurnSubmission) -> bool:
        """True once `submission` must not (or no longer) reach the provider."""
        if self._closed or submission.session_id in self._aborted_sessions:
            return True
        if self.ai_coordinator.active_ai_service_manager is not submission.manager:
            return True
        return (
            submission.method == RecordingMethod.WakeWord
            and not self.bot_state.is_consent_token_valid(
                submission.user_id, submission.grant_token
            )
        )

    def _abort_turns_locked(
        self,
        predicate: Callable[[TurnSubmission], bool],
        *,
        cancel_uploads: bool = False,
    ) -> None:
        """Marks matching pending turns aborted.

        Turns still converting are cancelled outright; turns already uploading
        observe the abort through `should_abort` so the provider can stop
        between wire writes and quarantine a partially written socket.
        """
        for session_id, (submission, task) in list(self._turn_tasks.items()):
            if not predicate(submission):
                continue
            self._aborted_sessions.add(session_id)
            if cancel_uploads or session_id not in self._uploading_sessions:
                task.cancel()

    def _handle_finished_recording(
        self, audio_data: bytes, submission: TurnSubmission | None = None
    ) -> None:
        """
        Creates a background task to process finished recording audio.

        The submission is frozen here, before the task is created, so nothing
        that happens while it waits to run can change what it is bound to.
        """
        if not audio_data:
            return
        if submission is None:
            submission = self._freeze_submission()
        logger.info(f"Creating audio processing task for {len(audio_data)} bytes.")
        task = asyncio.create_task(self._process_manual_audio_task(audio_data, submission))
        session_id = submission.session_id
        self._turn_tasks[session_id] = (submission, task)
        self._background_tasks.add(task)

        def done(finished: asyncio.Task) -> None:
            self._background_tasks.discard(finished)
            entry = self._turn_tasks.get(session_id)
            if entry is not None and entry[1] is finished:
                del self._turn_tasks[session_id]
                self._uploading_sessions.discard(session_id)
                self._aborted_sessions.discard(session_id)

        task.add_done_callback(done)

    async def _process_manual_audio_task(
        self, audio_data: bytes, submission: TurnSubmission | None = None
    ) -> None:
        """Converts one finished recording and uploads it, unless it gets aborted."""
        sub = submission or self._freeze_submission()
        session_id = sub.session_id

        try:
            if not sub.processing_format:
                logger.error(
                    f"Could not determine target audio format for guild {self.guild.id}. Aborting processing."
                )
                await self._safe_enter_error_state(session_id)
                return
            target_frame_rate, target_channels = sub.processing_format

            # Convert the raw audio to the required format using cached processor
            target_format = AudioFormat(
                sample_rate=target_frame_rate,
                channels=target_channels,
                sample_width=Config.SAMPLE_WIDTH,
            )
            processed_audio = await self._audio_processor.convert(
                source_format=DISCORD_FORMAT,
                target_format=target_format,
                audio_data=audio_data,
                strategy=ProcessingStrategy.QUALITY,
            )

            # Superseded, revoked, or provider switched (e.g. 24 kHz <-> 16 kHz)
            # while converting: drop the turn quietly.
            if (
                self._turn_aborted(sub)
                or self.ai_coordinator.get_processing_audio_format()
                != sub.processing_format
            ):
                logger.warning(
                    f"Discarding converted audio turn {session_id} for guild "
                    f"{self.guild.id}: aborted or provider changed during conversion."
                )
                return

            self._uploading_sessions.add(session_id)
            result = await self.ai_coordinator.send_audio_turn(
                processed_audio,
                expected_format=sub.processing_format,
                should_abort=lambda: self._turn_aborted(sub),
                manager=sub.manager,
            )
            if result is TurnSendResult.ABORTED:
                logger.info(
                    f"Audio turn {session_id} for guild {self.guild.id} was aborted."
                )
                return
            if not result:
                await self._safe_enter_error_state(session_id)
                return
            self._last_sent_turn = sub
            if self._turn_aborted(sub):
                # Revoked/superseded right as the upload finished: stop the reply.
                self._last_sent_turn = None
                await self._interrupt_ongoing_playback()
        except asyncio.CancelledError:
            logger.info(
                f"Manual audio processing task cancelled for guild {self.guild.id}."
            )
        except (openai.APIError, gemini_errors.APIError) as e:
            logger.error(
                f"AI service API error in manual audio task: {e}", exc_info=True
            )
            await self._safe_enter_error_state(session_id)
        except Exception as e:
            logger.error(f"Unexpected error in manual audio task: {e}", exc_info=True)
            await self._safe_enter_error_state(session_id)

    async def _safe_enter_error_state(self, original_session_id: int) -> None:
        """
        Safely enter error state only if the session hasn't changed.

        This prevents background tasks from corrupting unrelated new sessions.
        Only enters error state if we're still processing the same session
        that this background task was created for.

        Args:
            original_session_id: The session ID when this background task started
        """
        async with self._action_lock:
            if self._closed:
                return
            if self.bot_state.current_session_id == original_session_id:
                logger.info(
                    f"Background task entering error state for session {original_session_id}"
                )
                await self.bot_state.enter_connection_error_state()
            else:
                logger.info(
                    f"Background task from session {original_session_id} failed, but current session is "
                    f"{self.bot_state.current_session_id}. Not entering error state to avoid corruption."
                )

    # --- Session setup ---

    async def _initialize_sink(self) -> bool:
        """Creates and starts the audio sink for voice processing."""
        consented_users = self.bot_state.get_consented_user_ids()
        self._audio_sink = ManualControlSink(
            bot_state=self.bot_state,
            initial_consented_users=consented_users,
            on_wake_word_detected=self.on_wake_word_detected,
            on_vad_speech_end=self.on_vad_speech_end,
        )
        if not self.voice_connection.start_listening(self._audio_sink):
            logger.error(f"Failed to start listening in guild {self.guild.id}.")
            return False
        logger.info("Initialized ManualControlSink for voice processing")
        return True

    async def initialize_session(self, ctx: commands.Context) -> bool:
        """
        Handles the full connection logic when a user issues a connect command.

        The target channel is captured before the (slow) AI connect and
        re-checked afterwards. Any False return leaves partial resources for
        the caller's cleanup().
        """
        voice_channel = getattr(ctx.author.voice, "channel", None)
        if voice_channel is None:
            await ctx.send("You are not connected to a voice channel.")
            return False

        if not await self.ai_coordinator.ensure_connected(
            ctx, on_connect=self._on_ai_connect, on_disconnect=self._on_ai_disconnect
        ):
            return False

        if self._closed:
            return False
        if getattr(ctx.author.voice, "channel", None) != voice_channel:
            await ctx.send("You left the voice channel before I could join.")
            return False
        if not await self.voice_connection.connect_to_channel(voice_channel):
            await ctx.send("Failed to connect to the voice channel.")
            return False

        if not await self.ui_manager.create(ctx.channel):
            return False

        if self._closed or not await self._initialize_sink():
            await ctx.send("Failed to start listening in the voice channel.")
            return False
        await self.bot_state.set_state(BotStateEnum.STANDBY)

        await self.start_background_tasks()
        logger.info(
            f"Connect command successful for guild {self.guild.id}. Bot is in STANDBY."
        )
        return True

    async def set_provider(self, ctx: commands.Context, provider_name: str) -> None:
        """
        Handles the logic of the 'set' command.

        The coordinator never invokes the connect callback itself (it would
        re-enter `_action_lock`); recovery runs here, under the lock.
        """
        provider_name = provider_name.lower()
        if provider_name not in self.ai_coordinator.ai_service_factories:
            valid_providers = ", ".join(self.ai_coordinator.ai_service_factories.keys())
            await ctx.send(
                f"Invalid provider name '{provider_name}'. Valid options are: {valid_providers}."
            )
            return

        async with self._action_lock:
            if self._closed:
                return
            if self.bot_state.current_state == BotStateEnum.RECORDING:
                await ctx.send("Finish the current recording before switching providers.")
                return
            switched = await self.ai_coordinator.switch_provider(
                provider_name,
                ctx,
                self.voice_connection.is_connected(),
                on_connect=self._on_ai_connect,
                on_disconnect=self._on_ai_disconnect,
                is_closed=lambda: self._closed,
            )
            if not switched or self._closed:
                return
            await self._recover_to_standby_locked()
        await ctx.send(f"AI provider switched to '{provider_name.upper()}'.")
