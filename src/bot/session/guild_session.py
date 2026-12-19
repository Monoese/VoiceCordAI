"""Per-guild session lifecycle, event routing and synchronous consent fences."""

import asyncio
import logging
from collections.abc import Callable, Mapping

import discord
from discord.ext import commands

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
)
from src.ai_services.registry import ProviderSpec
from src.audio.contracts import OutputPort
from src.audio.output import create_output_port
from src.audio.playback import AudioPlaybackManager
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.context import DetectorBudget, SessionDeps, SessionFlags, TaskRegistry
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.interaction_handler import InteractionHandler, reaction_kind
from src.bot.session.live_controller import LiveModeController
from src.bot.session.notices import SessionNotices
from src.bot.session.provider_switcher import ProviderSwitcher
from src.bot.session.session_ui_manager import (
    SessionUIManager,
)
from src.bot.session.turn_controller import TurnController
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from src.config.config import Config
from src.core.consent import ConsentRegistry
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class GuildSession:
    """Coordinate one voice session under a single shared action lock."""

    def __init__(
        self,
        guild: discord.Guild,
        bot: commands.Bot,
        provider_specs: Mapping[str, ProviderSpec],
    ):
        self.guild = guild
        self.bot = bot
        self._action_lock = asyncio.Lock()
        self.flags = SessionFlags()
        self.task_registry = TaskRegistry()
        self.budget = DetectorBudget()
        self._pending_grants: dict[int, object] = {}
        self.consent_registry = ConsentRegistry(disclosure_version="turn.v1")
        self.conversation_memory = ConversationMemory()
        self._cleanup_task: asyncio.Task | None = None
        self.origin_channel_id: int | None = None
        # Set by the cog: asks it to end this session (fail-closed paths).
        self.on_session_lost: Callable[[str], object] | None = None

        self.bot_state = BotState(consent=self.consent_registry)
        self.ui_manager = SessionUIManager(
            self.guild,
            self.bot_state,
            spec_lookup=lambda: self.ai_coordinator.active_spec,
            provider_names=lambda: self.ai_coordinator.provider_specs.keys(),
        )
        self.ui_manager.on_control_lost = self._on_ui_control_lost
        self.notices = SessionNotices(self.guild, self.ui_manager, self.flags, self.task_registry)
        default_spec = provider_specs.get(Config.AI_SERVICE_PROVIDER)
        default_is_live = default_spec is not None and default_spec.mode == "live"
        if Config.AUDIO_OUTPUT_BACKEND == "pcm" or default_is_live:
            output = create_output_port(self.guild, backend="pcm")
        else:
            output = AudioPlaybackManager(self.guild)
        self.voice_connection = VoiceConnectionManager(self.guild, output)
        self.ai_coordinator = AIServiceCoordinator(
            bot_state=self.bot_state,
            audio_playback_manager=output,
            provider_specs=provider_specs,
            guild_id=self.guild.id,
        )
        self.deps = SessionDeps(
            guild=guild,
            bot=bot,
            lock=self._action_lock,
            bot_state=self.bot_state,
            ui=self.ui_manager,
            voice=self.voice_connection,
            coordinator=self.ai_coordinator,
            consent=self.consent_registry,
            memory=self.conversation_memory,
            notices=self.notices,
            tasks=self.task_registry,
            on_reader_stopped=self._on_reader_stopped,
            reconcile_under_lock=self._reconcile_locked,
            ensure_detector=self._ensure_detector,
            on_ui_control_lost=self._on_ui_control_lost,
            on_ai_connect=self._on_ai_connect,
            on_ai_disconnect=self._on_ai_disconnect,
        )
        self.turns = TurnController(self.deps, self.flags, self.budget)
        self.live = LiveModeController(self.deps, self.flags, self.budget, self.turns)
        self.switcher = ProviderSwitcher(
            self.deps, self.flags, self.turns, self.live, revoke_sync=self._revoke_sync
        )
        self.ai_coordinator.on_turn_error = self.turns.on_turn_error
        self.interaction_handler = InteractionHandler(
            guild_id=self.guild.id,
            bot=self.bot,
            ui_manager=self.ui_manager,
            guild_session=self,
        )

    @property
    def audio_playback_manager(self) -> OutputPort:
        return self.voice_connection.audio_playback_manager

    @property
    def provider_epoch(self) -> int:
        return self.flags.provider_epoch

    @property
    def voice_epoch(self) -> int:
        return self.flags.voice_epoch

    @property
    def voice_ok(self) -> bool:
        return self.flags.voice_ok

    @property
    def reader_ok(self) -> bool:
        return self.flags.reader_ok

    @property
    def ai_ok(self) -> bool:
        return self.flags.ai_ok

    @property
    def is_closed(self) -> bool:
        return self.flags.closed

    async def start_background_tasks(self) -> None:
        """Starts all persistent background tasks for the session."""
        self.ui_manager.start()
        logger.info("Background tasks started for guild %s.", self.guild.id)

    @property
    def cleanup_task(self) -> asyncio.Task | None:
        """The single owned teardown task, once teardown has started."""
        return self._cleanup_task

    @property
    def is_cleaned_up(self) -> bool:
        return self._cleanup_task is not None and self._cleanup_task.done()

    def start_cleanup(self) -> asyncio.Task:
        """Start (or return) the one teardown task every caller joins.

        `flags.closed` is set and consent revoked synchronously so in-flight operations
        stop promoting new state and audio threads are fenced before any `await`.
        """
        if self._cleanup_task is None:
            self.flags.closed = True
            self.consent_registry.revoke_all_sync()
            self.budget.release_all(self.guild.id)
            self._cleanup_task = asyncio.create_task(self._run_cleanup())
        return self._cleanup_task

    async def cleanup(self) -> None:
        """Join the owned teardown. Cancelling the caller never interrupts it."""
        await asyncio.shield(self.start_cleanup())

    async def wait_quiescent(self) -> None:
        """Wait (to a fixpoint) until no notice/turn/control/Live-callback task is pending.

        Excludes the recording timer (sleeps MAX_RECORDING_SECONDS) and the turn-phase
        watcher (a poller), so it never waits on a live recording or an idle reply.
        """
        live_idle = False
        while True:
            pending = {
                *self.task_registry.background,
                *(task for _sub, task in self.turns.tasks.values()),
                *self.task_registry.control,
            }
            pending.discard(self.turns.recording_timer)
            if pending := {t for t in pending if not t.done()}:
                live_idle = False
                await asyncio.gather(*pending, return_exceptions=True)
            elif live_idle or self.live.runtime is None:
                return
            else:  # Live callbacks may spawn session tasks while we wait; re-check after.
                await self.live.runtime.wait_idle()
                live_idle = True

    async def _run_cleanup(self) -> None:
        logger.info("Cleaning up session for guild %s", self.guild.id)
        tasks: tuple[asyncio.Task, ...] = ()
        try:
            async with self._action_lock:
                self.turns.abort_turns(lambda _sub: True, cancel_uploads=True)
                tasks = tuple(self.task_registry.background)
                for task in tasks:
                    task.cancel()
                await self.turns.reset_locked()
        finally:
            # Always release external resources, even if the locked part failed.
            await self.turns.stop_phase_watcher()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for teardown in (
                self.live.teardown_live_mode,
                self.ui_manager.cleanup,
                self.interaction_handler.cleanup,
                self.ai_coordinator.shutdown,
                self.voice_connection.disconnect,
                self.audio_playback_manager.stop,
            ):
                try:
                    await teardown()
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Session cleanup failed for guild %s",
                        self.guild.id,
                        exc=exc,
                        level=logging.ERROR,
                    )
            self.consent_registry.revoke_all_sync()
        logger.info("Session for guild %s cleaned up.", self.guild.id)

    async def send_notice(self, text: str) -> None:
        """Posts a message next to the session's status message."""
        await self.notices.send_notice(text)

    async def _reconcile_locked(self) -> None:
        """Preserve recordings while all three transports remain healthy."""
        assert self._action_lock.locked(), "_reconcile_locked requires _action_lock"
        if self.flags.closed or self.flags.control_lost:
            return
        voice_up = self.flags.voice_ok and self.flags.reader_ok and self.voice_connection.is_connected()
        ai_up = self.flags.ai_ok and self.ai_coordinator.is_healthy()
        if voice_up and ai_up:
            self.ui_manager.connection_issue = None
            await self.bot_state.recover_to_standby()
        else:
            self.ui_manager.connection_issue = (
                "voice_and_ai" if not (voice_up or ai_up) else ("voice" if not voice_up else "ai")
            )
            await self._connection_lost_locked()

    def _is_current_manager(self, manager: IRealtimeAIServiceManager | None) -> bool:
        return manager is None or manager is self.ai_coordinator.active_ai_service_manager

    async def _on_ai_connect(self, manager: IRealtimeAIServiceManager | None = None) -> None:
        """Provider (re)connected. Re-verified against the active manager under the lock."""
        async with self._action_lock:
            if self.flags.closed or not self._is_current_manager(manager):
                return
            logger.info("AI service connected for guild %s.", self.guild.id)
            self.flags.ai_ok = True
            await self._reconcile_locked()

    async def _on_ai_disconnect(self, manager: IRealtimeAIServiceManager | None = None) -> None:
        """Provider socket lost. Stale managers replaced by `/set` are ignored."""
        async with self._action_lock:
            if self.flags.closed or not self._is_current_manager(manager):
                return
            logger.warning("AI service disconnected for guild %s.", self.guild.id)
            self.flags.ai_ok = False
            await self._reconcile_locked()

    async def _connection_lost_locked(self) -> None:
        assert self._action_lock.locked(), "_connection_lost_locked requires _action_lock"
        if self.bot_state.current_state == BotStateEnum.RECORDING:
            await self.turns.discard_recording_locked(BotStateEnum.CONNECTION_ERROR)
        else:
            await self.bot_state.enter_connection_error_state()

    async def handle_voice_connection_update(
        self,
        before_channel_id: int | None,
        after_channel_id: int | None,
    ) -> bool:
        """Fail closed on moves away from the origin channel. Return True to end the session."""
        origin = self.origin_channel_id
        if (
            after_channel_id is not None
            and origin is not None
            and after_channel_id != origin
            and not self.flags.closed
        ):
            logger.warning(
                "Bot moved out of its session channel in guild %s; ending the session.", self.guild.id
            )
            if self.live.runtime is not None:
                self.live.runtime.on_channel_moved()
            self._fence_session_sync()
            async with self._action_lock:
                self.flags.voice_epoch += 1
                self.flags.voice_ok = False
                await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
            return True
        restarted_reader = False
        async with self._action_lock:
            if self.flags.closed or before_channel_id == after_channel_id:
                return False
            self.flags.voice_epoch += 1
            self.flags.voice_ok = after_channel_id is not None
            if after_channel_id is None:
                logger.warning("Voice connection lost for guild %s.", self.guild.id)
                if self.live.runtime is not None:
                    self.live.runtime.on_voice_lost()
            elif self.live.runtime is not None:
                restarted_reader = self.live.restore_capture_locked()
            elif not self.flags.reader_ok:
                restarted_reader = self.turns.restart_reader_locked()
            await self._reconcile_locked()
        if restarted_reader and not self.flags.closed:
            await self.deps.restore_detectors()
        return False

    def _fence_session_sync(self) -> None:
        """Synchronously mute and invalidate everything before the session ends."""
        if self.flags.closed or self.flags.control_lost:
            return
        self.flags.control_lost = True
        self.consent_registry.revoke_all_sync()
        if self.live.runtime is not None:
            self.live.runtime.on_disconnect()
        self._revoke_sync(all_turns=True)
        coordinator = self.ai_coordinator
        self.task_registry.track_control(
            coordinator.cancel_for_manager(coordinator.active_ai_service_manager)
        )
        try:
            self.voice_connection.stop_playback()
        except Exception as exc:
            log_unexpected(
                logger, "Failed to stop playback in guild %s", self.guild.id, exc=exc, level=logging.ERROR
            )

    def _request_end(self, reason: str) -> None:
        callback = self.on_session_lost
        if callback is not None and not self.flags.closed:
            callback(reason)

    def _on_ui_control_lost(self) -> None:
        """The status message can no longer be edited: fail closed."""
        if self.flags.closed or self.flags.control_lost:
            return
        logger.warning("Lost the status message in guild %s.", self.guild.id)
        self._fence_session_sync()
        self._request_end("status message unavailable")

    def fence_control_lost(self) -> None:
        """Control plane (channel, thread or guild) disappeared."""
        self._fence_session_sync()

    def _on_reader_stopped(self) -> None:
        """Called on the loop thread when the owned voice reader exits."""
        if self.flags.closed or self.flags.control_lost:
            return
        self.task_registry.spawn(self._handle_reader_lost())

    async def _handle_reader_lost(self) -> None:
        async with self._action_lock:
            if self.flags.closed or self.flags.control_lost or not self.flags.reader_ok:
                return
            logger.error("Voice reader stopped unexpectedly in guild %s.", self.guild.id)
            self.flags.reader_ok = False
            await self._reconcile_locked()
        await self.send_notice(
            "I stopped receiving voice audio. "
            f"Use `{Config.COMMAND_PREFIX}disconnect` and "
            f"`{Config.COMMAND_PREFIX}connect` if it does not recover."
        )

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        await self.live.hangup_live_window(ctx)

    def _revoke_sync(
        self,
        user_id: int | None = None,
        *,
        all_turns: bool = False,
        wake_only: bool = False,
    ) -> set[int]:
        """Fence grants and responses before waiting behind any session action."""
        if user_id is None:
            users = self.bot_state.get_consented_user_ids()
            self._pending_grants.clear()
            if wake_only:
                self.consent_registry.revoke_all_grants_sync()
            else:
                self.consent_registry.revoke_all_sync()
        else:
            users = {user_id}
            self._pending_grants.pop(user_id, None)
            self.consent_registry.revoke_sync(user_id)

        self.turns.revoke_sync(user_id, all_turns=all_turns)
        return users

    async def handle_consent_reaction(self, user_id: int, added: bool) -> None:
        """A queued grant cannot revive consent after a later remove or clear."""
        if self.flags.closed or self.flags.control_lost or (added and self.flags.switching_provider):
            return
        msg_epoch = self.ui_manager.message_epoch
        ticket = object()
        if added:
            self._pending_grants[user_id] = ticket
        else:
            self._revoke_sync(user_id)
        async with self._action_lock:
            if self.flags.closed or self.flags.control_lost:
                return
            if added:
                if (
                    self.flags.switching_provider
                    or self.ui_manager.message_epoch != msg_epoch
                    or self._pending_grants.get(user_id) is not ticket
                ):
                    return
                del self._pending_grants[user_id]
                await self.bot_state.grant_consent(user_id)
            else:
                await self.turns.abort_wake_recording_locked(user_id)
            self.ui_manager.schedule_update()
        if added:
            await self._ensure_detector(user_id)
        else:
            await self._evict_detector(user_id)

    async def handle_reactions_cleared(self, kind: str | None) -> None:
        if self.flags.closed or self.flags.control_lost:
            return
        users = self._revoke_sync(wake_only=(kind == "consent")) if kind in (None, "consent") else set()
        async with self._action_lock:
            if self.flags.closed or self.flags.control_lost:
                return
            for user_id in users:
                await self.turns.abort_wake_recording_locked(user_id)
            if kind in (None, "ptt") and self.bot_state.recording_method == RecordingMethod.PushToTalk:
                await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
            if kind in (None, "ptt") and self.live.runtime is not None:
                for uid in tuple(self.consent_registry.snapshot.permits):
                    self.live.runtime.on_ptt_removed(uid)
                    self.consent_registry.revoke_ptt_permit_sync(uid)
            self.ui_manager.schedule_update()
        for user_id in users:
            await self._evict_detector(user_id)
        await self.ui_manager.restore_reactions()

    async def handle_status_message_deleted(self) -> bool:
        """Fail closed immediately, including PTT and any stalled terminal write."""
        if self.flags.closed or self.flags.control_lost:
            return False
        self._fence_session_sync()
        self.ui_manager.forget_message()
        async with self._action_lock:
            await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
        return True

    async def _fail_closed_after_uncertain_reset(self) -> bool:
        """Discard every grant, permit and PTT recording we could not verify."""
        # Read before the fence: `_revoke_sync()` empties the snapshot.
        permit_uids = tuple(self.consent_registry.snapshot.permits)
        revoked = self._revoke_sync()
        ptt_cancelled = False
        async with self._action_lock:
            if self.flags.closed or self.flags.control_lost:
                return False
            for uid in revoked:
                await self.turns.abort_wake_recording_locked(uid)
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
            ):
                await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
                ptt_cancelled = True
            if self.live.runtime is not None:
                for uid in permit_uids:
                    self.live.runtime.on_ptt_removed(uid)
            if revoked or ptt_cancelled or permit_uids:
                self.ui_manager.schedule_update()
        for uid in revoked:
            await self._evict_detector(uid)
        if revoked or ptt_cancelled or permit_uids:
            await self.notices.gateway_reset(bool(revoked), ptt_cancelled)
        return True

    async def reconcile_after_gateway_reset(self) -> bool:
        """Reconcile reactions after READY/RESUME. Return False if control was lost."""
        if self.flags.closed or self.flags.control_lost:
            return False
        if self.ui_manager.standby_message is None:
            return True
        msg_epoch = self.ui_manager.message_epoch
        try:
            message = await self.ui_manager.fetch_status_message()
        except (discord.NotFound, discord.Forbidden):
            if self.ui_manager.message_epoch != msg_epoch:
                return True
            await self.handle_status_message_deleted()
            return False
        except Exception:
            logger.warning(
                "Could not fetch status message during gateway reconcile in guild %s; "
                "failing closed on wake-word consent.",
                self.guild.id,
            )
            return await self._fail_closed_after_uncertain_reset()

        if message is None:
            return True

        bot_user_id = getattr(getattr(self.bot, "user", None), "id", None)
        live_consent: set[int] = set()
        live_ptt: set[int] = set()
        try:
            for reaction in getattr(message, "reactions", ()):
                kind = reaction_kind(reaction.emoji)
                if kind is None:
                    continue
                target = live_consent if kind == "consent" else live_ptt
                async for user in reaction.users():
                    if bot_user_id is None or user.id != bot_user_id:
                        target.add(user.id)
        except Exception:
            logger.warning(
                "Could not enumerate status reactions during gateway reconcile in guild %s; failing closed.",
                self.guild.id,
            )
            return await self._fail_closed_after_uncertain_reset()

        revoked = self.bot_state.get_consented_user_ids() - live_consent
        for uid in revoked:
            self._revoke_sync(uid)

        async with self._action_lock:
            if self.flags.closed or self.flags.control_lost:
                return False
            for uid in revoked:
                await self.turns.abort_wake_recording_locked(uid)
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
                and self.bot_state.authority_user_id not in live_ptt
            ):
                await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
            if self.live.runtime is not None:
                for uid in tuple(self.consent_registry.snapshot.permits):
                    if uid not in live_ptt:
                        self.live.runtime.on_ptt_removed(uid)
                        self.consent_registry.revoke_ptt_permit_sync(uid)
            if revoked:
                self.ui_manager.schedule_update()

        for uid in revoked:
            await self._evict_detector(uid)
        return True

    async def _ensure_detector(self, user_id: int) -> None:
        """Route consented, in-channel detector loads to the current backend."""
        if self.live.wake_pool is not None:
            self.live.ensure_detector(user_id)
        else:
            await self.turns.ensure_detector(user_id)

    async def _evict_detector(self, user_id: int) -> None:
        if self.live.wake_pool is not None:
            self.live.evict_detector(user_id)
        else:
            await self.turns.evict_detector(user_id)

    async def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | discord.User | None = None,
    ) -> None:
        if added and self.flags.switching_provider:
            return
        if self.live.runtime is not None:
            self.live.handle_pushtotalk_reaction(user_id, added, member)
        else:
            await self.turns.handle_pushtotalk_reaction(user_id, added, member)

    async def on_wake_word_detected(
        self, user: discord.Member | discord.User, grant_token: int | None = None
    ) -> None:
        await self.turns.on_wake_word_detected(user, grant_token)

    async def on_vad_speech_end(self, session_id: int, speech_detected: bool = True) -> None:
        await self.turns.on_vad_speech_end(session_id, speech_detected)

    async def handle_member_voice_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Load detectors on arrival and end capture when the speaker leaves."""
        bot_channel = self.voice_connection.current_channel()
        if bot_channel is None or before.channel == after.channel:
            return
        if after.channel == bot_channel:
            await self._ensure_detector(member.id)
            return
        if before.channel != bot_channel:
            return
        async with self._action_lock:
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.authority_user_id == member.id
            ):
                logger.info(
                    "User %s left the voice channel while recording; discarding the recording.", member.id
                )
                await self.turns.discard_recording_locked(BotStateEnum.STANDBY)
            elif self.live.runtime is not None and self.live.runtime.status.owner_user_id == member.id:
                logger.info("User %s left the voice channel during Live window; ending window.", member.id)
                self.live.runtime.hangup("voice_lost")
        if member.id in self.budget.resident:
            await self._evict_detector(member.id)

    async def initialize_session(self, ctx: commands.Context) -> bool:
        """Recheck the channel after AI connect. The caller cleans up partial resources."""
        voice_channel = getattr(getattr(ctx.author, "voice", None), "channel", None)
        if voice_channel is None:
            await ctx.send("You are not connected to a voice channel.")
            return False

        if not await self.notices.check_permissions(ctx, voice_channel):
            return False

        if not await self.ai_coordinator.ensure_connected(
            ctx, on_connect=self._on_ai_connect, on_disconnect=self._on_ai_disconnect
        ):
            return False

        if self.flags.closed:
            return False
        if getattr(getattr(ctx.author, "voice", None), "channel", None) != voice_channel:
            await ctx.send("You left the voice channel before I could join.")
            return False
        # Bind the session to this channel before joining, so the join's own
        # voice-state update already compares against it.
        self.origin_channel_id = voice_channel.id
        if not await self.voice_connection.connect_to_channel(voice_channel):
            await ctx.send("Failed to connect to the voice channel.")
            return False

        if not await self.switcher.initialize_capture(ctx):
            return False
        await self.bot_state.set_state(BotStateEnum.STANDBY)

        if not await self.ui_manager.create(ctx.channel):
            await self.notices.safe_ctx_send(
                ctx,
                "I couldn't set up the control message here. "
                "I need Send Messages, Add Reactions and Read Message History in this channel.",
            )
            return False

        await self.start_background_tasks()
        logger.info("Connect command successful for guild %s. Bot is in STANDBY.", self.guild.id)
        return True

    async def set_provider(self, ctx: commands.Context, provider_name: str) -> None:
        await self.switcher.set_provider(ctx, provider_name)
