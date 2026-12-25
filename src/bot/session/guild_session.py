"""Per-guild session lifecycle, event routing and synchronous consent fences."""

import asyncio
import logging
from collections.abc import Callable, Mapping

import discord
from discord.ext import commands

from src.ai_services.registry import ProviderSpec
from src.audio.contracts import OutputPort
from src.audio.output import OutputController
from src.bot.session import context
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.fence import SessionFence
from src.bot.session.interaction_handler import InteractionHandler
from src.bot.session.link_recovery import LinkRecovery
from src.bot.session.live_controller import LiveModeController
from src.bot.session.notices import SessionNotices
from src.bot.session.provider_switcher import ProviderSwitcher
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState, BotStateEnum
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
        self.flags = context.SessionFlags()
        self.task_registry = context.TaskRegistry()
        self.budget = context.DetectorBudget()
        self.consent_registry = ConsentRegistry()
        self.conversation_memory = ConversationMemory()
        self._cleanup_task: asyncio.Task | None = None
        self.origin_channel_id: int | None = None
        # Set by the cog: asks it to end this session (fail-closed paths).
        self.on_session_lost: Callable[[str], object] | None = None
        # Set by the cog: a completed reconnect ends the lost-voice deadline.
        self.on_voice_restored: Callable[[], None] = lambda: None

        self.bot_state = BotState(consent=self.consent_registry)
        self.ui_manager = SessionUIManager(
            self.guild,
            self.bot_state,
            spec_lookup=lambda: self.ai_coordinator.active_spec,
            provider_names=lambda: self.ai_coordinator.provider_specs.keys(),
        )
        self.ui_manager.on_control_lost = self._on_ui_control_lost
        self.notices = SessionNotices(
            guild, self.ui_manager, self.flags, self.task_registry
        )
        output = OutputController(self.guild)
        self.voice_connection = VoiceConnectionManager(self.guild, output)
        self.ai_coordinator = AIServiceCoordinator(
            bot_state=self.bot_state,
            audio_playback_manager=output,
            provider_specs=provider_specs,
            guild_id=self.guild.id,
        )
        self.deps = context.SessionDeps(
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
        )
        self.live = LiveModeController(self.deps, self.flags, self.budget)
        self.fence = SessionFence(
            self.deps,
            self.flags,
            self.live,
            request_end=self._request_end,
        )
        self.switcher = ProviderSwitcher(
            self.deps, self.flags, self.live, revoke_sync=self._revoke_sync
        )
        self.interaction_handler = InteractionHandler(
            guild.id, bot, self.ui_manager, self
        )
        self.links = LinkRecovery(
            self.deps,
            self.flags,
            self.live,
            self.fence,
            revoke_sync=self._revoke_sync,
            evict_detectors=self._evict_detectors,
            read_reactions=self.interaction_handler.read_reactions,
            on_status_deleted=self.handle_status_message_deleted,
            on_voice_restored=lambda: self.on_voice_restored(),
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
    def is_closed(self) -> bool:
        return self.flags.closed

    @property
    def cleanup_task(self) -> asyncio.Task | None:
        """The single owned teardown task, once teardown has started."""
        return self._cleanup_task

    @property
    def is_cleaned_up(self) -> bool:
        return self._cleanup_task is not None and self._cleanup_task.done()

    def fence_cleanup(self) -> None:
        """Revoke immediately, even while initial resource acquisition is pending."""
        if not self.flags.closed:
            self.flags.closed = True
            self.fence.run(
                self.links.close,
                lambda: self.live.revoke_tasks_sync(cause="session_ended"),
                self.consent_registry.revoke_all_sync,
            )

    def start_cleanup(self) -> asyncio.Task:
        """Start or reuse the owned teardown after initialization exits."""
        self.fence_cleanup()
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._run_cleanup())
        return self._cleanup_task

    async def cleanup(self) -> None:
        """Join the owned teardown. Cancelling the caller never interrupts it."""
        await asyncio.shield(self.start_cleanup())

    async def wait_quiescent(self) -> None:
        """Drain tasks and Live callbacks to a fixpoint."""
        live_idle = False
        while True:
            pending = {
                *self.task_registry.background,
                *self.task_registry.control,
            }
            if pending := {t for t in pending if not t.done()}:
                live_idle = False
                await asyncio.shield(asyncio.gather(*pending, return_exceptions=True))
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
                tasks = tuple(self.task_registry.background)
                for task in tasks:
                    task.cancel()
                await self.bot_state.reset_to_idle()
        finally:
            # Always release external resources, even if the locked part failed.
            await self.switcher.wait_for_handoff()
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
        await self.notices.send_notice(text)

    async def _reconcile_locked(self) -> None:
        """Show on the card which Discord link is down, or that both are back."""
        assert self._action_lock.locked(), "_reconcile_locked requires _action_lock"
        if self.flags.closed or self.flags.control_lost:
            return
        voice_up = (
            self.voice_ok and self.reader_ok and self.voice_connection.is_connected()
        )
        if self.flags.control_link_down:
            self.ui_manager.connection_issue = "control"
        else:
            self.ui_manager.connection_issue = None if voice_up else "voice"
        if self.ui_manager.connection_issue is None:
            await self.bot_state.recover_to_standby()
        else:
            await self.bot_state.enter_connection_error_state()
            self.links.watch_voice()

    async def handle_voice_connection_update(
        self, before_channel_id: int | None, after_channel_id: int | None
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
                "Bot moved out of its session channel in guild %s; ending the session.",
                self.guild.id,
            )
            if self.live.runtime is not None:
                self.live.runtime.on_channel_moved()
            self.fence.close_sync()
            async with self._action_lock:
                self.flags.voice_epoch += 1
                self.flags.voice_ok = False
            return True
        if after_channel_id is None and before_channel_id is not None:
            self.live.revoke_tasks_sync(cause="voice_lost")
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
            elif self.voice_connection.is_connected():
                restarted_reader = self.links.restore_capture_locked()
                self.on_voice_restored()
            await self._reconcile_locked()
        if restarted_reader and not self.flags.closed:
            self.deps.restore_detectors()
        return False

    def _request_end(self, reason: str) -> None:
        callback = self.on_session_lost
        if callback is not None and not self.flags.closed:
            callback(reason)

    def _on_ui_control_lost(self) -> None:
        """The status message can no longer be edited: fail closed."""
        if self.flags.closed or self.flags.control_lost:
            return
        logger.warning("Lost the status message in guild %s.", self.guild.id)
        self.fence.close_sync()
        self._request_end("status message unavailable")

    def fence_control_lost(self) -> None:
        """Control plane (channel, thread or guild) disappeared."""
        self.fence.close_sync()

    def _on_reader_stopped(self) -> None:
        """Called on the loop thread when the owned voice reader exits."""
        if self.flags.closed or self.flags.control_lost:
            return
        # The callback belongs to the current reader. Nothing can be heard any more.
        self.live.on_capture_lost()
        self.task_registry.spawn(self._handle_reader_lost(self.flags.reader_epoch))

    async def _handle_reader_lost(self, reader_epoch: int) -> None:
        async with self._action_lock:
            stale = not self.flags.reader_ok or reader_epoch != self.flags.reader_epoch
            if self.flags.closed or self.flags.control_lost or stale:
                return
            logger.error("Voice reader stopped in guild %s.", self.guild.id)
            self.flags.reader_ok = False
            await self._reconcile_locked()
        if not self.voice_connection.is_connected():
            return  # The voice link itself went down; its own path reports that.
        await self.send_notice(
            "I stopped receiving voice audio. "
            f"Use `{Config.COMMAND_PREFIX}disconnect` and "
            f"`{Config.COMMAND_PREFIX}connect` if it does not recover."
        )

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        await self.live.hangup_live_window(ctx)

    def _revoke_sync(
        self, user_id: int | None = None, *, wake_only: bool = False
    ) -> set[int]:
        """Fence grants, calls and tasks before waiting behind any session action."""
        memory = self.conversation_memory
        if user_id is None:
            users = self.bot_state.get_consented_user_ids()
            if wake_only:
                self.consent_registry.revoke_all_grants_sync()
            else:
                self.consent_registry.revoke_all_sync()
        else:
            users = {user_id}
            self.consent_registry.revoke_sync(user_id)
        self.fence.require(
            lambda: self.live.revoke_tasks_sync(user_id),
            # Last, because an open window first compares its own history. During
            # a handoff there is no window to do this.
            lambda: [memory.clear_user(self.guild.id, uid) for uid in users],
        )
        return users

    async def handle_consent_reaction(
        self, user_id: int, added: bool, member: discord.Member | None = None
    ) -> None:
        """Record the change without an await, in the order Discord sent it.

        A change waiting for the action lock would be invisible to a withdrawal
        or to the re-read after a gateway loss.
        """
        flags = self.flags
        if flags.closed or flags.control_lost:
            return
        if added:
            if context.add_denied(flags, self.guild, user_id, member):
                return
            self.consent_registry.grant(user_id)
            self.links.consent_seen(user_id)
            self._ensure_detector(user_id)
        else:
            self._evict_detectors(self._revoke_sync(user_id))
        self.ui_manager.schedule_update()

    async def handle_reactions_cleared(self, kind: str | None) -> None:
        if self.flags.closed or self.flags.control_lost:
            return
        if kind in (None, "consent"):
            self._evict_detectors(self._revoke_sync(wake_only=kind == "consent"))
        if kind == "ptt":
            for user_id in tuple(self.consent_registry.snapshot.permits):
                self.live.abort_push_to_talk(user_id)
        self.ui_manager.schedule_update()
        await self.ui_manager.restore_reactions()

    async def handle_status_message_deleted(self) -> bool:
        """Fail closed immediately, including PTT and any stalled terminal write."""
        if self.flags.closed or self.flags.control_lost:
            return False
        self.fence.close_sync()
        self.ui_manager.forget_message()
        return True

    async def reconcile_after_gateway_reset(
        self, generation: int | None = None
    ) -> bool:
        """Reconcile reactions after READY/RESUME. Return False if control was lost."""
        return await self.links.reconcile(generation)

    def _ensure_detector(self, user_id: int) -> None:
        self.live.ensure_detector(user_id)

    def _evict_detectors(self, users: set[int]) -> None:
        for user_id in users:
            self.live.evict_detector(user_id)

    async def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | discord.User | None = None,
    ) -> None:
        if added and context.add_denied(self.flags, self.guild, user_id, member):
            return
        self.live.handle_pushtotalk_reaction(user_id, added, member)

    async def handle_member_voice_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Load detectors on arrival and end capture when the speaker leaves."""
        if before.channel == after.channel:
            return
        # Use the stored channel: a departure during a voice reconnect counts too.
        if after.channel is not None and after.channel.id == self.origin_channel_id:
            self._ensure_detector(member.id)
            return
        if before.channel is None or before.channel.id != self.origin_channel_id:
            return
        self.live.on_member_left(member.id)
        self._evict_detectors({member.id})

    async def initialize_session(self, ctx: commands.Context) -> bool:
        """Recheck the channel after the provider check. The caller cleans up partial resources."""
        channel = getattr(getattr(ctx.author, "voice", None), "channel", None)
        if channel is None:
            await ctx.send("You are not connected to a voice channel.")
            return False
        if not await self.notices.check_permissions(ctx, channel):
            return False
        if not await self.ai_coordinator.ensure_ready(ctx):
            return False

        if self.flags.closed:
            return False
        if getattr(getattr(ctx.author, "voice", None), "channel", None) != channel:
            await ctx.send("You left the voice channel before I could join.")
            return False
        # Bind before joining so the join's voice update sees the origin.
        self.origin_channel_id = channel.id
        if not await self.voice_connection.connect_to_channel(channel):
            await ctx.send("Failed to connect to the voice channel.")
            return False
        if self.flags.closed or not await self.switcher.initialize_capture(ctx):
            return False
        await self.bot_state.set_state(BotStateEnum.STANDBY)
        if not await self.ui_manager.create(ctx.channel):
            self.fence.close_sync()  # The card may be up; it must not start anything.
            await self.notices.safe_ctx_send(
                ctx,
                "I couldn't set up the control message here. "
                "I need Send Messages, Add Reactions and Read Message History in this channel.",
            )
            return False
        if self.flags.closed:
            return False
        self.ui_manager.start()
        self.notices.server_restricted(self.guild.me.voice)
        logger.info("Guild %s connected in STANDBY.", self.guild.id)
        return True

    async def set_provider(self, ctx: commands.Context, provider_name: str) -> None:
        await self.switcher.set_provider(ctx, provider_name)
