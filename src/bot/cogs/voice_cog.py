"""
Voice Cog module for managing per-guild voice interaction sessions.

This module provides the VoiceCog class, which acts as a stateless manager for
GuildSession objects. It is responsible for receiving user commands and events,
and routing them to the appropriate session for handling. This design allows the
bot to support concurrent voice sessions across multiple guilds.
"""

import asyncio
import logging
import time
import weakref
from collections.abc import Awaitable, Mapping
from typing import Any, cast

import discord
from discord import app_commands
from discord.ext import commands

from src.ai_services.registry import ProviderSpec, usable_provider_names
from src.bot.session.context import current_access_policy
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import PTT_SILENCE_S
from src.bot.session.notices import wake_word_name
from src.config.config import Config
from src.core.access import Action
from src.core.tasks import DELEGATION_MODES
from src.exceptions import StateTransitionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected


logger = get_logger(__name__)

KICK_GRACE_S = 3.0
VOICE_CHECK_S = 1.0
NOTICE_TIMEOUT_S = 10.0
MODE_CHOICES = [app_commands.Choice(name=m, value=m) for m in DELEGATION_MODES]


def _task_hint(spec: ProviderSpec) -> str:
    if not spec.local_tasks:
        return "no local tasks"
    return (
        "local tasks: results on cards"
        if spec.manual_turns
        else "local tasks: cards, may read results aloud"
    )


class MenuContext(commands.Context):
    """Track the answer separately from Discord's initial acknowledgement."""

    answered = False
    private = True

    async def defer(self, *, ephemeral: bool = False) -> None:
        self.private = ephemeral
        await super().defer(ephemeral=ephemeral)

    async def send(self, content: str | None = None, **kwargs: Any) -> discord.Message:
        # Context.send falls back to posting in the channel on expiry.
        if self.interaction is None or self.interaction.is_expired():
            raise discord.ClientException("Menu command expired")
        kwargs.setdefault("ephemeral", self.private)
        reply = await super().send(content, **kwargs)
        self.answered = True
        return reply


class CancelPicker(discord.ui.View):
    def __init__(self, session: GuildSession, *, private: bool):
        super().__init__(timeout=90)
        self.session = session
        for number, title, state in session.board.jobs():
            self.choose.add_option(
                label=f"Task {number} · {state}",
                # A text command can be in a different channel from the card.
                description=title if private else None,
                value=str(number),
            )

    @discord.ui.select(placeholder="Choose a task to stop")
    async def choose(
        self, interaction: discord.Interaction, select: discord.ui.Select
    ) -> None:
        number = int(select.values[0])
        stopped = self.session.board.cancel(number, interaction.user)
        text = f"Stopping task {number}." if stopped else "Task ended or access denied."
        await interaction.response.send_message(text, ephemeral=True)

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task picker unavailable", exc=error)


class VoiceCog(commands.Cog):
    """
    A stateless Discord Cog that manages GuildSessions for voice interactions.

    This cog acts as a dispatcher, receiving user commands and Discord events,
    and routing them to the appropriate GuildSession instance. It maintains a
    dictionary of active sessions, keyed by guild ID, ensuring that each guild's
    state is completely isolated.

    Session teardown that is not driven by a command (auto-leave, voice-kick
    grace, guild removal, status message deletion) runs as a detached,
    shielded task: once a session is detached from the cog, nothing can cancel
    its cleanup half-way.
    """

    def __init__(
        self,
        bot: commands.Bot,
        provider_specs: Mapping[str, ProviderSpec],
        voice_preflight_error: str | None = None,
    ):
        """
        Initializes the VoiceCog.

        Args:
            bot: The Discord bot instance.
            provider_specs: Registered providers by name (see src.ai_services.registry).
            voice_preflight_error: The voice component that failed its startup check.
        """
        self.bot = bot
        self.provider_specs = provider_specs
        self.task_owner_id: int | None = None
        self.voice_preflight_error = voice_preflight_error
        self._sessions: dict[int, GuildSession] = {}
        # Weak values: a lock held by `async with` is strongly referenced by the
        # waiting frames, so idle guilds are pruned without ever losing a held lock.
        self._session_locks: weakref.WeakValueDictionary[int, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        # The /connect of each guild that has not joined yet. A stop takes it out.
        self._connecting: dict[int, commands.Context] = {}
        self._empty_channel_timers: dict[int, asyncio.Task] = {}
        self._disconnect_timers: dict[int, asyncio.Task] = {}
        self._cleanup_tasks: set[asyncio.Task] = set()
        logger.info("VoiceCog initialized.")

    def _session_lock(self, guild_id: int) -> asyncio.Lock:
        """Return the guild's session lock, creating it on a miss."""
        lock = self._session_locks.get(guild_id)
        if lock is None:
            lock = self._session_locks[guild_id] = asyncio.Lock()
        return lock

    def _get_or_create_session(self, guild: discord.Guild) -> GuildSession:
        """
        Retrieves an existing session for a guild or creates a new one.

        Args:
            guild: The guild for which to get the session.

        Returns:
            The GuildSession instance for the specified guild.
        """
        if guild.id not in self._sessions:
            logger.info("Creating new session for guild %s", guild.id)
            session = GuildSession(
                guild=guild,
                bot=self.bot,
                provider_specs=self.provider_specs,
                task_owner_id=self.task_owner_id,
            )
            session.on_session_lost = lambda reason, gid=guild.id, s=session: (
                self._request_end(gid, s, reason)
            )
            session.on_voice_restored = lambda gid=guild.id: (
                self._cancel_disconnect_timer(gid)
            )
            self._sessions[guild.id] = session
        return self._sessions[guild.id]

    async def cog_unload(self) -> None:
        """
        Clean up all active sessions when the cog is unloaded.
        """
        logger.info("Unloading VoiceCog, cleaning up %s sessions.", len(self._sessions))
        for guild_id in set(self._empty_channel_timers) | set(self._disconnect_timers):
            self._cancel_timers(guild_id)
        self._connecting.clear()
        # Fence every guild before yielding. The same guild lock as /connect
        # protects final cleanup from a late voice join or status send.
        for guild_id, session in tuple(self._sessions.items()):
            self._request_end(guild_id, session, "cog unload")
        # A finished task stays in the set until its callback runs. Awaiting only
        # those would never let the loop run it.
        while tasks := [t for t in self._cleanup_tasks if not t.done()]:
            await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
        logger.info("All active sessions cleaned up.")

    # --- Session teardown helpers ---

    def _cancel_timers(self, guild_id: int) -> None:
        self._cancel_empty_channel_timer(guild_id)
        self._cancel_disconnect_timer(guild_id)

    def _detach_session(self, guild_id: int, session: GuildSession) -> None:
        """Removes `session` and its timers from the cog before tearing it down."""
        if self._sessions.get(guild_id) is session:
            del self._sessions[guild_id]
        self._cancel_timers(guild_id)

    async def _cleanup_session(
        self, guild_id: int, session: GuildSession
    ) -> Exception | None:
        try:
            await session.cleanup()
        except Exception as exc:
            log_unexpected(
                logger,
                "Error cleaning up session for guild %s",
                guild_id,
                exc=exc,
                level=logging.ERROR,
            )
            return exc
        return None

    def _start_cleanup(self, guild_id: int, session: GuildSession) -> asyncio.Task:
        """Track the session's single owned teardown task in the cog."""
        session.start_cleanup()  # Fence before detaching or yielding to queued results.
        task = asyncio.create_task(self._cleanup_session(guild_id, session))
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)
        return task

    async def _end_session(
        self, guild_id: int, session: GuildSession, reason: str
    ) -> Exception | None:
        """Detaches `session`, then joins its owned, shielded cleanup.

        The caller should hold the guild's session lock. Cancelling the caller
        (e.g. a timer or a command) never interrupts the cleanup itself; it
        still waits for the teardown before propagating the cancellation.
        """
        logger.info("Ending session for guild %s: %s", guild_id, reason)
        task = self._start_cleanup(guild_id, session)
        self._detach_session(guild_id, session)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await asyncio.wait({task})
            raise

    async def _announce_and_end(
        self, guild_id: int, session: GuildSession, reason: str, notice: str
    ) -> None:
        """Post why the session ends. A failed or stuck notice never keeps it alive."""
        session.fence_cleanup()  # Everything is silent before the goodbye is posted.
        try:
            async with asyncio.timeout(NOTICE_TIMEOUT_S):
                await session.send_notice(notice)
        except Exception as exc:
            logger.warning(
                "Could not post the session-ended notice for guild %s (%s).",
                guild_id,
                type(exc).__name__,
            )
        finally:
            await self._end_session(guild_id, session, reason)

    def _request_end(
        self,
        guild_id: int,
        session: GuildSession,
        reason: str,
        notice: str | None = None,
    ) -> asyncio.Task:
        """End `session` from a non-command path, tracked so unload joins it."""
        session.fence_cleanup()  # Not only once the guild lock is free.
        # A /connect that holds the lock ends the session itself and answers with this.
        session.end_notice = session.end_notice or notice

        async def run() -> None:
            async with self._session_lock(guild_id):
                if self._sessions.get(guild_id) is not session:
                    return
                if notice:
                    await self._announce_and_end(guild_id, session, reason, notice)
                else:
                    await self._end_session(guild_id, session, reason)

        task = asyncio.create_task(run())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)
        return task

    @staticmethod
    async def _safe_send(ctx: commands.Context, text: str) -> None:
        try:
            await ctx.send(text)
        except Exception:
            logger.warning("Failed to send command reply")

    def _end_session_for_error(
        self, guild_id: int, session: GuildSession, error: Exception
    ) -> asyncio.Task:
        log_unexpected(
            logger,
            "Caught unrecoverable state error in guild %s",
            guild_id,
            exc=error,
            level=logging.CRITICAL,
        )
        return self._request_end(guild_id, session, "unrecoverable state error")

    async def _handle_connect_command(self, ctx: commands.Context) -> None:
        """
        Handles the logic for connecting the bot to a voice channel.

        Any failure (False return or any exception) rolls the partial session
        back: AI provider, voice client, UI and sink are all released.

        Args:
            ctx: The command context.
        """
        if self.voice_preflight_error:
            await ctx.send(
                f"Voice is unavailable: the {self.voice_preflight_error} startup check failed "
                "(see the bot log). Install libopus (macOS: `brew install opus`), "
                "run `uv sync --frozen`, then restart the bot."
            )
            return
        prefix = Config.COMMAND_PREFIX
        guild = ctx.guild
        if guild is None:
            return
        lock = self._session_lock(guild.id)
        if guild.id in self._connecting or (
            isinstance(ctx, MenuContext) and lock.locked()
        ):
            await ctx.send("A voice change is in progress. Try again shortly.")
            return
        self._connecting[guild.id] = ctx
        try:
            async with lock:
                if self._connecting.get(guild.id) is not ctx:
                    notice = f"This `{prefix}connect` was cancelled."
                elif guild.id in self._sessions:
                    notice = f"I'm already in a session in this server. Use `{prefix}disconnect` to end it first."
                else:
                    session = self._get_or_create_session(guild)
                    notice = await self._initialize_session(ctx, guild.id, session)
                    if session.is_closed:
                        notice = notice or session.end_notice
        finally:
            if self._connecting.get(guild.id) is ctx:
                del self._connecting[guild.id]
        if notice:
            await self._safe_send(ctx, notice)

    async def _initialize_session(
        self, ctx: commands.Context, guild_id: int, session: GuildSession
    ) -> str | None:
        """Serialize connection and rollback, not delivery of the command reply."""
        success = False
        try:
            if isinstance(ctx, MenuContext):
                # Disconnect or unload can now fence this session during the ack.
                await ctx.defer(ephemeral=True)
                if session.is_closed:
                    return None
            success = await session.initialize_session(ctx)
        except StateTransitionError as e:
            log_unexpected(
                logger,
                "Caught unrecoverable state error in guild %s during connect",
                guild_id,
                exc=e,
                level=logging.CRITICAL,
            )
            return (
                "An unexpected internal error occurred. The session will now terminate."
            )
        except Exception as exc:
            log_unexpected(
                logger,
                "Unexpected error during connect in guild %s",
                guild_id,
                exc=exc,
                level=logging.ERROR,
            )
            return "Failed to start the session due to an unexpected error."
        finally:
            if not success or session.is_closed is True:
                logger.warning(
                    "Connection process failed for guild %s. Cleaning up session.",
                    guild_id,
                )
                await self._end_session(guild_id, session, "connect failed")
        if isinstance(ctx, MenuContext) and success and not session.is_closed:
            return "I joined your voice channel and posted the status card."
        return None

    # --- Voice state ---

    @commands.Cog.listener()
    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """
        Routes voice state changes to the guild's session.

        Other members' changes go to the session so it can react when the person
        recording leaves. For the bot itself, only channel changes (moved,
        disconnected, connected) are forwarded; a server mute or deafen only
        posts a notice.
        """
        bot_user = self.bot.user
        if not member.guild or bot_user is None:
            return

        session = self._sessions.get(member.guild.id)

        if member.id != bot_user.id:
            if session:
                await session.handle_member_voice_update(member, before, after)
                self._update_empty_channel_timer(member.guild)
            return

        if not session:
            return
        if after.channel is not None:
            session.notices.server_restricted(after)
        if before.channel == after.channel:
            return

        must_end = await session.handle_voice_connection_update(
            before.channel.id if before.channel else None,
            after.channel.id if after.channel else None,
        )
        if must_end is True:
            await asyncio.shield(
                self._request_end(
                    member.guild.id,
                    session,
                    "moved to another voice channel",
                    "I was moved out of the session's voice channel, so the session "
                    f"has ended. Use `{Config.COMMAND_PREFIX}connect` to start a new one.",
                )
            )
            return
        if after.channel is None:
            self._start_disconnect_timer(member.guild, session)
        # The timer notices a completed reconnect itself: this event only announces
        # the channel, before the voice handshake is done.
        self._update_empty_channel_timer(member.guild)

    # --- Voice-kick grace cleanup ---

    def _start_disconnect_timer(
        self, guild: discord.Guild, session: GuildSession
    ) -> None:
        """The bot lost its voice connection; end the session unless it comes back."""
        if guild.id in self._disconnect_timers:
            return
        logger.info(
            "Bot left voice in guild %s; ending the session in %gs unless it reconnects.",
            guild.id,
            Config.EMPTY_CHANNEL_TIMEOUT_SECONDS,
        )
        self._disconnect_timers[guild.id] = asyncio.create_task(
            self._end_if_still_disconnected(guild, session)
        )

    def _cancel_disconnect_timer(self, guild_id: int) -> None:
        task = self._disconnect_timers.pop(guild_id, None)
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _end_if_still_disconnected(
        self, guild: discord.Guild, session: GuildSession
    ) -> None:
        loop = asyncio.get_running_loop()
        timeout = Config.EMPTY_CHANNEL_TIMEOUT_SECONDS
        started = loop.time()
        notice = (
            f"I lost my voice connection and couldn't rejoin within {timeout:g} s, "
            f"so the session ended. Use `{Config.COMMAND_PREFIX}connect` to start again."
        )
        while (waited := loop.time() - started) < timeout:
            await asyncio.sleep(min(VOICE_CHECK_S, timeout - waited))
            connection = session.voice_connection
            if session.voice_ok and connection.is_connected():
                if self._disconnect_timers.get(guild.id) is asyncio.current_task():
                    del self._disconnect_timers[guild.id]
                return
            if loop.time() - started >= KICK_GRACE_S and not connection.is_registered():
                # discord.py keeps the client registered while it retries. Once it
                # is gone (kicked, channel deleted), nothing will reconnect.
                notice = (
                    "I was disconnected from the voice channel, so the session ended. "
                    f"Use `{Config.COMMAND_PREFIX}connect` to start again."
                )
                break
        async with self._session_lock(guild.id):
            if self._disconnect_timers.get(guild.id) is not asyncio.current_task():
                return
            del self._disconnect_timers[guild.id]
            if self._sessions.get(guild.id) is not session or (
                session.voice_ok and session.voice_connection.is_connected()
            ):
                return
            await self._announce_and_end(
                guild.id, session, "voice connection not restored", notice
            )

    @commands.Cog.listener()
    async def on_guild_remove(self, guild: discord.Guild) -> None:
        """The bot was removed from a guild: drop its session immediately."""
        self._connecting.pop(guild.id, None)
        if (session := self._sessions.get(guild.id)) is not None:
            session.fence_cleanup()  # A connection attempt may hold the lock.
        async with self._session_lock(guild.id):
            session = self._sessions.get(guild.id)
            if session is not None:
                await self._end_session(guild.id, session, "removed from guild")
            else:
                self._cancel_timers(guild.id)

    # --- Control-plane loss ---

    async def _control_plane_lost(
        self, guild_id: int | None, reason: str, *, channel_id: int | None = None
    ) -> None:
        if guild_id is None:
            return
        session = self._sessions.get(guild_id)
        if session is None:
            return
        ui = session.ui_manager
        if channel_id is not None and channel_id not in (
            ui.channel_id,
            ui.parent_channel_id,
        ):
            return
        session.fence_control_lost()
        await asyncio.shield(self._request_end(guild_id, session, reason))

    @commands.Cog.listener()
    async def on_guild_channel_delete(self, channel: discord.abc.GuildChannel) -> None:
        await self._control_plane_lost(
            channel.guild.id, "status channel deleted", channel_id=channel.id
        )

    @commands.Cog.listener()
    async def on_raw_thread_delete(self, payload: discord.RawThreadDeleteEvent) -> None:
        await self._control_plane_lost(
            payload.guild_id, "status thread deleted", channel_id=payload.thread_id
        )

    @commands.Cog.listener()
    async def on_guild_unavailable(self, guild: discord.Guild) -> None:
        self._connecting.pop(guild.id, None)
        await self._control_plane_lost(guild.id, "guild unavailable")

    # --- Auto-leave when the voice channel is empty ---

    @staticmethod
    def _bot_is_alone(guild: discord.Guild) -> bool:
        """True if the bot is in a voice channel with no human members."""
        if guild.voice_client is None or guild.voice_client.channel is None:
            return False
        channel = cast(discord.VoiceChannel, guild.voice_client.channel)
        bot_id = guild.me.id if guild.me else None
        for user_id in channel.voice_states:
            if user_id == bot_id:
                continue
            member = guild.get_member(user_id)
            # An uncached member is treated as a human so we never leave early.
            if member is None or not member.bot:
                return False
        return True

    def _update_empty_channel_timer(self, guild: discord.Guild) -> None:
        """Starts the auto-leave countdown when the bot is alone, cancels it otherwise."""
        if guild.id in self._sessions and self._bot_is_alone(guild):
            if guild.id not in self._empty_channel_timers:
                logger.info(
                    "Voice channel empty in guild %s; leaving in %gs unless someone joins.",
                    guild.id,
                    Config.EMPTY_CHANNEL_TIMEOUT_SECONDS,
                )
                self._empty_channel_timers[guild.id] = asyncio.create_task(
                    self._leave_if_still_alone(guild, self._sessions[guild.id])
                )
        else:
            self._cancel_empty_channel_timer(guild.id)

    def _cancel_empty_channel_timer(self, guild_id: int) -> None:
        task = self._empty_channel_timers.pop(guild_id, None)
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _leave_if_still_alone(
        self, guild: discord.Guild, session: GuildSession
    ) -> None:
        since = time.monotonic()
        try:
            while True:
                await session.board.wait_idle()
                deadline = (
                    max(since, session.board.idle_since)
                    + Config.EMPTY_CHANNEL_TIMEOUT_SECONDS
                )
                await asyncio.sleep(max(0, deadline - time.monotonic()))
                async with self._session_lock(guild.id):
                    if (
                        self._empty_channel_timers.get(guild.id)
                        is not asyncio.current_task()
                        or self._sessions.get(guild.id) is not session
                        or not self._bot_is_alone(guild)
                    ):
                        return
                    if (
                        session.board.running_count
                        or time.monotonic()
                        < session.board.idle_since
                        + Config.EMPTY_CHANNEL_TIMEOUT_SECONDS
                    ):
                        continue
                    del self._empty_channel_timers[guild.id]
                    logger.info("Leaving empty voice channel in guild %s.", guild.id)
                    await self._announce_and_end(
                        guild.id,
                        session,
                        "voice channel empty",
                        "Left the voice channel because it was empty. "
                        f"Use `{Config.COMMAND_PREFIX}connect` to start a new session.",
                    )
                    return
        finally:
            if self._empty_channel_timers.get(guild.id) is asyncio.current_task():
                del self._empty_channel_timers[guild.id]

    # --- Raw reaction / message events ---

    async def _dispatch_to_session(self, guild_id: int | None, action) -> None:
        if guild_id is None:
            return
        session = self._sessions.get(guild_id)
        if session is None:
            return
        try:
            await action(session)
        except StateTransitionError as e:
            await asyncio.shield(self._end_session_for_error(guild_id, session, e))

    @commands.Cog.listener()
    async def on_raw_reaction_add(
        self, payload: discord.RawReactionActionEvent
    ) -> None:
        await self._dispatch_to_session(
            payload.guild_id,
            lambda s: s.interaction_handler.handle_raw_reaction(payload, True),
        )

    @commands.Cog.listener()
    async def on_raw_reaction_remove(
        self, payload: discord.RawReactionActionEvent
    ) -> None:
        await self._dispatch_to_session(
            payload.guild_id,
            lambda s: s.interaction_handler.handle_raw_reaction(payload, False),
        )

    @commands.Cog.listener()
    async def on_raw_reaction_clear(
        self, payload: discord.RawReactionClearEvent
    ) -> None:
        await self._dispatch_to_session(
            payload.guild_id,
            lambda s: s.interaction_handler.handle_raw_reaction_clear(payload),
        )

    @commands.Cog.listener()
    async def on_raw_reaction_clear_emoji(
        self, payload: discord.RawReactionClearEmojiEvent
    ) -> None:
        await self._dispatch_to_session(
            payload.guild_id,
            lambda s: s.interaction_handler.handle_raw_reaction_clear_emoji(payload),
        )

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        reference = message.reference
        if (
            not message.guild
            or message.author.bot
            or message.webhook_id is not None
            or message.type is not discord.MessageType.reply
            or not reference
            or reference.type is not discord.MessageReferenceType.default
            or not reference.message_id
            or not message.content.strip()
            or message.content.startswith(Config.COMMAND_PREFIX)
        ):
            return
        session = self._sessions.get(message.guild.id)
        if not session or session.guild is not message.guild or session.is_closed:
            return
        number = session.board.reply_to(reference.message_id)
        if number is None:
            return
        reply = session.board.tell(
            number, message.content, by=message.author, source_id=message.id
        )
        if reply.accepted:
            return
        try:
            await message.reply(
                reply.text, allowed_mentions=discord.AllowedMentions.none()
            )
        except Exception as exc:
            log_unexpected(logger, "Task reply failed", exc=exc)

    async def _handle_deleted_messages(
        self, guild_id: int | None, channel_id: int, message_ids: set[int]
    ) -> None:
        if guild_id is None:
            return
        session = self._sessions.get(guild_id)
        if session is None or session.is_closed:
            return
        if not await session.interaction_handler.handle_raw_message_delete(
            guild_id, message_ids
        ):
            return
        async with self._session_lock(guild_id):
            if self._sessions.get(guild_id) is not session:
                return
            await self._end_session(guild_id, session, "status message deleted")
        channel = self.bot.get_channel(channel_id)
        if isinstance(channel, discord.abc.Messageable):
            try:
                await channel.send(
                    "The session's status message was deleted, so the session has ended. "
                    f"Use `{Config.COMMAND_PREFIX}connect` to start a new one."
                )
            except discord.DiscordException as e:
                log_unexpected(logger, "Failed to send session-ended notice", exc=e)

    @commands.Cog.listener()
    async def on_raw_message_delete(
        self, payload: discord.RawMessageDeleteEvent
    ) -> None:
        await self._handle_deleted_messages(
            payload.guild_id, payload.channel_id, {payload.message_id}
        )

    @commands.Cog.listener()
    async def on_raw_bulk_message_delete(
        self, payload: discord.RawBulkMessageDeleteEvent
    ) -> None:
        await self._handle_deleted_messages(
            payload.guild_id, payload.channel_id, set(payload.message_ids)
        )

    async def _reconcile_sessions_after_gateway_event(self, event_name: str) -> None:
        # Together, so one slow guild cannot use up another's grace period. The
        # generation is read now: by the time a read ends, the link may be lost again.
        await asyncio.gather(
            *(
                self._reconcile_session(
                    guild_id, session, event_name, session.links.generation
                )
                for guild_id, session in list(self._sessions.items())
                if not (session.is_closed or session.flags.control_lost)
            )
        )

    async def _reconcile_session(
        self, guild_id: int, session: GuildSession, event_name: str, generation: int
    ) -> None:
        reason = f"status message lost during gateway {event_name}"
        try:
            alive = await session.reconcile_after_gateway_reset(generation)
        except Exception as exc:
            log_unexpected(
                logger,
                "Gateway %s reconciliation failed in guild %s",
                event_name,
                guild_id,
                exc=exc,
                level=logging.ERROR,
            )
            # Nothing would retry, so the session would stay unverified for good.
            session.fence_control_lost()
            alive, reason = False, f"gateway {event_name} could not be verified"
        if not alive and self._sessions.get(guild_id) is session:
            self._request_end(guild_id, session, reason)

    def _end_orphaned_sessions(self) -> None:
        """READY starts a new gateway session, unlike RESUMED.

        `connect` follows it at once, `ready` only when all guilds have loaded.

        discord.py then replaces every guild and forgets every voice client, so an
        older session can neither see its members nor get its voice events.
        """
        for guild_id, ctx in list(self._connecting.items()):
            if self.bot.get_guild(guild_id) is not ctx.guild:
                del self._connecting[guild_id]
        for guild_id, session in list(self._sessions.items()):
            if session.is_closed or self.bot.get_guild(guild_id) is session.guild:
                continue
            session.fence_control_lost()
            self._request_end(
                guild_id,
                session,
                "gateway session was replaced",
                "The connection to Discord was reset, so the session ended. "
                f"Use `{Config.COMMAND_PREFIX}connect` to start again.",
            )

    @commands.Cog.listener()
    async def on_disconnect(self) -> None:
        for session in self._sessions.values():
            session.links.gateway_lost()

    @commands.Cog.listener()
    async def on_connect(self) -> None:
        self._end_orphaned_sessions()

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        self._end_orphaned_sessions()
        await self._reconcile_sessions_after_gateway_event("ready")

    @commands.Cog.listener()
    async def on_resumed(self) -> None:
        await self._reconcile_sessions_after_gateway_event("resumed")

    # --- Commands ---

    async def cog_check(self, ctx: commands.Context) -> bool:
        """Only allow-listed roles or users may control the bot.

        Anybody may hang up for themselves, even after losing access.
        """
        leaves = ctx.command is self.hangup_command and self._can_hang_up(ctx)
        return leaves or self._may_control(ctx)

    def _can_hang_up(self, ctx: commands.Context) -> bool:
        return self.session_for(ctx) is not None

    @staticmethod
    def _may_control(ctx: commands.Context) -> bool:
        author = ctx.author
        member = author if isinstance(author, discord.Member) else None
        return current_access_policy().is_allowed(
            member, Action.CONTROL, user_id=author.id
        )

    async def cog_after_invoke(self, ctx: commands.Context) -> None:
        # A connection or model change can lose the session while it waits.
        # The session itself then has nothing more to send.
        if isinstance(ctx, MenuContext) and not ctx.answered:
            await self._safe_send(ctx, "The session changed before I could finish.")

    async def cog_command_error(
        self, ctx: commands.Context, error: commands.CommandError
    ) -> None:
        """Gives users actionable feedback for common command mistakes."""
        prefix = Config.COMMAND_PREFIX
        command = ctx.command.qualified_name if ctx.command else "?"
        if isinstance(error, commands.MissingRequiredArgument):
            signature = ctx.command.signature if ctx.command else ""
            usage = f"{prefix}{command} {signature}".strip()
            hint = ""
            if command == "set":
                hint = f" Valid providers: {', '.join(self.provider_specs)}."
            await ctx.send(
                f"Missing required argument `{error.param.name}`. Usage: `{usage}`.{hint}"
            )
        elif isinstance(error, commands.UserInputError):
            await ctx.send(f"Invalid arguments. See `{prefix}help`.")
        elif isinstance(error, commands.NoPrivateMessage):
            await ctx.send("This command can only be used in a server.")
        elif isinstance(error, commands.CheckFailure):
            if isinstance(ctx, MenuContext):
                await self._safe_send(ctx, "You're not allowed to use this command.")
                return
            # Another bot may share the text prefix.
            logger.debug(
                "Ignoring command %s from user %s: access check failed.",
                command,
                ctx.author.id,
            )
        else:
            log_unexpected(
                logger,
                "Unhandled error in command %s",
                command,
                exc=error.original
                if isinstance(error, commands.CommandInvokeError)
                else error,
                level=logging.ERROR,
            )
            if isinstance(ctx, MenuContext) and not ctx.answered:
                await self._safe_send(ctx, "I couldn't finish that command.")

    @commands.hybrid_command(name="connect", ignore_extra=False)
    @commands.guild_only()
    async def connect_command(self, ctx: commands.Context) -> None:
        """Join your voice channel and post the status card."""
        await self._handle_connect_command(ctx)

    @commands.hybrid_command(name="set", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(
        provider_name="Voice model", mode="Where to run background tasks"
    )
    @app_commands.choices(mode=MODE_CHOICES)
    async def set_provider_command(
        self, ctx: commands.Context, provider_name: str, mode: str | None = None
    ) -> None:
        """Switch the voice model for everyone."""
        # Stage off the guild lock so disconnect never waits for a new provider.
        guild = ctx.guild
        if guild is None:
            return
        session = self.session_for(ctx)
        if not session:
            await ctx.send(
                "The bot is not currently in a session. "
                f"Use `{Config.COMMAND_PREFIX}connect` first."
            )
            return

        acknowledge = ctx.defer if isinstance(ctx, MenuContext) else None
        switching = session.set_provider(
            ctx, provider_name, mode, acknowledge=acknowledge
        )
        await self._switch(ctx, session, switching)

    async def _switch(
        self, ctx: commands.Context, session: GuildSession, switching: Awaitable[None]
    ) -> None:
        try:
            await switching
        except StateTransitionError as e:
            assert ctx.guild is not None  # Both commands are for servers only.
            ending = self._end_session_for_error(ctx.guild.id, session, e)
            await self._safe_send(
                ctx,
                "An unexpected internal error occurred. The session will now terminate.",
            )
            await asyncio.shield(ending)

    @set_provider_command.autocomplete("provider_name")
    async def provider_choices(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        return [
            app_commands.Choice(name=name, value=name)
            for name in usable_provider_names(self.provider_specs)
            if current.lower() in name
        ]

    def session_for(self, ctx: commands.Context) -> GuildSession | None:
        session = self._sessions.get(ctx.guild.id) if ctx.guild else None
        return session if session and session.is_closed is not True else None

    @commands.hybrid_command(name="task")
    @commands.guild_only()
    @app_commands.describe(request="Public request to send to Pi")
    async def task_command(self, ctx: commands.Context, *, request: str) -> None:
        """Give Pi a task. The voice AI sees a summary."""
        session = self.session_for(ctx)
        if not session or not (spec := session.ai_coordinator.active_spec):
            reply = f"Use `{Config.COMMAND_PREFIX}connect` first."
        elif session.flags.switching_provider:
            reply = "Wait for the switch to finish."
        elif not spec.local_tasks:
            reply = "This model does not support local tasks."
        elif session.ai_coordinator.preferences.delegation_mode == "cloud":
            reply = f"Local tasks are off. Turn them on with {Config.COMMAND_PREFIX}brain local."
        else:
            source = ctx.interaction or ctx.message
            _, reply = session.board.submit(
                source.id, request, fresh_speech=True, by=ctx.author
            )
        await ctx.send(reply)

    @commands.hybrid_command(name="say")
    @commands.guild_only()
    @app_commands.describe(text="Message for the shared voice conversation")
    async def say_command(self, ctx: commands.Context, *, text: str) -> None:
        """Type to the voice AI. Everyone in the voice channel hears the answer."""
        session = self.session_for(ctx)
        if not session:
            await ctx.send(f"Use `{Config.COMMAND_PREFIX}connect` first.")
        elif session.flags.switching_provider:
            await ctx.send("Wait for the switch to finish.")
        elif (
            not (desk := session.live.desk)
            or not desk.call.provider.capabilities.typed_input
        ):
            await ctx.send("This model can't read typed messages. Use /task or speak.")
        else:
            await desk.say(ctx, text)

    @commands.hybrid_command(name="tell")
    @commands.guild_only()
    @app_commands.describe(
        number="Task number on the card", text="Public change to send to Pi"
    )
    async def tell_command(
        self, ctx: commands.Context, number: int, *, text: str
    ) -> None:
        """Add to or correct a running task. The change appears on Discord."""
        session = self.session_for(ctx)
        if not session:
            await ctx.send("There are no active tasks.")
            return
        source = ctx.interaction or ctx.message
        reply = session.board.tell(number, text, by=ctx.author, source_id=source.id)
        await ctx.send(reply.text)

    @commands.hybrid_command(name="cancel", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(number="Task number on the card; leave blank to choose")
    async def cancel_command(
        self, ctx: commands.Context, number: int | None = None
    ) -> None:
        """Stop a task by number, or choose one."""
        session = self.session_for(ctx)
        if not session or not (jobs := session.board.jobs()):
            await ctx.send("There are no active tasks.")
            return
        if number is None:
            if len(jobs) > 1:
                await ctx.send(
                    "Which task should stop?",
                    view=CancelPicker(session, private=isinstance(ctx, MenuContext)),
                )
                return
            number = next(iter(jobs))[0]
        if session.board.cancel(number, ctx.author):
            await ctx.send(f"Stopping task {number}. What it already did stays done.")
        else:
            await ctx.send(f"No active task {number}.")

    @commands.hybrid_command(name="brain", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(mode="Where to run background tasks")
    @app_commands.choices(mode=MODE_CHOICES)
    async def brain_command(
        self, ctx: commands.Context, mode: str | None = None
    ) -> None:
        """Show or change where background tasks run."""
        session = self.session_for(ctx)
        if not session or not session.ai_coordinator.active_spec:
            await ctx.send(f"Use `{Config.COMMAND_PREFIX}connect` first.")
            return
        if mode is not None:
            acknowledge = ctx.defer if isinstance(ctx, MenuContext) else None
            switching = session.switcher.set_brain(ctx, mode, acknowledge=acknowledge)
            await self._switch(ctx, session, switching)
            return
        prefs = session.ai_coordinator.preferences
        spec = session.ai_coordinator.active_spec
        modes = DELEGATION_MODES if spec.local_tasks else ("cloud",)
        await ctx.send(
            f"Background tasks: {prefs.delegation_mode}. Available: {', '.join(modes)}."
        )

    @commands.hybrid_command(name="settings", ignore_extra=False)
    @commands.guild_only()
    async def settings_command(self, ctx: commands.Context) -> None:
        """Show this session's settings and tasks."""
        session = self.session_for(ctx)
        if not session or not (spec := session.ai_coordinator.active_spec):
            await ctx.send(f"Use `{Config.COMMAND_PREFIX}connect` first.")
            return
        coord = session.ai_coordinator
        pi = ""
        mode = coord.preferences.delegation_mode
        hint = _task_hint(spec)
        if mode == "cloud" and spec.local_tasks:
            hint = f"enable local tasks with `{Config.COMMAND_PREFIX}brain local`"
        if mode == "local":
            configured = coord.active_pi_launch and (
                Config.TASK_APPROVAL == "off" or session.board.owner_known
            )
            pi = (
                f"Pi: {'configured' if configured else 'unavailable'} · approval: {Config.TASK_APPROVAL}"
                f" · Pi profile: {'custom' if Config.PI_AGENT_DIR else 'default'}"
                f" · Clean context: {'on' if Config.PI_CLEAN_CONTEXT else 'off'}\n"
            )
        idle = f"Idle {Config.LIVE_WINDOW_IDLE_SECONDS:g}s"
        timers = f"{idle} after the wake word" + (
            f" · Auto-release after {PTT_SILENCE_S}s of silence"
            if spec.manual_turns
            else f", {Config.LIVE_BUTTON_IDLE_SECONDS:g}s after Join"
        )
        await ctx.send(
            f"**{spec.name}** · {spec.vendor_label}\n"
            f"Background tasks: {mode} · {hint}\n"
            f"{timers}\n"
            f"{pi}Tasks: {session.board.running_count} running, {len(session.board.jobs()) - session.board.running_count} waiting"
            f" · limit {Config.PI_MAX_JOBS_PER_GUILD} · {Config.PI_JOB_TIMEOUT_S:g}s each"
            f" · Cards: {'configured channel' if Config.TASK_CARD_CHANNEL else 'status channel'}"
        )

    @commands.hybrid_command(name="help", ignore_extra=False)
    @commands.guild_only()
    async def help_command(self, ctx: commands.Context) -> None:
        """Show voice commands and models."""
        ptt = Config.REACTION_TRIGGER_PTT
        prefix = Config.COMMAND_PREFIX
        chat = "" if prefix == "/" else f"In chat, replace `/` with `{prefix}`.\n"
        providers = "\n".join(
            f"• `{s.name}` · {s.vendor_label} · "
            + (
                f"release {ptt} to ask"
                if s.manual_turns
                else "one call for everybody, press Join on the card"
            )
            + f" · {_task_hint(s)}"
            for s in self.provider_specs.values()
        )
        await ctx.send(
            "**Voice / 语音**  `/connect` join · `/disconnect` leave · `/hangup` leave the call or end only your turn · `/clear` forget the shared conversation\n"
            "`/set <provider> [cloud|local]` · `/brain [cloud|local]` · `/settings` · `/help`\n"
            f"{chat}{providers}\n"
            "`/say <text>` ask in a shared call without turning on your mic · "
            "`/task <request>` give Pi a public task in local mode\n"
            f"After {PTT_SILENCE_S}s of silence I release {ptt} for you and ask only if you spoke. "
            "If still lit, remove it and add it again to speak. Anyone can interrupt an answer.\n"
            "Switching between shared models keeps everyone in. Otherwise start a new call.\n"
            "One agreement covers all configured models and local tasks for this session. "
            "Earlier words stay after you leave. Ask for details in text; everyone in the status channel can read them.\n"
            f"To hear a result, use Join or '{wake_word_name()}' on a model that reads results aloud. "
            "After a silence timeout, I can return to tell the channel without sending your voice. "
            "Leave or `/hangup` opts you out. "
            "Pi can run commands on the host. "
            "To change a running task, reply to its card or use `/tell <number> <text>`. "
            "Changes are public. In owner mode only the owner can make them. "
            "Tasks continue after hangup. Use `/cancel [number]` or Cancel on a card. Disconnect stops them all."
        )

    @commands.hybrid_command(name="hangup", ignore_extra=False)
    @commands.guild_only()
    async def hangup_command(self, ctx: commands.Context) -> None:
        """Leave the call or end your turn and opt out of spoken task results."""
        session = self.session_for(ctx)
        if session is None:
            await ctx.send(
                "The bot is not currently in a session. "
                f"Use `{Config.COMMAND_PREFIX}connect` first."
            )
            return
        await session.live.hangup_live_window(ctx)

    @commands.hybrid_command(name="clear", ignore_extra=False)
    @commands.guild_only()
    async def clear_command(self, ctx: commands.Context) -> None:
        """Forget the shared conversation, and end a call that knows it."""
        session = self.session_for(ctx)
        if session is None:
            await ctx.send(f"Use `{Config.COMMAND_PREFIX}connect` first.")
            return
        await session.live.clear_history(ctx)

    @commands.hybrid_command(name="disconnect", ignore_extra=False)
    @commands.guild_only()
    async def disconnect_command(self, ctx: commands.Context) -> None:
        """End the session, stop all tasks and leave voice."""
        guild = ctx.guild
        if guild is None:
            return
        # The session lock may be held by a connection or teardown. Fence
        # the observed generation now, never a replacement found after waiting.
        cancelled = self._connecting.pop(guild.id, None) is not None
        unfinished = f"Cancelled the unfinished `{Config.COMMAND_PREFIX}connect`."
        session = self._sessions.get(guild.id)
        if session is None:
            await ctx.send(
                unfinished
                if cancelled
                else "The bot is not currently in a session in this server."
            )
            return
        had_tasks = bool(session.board.jobs())
        session.fence_cleanup()
        ours = False  # Or whoever held the lock ended the session.
        error = None
        try:
            if isinstance(ctx, MenuContext):
                await ctx.defer(ephemeral=True)
            async with self._session_lock(guild.id):
                if ours := self._sessions.get(guild.id) is session:
                    error = await self._end_session(
                        guild.id, session, "disconnect command"
                    )
        finally:
            # Neither a failed acknowledgement nor cancellation while queued
            # may strand a fenced session.
            if self._sessions.get(guild.id) is session:
                self._request_end(guild.id, session, "interrupted disconnect")
        if not ours:
            if cancelled:
                await ctx.send(unfinished)
        elif isinstance(error, StateTransitionError):
            await ctx.send(
                "An unexpected internal error occurred during cleanup. "
                "The session has been forcefully removed."
            )
        elif error is not None:
            await ctx.send(
                "An error occurred during cleanup. The session has been forcefully removed."
            )
        elif had_tasks:
            await ctx.send("Session ended. All tasks stopped.")
        elif isinstance(ctx, MenuContext):
            await ctx.send("Session ended.")
