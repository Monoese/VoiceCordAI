"""One task board and at most one voice session per guild."""

import asyncio
import json
import logging
import weakref
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from typing import Any, cast

import discord
from discord import app_commands
from discord.ext import commands
from discord.ext.commands.view import StringView

from src.ai_services.registry import ProviderSpec, removed_provider_hint
from src.bot.session.call_card import duration
from src.bot.session import past_cards
from src.bot.session.provider_switcher import IN_PROGRESS
from src.bot.tasks.task_cards import stopping
from src.bot.tasks.task_board import TaskBoard, PI_UNAVAILABLE
from src.bot.tasks.task_store import TaskStore, Saved, MIGRATIONS
from src.storage import Database, DatabaseBusy, joined
from src.bot.tasks.task_retention import Expiry
from src.bot.tasks.task_buttons import TaskButton, expired
from src.ai_services.harness import PiLaunch
from src.bot.tasks.task_sleep import TaskModal
from src.bot.tasks.task_materials import (
    UNREADABLE,
    call_text,
    snapshot as message_snapshot,
)
from src.bot.settings import DENIED, GuildConfig, load
from src.bot.settings_ui import Panel, notification, summary
from src.bot.session.guild_session import GuildSession
from src.bot.session.notices import RECEIPT_S, receipt, wake_word_name, discord_length
from src.config.config import Config
from src.core.preferences import GuildSettings
from src.core.tasks import DELEGATION_MODES
from src.exceptions import ConfigurationError, StateTransitionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected


logger = get_logger(__name__)

KICK_GRACE_S = 3.0
VOICE_CHECK_S = 1.0
NOTICE_TIMEOUT_S = 10.0
PUBLIC_COMMANDS = {"set", "clear", "disconnect"}
NO_TASKS = "There are no active tasks."
TASK_ENDED = "Task ended or access denied."
CONNECTING = "Still connecting. Try again shortly."
CANCELLED = "Connection cancelled."
UNFINISHED = "I couldn’t finish that. Check the card before repeating it."


def _connect_first() -> str:
    return f"Join voice and use `{Config.COMMAND_PREFIX}connect` first."


def _ending(reason: str) -> str:
    return f"Session ended: {reason}. Pi tasks continue. Use `{Config.COMMAND_PREFIX}connect` to start again."


def _connected(session: GuildSession, *, already: bool = False) -> str:
    if not (card := session.ui_manager.standby_message):
        return CONNECTING
    link = f"[Open voice controls]({card.jump_url})."
    if already and not session.flags.voice_ok:
        return link
    return ("Already in voice. " if already else "Ready. ") + link


def _controls(session: GuildSession, zh: bool = False) -> str:
    card = session.ui_manager.standby_message
    spec = session.ai_coordinator.active_spec
    label = "语音控制卡" if zh else "Voice controls"
    return f"[{label}]({card.jump_url}) · {spec.label}" if card and spec else ""


class MenuContext(commands.Context):
    """Track the answer separately from Discord's initial acknowledgement."""

    answered = False

    @property
    def private(self) -> bool:
        return self.command is None or self.command.name not in PUBLIC_COMMANDS

    async def defer(self, *, ephemeral: bool = False) -> None:
        await super().defer(ephemeral=self.private)

    async def send(self, content: str | None = None, **kwargs: Any) -> discord.Message:
        # Never call Context.send: it checks expiry again and can post publicly.
        interaction = self.interaction
        if interaction is None or interaction.is_expired():
            raise discord.ClientException("Menu command expired")
        kwargs.setdefault("ephemeral", self.private)
        self.answered = True
        if interaction.response.is_done():
            return await _followup(interaction, content or "", **kwargs)
        response = await interaction.response.send_message(content=content, **kwargs)
        if isinstance(response.resource, discord.InteractionMessage):
            return response.resource
        return await interaction.original_response()


async def _followup(
    interaction: discord.Interaction, content: str, **kwargs: Any
) -> discord.Message:
    delay = kwargs.pop("delete_after", None)
    message = await interaction.followup.send(content=content, wait=True, **kwargs)
    if delay is not None:
        with suppress(Exception):
            await message.delete(delay=delay)
    return message


async def _private(interaction: discord.Interaction, text: str) -> None:
    if interaction.response.is_done():
        await _followup(interaction, text, ephemeral=True, delete_after=RECEIPT_S)
    else:
        await interaction.response.send_message(
            text, ephemeral=True, delete_after=RECEIPT_S
        )


def _stop_all(
    board: TaskBoard, member: discord.Member | discord.User, rounds: dict[int, object]
) -> str:
    count = sum(board.cancel(n, member, token=token) for n, token in rounds.items())
    return (
        f"Stopping {count} task(s). Earlier actions can’t be undone."
        if count
        else TASK_ENDED
    )


class CancelPicker(discord.ui.View):
    def __init__(self, board: TaskBoard):
        super().__init__(timeout=90)
        self.message: discord.Message | None = None
        self.board = board
        self.rounds: dict[int, object] = {}
        for job in board.jobs():
            self.rounds[job.number] = job.token
            self.choose.add_option(
                label=f"{job.label} · {job.state}", value=str(job.number)
            )
        self.choose.add_option(label=f"Stop all ({len(self.rounds)})", value="all")

    async def on_timeout(self) -> None:
        if self.message:
            try:
                await self.message.delete()
            except discord.HTTPException:
                pass
            except Exception as exc:
                log_unexpected(logger, "Task picker cleanup failed", exc=exc)

    @discord.ui.select(placeholder="Choose a task to stop")
    async def choose(
        self, interaction: discord.Interaction, select: discord.ui.Select
    ) -> None:
        if select.values[0] == "all":
            text = _stop_all(self.board, interaction.user, self.rounds)
        else:
            number = int(select.values[0])
            stopped = self.board.cancel(
                number, interaction.user, token=self.rounds[number]
            )
            text = stopping(number) if stopped else TASK_ENDED
        await interaction.response.send_message(
            text, ephemeral=True, delete_after=RECEIPT_S
        )

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task picker unavailable", exc=error)


class VoiceCog(commands.Cog):
    """
    Route task commands to the server's board even when nobody is in voice.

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
        self._boards: dict[int, TaskBoard] = {}
        self._menus: list[app_commands.ContextMenu] = []
        self._gateway_ready = False
        self._closing = False
        self._database: Database | None = None
        self._configs: dict[int, GuildConfig] = {}
        self._initializing: asyncio.Task[None] | None = None
        self._loaded = False
        self._gateway_epoch = 0
        self._launches: dict[int, PiLaunch] = {}
        self._store: TaskStore | None = None
        self._expiry: Expiry | None = None
        self._maintenance: asyncio.Task[None] | None = None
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

    async def cog_load(self) -> None:
        try:
            for menu in (
                app_commands.ContextMenu(name="Give to Pi", callback=self.give_to_pi),
                app_commands.ContextMenu(name="Give to AI", callback=self.give_to_ai),
            ):
                self.bot.tree.add_command(menu)
                self._menus.append(menu)
            self.bot.add_dynamic_items(TaskButton)
        except Exception:
            self._remove_menus()
            raise
        try:
            data = await asyncio.to_thread(Config.data_path)
            self._database = await Database.open(data, MIGRATIONS)
        except DatabaseBusy:
            self._remove_menus()
            raise ConfigurationError(
                "Another bot is using this database. Stop it or choose another DATA_DIR."
            ) from None
        except Exception as exc:
            log_unexpected(
                logger,
                "Database unavailable; owner-only voice, Pi disabled. Check DATA_DIR.",
                exc=exc,
            )

    def _remove_menus(self) -> None:
        for menu in self._menus:
            if self.bot.tree.get_command(menu.name, type=menu.type) is menu:
                self.bot.tree.remove_command(menu.name, type=menu.type)
        self._menus.clear()

    def _message_board(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> TaskBoard | None:
        # Context menus don't run cog_check. The target author isn't the actor.
        gid = interaction.guild_id
        board = self._boards.get(gid) if gid else None
        if (
            not board
            or self._closing
            or not board.access.available()
            or board.access.guild is not message.guild
            or interaction.guild is not message.guild
            or message.channel.id != interaction.channel_id
            or not board.settings.allows(interaction.user.id)
        ):
            return None
        return board

    @app_commands.guild_only()
    async def give_to_pi(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        board = self._message_board(interaction, message)
        if not board:
            return await _private(interaction, DENIED)
        gid, actor, channel_id = (
            board.access.guild_id,
            interaction.user.id,
            message.channel.id,
        )
        if reason := board.new_task_refusal(channel_id):
            return await _private(interaction, reason)
        materials = message_snapshot(message)
        if isinstance(materials, str):
            return await _private(interaction, materials)
        admission = board.task_admission

        def proceed(action: discord.Interaction, text: str) -> str:
            channel = action.channel
            if (
                self._boards.get(gid) is not board
                or self._closing
                or action.guild_id != gid
                or action.user.id != actor
                or action.channel_id != channel_id
                or not isinstance(channel, discord.abc.Messageable)
                or not board.access.available()
                or not board.settings.allows(actor)
            ):
                return DENIED
            if error := board.new_task_refusal(channel_id):
                return error
            if admission is not board.task_admission:
                return "Pi changed. Use Give to Pi again."
            return board.submit(
                action.id,
                text,
                fresh_speech=True,
                by=action.user,
                channel=channel,
                materials=materials,
            )[1]

        await interaction.response.send_modal(
            TaskModal("Give to Pi · Public task", proceed, materials=True)
        )

    @app_commands.guild_only()
    async def give_to_ai(
        self, interaction: discord.Interaction, message: discord.Message
    ) -> None:
        if not self._message_board(interaction, message):
            return await _private(interaction, DENIED)
        content, files = call_text(message)
        if not content:
            return await _private(
                interaction,
                "AI in the call can’t open files. Use Give to Pi."
                if files
                else UNREADABLE,
            )
        author = json.dumps(message.author.display_name, ensure_ascii=False)
        text = f"Message from {author}: {content}"
        if len(text.encode()) > 1000:
            return await _private(
                interaction, "Over the 1,000 bytes allowed in a call. Use Give to Pi."
            )

        async def acknowledge() -> None:
            await interaction.response.defer(ephemeral=True, thinking=True)

        try:
            answer = await self._say(
                self.session_for(interaction), interaction.user.id, text, acknowledge
            )
        except Exception as exc:
            log_unexpected(logger, "Call message failed", exc=exc)
            answer = "I can’t confirm delivery. I won’t resend it."
        await _private(interaction, answer)

    def _config(self, gid: int) -> GuildConfig:
        if gid not in self._configs:
            self._configs[gid] = GuildConfig(
                gid,
                lambda id: self.bot.get_guild(id),
                self.task_owner_id,
                self._database if self._loaded else None,
                changed=lambda actor, old, new: self._published(gid, actor, old, new),
                stop_pi=lambda: self.board_for(gid).stop_admission(),
            )
        return self._configs[gid]

    def _published(
        self, gid: int, actor: int, old: GuildSettings, new: GuildSettings
    ) -> None:
        if board := self._boards.get(gid):
            board.settings_changed(
                old.TASK_APPROVAL != new.TASK_APPROVAL, old.ACCESS != new.ACCESS
            )
        session = self._sessions.get(gid)
        if old.ACCESS != new.ACCESS:
            if session:
                self._recheck_access(session.guild)
            if (ctx := self._connecting.get(gid)) and not self._config(gid).allows(
                ctx.author.id
            ):
                self._connecting.pop(gid, None)
        if (
            session
            and session.ui_manager.standby_message
            and old != new
            and self._config(gid).database
        ):
            session.notices.spawn_notice(notification(actor, old, new), keep=True)

    async def _initialize(self, guilds: tuple[int, ...]) -> None:
        self._store = TaskStore(Config.PI_WORKDIR)
        db = self._database
        if db:
            try:
                snapshots = await db.transaction(lambda conn: load(conn, guilds))
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Settings unavailable; owner-only voice, Pi disabled.",
                    exc=exc,
                )
                await db.aclose()
                self._database = None
            else:
                try:
                    previous = await db.transaction(past_cards.previous)
                    if previous:
                        cleanup = asyncio.create_task(
                            past_cards.retire(self.bot, db, previous)
                        )
                        self._cleanup_tasks.add(cleanup)
                        cleanup.add_done_callback(self._cleanup_tasks.discard)
                except Exception as exc:
                    log_unexpected(logger, "Could not load old voice messages", exc=exc)
                for gid, snapshot in snapshots.items():
                    config = self._config(gid)
                    config.current, config.invalid = snapshot
                    config.database = db
                try:
                    work = await asyncio.to_thread(Config.resolve_pi_workdir)
                    self._store = await TaskStore.attach(work, db)
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Pi unavailable: check PI_WORKDIR and jobs lock",
                        exc=exc,
                    )
        if self._store.valid and not self._closing:
            local = [
                gid
                for gid, c in self._configs.items()
                if c.current.DELEGATION_MODE == "local"
            ]
            if local:
                try:
                    launch = await TaskBoard.preflight()
                except ConfigurationError:
                    logger.warning(
                        "Pi unavailable. Try /set local after fixing the host setup."
                    )
                else:
                    self._launches = dict.fromkeys(local, launch)
            if not self._closing:
                self._expiry = Expiry(self._store, self._expired)
                self._maintenance = asyncio.create_task(self._expiry.run())
        self._loaded = True

    def _expired(self, saved: Saved) -> None:
        if board := self._boards.get(saved.guild_id):
            board.expire(saved)

    async def task_button(self, key: str, interaction: discord.Interaction) -> None:
        if interaction.guild_id and (board := self._boards.get(interaction.guild_id)):
            await board.dispatch_button(key, interaction)
        else:
            await expired(interaction)

    def board_for(self, guild_id: int) -> TaskBoard:
        if self._closing:
            raise commands.CheckFailure()
        if guild_id not in self._boards:
            board = TaskBoard(
                self._config(guild_id),
                None,
                ready=self._gateway_ready,
                store=self._store,
            )
            if launch := self._launches.pop(guild_id, None):
                board.use(launch)
            self._boards[guild_id] = board
        return self._boards[guild_id]

    def _remove_board(self, guild_id: int) -> asyncio.Task | None:
        if board := self._boards.pop(guild_id, None):
            board.close_sync()
            task = asyncio.create_task(board.aclose())
            self._cleanup_tasks.add(task)
            task.add_done_callback(self._cleanup_tasks.discard)
            return task
        return None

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
                board=self.board_for(guild.id),
            )
            session.on_session_lost = lambda reason, gid=guild.id, s=session: (
                self._request_end(
                    gid, s, reason, _ending("I couldn’t recover the session")
                )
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
        self._closing = True
        self._remove_menus()
        if self._expiry and self._maintenance:
            self._expiry.stopping.set()
            self._cleanup_tasks.add(self._maintenance)
            self._maintenance.add_done_callback(self._cleanup_tasks.discard)
        self._connecting.clear()
        for guild_id in tuple(self._boards):
            self._remove_board(guild_id)
        # Fence every guild before yielding. The same guild lock as /connect
        # protects final cleanup from a late voice join or status send.
        for guild_id, session in tuple(self._sessions.items()):
            self._request_end(guild_id, session, "cog unload")
        # A finished task stays in the set until its callback runs. Awaiting only
        # those would never let the loop run it.
        cancelled = False
        while tasks := [t for t in self._cleanup_tasks if not t.done()]:
            try:
                await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
            except asyncio.CancelledError:
                cancelled = True
        self.bot.remove_dynamic_items(TaskButton)
        if self._store:
            close = asyncio.create_task(self._store.aclose())
            while not close.done():
                try:
                    await asyncio.shield(close)
                except asyncio.CancelledError:
                    cancelled = True
            close.result()
        if self._database:
            await joined(asyncio.create_task(self._database.aclose()))
        if cancelled:
            raise asyncio.CancelledError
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
    async def _safe_send(
        ctx: commands.Context, text: str, *, keep: bool = False
    ) -> None:
        try:
            if keep:
                await ctx.send(text)
            else:
                await receipt(ctx, text)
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
            await receipt(
                ctx,
                f"Voice is unavailable: the {self.voice_preflight_error} startup check failed "
                "(see the bot log). Install libopus (macOS: `brew install opus`), "
                "run `uv sync --frozen`, then restart the bot.",
            )
            return
        guild = ctx.guild
        if guild is None:
            return
        lock = self._session_lock(guild.id)
        if guild.id in self._connecting or (
            isinstance(ctx, MenuContext) and lock.locked()
        ):
            await receipt(ctx, CONNECTING)
            return
        keep = False
        self._connecting[guild.id] = ctx
        try:
            async with lock:
                if self._connecting.get(guild.id) is not ctx:
                    notice = CANCELLED
                elif guild.id in self._sessions:
                    notice = _connected(self._sessions[guild.id], already=True)
                else:
                    session = self._get_or_create_session(guild)
                    notice = await self._initialize_session(ctx, guild.id, session)
                    if session.is_closed and not notice:
                        notice = session.end_notice
                        keep = True
        finally:
            if self._connecting.get(guild.id) is ctx:
                del self._connecting[guild.id]
        if notice:
            await self._safe_send(ctx, notice, keep=keep)

    async def _initialize_session(
        self, ctx: commands.Context, guild_id: int, session: GuildSession
    ) -> str | None:
        """Serialize connection and rollback, not delivery of the command reply."""
        success = False
        try:
            if isinstance(ctx, MenuContext):
                # Disconnect or unload can now fence this session during the ack.
                await ctx.defer()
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
            return UNFINISHED
        except Exception as exc:
            log_unexpected(
                logger,
                "Unexpected error during connect in guild %s",
                guild_id,
                exc=exc,
                level=logging.ERROR,
            )
            return UNFINISHED
        finally:
            if not success or session.is_closed is True:
                logger.warning(
                    "Connection process failed for guild %s. Cleaning up session.",
                    guild_id,
                )
                await self._end_session(guild_id, session, "connect failed")
        if isinstance(ctx, MenuContext) and success and not session.is_closed:
            return _connected(session)
        return None

    def _recheck_access(self, guild: discord.Guild) -> None:
        session = self._sessions.get(guild.id)
        if session and session.guild is guild and not session.is_closed:
            session.live.recheck_access()

    @commands.Cog.listener()
    async def on_member_update(
        self, before: discord.Member, after: discord.Member
    ) -> None:
        self._recheck_access(after.guild)

    @commands.Cog.listener()
    async def on_member_remove(self, member: discord.Member) -> None:
        self._recheck_access(member.guild)

    @commands.Cog.listener()
    async def on_guild_role_delete(self, role: discord.Role) -> None:
        self._recheck_access(role.guild)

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
                    _ending("I was moved"),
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
        notice = _ending(f"I couldn’t rejoin voice in {duration(timeout)}")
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
                notice = _ending("I was disconnected")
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
        cleanup = self._remove_board(guild.id)
        self._connecting.pop(guild.id, None)
        if (session := self._sessions.get(guild.id)) is not None:
            session.fence_cleanup()  # A connection attempt may hold the lock.
        async with self._session_lock(guild.id):
            session = self._sessions.get(guild.id)
            if session is not None:
                await self._end_session(guild.id, session, "removed from guild")
            else:
                self._cancel_timers(guild.id)
        if cleanup:
            await asyncio.shield(cleanup)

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

    async def _restore_tasks(self, guild: discord.Guild) -> None:
        if self._closing or not self._loaded or not self._store or guild.unavailable:
            return
        board = self.board_for(guild.id)
        task = asyncio.create_task(board.restore())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)
        await asyncio.shield(task)

    @commands.Cog.listener()
    async def on_guild_join(self, guild: discord.Guild) -> None:
        await self._restore_tasks(guild)

    @commands.Cog.listener()
    async def on_guild_available(self, guild: discord.Guild) -> None:
        if board := self._boards.get(guild.id):
            board.access.gateway(self._gateway_ready)
        if self._gateway_ready:
            await self._restore_tasks(guild)

    @commands.Cog.listener()
    async def on_guild_unavailable(self, guild: discord.Guild) -> None:
        if board := self._boards.get(guild.id):
            board.access.gateway(False)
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
        try:
            await asyncio.sleep(Config.EMPTY_CHANNEL_TIMEOUT_SECONDS)
            async with self._session_lock(guild.id):
                if (
                    self._empty_channel_timers.get(guild.id)
                    is not asyncio.current_task()
                    or self._sessions.get(guild.id) is not session
                    or not self._bot_is_alone(guild)
                ):
                    return
                del self._empty_channel_timers[guild.id]
                logger.info("Leaving empty voice channel in guild %s.", guild.id)
                await self._end_session(guild.id, session, "voice channel empty")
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
            or (not message.content.strip() and not message.attachments)
            or (
                message.content.startswith(Config.COMMAND_PREFIX)
                and StringView(
                    message.content.removeprefix(Config.COMMAND_PREFIX)
                ).get_word()
                in self.bot.all_commands
            )
        ):
            return
        board = self._boards.get(message.guild.id)
        if not board or board.access.guild is not message.guild:
            return
        reply = None
        if (
            message.type is discord.MessageType.reply
            and reference
            and reference.type is discord.MessageReferenceType.default
            and reference.message_id
        ):
            reply = board.reply_to(reference.message_id, message)
        elif message.type is not discord.MessageType.default or reference is not None:
            return
        if reply is not None:
            if reply.accepted:
                return
        elif self.bot.user:
            words = message.content.split(maxsplit=1)
            if not words or words[0] not in (
                f"<@{self.bot.user.id}>",
                f"<@!{self.bot.user.id}>",
            ):
                return
            if (
                reference
                and isinstance(reference.resolved, discord.Message)
                and reference.resolved.author.id == self.bot.user.id
            ):
                # Never turn an evicted task note or old question into a new job.
                return
            reply = board.mentioned(message, words[1] if len(words) > 1 else "")
            if not reply or (reply.accepted and board.thread_task(message.channel.id)):
                return
        else:
            return
        try:
            await message.reply(
                reply.text,
                allowed_mentions=discord.AllowedMentions.none(),
                delete_after=RECEIPT_S,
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
                await channel.send(_ending("the control card was deleted"))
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
            self._request_end(
                guild_id, session, reason, _ending("I couldn’t recover the session")
            )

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
                _ending("Discord reset the connection"),
            )

    def _gateway(self, ready: bool) -> None:
        self._gateway_epoch += 1
        self._gateway_ready = ready
        for board in self._boards.values():
            board.access.gateway(ready)

    @commands.Cog.listener()
    async def on_disconnect(self) -> None:
        self._gateway(False)
        for session in self._sessions.values():
            session.links.gateway_lost()

    @commands.Cog.listener()
    async def on_connect(self) -> None:
        self._gateway(False)
        self._end_orphaned_sessions()

    @commands.Cog.listener()
    async def on_ready(self) -> None:
        if self._closing:
            return
        if not self._loaded:
            epoch = self._gateway_epoch
            if not self._initializing:
                guilds = tuple(g.id for g in self.bot.guilds)
                task = self._initializing = asyncio.create_task(
                    self._initialize(guilds)
                )
                self._cleanup_tasks.add(task)
                task.add_done_callback(self._cleanup_tasks.discard)
            await joined(self._initializing)
            if self._closing or epoch != self._gateway_epoch:
                return
        for guild_id in tuple(self._boards):
            if self.bot.get_guild(guild_id) is None:
                self._remove_board(guild_id)
        self._gateway(True)
        self._end_orphaned_sessions()
        await self._reconcile_sessions_after_gateway_event("ready")
        if self._store:
            await asyncio.gather(*(self._restore_tasks(g) for g in self.bot.guilds))

    @commands.Cog.listener()
    async def on_resumed(self) -> None:
        self._gateway(True)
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

    def _may_control(self, ctx: commands.Context) -> bool:
        if not ctx.guild or self._closing or not self._loaded:
            return False
        return self._config(ctx.guild.id).allows(ctx.author.id)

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
        if isinstance(ctx, MenuContext) and ctx.answered:
            return
        if isinstance(error, commands.UserInputError):
            signature = ctx.command.signature if ctx.command else ""
            usage = f"{prefix}{command} {signature}".strip()
            await receipt(ctx, f"Try `{usage}`. See `{prefix}help`.")
        elif isinstance(error, commands.NoPrivateMessage):
            await receipt(ctx, "This command can only be used in a server.")
        elif isinstance(error, commands.CheckFailure):
            if isinstance(ctx, MenuContext):
                await ctx.send(
                    DENIED,
                    ephemeral=True,
                    delete_after=RECEIPT_S,
                )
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
            await self._safe_send(ctx, UNFINISHED)

    @commands.hybrid_command(name="connect", ignore_extra=False)
    @commands.guild_only()
    async def connect_command(self, ctx: commands.Context) -> None:
        """Bring the bot to voice or find the current controls."""
        await self._handle_connect_command(ctx)

    @commands.hybrid_command(name="set", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(
        model="Shared call model", tasks="Allow new Pi tasks on the host"
    )
    @app_commands.choices(
        tasks=[
            app_commands.Choice(name="Pi off", value="cloud"),
            app_commands.Choice(name="Pi on · runs host commands", value="local"),
        ]
    )
    async def set_provider_command(
        self, ctx: commands.Context, model: str | None = None, tasks: str | None = None
    ) -> None:
        """Change the model or Pi tasks for everyone. This may interrupt the call."""
        if (
            not isinstance(ctx, MenuContext)
            and tasks is None
            and model
            and model.lower() in DELEGATION_MODES
        ):
            model, tasks = None, model
        await self._switch(ctx, model, tasks)

    @commands.command(name="brain", hidden=True, ignore_extra=False)
    @commands.guild_only()
    async def brain_command(
        self, ctx: commands.Context, mode: str | None = None
    ) -> None:
        if mode is None:
            await self._settings(ctx)
        else:
            await self._switch(ctx, None, mode)

    async def _switch(
        self, ctx: commands.Context, model: str | None, tasks: str | None
    ) -> None:
        if model is None and tasks is None:
            prefix = Config.COMMAND_PREFIX
            await receipt(
                ctx,
                f"Use `{prefix}set <model> [cloud|local]`, `{prefix}set local` or `{prefix}set cloud`.",
            )
            return
        if model and (hint := removed_provider_hint(model)):
            await receipt(ctx, hint)
            return
        session = self.session_for(ctx)
        acknowledge = ctx.defer if isinstance(ctx, MenuContext) else None
        if not session:
            assert ctx.guild
            board = self.board_for(ctx.guild.id)
            if model:
                model = model.lower()
                spec = self.provider_specs.get(model)
                if not spec or not spec.is_usable():
                    await receipt(ctx, "Choose an available model with `/set`.")
                    return
            error = await board.configure(
                ctx.author.id, tasks.lower() if tasks else None, model, acknowledge
            )
            text = "Pi on." if board.runner else "Pi off. Existing tasks continue."
            if model:
                text = f"Saved {model} for the next /connect. {text}"
            await receipt(ctx, error or text)
            return
        try:
            if model is None:
                assert tasks is not None
                await session.switcher.set_brain(ctx, tasks, acknowledge=acknowledge)
            else:
                await session.set_provider(ctx, model, tasks, acknowledge=acknowledge)
        except StateTransitionError as e:
            assert ctx.guild is not None
            ending = self._end_session_for_error(ctx.guild.id, session, e)
            await self._safe_send(
                ctx, _ending("I couldn’t recover the session"), keep=True
            )
            await asyncio.shield(ending)

    @set_provider_command.autocomplete("model")
    async def provider_choices(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        return [
            app_commands.Choice(
                name=f"{s.name} · shared call"
                + ("" if s.local_tasks else " · Pi by text"),
                value=s.name,
            )
            for s in self.provider_specs.values()
            if s.is_usable() and current.lower() in s.name
        ]

    def session_for(
        self, ctx: commands.Context | discord.Interaction
    ) -> GuildSession | None:
        session = self._sessions.get(ctx.guild.id) if ctx.guild else None
        return session if session and session.is_closed is not True else None

    @commands.hybrid_command(name="task")
    @commands.guild_only()
    @app_commands.describe(
        request="Public to people with access across this server, including by voice. No secrets.",
        project="Optional registered repository. Each task gets its own worktree.",
    )
    async def task_command(
        self, ctx: commands.Context, *, request: str, project: str | None = None
    ) -> None:
        """Give Pi a public task, even without voice."""
        assert ctx.guild
        board = self.board_for(ctx.guild.id)
        if not (reply := board.new_task_refusal(ctx.channel.id)):
            source = ctx.interaction or ctx.message
            _, reply = board.submit(
                source.id,
                request,
                project=project,
                fresh_speech=True,
                by=ctx.author,
                channel=ctx.channel,
            )
        await receipt(ctx, reply)

    @task_command.autocomplete("project")
    async def project_choices(
        self, interaction: discord.Interaction, current: str
    ) -> list[app_commands.Choice[str]]:
        guild = interaction.guild
        board = self._boards.get(guild.id) if guild else None
        if (
            self._closing
            or not board
            or not board.access.available()
            or board.access.guild is not guild
            or not board.settings.pi_allowed
            or not board.access.allowed((interaction.user.id,))
        ):
            return []
        return [
            app_commands.Choice(name=name, value=name)
            for name in Config.PROJECTS
            if current.lower() in name
        ][:25]

    @commands.hybrid_command(name="say")
    @commands.guild_only()
    @app_commands.describe(text="Shared with the AI, not private")
    async def say_command(self, ctx: commands.Context, *, text: str) -> None:
        """Type into an active shared call. Everyone in voice hears the answer."""

        async def acknowledge() -> None:
            await ctx.defer(ephemeral=True)

        answer = await self._say(
            self.session_for(ctx), ctx.author.id, text, acknowledge
        )
        await receipt(ctx, answer)

    @staticmethod
    async def _say(
        session: GuildSession | None,
        actor: int,
        text: str,
        acknowledge: Callable[[], Awaitable[None]],
    ) -> str:
        if not session:
            return _connect_first()
        if session.flags.switching_provider:
            return IN_PROGRESS
        if not (desk := session.live.desk):
            return "Wait for the call controls."
        if not desk.call.provider.capabilities.typed_input:
            return f"This model doesn’t support typed messages. Use `{Config.COMMAND_PREFIX}set` to change models."
        return await desk.say(actor, text, acknowledge)

    @commands.hybrid_command(name="tell")
    @commands.guild_only()
    @app_commands.describe(
        number="Task number", text="Public answer, change or follow-up for Pi"
    )
    async def tell_command(
        self, ctx: commands.Context, number: int, *, text: str
    ) -> None:
        """Answer a question, change a task or continue a finished one. All are public."""
        assert ctx.guild
        board = self.board_for(ctx.guild.id)
        source = ctx.interaction or ctx.message
        reply = board.tell(
            number,
            text,
            by=ctx.author,
            source_id=source.id,
            channel=ctx.channel,
            issued=source.created_at,
        )
        await receipt(ctx, reply.text)

    @commands.hybrid_command(name="cancel", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(number="Task number or all")
    async def cancel_command(
        self, ctx: commands.Context, number: str | None = None
    ) -> None:
        """Stop a task, or all tasks. Leave blank to choose."""
        assert ctx.guild
        board = self.board_for(ctx.guild.id)
        if not board.settings.allows(ctx.author.id, task=True):
            await receipt(ctx, DENIED)
        elif not (jobs := board.jobs()):
            await receipt(ctx, NO_TASKS)
        elif number is None:
            picker = CancelPicker(board)
            picker.message = await ctx.send("Which task should stop?", view=picker)
        elif str(number).lower() == "all":
            await receipt(
                ctx, _stop_all(board, ctx.author, {j.number: j.token for j in jobs})
            )
        else:
            try:
                n = int(number)
            except ValueError:
                await receipt(ctx, "Choose a task number or all.")
                return
            await receipt(
                ctx, stopping(n) if board.cancel(n, ctx.author) else TASK_ENDED
            )

    @commands.hybrid_command(name="settings", ignore_extra=False)
    @commands.guild_only()
    async def settings_command(self, ctx: commands.Context) -> None:
        """See tasks and edit this server’s voice, auto-leave, Pi and access settings."""
        await self._settings(ctx)

    async def _settings(self, ctx: commands.Context) -> None:
        assert ctx.guild
        guild = ctx.guild
        board = self.board_for(guild.id)
        panel = None
        if isinstance(ctx, MenuContext):

            def current() -> bool:
                return (
                    not self._closing
                    and self._boards.get(guild.id) is board
                    and board.access.available()
                    and self.bot.get_guild(guild.id) is guild
                )

            panel = Panel(
                board.settings,
                guild,
                ctx.author.id,
                current,
                lambda: self._sessions.get(guild.id),
            )
            if panel.owner and board.settings.current.ACCESS.allowed_user_ids:
                await ctx.defer()
                if current():
                    await panel.lookup()
                if not current() or not board.settings.allows(ctx.author.id):
                    await ctx.send(DENIED)
                    return
        session = self.session_for(ctx)
        spec = session.ai_coordinator.active_spec if session else None
        local = board.runner is not None
        settings = board.settings.current
        tasks = board.settings.allows(ctx.author.id, task=True)
        jobs = board.jobs() if tasks else ()
        lines = [
            f"{_controls(session) or spec.label} · shared call"
            if session and spec
            else "Voice disconnected."
        ]
        lines.extend(summary(board.settings, bool(panel and panel.owner)))
        if not panel:
            lines.append("Open /settings from the / menu to edit.")
        if local:
            owner = settings.TASK_APPROVAL == "owner"
            if not owner or board.owner_known:
                approval = "owner approval" if owner else "no approval"
                updates = (
                    "updates may be spoken"
                    if session
                    and spec
                    and spec.local_tasks
                    and session.ai_coordinator.voice_current
                    else f"use `{Config.COMMAND_PREFIX}task` · check task cards"
                )
                lines.append(f"Pi on · {approval} · {updates}")
            else:
                lines.append("Pi unavailable")
        elif self._store and not self._store.valid:
            lines.append(PI_UNAVAILABLE)
        else:
            lines.append("Pi off")
        if local or jobs:
            running = board.running_count
            lines.append(
                f"{running} approved · {len(jobs) - running} awaiting approval · {settings.PI_MAX_JOBS_PER_GUILD} slots · {duration(Config.PI_JOB_TIMEOUT_S)} per job"
            )
            for job in jobs:
                if not job.card:
                    lines.append(f"{job.label} · posting…")
                    continue
                line = f"[{job.label}]({job.card})"
                if job.question:
                    line += f" · [Question]({job.question})"
                elif job.state == "waiting for approval":
                    line += " · awaiting approval"
                lines.append(line)
        if session and not session.ai_coordinator.voice_current:
            lines.append(
                f"Voice tools not updated. Retry `{Config.COMMAND_PREFIX}set`."
            )
        if self._store and self._store.large:
            lines.append("Pi task storage exceeds 10 GB.")
        if tasks and (sleeping := board.sleep_links()):
            numbers = ", ".join(f"[{n}]({url})" for n, url in sleeping.items())
            lines.append(
                f"Can continue: {numbers}" + ("" if local else " · turn Pi on first")
            )
        if local:
            lines.append(
                f"-# Pi profile: {'custom' if Config.PI_AGENT_DIR else 'default'} · Clean context: {'on' if Config.PI_CLEAN_CONTEXT else 'off'}"
            )
        page = ""
        for line in lines:
            if discord_length(page + "\n" + line) > 2000:
                await ctx.send(page, suppress_embeds=True)
                page = ""
            page = f"{page}\n{line}" if page else line
        if panel:
            await ctx.send(page, suppress_embeds=True, view=panel.buttons())
        else:
            await ctx.send(page, suppress_embeds=True)

    @commands.hybrid_command(name="help", ignore_extra=False)
    @commands.guild_only()
    @app_commands.describe(language="English or 中文")
    @app_commands.choices(
        language=[
            app_commands.Choice(name="中文", value="zh"),
            app_commands.Choice(name="English", value="en"),
        ]
    )
    async def help_command(
        self, ctx: commands.Context, language: str | None = None
    ) -> None:
        """How to talk, type and use Pi · 中文帮助"""
        if language is not None and language not in ("en", "zh"):
            raise commands.BadArgument()
        zh = language == "zh" or (
            language is None
            and isinstance(ctx, MenuContext)
            and ctx.interaction is not None
            and str(ctx.interaction.locale).startswith("zh")
        )
        session = self.session_for(ctx)
        prefix = Config.COMMAND_PREFIX
        lines = []
        if session and (link := _controls(session, zh)):
            lines.append(link)
        if prefix != "/":
            lines.append(
                f"发聊天消息时，把 `/` 换成 `{prefix}`。"
                if zh
                else f"In chat, replace `/` with `{prefix}`."
            )
        ear, word = Config.REACTION_GRANT_CONSENT, wake_word_name()
        projects = ""
        if Config.PROJECTS:
            projects = (
                "新建代码任务：菜单选 project，或文字要求开头写 `#项目名`。项目任务独立分支，永久保留；其他任务：\n"
                if zh
                else "Select project or type `#name` first. Own branch, no expiry. Otherwise:\n"
            )
        if zh:
            specs = (
                session.ai_coordinator.provider_specs
                if session
                else self.provider_specs
            )
            companies = " 和 ".join(
                dict.fromkeys(
                    s.vendor_label
                    for s in specs.values()
                    if s.is_usable()
                    or (session and s is session.ai_coordinator.active_spec)
                )
            )
            companies = companies or "已配置的模型"
            lines.append(f"""**语音**
进入语音频道，发 `/connect`，先读控制卡。
多人通话：点 **Join** 加入，**Leave** 退出。OpenAI Live 通话中可用 `/say 内容` 打字，大家都能听到回答。
消息右键 → Apps → **Give to AI** 只转发文字和链接。和 `/say` 一样，可能触发 Pi 任务。
先点 {ear}，再说“{word}”。取消 {ear} 会停止免手动加入并退出靠唤醒加入的通话，不影响 **Join**。
通话中本机也识别“{word}”。说“{word}，没你事了”可请求退出；没认出来就按 **Leave**。
`/hangup` 只结束你这边的通话，取消为你播报任务消息，{ear} 仍然有效。

**Pi** · 启用后可用，任务公开
无需连接语音：`/task 安排六人晚餐`。本服务器有使用权的人都能通过文字或语音看到任务。不要发送秘密。
消息右键 → Apps → **Give to Pi**，或开头 @我 加要求（回复时带上原消息）。仅新建和续做可附文件。
在任务帖子里，开头 @我 可以修改、回答或续做。普通聊天不会发给 Pi。编辑或删除不会撤回。
任务进行中，回复任务卡、修改记录或发 `/tell 3 改成素食` 就能修改。有问题时，这算作回答，也可回复问题、点选项或 **Answer publicly**。
任务完成后，点 **Continue**、用 `/tell` 或在 OpenAI Live 里直接说就能接着做。Pi 还能用之前的文件和对话。只回复消息不会重启任务。
{projects}语音对话只在内存。任务文件和 Pi 记忆在 bot 电脑上从最后使用起保留 7 天。点 **Keep** 一直保留，**Stop keeping** 后重新计时。
`/cancel` 或对 OpenAI Live 说“停掉任务 3”，`/cancel all` 全部停止。即使没人说话，OpenAI Live 也可能回来播报。

**影响所有人**
`/set` 保存本服模型和 Pi 开关。在 `/` 菜单打开 `/settings` 改声音和自动退出。主人在 **Access** 加人、在 **Pi** 设审批。开放语音会关闭 Pi。
`/clear` 只清对话，`/disconnect` 只离开语音。任务继续，仍可查询。重启会中断任务。

**同意范围**
点 {ear} 或 **Join** 即同意本次会话中所有人共享对话。切换模型后，{companies} 也能使用之前的内容。退出不抹去历史。
通话只混合发送已加入者的声音。
你也同意启用后由 Pi 在主机执行命令。任务请求、修改和回答会发给 Pi 及其服务商，任务卡、回复和文件在任务频道公开。""")
        else:
            lines.append(f"""**Talk**
Join voice → `/connect` → read the card.
Shared: **Join** · **Leave** · `/say text` while muted (OpenAI Live).
Apps → **Give to AI** shares text and links with the call. Like `/say`, it can trigger Pi tasks.
Hands-free: add {ear}, say “{word}”. Remove {ear} to stop.
Wake detection is local, even in calls. Try “{word}, stop listening to me” or press **Leave**.
`/hangup` stops your part and opts you out of spoken updates. {ear} stays on.

**Pi** · public tasks when enabled
`/task Plan dinner for six` works without voice. Anyone with access on this server can see tasks in voice or text. No secrets.
Apps → **Give to Pi** or start with @me + a request. Reply to include a message. Files: new tasks and follow-ups only.
In task threads start with @me to change, answer or continue. Chat is ignored. Edits and deletions don't undo input.
Reply to the card or change note, or use `/tell 3 Make it vegan` to change a task or answer an open question. Or reply to the question, pick an option or use **Answer publicly**.
To reuse files and memory, ask OpenAI Live, use `/tell` or press **Continue**. A reply alone won’t restart work.
{projects}Voice history stays in RAM. Task files and Pi memory stay on the bot’s computer for 7 days after use. **Keep** saves indefinitely; **Stop keeping** restarts 7 days.
`/cancel` or tell OpenAI Live “stop task 3” · `/cancel all` stop all
OpenAI Live may announce updates even after silence.

**For everyone**
`/set` saves the model and Pi switch. Open `/settings` in the `/` menu for voice and timers. Owner: add people in **Access**, set approval in **Pi**. Opening voice to everyone turns Pi off.
`/clear` forget the conversation · `/disconnect` leave voice
Tasks continue and stay visible. A bot restart interrupts them.""")
        await ctx.send("\n".join(lines), suppress_embeds=True)

    @commands.hybrid_command(name="hangup", ignore_extra=False)
    @commands.guild_only()
    async def hangup_command(self, ctx: commands.Context) -> None:
        """Stop only your call and opt out of spoken task updates."""
        session = self.session_for(ctx)
        if not session:
            await receipt(ctx, _connect_first())
            return
        await session.live.hangup_live_window(ctx)

    @commands.hybrid_command(name="clear", ignore_extra=False)
    @commands.guild_only()
    async def clear_command(self, ctx: commands.Context) -> None:
        """Forget the conversation for everyone. Keep posts and tasks."""
        session = self.session_for(ctx)
        if not session:
            await receipt(ctx, _connect_first())
            return
        await session.live.clear_history(ctx)

    @commands.hybrid_command(name="disconnect", ignore_extra=False)
    @commands.guild_only()
    async def disconnect_command(self, ctx: commands.Context) -> None:
        """Leave voice. Pi tasks continue."""
        guild = ctx.guild
        if guild is None:
            return
        # The session lock may be held by a connection or teardown. Fence
        # the observed generation now, never a replacement found after waiting.
        cancelled = self._connecting.pop(guild.id, None) is not None
        session = self._sessions.get(guild.id)
        if session is None:
            await receipt(ctx, CANCELLED if cancelled else "No active session.")
            return
        had_tasks = bool(session.board.jobs())
        session.fence_cleanup()
        ours = False  # Or whoever held the lock ended the session.
        error = None
        try:
            if isinstance(ctx, MenuContext):
                await ctx.defer()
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
                await receipt(ctx, CANCELLED)
        elif error is not None:
            await ctx.send("Session closed. I couldn’t confirm cleanup.")
        elif had_tasks:
            await ctx.send(
                f"Session ended. Pi tasks continue. Use `{Config.COMMAND_PREFIX}cancel` to stop them."
            )
        else:
            await ctx.send("Session ended.")
