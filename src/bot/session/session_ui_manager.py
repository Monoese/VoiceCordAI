"""
UI Manager module for handling GuildSession UI components.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable

import discord

from src.ai_services.registry import ProviderSpec
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.past_cards import record
from src.storage import Database
from src.bot.session.call_card import (
    duration,
    CallCard,
    how_to_lines,
    billing,
    join_names,
    status_lines,
)
from src.bot.session.context import ConnectionIssue
from src.bot.session.notices import (
    clip,
    discord_length,
    DEAFENED,
    RECEIPT_S,
    reader_notice,
    escape_inline,
    wake_word_name,
)
from src.config.config import Config
from src.core.preferences import GuildSettings
from src.bot.state import BotState, BotStateEnum
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

EDIT_RETRY_S = 2.0
EDIT_RETRY_MAX_S = 60.0
DELETE_TIMEOUT_S = 3.0
CREATE_TIMEOUT_S = 10.0
CARD_LIMIT = 2000


class SessionUIManager:
    """Manages the UI components of a GuildSession, primarily the standby message."""

    call_card: CallCard | None = None
    # What put the card in CONNECTION_ERROR; None means unknown.
    connection_issue: ConnectionIssue | None = None

    def __init__(
        self,
        guild: discord.Guild,
        bot_state: BotState,
        *,
        database: Database | None = None,
        settings: Callable[[], GuildSettings] = GuildSettings,
        spec_lookup: Callable[[], ProviderSpec | None] = lambda: None,
        providers: Callable[[], Iterable[ProviderSpec]] = lambda: (),
        local_tasks_on: Callable[[], bool] = lambda: False,
        voice_current: Callable[[], bool] = lambda: True,
        typed_input: Callable[[], bool] = lambda: False,
    ):
        self.guild = guild
        self.database = database
        self._settings = settings
        self._spec_lookup = spec_lookup
        self._providers = providers
        self._local_tasks_on = local_tasks_on
        self._voice_current = voice_current
        self._typed_input = typed_input
        self.guild_id = guild.id
        self.bot_state = bot_state
        self.standby_message: discord.Message | None = None
        self.has_work: Callable[[], bool] = lambda: False
        self.pending_updates: Callable[[], bool] = lambda: False
        self.call_card: CallCard | None = None  # Of a call that everybody shares.
        self.connection_issue: ConnectionIssue | None = None
        self.deafened = False  # By a moderator.
        self.switching: Callable[[], bool] = lambda: False  # Nothing can start.
        self.make_buttons: Callable[[], discord.ui.View] | None = None
        self._buttons: discord.ui.View | None = None
        self._controls_changed = False
        self._posted = ""  # What the last card said when it was sent.
        self._dirty = asyncio.Event()
        self.on_control_lost: Callable[[], None] | None = None
        self.channel_id: int | None = None
        self.parent_channel_id: int | None = None
        self._updater_task: asyncio.Task[None] | None = None
        self._edit_retry: asyncio.TimerHandle | None = None
        self.bot_state.subscribe_to_state_changes(self._on_state_change)

    async def _on_state_change(self) -> None:
        """Callback for when bot state changes, which schedules a UI update."""
        self.schedule_update()

    def _get_consented_user_list(self, budget: int) -> str:
        users = sorted(self.bot_state.get_consented_user_ids())
        if not users:
            return "nobody"
        names = []
        for user_id in users:
            member = self.guild.get_member(user_id)
            names.append(
                escape_inline(member.display_name)
                if member
                else f"Unknown User (ID: {user_id})"
            )
        return join_names(names, budget)

    def _privacy_lines(self) -> str:
        spec = self._spec_lookup()
        vendor = spec.vendor_label if spec else "the AI provider"
        companies = " and ".join(
            dict.fromkeys(m.vendor_label for m in self._providers())
        )
        during = f"Only mics in the call go to {vendor}, mixed together."
        prefix = Config.COMMAND_PREFIX
        lines = (
            f"{during} Everyone in voice hears replies. I detect “{escape_inline(wake_word_name()[:32])}” locally in calls too, even without {Config.REACTION_GRANT_CONSENT}.\n"
            f"With {Config.REACTION_GRANT_CONSENT} or **Join**, "
            f"you agree to share one conversation with everyone here, {companies or vendor} for this session, even after a switch. "
            f"Leaving stops your mic. Earlier words stay until `{prefix}clear` or session end. Posts and Pi tasks stay.\n"
        )
        local = self._local_tasks_on()
        running = self.has_work()
        if local or running:
            scope = "Pi on" if local else "New Pi tasks off"
            approval = (
                "with owner approval"
                if self._settings().TASK_APPROVAL == "owner"
                else "without approval"
            )
            destination = (
                f"in <#{self._settings().TASK_CARD_CHANNEL}>"
                if self._settings().TASK_CARD_CHANNEL
                else "here for voice, in the command channel for text"
            )
            lines += (
                f"**{scope}** · You also agree Pi can run host commands {approval}. "
                "Anyone’s words can influence tasks. Pi and its services get requests, changes and answers. "
                f"Anyone with access here can see server tasks by voice or text. Cards, replies and files are public {destination}."
            )
        else:
            lines += "**Pi off** · You also agree Pi can run host commands if enabled."
        if not self._voice_current():
            lines += f" Voice tools not updated. Retry `{prefix}set`."
        if local or running or self.pending_updates():
            if spec and spec.local_tasks:
                lines += "\nI may return after silence to read questions or results aloud without sending your mic. **Leave** opts you out. Tasks continue;"
            else:
                if local:
                    lines += f" Use `{prefix}task`, not voice."
                lines += (
                    "\nCheck task cards for updates. Tasks continue after you leave;"
                )
            lines += f" `{prefix}cancel` stops one."
        return lines

    def _paused(self, model: str) -> str:
        if self.bot_state.current_state is BotStateEnum.CONNECTION_ERROR:
            if self.connection_issue == "reader":
                return "⚠️ " + reader_notice()
            if self.connection_issue == "control":
                return "🟡 **Listening paused** · checking Discord reactions."
            return "🟡 **Voice lost** · trying to rejoin Discord."
        if self.deafened:
            card = self.call_card
            if card and card.status and card.status.state is LiveWindowState.ACTIVE:
                return f"{DEAFENED}\n**{model}** · {billing(card)}"
            return DEAFENED
        if self.switching():
            return f"🟡 **Switching to {model}** · wait before speaking."
        if self.bot_state.current_state is BotStateEnum.IDLE:
            return f"🟡 **Starting {model}…**"
        return ""

    def get_message_content(self) -> str:
        """Reserve space for the agreement before listing wake grants."""
        spec = self._spec_lookup()
        model = spec.label if spec else self.bot_state.active_ai_provider_name
        ear = Config.REACTION_GRANT_CONSENT
        word = escape_inline(wake_word_name()[:32])
        prefix = Config.COMMAND_PREFIX
        top = self._paused(model)
        if not top:
            wait = "the tone" if self._settings().LIVE_READY_CUE else "🟢"
            wake = f"Add {ear}, say “{word}”, wait for {wait}."
            silence = duration(self._settings().LIVE_WINDOW_IDLE_SECONDS)
            top = status_lines(self.call_card or CallCard(), model)
            top += f"\n{how_to_lines(self._typed_input())}\n{wake} You’re out after {silence} of silence."
        top += f"\nRemove {ear} to stop hands-free joining and calls started that way. "
        top += "If you pressed **Join**, use **Leave**."
        top += f"\n{ear} Enabled for: "
        bottom = (
            f"\n\n{self._privacy_lines()}\n-# `{prefix}help` · 中文：`{prefix}help zh`"
        )
        budget = CARD_LIMIT - discord_length(top + bottom)
        if budget < 20:
            top = clip(top, CARD_LIMIT - discord_length(bottom) - 24) + "…\n"
            budget = 20
        return top + self._get_consented_user_list(budget) + bottom

    def show_connection(self, issue: ConnectionIssue | None) -> None:
        """The state may stay CONNECTION_ERROR while its cause changes."""
        if issue != self.connection_issue:
            self.connection_issue = issue
            self.schedule_update()

    def schedule_update(self) -> None:
        self._dirty.set()

    async def _updater_loop(self) -> None:
        """Coalesce updates even when Discord is rate limiting an in-flight edit."""
        forbidden = False
        failures = 0
        while True:
            await self._dirty.wait()
            self._dirty.clear()
            message = self.standby_message
            if message is None:
                continue
            try:
                if self._controls_changed:
                    buttons = self._buttons
                    await message.edit(content=self.get_message_content(), view=buttons)
                    self._controls_changed = buttons is not self._buttons
                else:
                    await message.edit(content=self.get_message_content())
                forbidden = False
                failures = 0
            except (discord.Forbidden, discord.NotFound) as exc:
                if message is not self.standby_message:
                    continue
                if isinstance(exc, discord.Forbidden) and not forbidden:
                    forbidden = True
                    self.schedule_update()
                    continue
                if self.on_control_lost:
                    self.on_control_lost()
                return
            except Exception:
                logger.warning("Status update failed in guild %s", self.guild_id)
                # No later event may come, so the stale card has to fix itself.
                delay = min(EDIT_RETRY_MAX_S, EDIT_RETRY_S * 2 ** min(failures, 5))
                failures += 1
                self._cancel_edit_retry()
                self._edit_retry = asyncio.get_running_loop().call_later(
                    delay, self.schedule_update
                )

    def _cancel_edit_retry(self) -> None:
        if self._edit_retry is not None:
            self._edit_retry.cancel()
            self._edit_retry = None

    def start(self) -> None:
        """Start the background UI updater task if it is not already running."""
        if self._updater_task is None or self._updater_task.done():
            self._updater_task = asyncio.create_task(self._updater_loop())
            logger.info("UI updater task started for guild %s.", self.guild_id)

    async def stop(self) -> None:
        """Stop the background UI updater task gracefully."""
        self._cancel_edit_retry()
        if self._updater_task and not self._updater_task.done():
            self._updater_task.cancel()
            try:
                await self._updater_task
            except asyncio.CancelledError:
                pass  # This is expected.
            finally:
                self._updater_task = None
                logger.info("UI updater task stopped for guild %s.", self.guild_id)

    async def create(
        self,
        channel: discord.abc.MessageableChannel,
    ) -> bool:
        """Post one card and seed its reactions within one deadline."""
        self.channel_id = channel.id
        self.parent_channel_id = getattr(channel, "parent_id", None)
        try:
            async with asyncio.timeout(CREATE_TIMEOUT_S):
                message = await self._post(channel)
                self.standby_message = message
                await record(self.database, self.guild_id, message, "card")
                if self.get_message_content() != self._posted:
                    self.schedule_update()  # Nobody could edit it until now.
                await message.add_reaction(Config.REACTION_GRANT_CONSENT)
            return True
        except (TimeoutError, discord.DiscordException) as e:
            log_unexpected(
                logger,
                "Failed to create standby message for guild %s",
                self.guild_id,
                exc=e,
                level=logging.ERROR,
            )
            return False

    async def _post(self, channel: discord.abc.MessageableChannel) -> discord.Message:
        self._stop_buttons()
        self._posted = content = self.get_message_content()
        if self.make_buttons is None:
            return await channel.send(content)
        self._buttons = buttons = self.make_buttons()
        return await channel.send(content, view=buttons)

    def _stop_buttons(self) -> None:
        """A card that is no longer the current one must not do anything."""
        if self._buttons is not None:
            self._buttons.stop()
            self._buttons = None

    async def cleanup(self) -> None:
        """Cleans up UI resources, like deleting the standby message."""
        await self.stop()
        self._stop_buttons()
        message, self.standby_message = self.standby_message, None
        await self._delete_card(message)

    async def _delete_card(self, message: discord.Message | None) -> None:
        """Best effort. Leaving voice waits for this, so it must not take long."""
        if message is None:
            return
        try:
            async with asyncio.timeout(DELETE_TIMEOUT_S):
                await message.delete()
        except discord.NotFound:
            pass  # Already deleted.
        except (TimeoutError, discord.DiscordException) as exc:
            log_unexpected(
                logger,
                "Failed to delete a status card in guild %s",
                self.guild_id,
                exc=exc,
            )
            return
        await record(self.database, self.guild_id, message, None)

    async def send_notice(self, text: str, *, keep: bool = False) -> None:
        """Posts a one-off message in the channel that holds the status message."""
        if not self.standby_message:
            return
        try:
            if keep:
                await self.standby_message.channel.send(text)
            else:
                await self.standby_message.channel.send(text, delete_after=RECEIPT_S)
        except Exception as e:  # A notice is best effort; timeouts are not Discord's.
            log_unexpected(
                logger, "Failed to send notice in guild %s", self.guild_id, exc=e
            )

    def get_message_id(self) -> int | None:
        """Returns the ID of the standby message, if it exists."""
        return self.standby_message.id if self.standby_message else None

    def forget_message(self) -> None:
        """Drops the reference to a status message that was deleted externally."""
        self._stop_buttons()
        self.standby_message = None

    async def refresh_controls(self) -> None:
        """Keep the same card and ear reactions across a change of model."""
        self.schedule_update()
        if (self._buttons is None) == (self.make_buttons is None):
            return
        self._stop_buttons()
        self._buttons = self.make_buttons() if self.make_buttons else None
        self._controls_changed = True

    async def fetch_status_message(self) -> discord.Message | None:
        """Re-fetches the live standby message from Discord for gateway reconciliation."""
        message = self.standby_message
        if message is None:
            return None
        channel = getattr(message, "channel", None)
        if channel is None:
            return None
        fetched = await channel.fetch_message(message.id)
        if self.standby_message is None:
            return None
        self.standby_message = fetched
        return fetched

    async def restore_reactions(self) -> None:
        """Re-adds the bot's control reactions after they were cleared."""
        message = self.standby_message
        if message is None:
            return
        try:
            await message.add_reaction(Config.REACTION_GRANT_CONSENT)
        except discord.DiscordException as e:
            log_unexpected(
                logger, "Failed to restore reaction in guild %s", self.guild_id, exc=e
            )
