"""
UI Manager module for handling GuildSession UI components.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable, Sequence

import discord

from src.ai_services.registry import ProviderSpec
from src.bot.session.call_card import (
    duration,
    CallCard,
    how_to_lines,
    join_names,
    status_lines,
)
from src.bot.session.context import ConnectionIssue
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import LiveWindowStatus
from src.bot.session.notices import (
    clip,
    discord_length,
    DEAFENED,
    RECEIPT_S,
    reader_notice,
    escape_inline,
    member_display_name,
    wake_word_name,
)
from src.config.config import Config
from src.bot.state import BotState, BotStateEnum
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

EDIT_RETRY_S = 2.0
EDIT_RETRY_MAX_S = 60.0
DELETE_TIMEOUT_S = 3.0
CREATE_TIMEOUT_S = 10.0
CARD_LIMIT = 2000
ALL_REACTIONS = (Config.REACTION_GRANT_CONSENT, Config.REACTION_TRIGGER_PTT)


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
        spec_lookup: Callable[[], ProviderSpec | None] = lambda: None,
        providers: Callable[[], Iterable[ProviderSpec]] = lambda: (),
        local_tasks_on: Callable[[], bool] = lambda: False,
    ):
        self.guild = guild
        self._spec_lookup = spec_lookup
        self._providers = providers
        self._local_tasks_on = local_tasks_on
        self.guild_id = guild.id
        self.bot_state = bot_state
        self.standby_message: discord.Message | None = None
        self.has_work: Callable[[], bool] = lambda: False
        self.pending_updates: Callable[[], bool] = lambda: False
        self.turn_status: Callable[[], LiveWindowStatus | None] = lambda: None
        self.call_card: CallCard | None = None  # Of a call that everybody shares.
        self.connection_issue: ConnectionIssue | None = None
        self.deafened = False  # By a moderator.
        self.idle_mics: Callable[[], Sequence[int]] = tuple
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

    @property
    def _shared(self) -> bool:
        """This model holds one call for everybody, with buttons instead of 🎙️."""
        spec = self._spec_lookup()
        return spec is not None and not spec.manual_turns

    def _reactions(self) -> tuple[str, ...]:
        ear = Config.REACTION_GRANT_CONSENT
        return (ear,) if self._shared else (ear, Config.REACTION_TRIGGER_PTT)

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

    @staticmethod
    def _close_phrase(reason: str | None, opened: bool) -> str:
        if reason == "voice_lost":
            return "ended when the connection to Discord dropped"
        if reason == "error":
            return "ended on a connection error" if opened else "couldn't connect"
        if reason == "open_cancelled":
            return "couldn't connect (timed out)"
        if reason in ("expired", "content"):
            return "was ended by the provider"
        if reason == "consent_revoked":
            return "ended because consent was withdrawn"
        return "ended"

    def _privacy_lines(self) -> str:
        spec = self._spec_lookup()
        vendor = spec.vendor_label if spec else "the AI provider"
        companies = " and ".join(
            dict.fromkeys(m.vendor_label for m in self._providers())
        )
        during = (
            f"Only mics in the call go to {vendor}, mixed together."
            if self._shared
            else f"On your turn, {vendor} gets your voice as you speak."
        )
        prefix = Config.COMMAND_PREFIX
        lines = (
            f"{during} Everyone in voice hears replies. Wake detection is local.\n"
            f"With {Config.REACTION_GRANT_CONSENT}, {Config.REACTION_TRIGGER_PTT} or **Join**, "
            f"you agree to share one conversation with everyone here, {companies or vendor} for this session, even after a switch. "
            f"Leaving stops your mic. Earlier words and task summaries stay until `{prefix}clear` or session end. Public posts stay.\n"
        )
        local = bool(spec and spec.local_tasks and self._local_tasks_on())
        running = self.has_work()
        if local or running:
            scope = "Pi on" if local else "New Pi tasks off"
            approval = (
                "with owner approval"
                if Config.TASK_APPROVAL == "owner"
                else "without approval"
            )
            destination = (
                f"in <#{Config.TASK_CARD_CHANNEL}>"
                if Config.TASK_CARD_CHANNEL
                else "here"
            )
            lines += (
                f"**{scope}** · You also agree Pi can run host commands {approval}. "
                "Anyone’s words can influence tasks. Pi and its services get requests, changes and answers. "
                f"AI can read tasks. Cards, replies and files are public {destination}."
            )
        else:
            lines += "**Pi off** · You also agree Pi can run host commands if enabled."
        if local or running or self.pending_updates():
            if spec and spec.local_tasks and self._shared:
                lines += "\nI may return after silence to read questions or results aloud without sending your mic. **Leave** opts you out. Tasks continue;"
            else:
                lines += (
                    "\nCheck task cards for updates. Tasks continue after you leave;"
                )
            lines += f" `{prefix}cancel` stops one."
        return lines

    def _turn_heading(self, model: str, word: str) -> str:
        turn = self.turn_status()
        mic = Config.REACTION_TRIGGER_PTT
        if not turn or turn.state is LiveWindowState.STANDBY:
            text = f"⚪ **{model} · Ready** — one speaker at a time"
            if mics := self.idle_mics():
                names = (
                    escape_inline(member_display_name(self.guild, uid)) for uid in mics
                )
                text += f"\n{mic} is still lit for {join_names(names, 180)}, but isn’t recording. Remove and add it again to speak."
            if turn and turn.last_close_reason in {
                "error",
                "open_cancelled",
                "expired",
                "voice_lost",
                "content",
            }:
                text += f"\n**Last call:** {self._close_phrase(turn.last_close_reason, turn.last_close_opened)}."
            return text
        if turn.owner_user_id is None:
            return f"**{model} · ending the call…**"
        name = escape_inline((turn.owner_user_name or str(turn.owner_user_id))[:32])
        if turn.state is not LiveWindowState.ACTIVE:
            status = (
                f"{name}’s question is waiting."
                if turn.answering
                else f"capturing {name} now."
            )
            return f"🟡 **{model} · connecting** · {status}"
        if turn.answering:
            return f"⏳ **{model} · answering {name}** · add {mic} for a new question."
        if turn.consent_source == "wake_word":
            return f"🟢 **{model} · {name} via {word}** · `{Config.COMMAND_PREFIX}hangup` to stop."
        return f"🟢 **{model} · {name}** · remove {mic} for the answer."

    def _paused(self, model: str) -> str:
        if self.bot_state.current_state is BotStateEnum.CONNECTION_ERROR:
            if self.connection_issue == "reader":
                return "⚠️ " + reader_notice()
            if self.connection_issue == "control":
                return "🟡 **Listening paused** · checking Discord reactions."
            return "🟡 **Voice lost** · trying to rejoin Discord."
        if self.deafened:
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
        ear, mic = Config.REACTION_GRANT_CONSENT, Config.REACTION_TRIGGER_PTT
        word = escape_inline(wake_word_name()[:32])
        prefix = Config.COMMAND_PREFIX
        top = self._paused(model)
        if not top:
            wait = "the tone" if Config.LIVE_READY_CUE else "🟢"
            wake = f"Add {ear}, say “{word}”, wait for {wait}."
            silence = duration(Config.LIVE_WINDOW_IDLE_SECONDS)
            if self._shared:
                top = status_lines(self.call_card or CallCard(), model)
                top += (
                    f"\n{how_to_lines()}\n{wake} You’re out after {silence} of silence."
                )
            else:
                top = self._turn_heading(model, word)
                top += f"\nAdd {mic}, speak, then remove it for the answer.\n{wake} `{prefix}hangup` or {silence} of silence ends it."
        elif not self._shared:
            top += f"\n`{prefix}hangup` ends your turn."
        top += f"\nRemove {ear} to stop “{word}” and calls started that way. "
        top += (
            "If you pressed **Join**, use **Leave**."
            if self._shared
            else f"{mic} is separate."
        )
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
                if self.get_message_content() != self._posted:
                    self.schedule_update()  # Nobody could edit it until now.
                for emoji in ALL_REACTIONS:
                    await self._add_own(message, emoji)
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
        message = self.standby_message
        if message is not None:
            # Change only our own mic reaction, never anybody else's or the ears.
            mic = Config.REACTION_TRIGGER_PTT
            try:
                async with asyncio.timeout(CREATE_TIMEOUT_S):
                    if self._shared:
                        await message.remove_reaction(mic, message.author)
                    else:
                        await message.add_reaction(mic)
            except (TimeoutError, discord.DiscordException):
                logger.warning(
                    "Could not update mic reaction in guild %s", self.guild_id
                )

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

    async def _add_own(self, message: discord.Message, emoji: str) -> None:
        """The model can change before and while Discord takes it."""
        if emoji in self._reactions():
            await message.add_reaction(emoji)
            if emoji not in self._reactions():
                await message.remove_reaction(emoji, message.author)

    async def restore_reactions(self) -> None:
        """Re-adds the bot's control reactions after they were cleared."""
        message = self.standby_message
        if message is None:
            return
        for emoji in ALL_REACTIONS:
            try:
                await self._add_own(message, emoji)
            except discord.DiscordException as e:
                log_unexpected(
                    logger,
                    "Failed to restore reaction %s in guild %s",
                    emoji,
                    self.guild_id,
                    exc=e,
                )
