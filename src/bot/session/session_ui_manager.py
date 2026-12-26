"""
UI Manager module for handling GuildSession UI components.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable

import discord

from src.ai_services.registry import ProviderSpec
from src.bot.session.call_card import (
    JOIN,
    CallCard,
    how_to_lines,
    join_names,
    status_lines,
)
from src.bot.session.context import ConnectionIssue
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import LiveWindowStatus
from src.bot.session.notices import code_span_safe, escape_inline, wake_word_name
from src.config.config import Config
from src.core.consent import (
    is_stored_disclosure,
    is_local_disclosure,
    live_disclosure,
)
from src.bot.state import BotState, BotStateEnum
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

EDIT_RETRY_S = 2.0
EDIT_RETRY_MAX_S = 60.0
DELETE_TIMEOUT_S = 3.0
CREATE_TIMEOUT_S = 10.0  # Leaving voice waits for a card that `/set` is posting.


class SessionUIManager:
    """Manages the UI components of a GuildSession, primarily the standby message."""

    disclosure_version: str = live_disclosure(stored=False, local=False)
    message_epoch: int = 0
    live_status: LiveWindowStatus | None = None
    call_card: CallCard | None = None
    # What put the card in CONNECTION_ERROR; None means unknown.
    connection_issue: ConnectionIssue | None = None

    def __init__(
        self,
        guild: discord.Guild,
        bot_state: BotState,
        *,
        spec_lookup: Callable[[], ProviderSpec | None] = lambda: None,
        provider_names: Callable[[], Iterable[str]] = lambda: (),
    ):
        self.guild = guild
        self._spec_lookup = spec_lookup
        self._provider_names = provider_names
        self.guild_id = guild.id
        self.bot_state = bot_state
        self.standby_message: discord.Message | None = None
        self.disclosure_version: str = live_disclosure(stored=False, local=False)
        self.message_epoch: int = 0
        self.live_status: LiveWindowStatus | None = None
        self.call_card: CallCard | None = None  # Of a call that everybody shares.
        self.connection_issue: ConnectionIssue | None = None
        self.deafened = False  # By a moderator.
        self.make_buttons: Callable[[], discord.ui.View] | None = None
        self._buttons: discord.ui.View | None = None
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
            return "no one yet"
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
        if reason == "idle":
            return f"ended after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s of silence"
        if reason == "user_hangup":
            return f"was ended with {Config.COMMAND_PREFIX}hangup"
        if reason == "cleared":
            return f"was ended with {Config.COMMAND_PREFIX}clear"
        if reason == "member_left":
            return "ended because the caller left the voice channel"
        if reason == "handoff":
            return "was handed to another user"
        if reason in ("expired", "window_cap"):
            return "hit the session time limit"
        if reason == "voice_lost":
            return "ended when the connection to Discord dropped"
        if reason == "error":
            return "ended on a connection error" if opened else "couldn't connect"
        if reason == "open_cancelled":
            return "couldn't connect (timed out)"
        if reason == "content":
            return "was ended by the provider"
        if reason == "consent_revoked":
            return "ended because consent was withdrawn"
        return "ended"

    def _privacy_lines(self) -> str:
        """What happens to audio and requests. Every version of the card shows it."""
        spec = self._spec_lookup()
        vendor = spec.vendor_label if spec is not None else "the AI provider"
        if not is_stored_disclosure(self.disclosure_version):
            storage = "session storage there is off"
        else:
            storage = (spec.stored_retention_notice if spec is not None else None) or (
                f"**{vendor} may retain session audio & transcripts**"
            )
        during = (
            f"Only the microphones of people in the call go to {vendor}, mixed into one "
            f"stream, and the whole channel hears the answers; {storage}"
            if self._shared
            else f"Your audio goes to {vendor} only during a call; {storage}"
        )
        agree = f"**{JOIN}**" if self._shared else Config.REACTION_TRIGGER_PTT
        lines = (
            f"- **Privacy**: The wake word is detected on the bot's own machine. "
            f"{during}.\n"
            "- **Memory**: Everyone here shares one conversation, and each call starts with "
            f"its text. With {Config.REACTION_GRANT_CONSENT} or {agree} "
            f"you let {vendor} have what you said here earlier too, in anybody's call. It "
            "stays when you stop, until "
            f"`{Config.COMMAND_PREFIX}clear`, {int(Config.LIVE_CONTEXT_TTL_S // 60)} min "
            "without a call, or I leave.\n"
        )

        if is_local_disclosure(self.disclosure_version):
            destination = (
                f"channel {Config.TASK_CARD_CHANNEL}"
                if Config.TASK_CARD_CHANNEL
                else "this channel"
            )
            lines += (
                "- **Local tasks**: Pi can execute commands on the host. Requests plus up to 6 recent "
                "user/assistant lines from this call (1,500 characters) go to Pi and its configured services. "
                f"Results appear in {destination}. Ending a call does not cancel a task. "
                f"Use `{Config.COMMAND_PREFIX}cancel` or Cancel on your card, revoke {Config.REACTION_GRANT_CONSENT} or leave voice to stop.\n"
            )
        return lines

    def _get_call_content(self) -> str:
        """The card of a call that everybody shares."""
        waiting = self.bot_state.current_state is not BotStateEnum.IDLE
        return (
            "**🎙️ Voice Chat Session**\n"
            "---\n"
            f"{how_to_lines()}"
            f"{self._privacy_lines()}"
            "---\n"
            f"{status_lines(self.call_card or CallCard(), waiting=waiting)}"
            f"- **Opted in {Config.REACTION_GRANT_CONSENT}**: "
        )

    def _get_status_content(self) -> str:
        """The card of a model that answers one person at a time."""
        state = self.bot_state.current_state
        wake_word = wake_word_name()
        ls = self.live_status
        # Two separate connections: a Live provider is attached only during a call.
        voice_info = "🟢 In channel"
        ai_info = "Initializing..."

        if state == BotStateEnum.IDLE:
            voice_info = "Initializing..."
        elif state == BotStateEnum.STANDBY:
            voice_info = (
                f"🟢 In channel, waiting for '{wake_word}' "
                f"or {Config.REACTION_TRIGGER_PTT}"
            )
            ai_info = "⚪ Not connected, no audio is sent"
        elif state == BotStateEnum.LIVE_OPENING:
            auth_user = self.bot_state.get_authority_user_name()
            name = code_span_safe(
                str(auth_user or self.bot_state.authority_user_id), limit=32
            )
            src = ls.consent_source if ls is not None else None
            trigger = wake_word if src == "wake_word" else Config.REACTION_TRIGGER_PTT
            ai_info = (
                f"🟡 Connecting: the question of {name} is saved and sent next"
                if ls is not None and ls.answering
                else f"🟡 Connecting: you can speak now, it's buffered ({trigger}) for {name}"
            )[:100]
        elif state == BotStateEnum.LIVE_ACTIVE:
            auth_user = self.bot_state.get_authority_user_name()
            name = code_span_safe(
                str(auth_user or self.bot_state.authority_user_id), limit=32
            )
            src = ls.consent_source if ls is not None else None
            trigger = wake_word if src == "wake_word" else Config.REACTION_TRIGGER_PTT
            if src == "wake_word":
                end_hint = f"{Config.COMMAND_PREFIX}hangup to end"
            elif ls is not None and ls.answering:
                end_hint = f"{trigger} again asks something new"
            else:
                end_hint = f"remove {trigger} to get the answer"
            extra = ""
            if ls is not None:
                parts = []
                if ls.usage_seconds is not None:
                    parts.append(f"{int(ls.usage_seconds)}s")
                if ls.pending_delegations:
                    parts.append(
                        "task running"
                        if is_local_disclosure(self.disclosure_version)
                        else "searching..."
                    )
                if parts:
                    extra = f" ({', '.join(parts)})"
            answering = ls is not None and ls.answering
            phase = "⏳ Answering" if answering else f"🟢 In a call ({trigger}) with"
            ai_info = f"{phase} {name}{extra} · {end_hint}"[:100]
        elif state == BotStateEnum.LIVE_CLOSING:
            if ls and ls.owner_user_id is not None:
                name = code_span_safe(
                    ls.owner_user_name or str(ls.owner_user_id), limit=32
                )
                ai_info = (
                    f"🟡 Connecting: question saved for {name}"
                    if ls.answering
                    else f"🟡 Listening to {name} while connecting"
                )
            else:
                ai_info = "🟠 Ending the call..."

        stale_ptt_line = ""
        last_call_line = ""
        if (
            state == BotStateEnum.STANDBY
            and ls is not None
            and ls.state is LiveWindowState.STANDBY
        ):
            phrase = self._close_phrase(ls.last_close_reason, ls.last_close_opened)
            if ls.stale_ptt_hint:
                who = "Your"
                if ls.stale_ptt_user_id is not None:
                    member = self.guild.get_member(ls.stale_ptt_user_id)
                    if member is not None:
                        who = f"{escape_inline(member.display_name)}'s"
                stale_ptt_line = (
                    f"- **Tip**: {who} last call {phrase}; "
                    f"remove and re-add {Config.REACTION_TRIGGER_PTT} to start a new one.\n"
                )
            elif ls.last_close_reason in {
                "error",
                "open_cancelled",
                "expired",
                "window_cap",
                "voice_lost",
                "content",
            }:
                last_call_line = f"- **Last call**: {phrase}.\n"

        ptt, consent = Config.REACTION_TRIGGER_PTT, Config.REACTION_GRANT_CONSENT
        hangup = f"`{Config.COMMAND_PREFIX}hangup`"
        silence = f"{int(Config.LIVE_WINDOW_IDLE_SECONDS)}s of silence"
        ptt_line = (
            f"- **Ask**: Add {ptt} and speak. Your words are sent as you talk; "
            "remove it to get the answer. Anyone can interrupt the answer.\n"
        )
        wake_line = (
            f"- **Hands-free**: Add {consent} once, then say '{wake_word}' to start a call. "
            f"{hangup} or {silence} ends it. "
            f"Remove {consent} and I stop listening for you.\n"
        )

        return (
            f"**🎙️ Voice Chat Session**\n"
            f"---\n"
            f"{ptt_line}"
            f"{wake_line}"
            f"{self._privacy_lines()}"
            f"{stale_ptt_line}"
            f"{last_call_line}"
            f"---\n"
            f"- **Voice**: `{voice_info}`\n"
            f"- **AI**: `{ai_info}`\n"
            f"- **Opted in {consent}**: "
        )

    def get_message_content(self) -> str:
        """Generate the standby message content based on the current state."""
        if self.bot_state.current_state == BotStateEnum.CONNECTION_ERROR:
            current = self.bot_state.active_ai_provider_name
            prefix = Config.COMMAND_PREFIX
            reconnect_voice = f"`{prefix}disconnect` then `{prefix}connect`"
            if self.connection_issue == "reader":
                details = "I stopped receiving audio. This does not recover by itself."
                advice = f"**To fix it**: Use {reconnect_voice}"
            else:
                details = (
                    "Lost the control connection to Discord, so I can't see reactions. "
                    "Nothing is recorded until it is back. Reconnecting automatically..."
                    if self.connection_issue == "control"
                    else "Lost the voice connection. Reconnecting automatically. "
                    "If that fails, the session ends."
                )
                advice = f"**If it doesn't recover**: Use {reconnect_voice}"
            return (
                f"**⚠️ Voice Chat Session: connection problem**\n\n"
                f"---\n"
                f"- **State**: `{self.bot_state.current_state.value}`\n"
                f"- **Details**: {details}\n"
                f"- {advice}.\n"
                f"{self._privacy_lines()}"
                f"---\n"
                f"### 🤖 AI Provider: `{current.upper()}`"
            )

        status_content = (
            self._get_call_content() if self._shared else self._get_status_content()
        )

        names = ", ".join(self._provider_names())
        examples = f" (e.g., {names})" if names else ""
        shared_content = (
            f"---\n"
            f"### 🤖 AI Provider: `{self.bot_state.active_ai_provider_name.upper()}`\n"
            f"Use `{Config.COMMAND_PREFIX}set <name>`{examples} to switch."
        )

        if self.deafened:
            shared_content = (
                "- **⚠️ I'm server-deafened**: I can't hear anyone until somebody "
                f"undeafens me.\n{shared_content}"
            )
        budget = 2000 - len(status_content) - len(shared_content) - 1
        users = self._get_consented_user_list(budget)
        return f"{status_content}{users}\n{shared_content}"[:2000]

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
            epoch = self.message_epoch
            if message is None:
                continue
            try:
                await message.edit(content=self.get_message_content())
                forbidden = False
                failures = 0
            except (discord.Forbidden, discord.NotFound) as exc:
                if message is not self.standby_message or epoch != self.message_epoch:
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
        on_posted: Callable[[], None] | None = None,
        wanted: Callable[[], bool] = lambda: True,
    ) -> bool:
        """Post the status message, then its reactions, within one deadline.

        `on_posted` runs as soon as the message is current. A reaction may arrive
        from then on, before the second one has been added. A message that `/set`
        overtook names the wrong provider and must never become current. Once
        `wanted` turns false the session is ending and deletes what was posted.
        """
        self.channel_id = channel.id
        self.parent_channel_id = getattr(channel, "parent_id", None)
        epoch = self.message_epoch
        posted = False
        try:
            async with asyncio.timeout(CREATE_TIMEOUT_S):
                message = await self._post(channel)
                while epoch != self.message_epoch:
                    epoch = self.message_epoch
                    await self._delete_card(message)
                    message = await self._post(channel)
                self.standby_message = message
                posted = True
                if self.get_message_content() != self._posted:
                    self.schedule_update()  # Nobody could edit it until now.
                if on_posted is not None:
                    on_posted()
                for emoji in self._reactions():
                    if wanted():
                        await message.add_reaction(emoji)
            return True
        except (TimeoutError, discord.DiscordException) as e:
            if posted and epoch != self.message_epoch:
                return True  # `/set` replaced the card and answers for the new one.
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

    async def send_notice(self, text: str) -> None:
        """Posts a one-off message in the channel that holds the status message."""
        if not self.standby_message:
            return
        try:
            await self.standby_message.channel.send(text)
        except Exception as e:  # A notice is best effort; timeouts are not Discord's.
            log_unexpected(
                logger, "Failed to send notice in guild %s", self.guild_id, exc=e
            )

    def get_message_id(self) -> int | None:
        """Returns the ID of the standby message, if it exists."""
        return self.standby_message.id if self.standby_message else None

    def status_jump_url(self) -> str | None:
        """Returns the Discord jump_url for the standby message when available."""
        url = getattr(self.standby_message, "jump_url", None)
        return url if isinstance(url, str) and url else None

    def forget_message(self) -> None:
        """Drops the reference to a status message that was deleted externally."""
        self._stop_buttons()
        self.standby_message = None

    def detach_for_disclosure(
        self, new_version: str
    ) -> tuple[discord.Message | None, discord.abc.MessageableChannel | None]:
        """Synchronously detach the old status message under the session lock."""
        old_message = self.standby_message
        channel = getattr(old_message, "channel", None)
        self.message_epoch += 1
        self.disclosure_version = new_version
        self.standby_message = None
        self._stop_buttons()
        return old_message, channel

    async def finish_disclosure_rebuild(
        self,
        old_message: discord.Message | None,
        channel: discord.abc.MessageableChannel | None,
        on_posted: Callable[[], None] | None = None,
        wanted: Callable[[], bool] = lambda: True,
    ) -> bool:
        """Delete the detached message and post a fresh one with the new disclosure.

        Nothing is posted if `wanted` turned false meanwhile: shutdown waits here.
        """
        await self._delete_card(old_message)
        if channel is None or not wanted():
            return True
        return await self.create(channel, on_posted, wanted)

    async def fetch_status_message(self) -> discord.Message | None:
        """Re-fetches the live standby message from Discord for gateway reconciliation."""
        message = self.standby_message
        epoch = self.message_epoch
        if message is None:
            return None
        channel = getattr(message, "channel", None)
        if channel is None:
            return None
        fetched = await channel.fetch_message(message.id)
        if self.message_epoch != epoch:
            return None
        self.standby_message = fetched
        return fetched

    async def restore_reactions(self) -> None:
        """Re-adds the bot's control reactions after they were cleared."""
        message = self.standby_message
        if message is None:
            return
        for emoji in self._reactions():
            try:
                await message.add_reaction(emoji)
            except discord.DiscordException as e:
                log_unexpected(
                    logger,
                    "Failed to restore reaction %s in guild %s",
                    emoji,
                    self.guild_id,
                    exc=e,
                )
