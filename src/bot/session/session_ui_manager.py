"""
UI Manager module for handling GuildSession UI components.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Callable, Iterable
from typing import Literal

import discord

from src.ai_services.registry import ProviderSpec
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import LiveWindowStatus
from src.bot.session.notices import code_span_safe, escape_inline
from src.config.config import Config
from src.core.consent import (
    is_live_disclosure,
    is_stored_disclosure,
    is_local_disclosure,
)
from src.bot.state import BotState, BotStateEnum, StateEvent
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

type ConnectionIssue = Literal["voice", "ai", "voice_and_ai", "control"]

EDIT_RETRY_S = 2.0
EDIT_RETRY_MAX_S = 60.0
DELETE_TIMEOUT_S = 3.0
CREATE_TIMEOUT_S = 10.0  # Leaving voice waits for a card that `/set` is posting.


def wake_word_name() -> str:
    """Derive display name of the configured wake word from its model filename."""
    model_filename = os.path.basename(Config.WAKE_WORD_MODEL_PATH)
    return model_filename.split("_")[0].capitalize()


class SessionUIManager:
    """Manages the UI components of a GuildSession, primarily the standby message."""

    disclosure_version: str = "turn.v1"
    message_epoch: int = 0
    live_status: LiveWindowStatus | None = None
    turn_phase: str | None = None
    # Which transport put the card in CONNECTION_ERROR; None means unknown.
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
        self.disclosure_version: str = "turn.v1"
        self.message_epoch: int = 0
        self.live_status: LiveWindowStatus | None = None
        self.turn_phase: str | None = None
        self.connection_issue: ConnectionIssue | None = None
        self._dirty = asyncio.Event()
        self.on_control_lost: Callable[[], None] | None = None
        self.channel_id: int | None = None
        self.parent_channel_id: int | None = None
        self._updater_task: asyncio.Task[None] | None = None
        self._edit_retry: asyncio.TimerHandle | None = None
        self.bot_state.subscribe_to_state_changes(self._on_state_change)

    async def _on_state_change(self, event: StateEvent) -> None:
        """Callback for when bot state changes, which schedules a UI update."""
        self.schedule_update()

    def _get_consented_user_list(self, budget: int) -> str:
        users = sorted(self.bot_state.get_consented_user_ids())
        if not users:
            return "No one has consented yet."
        names = []
        for index, user_id in enumerate(users):
            member = self.guild.get_member(user_id)
            name = (
                escape_inline(member.display_name)
                if member
                else f"Unknown User (ID: {user_id})"
            )
            remaining = len(users) - index - 1
            suffix = f", +{remaining} more" if remaining else ""
            if len(", ".join([*names, name]) + suffix) > budget:
                names.append(f"+{remaining + 1} more")
                break
            names.append(name)
        return ", ".join(names)

    @staticmethod
    def _close_phrase(reason: str | None, opened: bool) -> str:
        if reason == "idle":
            return f"ended after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s of silence"
        if reason == "user_hangup":
            return f"was ended with {Config.COMMAND_PREFIX}hangup"
        if reason == "handoff":
            return "was handed to another user"
        if reason in ("expired", "window_cap"):
            return "hit the session time limit"
        if reason == "voice_lost":
            return "ended when the voice connection dropped"
        if reason == "error":
            return "ended on a connection error" if opened else "couldn't connect"
        if reason == "open_cancelled":
            return "couldn't connect (timed out)"
        if reason == "content":
            return "was ended by the provider"
        if reason == "consent_revoked":
            return "ended because consent was withdrawn"
        return "ended"

    def _get_status_content(self) -> str:
        """Generates the UI content for the current session status."""
        state = self.bot_state.current_state
        wake_word = wake_word_name()
        ls = self.live_status
        spec = self._spec_lookup()
        manual = spec is not None and spec.manual_turns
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
            if is_live_disclosure(self.disclosure_version):
                ai_info = "⚪ Not connected, no audio is sent"
            elif self.turn_phase == "sending":
                ai_info = "⏳ Sending your question..."
            elif self.turn_phase == "thinking":
                ai_info = f"⏳ Thinking... ({Config.REACTION_TRIGGER_PTT} interrupts)"
            else:
                ai_info = "🟢 Connected, audio is sent after you finish"
        elif state == BotStateEnum.RECORDING:
            auth_user = self.bot_state.get_authority_user_name()
            # Inside a code span: markdown cannot render, only a backtick escapes it.
            name = code_span_safe(str(auth_user or self.bot_state.authority_user_id))
            voice_info = f"🔴 Recording {name}..."[:100]
            ai_info = "🟢 Connected, audio is sent after you finish"
        elif state == BotStateEnum.LIVE_OPENING:
            auth_user = self.bot_state.get_authority_user_name()
            name = code_span_safe(
                str(auth_user or self.bot_state.authority_user_id), limit=32
            )
            src = ls.consent_source if ls is not None else None
            trigger = wake_word if src == "wake_word" else Config.REACTION_TRIGGER_PTT
            ai_info = (
                f"🟡 Connecting: you can speak now, it's buffered ({trigger}) for {name}"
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
            elif not manual:
                end_hint = f"remove {trigger} or {Config.COMMAND_PREFIX}hangup"
            elif ls is not None and ls.answering:
                end_hint = f"{trigger} again asks something new"
            else:
                end_hint = f"remove {trigger} to send"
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
            phase = "⏳ Answering" if answering else f"🟢 Live ({trigger}) with"
            ai_info = f"{phase} {name}{extra} · {end_hint}"[:100]
        elif state == BotStateEnum.LIVE_CLOSING:
            ai_info = "🟠 Closing Live window..."

        provider_label = spec.vendor_label if spec is not None else "the AI provider"
        disclosure_lines = f"- **Turn Privacy (`turn.v1`)**: Recorded turns are sent to {provider_label} when triggered.\n"
        if is_live_disclosure(self.disclosure_version) and not is_stored_disclosure(
            self.disclosure_version
        ):
            disclosure_lines = (
                f"- **Live Privacy (`{self.disclosure_version}`)**: Full-duplex audio streams to {provider_label} while a window is open "
                f"(auto-hangup after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s idle; provider session storage is OFF). "
                f"Use `{Config.COMMAND_PREFIX}hangup` to end early.\n"
            )
        elif is_stored_disclosure(self.disclosure_version):
            retention = (
                spec.stored_retention_notice if spec is not None else None
            ) or (
                f"**{provider_label} may retain session audio & transcripts** "
                "for server-side continuity"
            )
            disclosure_lines = (
                f"- **Live Privacy (`{self.disclosure_version}`)**: Full-duplex audio streams to {provider_label} while a window is open, "
                f"and {retention}. "
                f"Use `{Config.COMMAND_PREFIX}hangup` to end early.\n"
            )

        if is_local_disclosure(self.disclosure_version):
            destination = (
                f"channel {Config.TASK_CARD_CHANNEL}"
                if Config.TASK_CARD_CHANNEL
                else "this channel"
            )
            disclosure_lines += (
                "- **Local tasks**: Pi can execute commands on the host. Requests plus up to 6 recent "
                "user/assistant lines from this call (1,500 characters) go to Pi and its configured services. "
                f"Results appear in {destination}. Hangup, PTT release or handoff ends voice only. "
                f"Use `{Config.COMMAND_PREFIX}cancel` or Cancel on your card, revoke 👂 or leave voice to stop.\n"
            )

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

        if is_live_disclosure(self.disclosure_version):
            ptt_line = (
                f"- **Push-to-Talk**: Add {Config.REACTION_TRIGGER_PTT} and speak; remove it to send. "
                f"Add it again to interrupt the answer.\n"
                if manual
                else f"- **Push-to-Talk**: React with {Config.REACTION_TRIGGER_PTT} to open a Live call "
                f"(keep it on through the reply; removing it or `{Config.COMMAND_PREFIX}hangup` ends the call).\n"
            )
            wake_line = (
                f"- **Wake Word**: Say '{wake_word}' to open a Live call "
                f"(auto-hangs up after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s idle).\n"
            )
        else:
            ptt_line = f"- **Push-to-Talk**: React with {Config.REACTION_TRIGGER_PTT} to start/stop recording.\n"
            wake_line = f"- **Wake Word**: Say '{wake_word}' to start recording.\n"

        return (
            f"**🎙️ Voice Chat Session**\n\n"
            f"---\n"
            f"### Instructions\n"
            f"{ptt_line}"
            f"{wake_line}"
            f"- **Give Consent**: React with {Config.REACTION_GRANT_CONSENT} to grant/revoke consent.\n"
            f"{disclosure_lines}"
            f"{stale_ptt_line}"
            f"{last_call_line}"
            f"---\n"
            f"### Status\n"
            f"- **Voice**: `{voice_info}`\n"
            f"- **AI**: `{ai_info}`\n"
            f"- **Consented Users for Wake Word**: "
        )

    def get_message_content(self) -> str:
        """Generate the standby message content based on the current state."""
        if self.bot_state.current_state == BotStateEnum.CONNECTION_ERROR:
            current = self.bot_state.active_ai_provider_name
            prefix = Config.COMMAND_PREFIX
            reconnect_voice = f"`{prefix}disconnect` then `{prefix}connect`"
            issue = self.connection_issue
            if issue == "voice":
                details = (
                    "Lost the voice connection (or stopped receiving audio). "
                    "Reconnecting automatically..."
                )
                advice = f"Use {reconnect_voice}."
            elif issue == "voice_and_ai":
                details = (
                    "Lost the connection to voice and to the AI provider. "
                    "Reconnecting automatically..."
                )
                advice = f"Use {reconnect_voice}."
            elif issue == "control":
                details = (
                    "Lost the control connection to Discord, so I can't see reactions. "
                    "Nothing is recorded until it is back. Reconnecting automatically..."
                )
                advice = f"Use {reconnect_voice}."
            else:  # "ai" or unknown cause
                details = (
                    "Lost the connection to the AI provider or to voice. "
                    "Reconnecting automatically..."
                )
                advice = f"Use `{prefix}set {current}` to reconnect the AI, or {reconnect_voice}."
            return (
                f"**⚠️ Voice Chat Session: connection problem**\n\n"
                f"---\n"
                f"- **State**: `{self.bot_state.current_state.value}`\n"
                f"- **Details**: {details}\n"
                f"- **If it doesn't recover**: {advice}\n"
                f"---\n"
                f"### 🤖 AI Provider: `{current.upper()}`"
            )

        status_content = self._get_status_content()

        names = ", ".join(self._provider_names())
        examples = f" (e.g., {names})" if names else ""
        shared_content = (
            f"---\n"
            f"### 🤖 AI Provider: `{self.bot_state.active_ai_provider_name.upper()}`\n"
            f"Use `{Config.COMMAND_PREFIX}set <name>`{examples} to switch."
        )

        budget = 2000 - len(status_content) - len(shared_content) - 1
        users = self._get_consented_user_list(budget)
        return f"{status_content}{users}\n{shared_content}"[:2000]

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
        """Post the status message, then its two reactions, within one deadline.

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
                message = await channel.send(self.get_message_content())
                while epoch != self.message_epoch:
                    epoch = self.message_epoch
                    await self._delete_card(message)
                    message = await channel.send(self.get_message_content())
                self.standby_message = message
                posted = True
                if on_posted is not None:
                    on_posted()
                for emoji in (
                    Config.REACTION_GRANT_CONSENT,
                    Config.REACTION_TRIGGER_PTT,
                ):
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

    async def cleanup(self) -> None:
        """Cleans up UI resources, like deleting the standby message."""
        await self.stop()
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

    async def rebuild_for_disclosure(self, new_version: str) -> bool:
        """Replace the status message when disclosure tier changes so prior reactions cannot carry over."""
        old_message, channel = self.detach_for_disclosure(new_version)
        return await self.finish_disclosure_rebuild(old_message, channel)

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
        for emoji in (Config.REACTION_GRANT_CONSENT, Config.REACTION_TRIGGER_PTT):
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
