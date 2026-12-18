"""
UI Manager module for handling GuildSession UI components.
"""

import asyncio
import os
from collections.abc import Callable
from typing import Optional

import discord

from src.bot.session.live_window import LiveWindowStatus
from src.config.config import Config
from src.bot.state import BotState, BotStateEnum, StateEvent
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SessionUIManager:
    """Manages the UI components of a GuildSession, primarily the standby message."""

    disclosure_version: str = "turn.v1"
    message_epoch: int = 0
    live_status: Optional[LiveWindowStatus] = None

    def __init__(self, guild: discord.Guild, bot_state: BotState):
        self.guild = guild
        self.guild_id = guild.id
        self.bot_state = bot_state
        self.standby_message: Optional[discord.Message] = None
        self.disclosure_version: str = "turn.v1"
        self.message_epoch: int = 0
        self.live_status: Optional[LiveWindowStatus] = None
        self._dirty = asyncio.Event()
        self.on_control_lost: Callable[[], None] | None = None
        self.channel_id: int | None = None
        self.parent_channel_id: int | None = None
        self._updater_task: Optional[asyncio.Task[None]] = None
        self.bot_state.subscribe_to_state_changes(self._on_state_change)

    async def _on_state_change(self, event: StateEvent) -> None:
        """Callback for when bot state changes, which schedules a UI update."""
        self.schedule_update()

    @staticmethod
    def _escape(name: str) -> str:
        return discord.utils.escape_mentions(discord.utils.escape_markdown(name.replace("\n", " ")))

    def _get_consented_user_list(self, budget: int) -> str:
        users = sorted(self.bot_state.get_consented_user_ids())
        if not users:
            return "No one has consented yet."
        names = []
        for index, user_id in enumerate(users):
            member = self.guild.get_member(user_id)
            name = self._escape(member.display_name) if member else f"Unknown User (ID: {user_id})"
            remaining = len(users) - index - 1
            suffix = f", +{remaining} more" if remaining else ""
            if len(", ".join([*names, name]) + suffix) > budget:
                names.append(f"+{remaining + 1} more")
                break
            names.append(name)
        return ", ".join(names)

    def _get_status_content(self) -> str:
        """Generates the UI content for the current session status."""
        state = self.bot_state.current_state
        state_info = "Initializing..."

        if state == BotStateEnum.STANDBY:
            state_info = "Listening for wake word or Push-to-Talk..."
        elif state == BotStateEnum.RECORDING:
            auth_user = self.bot_state.get_authority_user_name()
            # Inside a code span: markdown cannot render, only a backtick escapes it.
            name = str(auth_user or self.bot_state.authority_user_id).replace("`", "ʼ")
            state_info = f"🔴 Recording {name}..."[:100]
        elif state == BotStateEnum.LIVE_OPENING:
            auth_user = self.bot_state.get_authority_user_name()
            name = str(auth_user or self.bot_state.authority_user_id).replace("`", "ʼ")
            state_info = f"🟡 Opening Live window for {name}..."[:100]
        elif state == BotStateEnum.LIVE_ACTIVE:
            auth_user = self.bot_state.get_authority_user_name()
            name = str(auth_user or self.bot_state.authority_user_id).replace("`", "ʼ")
            extra = ""
            if self.live_status is not None:
                parts = []
                if self.live_status.usage_seconds is not None:
                    parts.append(f"{int(self.live_status.usage_seconds)}s")
                if self.live_status.pending_delegations:
                    parts.append("searching...")
                if parts:
                    extra = f" ({', '.join(parts)})"
            state_info = f"🟢 Live with {name}{extra}"[:100]
        elif state == BotStateEnum.LIVE_CLOSING:
            state_info = "🟠 Closing Live window..."

        # Dynamically get the wake word from the model filename
        model_filename = os.path.basename(Config.WAKE_WORD_MODEL_PATH)
        wake_word = model_filename.split("_")[0].capitalize()

        provider_label = (
            "Google Gemini"
            if self.bot_state.active_ai_provider_name.startswith("gemini")
            else "OpenAI"
        )
        disclosure_lines = ""
        if self.disclosure_version == "live.v1":
            disclosure_lines = (
                f"- **Live Privacy (`live.v1`)**: Full-duplex audio streams to {provider_label} while a window is open "
                f"(auto-hangup after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s idle; provider session storage is OFF). "
                f"Use `{Config.COMMAND_PREFIX}hangup` to end early.\n"
            )
        elif self.disclosure_version == "live_stored.v1":
            if provider_label == "OpenAI":
                retention = (
                    "**OpenAI retains session audio & transcripts (~30 days, non-deletable via API)** "
                    "for server-side fork continuity"
                )
            else:
                retention = (
                    "**Google Gemini retains session audio & transcripts** "
                    "for server-side resumption continuity"
                )
            disclosure_lines = (
                f"- **Live Privacy (`live_stored.v1`)**: Full-duplex audio streams to {provider_label} while a window is open, "
                f"and {retention}. "
                f"Use `{Config.COMMAND_PREFIX}hangup` to end early.\n"
            )

        stale_ptt_line = ""
        if self.live_status is not None and self.live_status.stale_ptt_hint:
            stale_ptt_line = (
                f"- **Tip**: Window closed after idle; remove and re-add {Config.REACTION_TRIGGER_PTT} to start a new one.\n"
            )

        is_live_disclosure = self.disclosure_version in ("live.v1", "live_stored.v1")
        if is_live_disclosure:
            ptt_line = (
                f"- **Push-to-Talk**: React with {Config.REACTION_TRIGGER_PTT} to open a Live call "
                f"(keep it on while talking; remove it or use `{Config.COMMAND_PREFIX}hangup` to end).\n"
            )
            wake_line = (
                f"- **Wake Word**: Say '{wake_word}' to open a Live call "
                f"(auto-hangs up after {int(Config.LIVE_WINDOW_IDLE_SECONDS)}s idle).\n"
            )
        else:
            ptt_line = (
                f"- **Push-to-Talk**: React with {Config.REACTION_TRIGGER_PTT} to start/stop recording.\n"
            )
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
            f"---\n"
            f"### Status\n"
            f"- **State**: `{state_info}`\n"
            f"- **Consented Users for Wake Word**: "
        )

    def get_message_content(self) -> str:
        """Generate the standby message content based on the current state."""
        if self.bot_state.current_state == BotStateEnum.CONNECTION_ERROR:
            return (
                f"**⚠️ Voice Chat Session - CONNECTION ERROR **\n\n"
                f"---\n"
                f"- **State**: `{self.bot_state.current_state.value}`\n"
                f"- **Details**: The bot has encountered a connection issue.\n"
                f"- **Action**: Try `{Config.COMMAND_PREFIX}disconnect` and then `{Config.COMMAND_PREFIX}connect` again."
            )

        status_content = self._get_status_content()

        shared_content = (
            f"---\n"
            f"### 🤖 AI Provider: `{self.bot_state.active_ai_provider_name.upper()}`\n"
            f"Use `{Config.COMMAND_PREFIX}set <name>` (e.g., openai, openai-live, gemini, gemini-live) to switch."
        )

        budget = 2000 - len(status_content) - len(shared_content) - 1
        users = self._get_consented_user_list(budget)
        return f"{status_content}{users}\n{shared_content}"[:2000]

    def schedule_update(self) -> None:
        self._dirty.set()

    async def _updater_loop(self) -> None:
        """Coalesce updates even when Discord is rate limiting an in-flight edit."""
        forbidden = False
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

    def start(self) -> None:
        """Start the background UI updater task if it is not already running."""
        if self._updater_task is None or self._updater_task.done():
            self._updater_task = asyncio.create_task(self._updater_loop())
            logger.info(f"UI updater task started for guild {self.guild_id}.")

    async def stop(self) -> None:
        """Stop the background UI updater task gracefully."""
        if self._updater_task and not self._updater_task.done():
            self._updater_task.cancel()
            try:
                await self._updater_task
            except asyncio.CancelledError:
                pass  # This is expected.
            finally:
                self._updater_task = None
                logger.info(f"UI updater task stopped for guild {self.guild_id}.")

    async def create(self, channel: discord.TextChannel) -> bool:
        """Creates and sends the initial standby message."""
        self.channel_id = channel.id
        self.parent_channel_id = getattr(channel, "parent_id", None)
        try:
            self.standby_message = await channel.send(self.get_message_content())
            await self.standby_message.add_reaction(Config.REACTION_GRANT_CONSENT)
            await self.standby_message.add_reaction(Config.REACTION_TRIGGER_PTT)
            return True
        except discord.DiscordException as e:
            logger.error(
                f"Failed to create standby message for guild {self.guild_id}: {e}",
                exc_info=True,
            )
            return False

    async def cleanup(self) -> None:
        """Cleans up UI resources, like deleting the standby message."""
        await self.stop()
        if self.standby_message:
            try:
                await self.standby_message.delete()
            except discord.NotFound:
                pass  # Message was already deleted
            except discord.DiscordException as e:
                logger.warning(
                    f"Failed to delete standby message during cleanup for guild {self.guild_id}: {e}",
                    exc_info=True,
                )
            finally:
                self.standby_message = None

    async def send_notice(self, text: str) -> None:
        """Posts a one-off message in the channel that holds the status message."""
        if not self.standby_message:
            return
        try:
            await self.standby_message.channel.send(text)
        except discord.DiscordException as e:
            logger.warning(f"Failed to send notice in guild {self.guild_id}: {e}")

    def get_message_id(self) -> Optional[int]:
        """Returns the ID of the standby message, if it exists."""
        return self.standby_message.id if self.standby_message else None

    def forget_message(self) -> None:
        """Drops the reference to a status message that was deleted externally."""
        self.standby_message = None

    def detach_for_disclosure(
        self, new_version: str
    ) -> tuple[Optional[discord.Message], object]:
        """Synchronously detach the old status message under the session lock."""
        old_message = self.standby_message
        channel = getattr(old_message, "channel", None)
        self.message_epoch += 1
        self.disclosure_version = new_version
        self.standby_message = None
        return old_message, channel

    async def finish_disclosure_rebuild(
        self, old_message: Optional[discord.Message], channel: object
    ) -> bool:
        """Delete the detached message and post a fresh one with the new disclosure."""
        if old_message is not None:
            try:
                await old_message.delete()
            except discord.NotFound:
                pass
            except discord.DiscordException as e:
                logger.warning(
                    f"Failed to delete superseded standby message in guild {self.guild_id}: {e}"
                )
        if channel is None:
            return True
        return await self.create(channel)  # type: ignore[arg-type]

    async def rebuild_for_disclosure(self, new_version: str) -> bool:
        """Replace the status message when disclosure tier changes so prior reactions cannot carry over."""
        old_message, channel = self.detach_for_disclosure(new_version)
        return await self.finish_disclosure_rebuild(old_message, channel)

    async def fetch_status_message(self) -> Optional[discord.Message]:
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
                logger.warning(
                    f"Failed to restore reaction {emoji} in guild {self.guild_id}: {e}"
                )
