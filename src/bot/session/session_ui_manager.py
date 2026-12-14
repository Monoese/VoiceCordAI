"""
UI Manager module for handling GuildSession UI components.
"""

import asyncio
import os
from collections.abc import Callable
from typing import Optional

import discord

from src.config.config import Config
from src.bot.state import BotState, BotStateEnum, StateEvent
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SessionUIManager:
    """Manages the UI components of a GuildSession, primarily the standby message."""

    def __init__(self, guild: discord.Guild, bot_state: BotState):
        self.guild = guild
        self.guild_id = guild.id
        self.bot_state = bot_state
        self.standby_message: Optional[discord.Message] = None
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

        # Dynamically get the wake word from the model filename
        model_filename = os.path.basename(Config.WAKE_WORD_MODEL_PATH)
        wake_word = model_filename.split("_")[0].capitalize()

        return (
            f"**🎙️ Voice Chat Session**\n\n"
            f"---\n"
            f"### Instructions\n"
            f"- **Push-to-Talk**: React with {Config.REACTION_TRIGGER_PTT} to start/stop recording.\n"
            f"- **Wake Word**: Say '{wake_word}' to start recording.\n"
            f"- **Give Consent**: React with {Config.REACTION_GRANT_CONSENT} to grant/revoke consent.\n"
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
            f"Use `{Config.COMMAND_PREFIX}set <name>` (e.g., openai, gemini) to switch."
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
            if message is None:
                continue
            try:
                await message.edit(content=self.get_message_content())
                forbidden = False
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

    async def fetch_status_message(self) -> Optional[discord.Message]:
        """Re-fetches the live standby message from Discord for gateway reconciliation."""
        message = self.standby_message
        if message is None:
            return None
        channel = getattr(message, "channel", None)
        if channel is None:
            return None
        fetched = await channel.fetch_message(message.id)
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
