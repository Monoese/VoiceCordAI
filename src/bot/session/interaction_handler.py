"""
Interaction Handler module for processing user interactions within a GuildSession.

Reactions arrive as raw gateway events so they work for uncached messages and
for removals where only `payload.user_id` is known (no member lookup needed).
"""

from typing import TYPE_CHECKING
from collections.abc import Iterable

import discord
from discord.ext import commands

from src.bot.session.context import may_interact
from src.config.config import Config
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.bot.session.guild_session import GuildSession
    from src.bot.session.session_ui_manager import SessionUIManager


logger = get_logger(__name__)


def _normalize_emoji(emoji: object) -> str:
    """Compares emoji ignoring the variation selector Discord may drop or add."""
    return str(emoji).replace("\ufe0f", "")


def reaction_kind(emoji: object) -> str | None:
    """Classify a status-card reaction emoji as ``"consent"``, ``"ptt"`` or neither."""
    normalized = _normalize_emoji(emoji)
    if normalized == _normalize_emoji(Config.REACTION_GRANT_CONSENT):
        return "consent"
    if normalized == _normalize_emoji(Config.REACTION_TRIGGER_PTT):
        return "ptt"
    return None


class InteractionHandler:
    """
    Handles user interactions like reactions for a specific GuildSession.

    This class acts as a pure dispatcher: it filters raw events down to the
    session's status message, ignores the bot's own reactions, and forwards
    the rest to the GuildSession for stateful processing.
    """

    def __init__(
        self,
        guild_id: int,
        bot: commands.Bot,
        ui_manager: "SessionUIManager",
        guild_session: "GuildSession",
    ):
        self.guild_id = guild_id
        self.bot = bot
        self.ui_manager = ui_manager
        self.guild_session = guild_session

    async def read_reactions(
        self, message: discord.Message
    ) -> tuple[set[int], set[int]]:
        consent: set[int] = set()
        ptt: set[int] = set()
        for reaction in message.reactions:
            kind = reaction_kind(reaction.emoji)
            if kind is None:
                continue
            target = consent if kind == "consent" else ptt
            async for user in reaction.users():
                if not self._is_bot(user.id):
                    target.add(user.id)
        return consent, ptt

    async def cleanup(self) -> None:
        """No-op cleanup for the dispatcher. All resources are managed by GuildSession."""
        pass

    def _is_status_message(self, guild_id: int | None, message_id: int) -> bool:
        status_id = self.ui_manager.get_message_id()
        return (
            status_id is not None
            and message_id == status_id
            and guild_id == self.guild_id
        )

    def _is_bot(self, user_id: int) -> bool:
        bot_user = self.bot.user
        return bot_user is not None and user_id == bot_user.id

    async def handle_raw_reaction(
        self, payload: discord.RawReactionActionEvent, added: bool
    ) -> None:
        """Dispatches a raw reaction add/remove on the status message."""
        if not self._is_status_message(payload.guild_id, payload.message_id):
            return
        if self._is_bot(payload.user_id):
            return
        kind = reaction_kind(payload.emoji)
        if kind is None:
            return
        member = getattr(payload, "member", None) if added else None
        # Removals are never gated: revoking consent or PTT must always work.
        if added and not may_interact(
            self.guild_session.guild, payload.user_id, member
        ):
            logger.debug(
                "Ignoring %s reaction from a user outside the access policy in guild %s.",
                kind,
                self.guild_id,
            )
            return
        if kind == "consent":
            await self.guild_session.handle_consent_reaction(
                payload.user_id, added, member=member
            )
        else:
            await self.guild_session.handle_pushtotalk_reaction(
                payload.user_id, added, member=member
            )

    async def handle_raw_reaction_clear(
        self, payload: discord.RawReactionClearEvent
    ) -> None:
        """Every reaction was removed from the status message."""
        if self._is_status_message(payload.guild_id, payload.message_id):
            await self.guild_session.handle_reactions_cleared(None)

    async def handle_raw_reaction_clear_emoji(
        self, payload: discord.RawReactionClearEmojiEvent
    ) -> None:
        """Every reaction of one emoji was removed from the status message."""
        if not self._is_status_message(payload.guild_id, payload.message_id):
            return
        kind = reaction_kind(payload.emoji)
        if kind is not None:
            await self.guild_session.handle_reactions_cleared(kind)

    async def handle_raw_message_delete(
        self, guild_id: int | None, message_ids: Iterable[int]
    ) -> bool:
        """Returns True if the status message was deleted and the session must end."""
        if not any(self._is_status_message(guild_id, mid) for mid in message_ids):
            return False
        return await self.guild_session.handle_status_message_deleted()
