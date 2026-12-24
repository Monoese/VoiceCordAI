"""Render Discord display names, schedule notices and check permissions."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

import discord
from discord.ext import commands

from src.config.config import Config
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.bot.session.context import SessionFlags, TaskRegistry
    from src.bot.session.session_ui_manager import SessionUIManager

logger = get_logger(__name__)

SAFE_CODE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
CODE_SPAN_TICK = "\u02bc"


def member_display_name(
    guild: discord.Guild,
    user_id: int | None,
    member: discord.Member | discord.User | None = None,
) -> str:
    if user_id is None:
        return "another user"
    if member is None:
        lookup = getattr(guild, "get_member", None)
        member = lookup(user_id) if lookup else None
    raw = getattr(member, "display_name", None) or getattr(member, "name", None)
    return str(raw) if raw else f"User {user_id}"


def _single_line(text: str) -> str:
    # Discord's helper only escapes numeric mentions of snowflake length.
    text = discord.utils.escape_mentions(text.replace("\r", " ").replace("\n", " "))
    return re.sub(r"<@(?=[!&]?\d+>)", "<@\u200b", text)


def escape_inline(text: str) -> str:
    return discord.utils.escape_markdown(_single_line(text))


def code_span_safe(text: str, limit: int | None = None) -> str:
    return _single_line(text).replace("`", CODE_SPAN_TICK)[:limit]


class SessionNotices:
    """Render and schedule permission, detector and session notices."""

    def __init__(
        self,
        guild: discord.Guild,
        ui: SessionUIManager,
        flags: SessionFlags,
        tasks: TaskRegistry,
    ) -> None:
        self.guild = guild
        self.ui_manager = ui
        self.flags = flags
        self.task_registry = tasks
        self._detector_notice_sent = False
        self.notice_at: dict[tuple, float] = {}

    async def send_notice(self, text: str) -> None:
        """Posts a message next to the session's status message."""
        await self.ui_manager.send_notice(text)

    def member_name(self, user_id: int | None) -> str:
        return escape_inline(member_display_name(self.guild, user_id))

    def spawn_notice(self, text: str) -> None:
        """Schedule a channel notice without awaiting Discord I/O under locks."""
        if self.flags.closed or self.flags.control_lost:
            return
        self.task_registry.spawn(self.send_notice(text))

    def throttled_notice(self, key: tuple, text: str, interval_s: float) -> bool:
        now = asyncio.get_running_loop().time()
        last = self.notice_at.get(key)
        if last is not None and now - last < interval_s:
            return False
        self.notice_at[key] = now
        self.spawn_notice(text)
        return True

    def turn_busy(self, user_id: int) -> None:
        """A push-to-talk press that cannot start while someone else is recorded."""
        self.throttled_notice(
            ("turn_busy", user_id),
            f"{self.member_name(user_id)}: I'm recording someone else. Remove and "
            f"re-add {Config.REACTION_TRIGGER_PTT} once they finish.",
            20.0,
        )

    def server_restricted(self, voice: discord.VoiceState | None) -> None:
        """Say why the bot is silent or deaf after a moderator restricted it."""
        if voice is None or self.ui_manager.standby_message is None:
            return
        if voice.mute is True:
            self.throttled_notice(
                ("server_mute",),
                "I'm server-muted, so nobody can hear my replies. "
                "Unmute me, or end the session to avoid paying for unheard answers.",
                30.0,
            )
        if voice.deaf is True:
            self.throttled_notice(
                ("server_deaf",),
                "I'm server-deafened, so I can't hear anyone. Undeafen me to continue.",
                30.0,
            )

    async def safe_ctx_send(self, ctx: commands.Context, text: str) -> None:
        try:
            await ctx.send(text)
        except Exception:
            logger.warning("Failed to send reply in guild %s", self.guild.id)

    async def detector_failed_notice(self) -> None:
        if self._detector_notice_sent or self.flags.closed:
            return
        self._detector_notice_sent = True
        await self.send_notice(
            "Wake word detection could not start for a user. Push-to-talk still works."
        )

    @staticmethod
    def _missing_permissions(
        ctx: commands.Context, voice_channel: object
    ) -> tuple[list[str], list[str]]:
        """Check text & voice permissions; only flags explicit False booleans."""
        me = getattr(getattr(ctx, "guild", None), "me", None)
        if me is None:
            return [], []
        missing_text: list[str] = []
        missing_voice: list[str] = []
        try:
            text_perms_fn = getattr(ctx.channel, "permissions_for", None)
            if callable(text_perms_fn):
                perms = text_perms_fn(me)
                for attr, label in (
                    ("send_messages", "Send Messages"),
                    ("add_reactions", "Add Reactions"),
                    ("read_message_history", "Read Message History"),
                ):
                    if getattr(perms, attr, True) is False:
                        missing_text.append(label)
            voice_perms_fn = getattr(voice_channel, "permissions_for", None)
            if callable(voice_perms_fn):
                vperms = voice_perms_fn(me)
                for attr, label in (("connect", "Connect"), ("speak", "Speak")):
                    if getattr(vperms, attr, True) is False:
                        missing_voice.append(label)
        except Exception:
            return [], []
        return missing_text, missing_voice

    async def check_permissions(
        self, ctx: commands.Context, voice_channel: object
    ) -> bool:
        missing_text, missing_voice = self._missing_permissions(ctx, voice_channel)
        if missing_text or missing_voice:
            parts = []
            if missing_text:
                parts.append(f"{', '.join(missing_text)} (in this text channel)")
            if missing_voice:
                parts.append(f"{', '.join(missing_voice)} (in the voice channel)")
            await self.safe_ctx_send(
                ctx, f"I'm missing required permissions: {'; '.join(parts)}."
            )
            return False
        return True

    async def gateway_reset(self, revoked: bool, ptt_cancelled: bool) -> None:
        parts = ["Connection to Discord was briefly interrupted."]
        if revoked:
            parts.append(
                f"Re-add {Config.REACTION_GRANT_CONSENT} if you want wake-word listening."
            )
        if ptt_cancelled:
            parts.append("Your push-to-talk recording was discarded, not sent.")
        parts.append(
            f"If {Config.REACTION_TRIGGER_PTT} is still highlighted, remove and re-add it."
        )
        await self.send_notice(" ".join(parts))
