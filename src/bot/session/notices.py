"""Render Discord display names, schedule notices and check permissions."""

from __future__ import annotations

import asyncio
import os
import re
from typing import TYPE_CHECKING, Literal

import discord
from discord.ext import commands

from src.config.config import Config
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.bot.session.context import SessionFlags, TaskRegistry
    from src.bot.session.session_ui_manager import SessionUIManager

logger = get_logger(__name__)

type Trigger = Literal["ear", "ptt", "word", "join"]
type IgnoredReason = Literal[
    "access",
    "switching",
    "control",
    "voice",
    "reader",
    "absent",
    "missed",
    "ended",
    "ending",
    "deaf",
    "shared",
]

RECEIPT_S = 60
DEAFENED = "I’m server-deafened. Ask a moderator to undeafen me."
RECONNECTING = "Reconnecting everyone. Wait for 🟢."


def reader_notice() -> str:
    prefix = Config.COMMAND_PREFIX
    return f"I can’t receive audio. Restart with `{prefix}disconnect` then `{prefix}connect`. This stops tasks."


async def receipt(ctx: commands.Context, text: str) -> None:
    await ctx.send(text, delete_after=RECEIPT_S, suppress_embeds=True)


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


# discord.py 2.7.1's ignore_links=False, without positional re.sub count/flags.
_MARKDOWN = re.compile(
    r"[_\\~|*`]|^>(?:>>)?\s|\[.+\]\(.+\)|^#{1,3}|^\s*-", re.MULTILINE
)


def escape_markdown(text: str) -> str:
    return _MARKDOWN.sub(r"\\\g<0>", text)


def escape_inline(text: str) -> str:
    return escape_markdown(_single_line(text))


def discord_length(text: str) -> int:
    """Discord counts UTF-16 units: most emoji are two."""
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def clip(text: str, limit: int) -> str:
    units = text.encode("utf-16-le", errors="surrogatepass")
    return units[: 2 * limit].decode("utf-16-le", errors="ignore")


def wake_word_name() -> str:
    """Derive display name of the configured wake word from its model filename."""
    model_filename = os.path.basename(Config.WAKE_WORD_MODEL_PATH)
    return model_filename.split("_")[0].capitalize()


def _label(trigger: Trigger) -> str:
    if trigger == "word":
        return f"'{wake_word_name()}'"
    if trigger == "join":
        return "**Join**"
    ear = trigger == "ear"
    return Config.REACTION_GRANT_CONSENT if ear else Config.REACTION_TRIGGER_PTT


def retry(trigger: Trigger) -> str:
    # A reaction stays lit although it did nothing.
    label = _label(trigger)
    if trigger == "word":
        return f"say {label} again"
    if trigger == "join":
        return f"press {label} again"
    return f"remove {label} and add it again"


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
        self.notice_at: dict[tuple, float] = {}

    async def send_notice(self, text: str, *, keep: bool = False) -> None:
        """Posts a message next to the session's status message."""
        await self.ui_manager.send_notice(text, keep=keep)

    def member_name(self, user_id: int | None) -> str:
        return escape_inline(member_display_name(self.guild, user_id))

    def spawn_notice(self, text: str, *, keep: bool = False) -> None:
        """Schedule a channel notice without awaiting Discord I/O under locks."""
        if self.flags.closed or self.flags.control_lost:
            return
        self.task_registry.spawn(
            self.send_notice(text, keep=True) if keep else self.send_notice(text)
        )

    def throttled_notice(self, key: tuple, text: str, interval_s: float) -> bool:
        now = asyncio.get_running_loop().time()
        last = self.notice_at.get(key)
        if last is not None and now - last < interval_s:
            return False
        self.notice_at[key] = now
        self.spawn_notice(text)
        return True

    def server_restricted(self, voice: discord.VoiceState | None) -> None:
        """Say why the bot is silent or deaf after a moderator restricted it."""
        deaf = voice is not None and voice.deaf is True
        if deaf is not self.flags.deafened:
            self.flags.deafened = self.ui_manager.deafened = deaf
            self.ui_manager.schedule_update()
        if voice is None or self.ui_manager.standby_message is None:
            return
        if voice.mute is True:
            self.throttled_notice(
                ("server_mute",),
                "I’m server-muted. You can’t hear me. The call can still cost money.",
                30.0,
            )
        if voice.deaf is True:
            self.throttled_notice(
                ("server_deaf",),
                DEAFENED,
                30.0,
            )

    def ignored(
        self,
        user_id: int,
        trigger: Trigger,
        reason: IgnoredReason,
        member: discord.Member | discord.User | None = None,
    ) -> None:
        """Say why a click or the wake word did nothing, and what to do."""
        name = escape_inline(member_display_name(self.guild, user_id, member))
        access = reason == "access"
        self.throttled_notice(
            ("ignored", user_id, reason)
            if access
            else ("ignored", user_id, trigger, reason),
            f"{name}: {self.why(trigger, reason)}",
            600.0 if access else 20.0,
        )

    @staticmethod
    def why(trigger: Trigger, reason: IgnoredReason) -> str:
        again = retry(trigger)
        return {
            "access": "That control is restricted here.",
            "switching": f"After the switch, {again}.",
            "control": f"When Discord reconnects, {again}.",
            "voice": f"When Discord reconnects, {again}.",
            "reader": reader_notice(),
            "absent": f"Join my voice channel, then {again}.",
            "missed": f"Discord reconnected. Please {again}.",
            "ending": f"The last call is closing. In a moment, {again}.",
            "deaf": DEAFENED,
            "ended": f"Session ended. Use `{Config.COMMAND_PREFIX}connect`.",
            "shared": "Use **Join** on this model.",
        }[reason]

    async def safe_ctx_send(self, ctx: commands.Context, text: str) -> None:
        try:
            await receipt(ctx, text)
        except Exception:
            logger.warning("Failed to send reply in guild %s", self.guild.id)

    def no_detector(self, user_id: int, *, shared: bool = False) -> None:
        """The card lists this person as opted in, yet nobody listens for them."""
        other = _label("join" if shared else "ptt")
        self.throttled_notice(
            ("no_detector", user_id),
            f"{self.member_name(user_id)}: I can’t detect “{wake_word_name()}” for you right now. Use {other}.",
            600.0,
        )

    @staticmethod
    def posting_permission(channel: object) -> tuple[str, str]:
        if isinstance(channel, discord.Thread):
            return "send_messages_in_threads", "Send Messages in Threads"
        return "send_messages", "Send Messages"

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
                    SessionNotices.posting_permission(ctx.channel),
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
        if isinstance(voice_channel, discord.StageChannel):
            await self.safe_ctx_send(
                ctx,
                "I can't talk in a Stage channel. Join a normal voice channel and try again.",
            )
            return False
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

    async def gateway_reset(
        self, revoked: bool, *, call: Literal["ended", "on", "none"] | None = None
    ) -> None:
        """`call`: what became of a call that everybody shares, if the model holds one."""
        ptt = Config.REACTION_TRIGGER_PTT
        parts = []
        if call is None:
            parts.append(f"If {ptt} is lit, remove and add it again.")
        elif call == "ended":
            parts.append("Call ended. Press **Join** to return.")
        elif call == "on":
            parts.append("Check who’s still in on the card.")
        if revoked:
            parts.append(
                f"Add {Config.REACTION_GRANT_CONSENT} again to restore wake listening."
            )
        if parts:
            await self.send_notice("Discord reconnected. " + " ".join(parts))
