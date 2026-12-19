"""Render raw Discord member names at the final display boundary."""

import re

import discord

CODE_SPAN_TICK = "\u02bc"


def member_display_name(
    guild: discord.Guild, user_id: int | None, member: discord.Member | discord.User | None = None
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
