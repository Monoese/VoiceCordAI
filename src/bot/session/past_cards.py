"""Best-effort recovery, not the source of truth for any live control."""

import asyncio
import sqlite3

import discord

from src.storage import Database
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


def previous(db: sqlite3.Connection) -> list[sqlite3.Row]:
    db.execute("""CREATE TABLE IF NOT EXISTS voice_messages(
        message INTEGER PRIMARY KEY, guild INTEGER NOT NULL, channel INTEGER NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('card','cost'))) STRICT""")
    return db.execute("SELECT * FROM voice_messages").fetchall()


async def _forget(db: Database, gid: int, mid: int) -> None:
    def remove(c: sqlite3.Connection) -> None:
        c.execute("DELETE FROM voice_messages WHERE message=? AND guild=?", (mid, gid))

    try:
        await db.transaction(remove)
    except Exception as exc:
        log_unexpected(logger, "Could not forget voice message", exc=exc)


async def record(
    db: Database | None, gid: int, message: discord.Message, kind: str | None
) -> None:
    if not db:
        return
    if not kind:
        await _forget(db, gid, message.id)
        return
    mid, channel = message.id, message.channel.id

    def save(c: sqlite3.Connection) -> None:
        c.execute(
            "INSERT OR IGNORE INTO voice_messages VALUES(?,?,?,?)",
            (mid, gid, channel, kind),
        )

    try:
        await db.transaction(save)
    except Exception as exc:
        log_unexpected(logger, "Could not track voice message", exc=exc)


async def retire(bot: discord.Client, db: Database, rows: list[sqlite3.Row]) -> None:
    if not bot.user:
        return
    for row in rows:
        try:
            guild = bot.get_guild(row["guild"])
            channel = guild.get_channel_or_thread(row["channel"]) if guild else None
            if not isinstance(channel, discord.abc.Messageable):
                continue
            async with asyncio.timeout(5):
                m = await channel.fetch_message(row["message"])
                if (
                    m.id != row["message"]
                    or m.channel.id != row["channel"]
                    or m.guild is not guild
                    or m.author.id != bot.user.id
                    or m.type != discord.MessageType.default
                ):
                    continue
                if (
                    row["kind"] == "card"
                    and "Enabled for:" in m.content
                    and "hands-free joining" in m.content
                ):
                    await m.edit(content="Ended", view=None)
                elif (
                    row["kind"] == "cost"
                    and m.content.startswith("Connected for ")
                    and "costs money even in silence." in m.content
                ):
                    await m.delete()
                else:
                    continue
        except discord.NotFound:
            pass
        except Exception as exc:
            log_unexpected(logger, "Could not retire voice message", exc=exc)
            continue
        await _forget(db, row["guild"], row["message"])
