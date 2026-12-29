"""One public task destination, kept across attempts and gateway resets."""

import asyncio
import io
from datetime import datetime
from typing import Any

import discord

from src.bot.tasks.task_access import TaskAccess
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
INTRO = "Mention me or use the buttons to reach Pi. Everything else is just chat."
RECENT_IDS = 2048


class Recent[K, V](dict[K, V]):
    """For duplicate refusals and helpful replies to old posts, never authorization."""

    def __setitem__(self, key: K, value: V) -> None:
        super().__setitem__(key, value)
        if len(self) > RECENT_IDS:
            del self[next(iter(self))]


class Calls(Recent[str | int, None]):
    """Once a Discord snowflake falls out, older messages cannot start work."""

    retired = -1

    def seen(self, key: str | int) -> bool:
        if key in self or isinstance(key, int) and key <= self.retired:
            return True
        if len(self) >= RECENT_IDS:
            oldest = next(iter(self))
            if isinstance(oldest, int):
                self.retired = max(self.retired, oldest)
        self[key] = None
        return False


class TaskRoute:
    def __init__(self, access: TaskAccess, channel: discord.abc.Messageable):
        self.access = access
        self.channel = channel
        self.card: discord.Message | None = None
        self.card_id: int | None = None
        self.thread_id: int | None = None
        self.initial = ""
        self.since = discord.utils.utcnow()

    def changed(self, message: discord.Message | None = None) -> None:
        if message:
            if isinstance(message.edited_at, datetime):
                self.since = message.edited_at
                return
            self.since = message.created_at
        else:
            self.since = discord.utils.utcnow()

    async def load(self) -> None:
        if self.card_id and not self.card:
            self.card = await self.channel.fetch_message(self.card_id)
            if self.card.id != self.card_id:
                raise ValueError("Wrong task card")
            if not self.thread_id:
                self.initial = self.card.content

    async def start(self, title: str) -> None:
        card = self.card
        if (
            not card
            or not isinstance(self.channel, discord.TextChannel)
            or self.channel.type is not discord.ChannelType.text
        ):
            return
        try:
            async with asyncio.timeout(5):
                thread = await card.create_thread(
                    name=title[:100], auto_archive_duration=4320
                )
                if thread.id != card.id or thread.guild.id != self.access.guild_id:
                    return
                await thread.send(
                    INTRO, allowed_mentions=discord.AllowedMentions.none()
                )
                await thread.send(
                    self.initial,
                    allowed_mentions=discord.AllowedMentions.none(),
                    suppress_embeds=True,
                )
                self.initial = ""
                self.thread_id = thread.id
        except Exception as exc:
            log_unexpected(logger, "Task thread creation failed", exc=exc)

    async def _thread(self) -> discord.Thread | None:
        guild = self.access.guild
        if not self.thread_id or not guild:
            return None
        try:
            async with asyncio.timeout(2):
                thread = guild.get_thread(self.thread_id)
                if thread is None:
                    thread = await guild.fetch_channel(self.thread_id)
                if (
                    isinstance(thread, discord.Thread)
                    and thread.guild.id == guild.id
                    and thread.id == self.thread_id
                ):
                    return (
                        await thread.edit(archived=False) if thread.archived else thread
                    )
        except Exception as exc:
            log_unexpected(logger, "Task thread unavailable", exc=exc)
        return None

    async def send(
        self, content: str, *, reply_to: discord.Message | None = None, **kwargs: Any
    ) -> discord.Message:
        """Only a definite refusal permits another send. Discord closes uploads on failure."""
        assert self.card
        if thread := await self._thread():
            file: discord.File | None = kwargs.get("file")
            data = b""
            try:
                if file:
                    # The source is a bounded, in-memory upload.
                    data = file.fp.read()
                    file.reset()
                return await thread.send(content, **kwargs)
            except discord.HTTPException as exc:
                if exc.status not in (403, 404) and exc.code != 50083:
                    raise
                if file:
                    kwargs["file"] = discord.File(
                        io.BytesIO(data), filename=file.filename
                    )
        target = self.card if self.thread_id else (reply_to or self.card)
        return await target.reply(content, **kwargs)

    async def record(self, content: str, mentions: discord.AllowedMentions) -> None:
        posted = await self.send(
            content, allowed_mentions=mentions, suppress_embeds=True
        )
        if posted.content != content:
            raise ValueError("Public request changed")
