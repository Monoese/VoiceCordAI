"""Freeze Discord text at input. Only a verified, approved round may fetch files."""

import asyncio
import hashlib
import io
import json
import re
from dataclasses import dataclass

import discord

from src.ai_services.harness.pi_workspace import MemoryLost, PiInputs
from src.bot.tasks.task_store import disk
from src.bot.tasks.task_text import credentials
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
MAX_BYTES = 25 * 1024 * 1024
TOTAL_BYTES = 50 * 1024 * 1024
DOWNLOAD_SECONDS = 60
FILES_ONLY = "Files only work with a new task or Continue."
_LIMIT = "Use up to 10 files, 25 MB each and 50 MB total."


def _name(filename: str, taken: set[str]) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_.-]", "_", filename).lstrip(".-") or "file"
    base, dot, ext = clean.rpartition(".")
    if not base or len(ext) > 16:
        base, dot, ext = clean, "", ""
    base = base[:96]
    name = base + dot + ext
    number = 1
    while name.lower() in taken:
        number += 1
        name = f"{base}-{number}{dot}{ext}"
    taken.add(name.lower())
    return name


@dataclass(frozen=True, slots=True, repr=False)
class Materials:
    channel: int
    snapshot: bytes
    links: tuple[str, ...]
    files: tuple[tuple[str, discord.Attachment], ...]

    @property
    def identity(self) -> str:
        return hashlib.sha256(self.snapshot).hexdigest()

    def local(self, channel: discord.abc.Messageable) -> bool:
        return isinstance(
            channel,
            (discord.abc.GuildChannel, discord.Thread, discord.PartialMessageable),
        ) and (
            channel.id == self.channel
            or isinstance(channel, discord.Thread)
            and channel.parent_id == self.channel
        )

    def notice(self, channel: discord.abc.Messageable) -> str:
        parts = [f"<{url}>" for url in self.links]
        if self.local(channel):
            parts.extend(f"`{name}`" for name, _ in self.files)
        return "\nMaterials for Pi: " + " ".join(parts)

    def upload(self, channel: discord.abc.Messageable) -> discord.File | None:
        if self.local(channel):
            return discord.File(io.BytesIO(self.snapshot), filename="message.txt")
        return None

    async def download(self, batch: PiInputs) -> str | None:
        name = "message.txt"
        try:
            async with asyncio.timeout(DOWNLOAD_SECONDS):
                await disk(batch.open)
                await disk(batch.write, name, self.snapshot)
                total = 0
                for name, attachment in self.files:
                    data = await attachment.read()
                    total += len(data)
                    if (
                        len(data) != attachment.size
                        or len(data) > MAX_BYTES
                        or total > TOTAL_BYTES
                    ):
                        return f"Invalid download size for `{name}`. {_LIMIT}"
                    await disk(batch.write, name, data)
                    del data
                await disk(batch.verify)
        except MemoryLost:
            raise
        except TimeoutError:
            return f"Timed out preparing `{name}`."
        except Exception as exc:
            log_unexpected(logger, "Pi material unavailable", exc=exc)
            return f"Couldn’t download or save `{name}`. Check the file and try again."
        return None


def snapshot(
    target: discord.Message, extra: discord.Message | None = None
) -> Materials | str:
    """extra is the request itself, only when it adds attachments to a reply."""
    links = []
    records = []
    taken = {"message.txt"}
    files = []
    total = 0
    for message in (target, extra):
        if message is None:
            continue
        names = []
        for attachment in message.attachments:
            if reason := credentials(attachment.filename):
                return reason[1]
            name = _name(attachment.filename, taken)
            total += attachment.size
            if (
                len(files) >= 10
                or not 0 <= attachment.size <= MAX_BYTES
                or total > TOTAL_BYTES
            ):
                return f"Can’t add `{name}`. {_LIMIT}"
            files.append((name, attachment))
            names.append(dict(name=name, id=attachment.id, bytes=attachment.size))
        links.append(message.jump_url)
        embeds = [(e.title, e.url) for e in message.embeds if e.title or e.url]
        for value in (
            message.author.display_name,
            message.content,
            *(v for row in embeds for v in row if v),
        ):
            if reason := credentials(value):
                return reason[1]
        records.append(
            dict(
                author=message.author.display_name,
                author_id=message.author.id,
                created=message.created_at.isoformat(),
                link=message.jump_url,
                text=message.content,
                embeds=embeds,
                files=names,
            )
        )
    data = json.dumps(records, ensure_ascii=False, indent=2).encode()
    return Materials(target.channel.id, data, tuple(links), tuple(files))
