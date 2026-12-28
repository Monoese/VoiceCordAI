"""Task cards and controls. Keep requests literal and results scrubbed."""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import discord

from src.ai_services.harness.pi_rpc import Delivery
from src.bot.session.context import SessionDeps
from src.bot.session.notices import discord_length
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_MINUTES = 15
EDIT_INTERVAL_S = 5.0
_RESULT_NOTICE = "AI may read this task."
# Only start at a token boundary. A long word must never be scanned once per
# suffix. Possessive quoted values also redact unterminated/truncated strings.
_SECRET = re.compile(
    r"""(?ix)(?<![\w-])(?:
    (?:sk-|gh[pousr]_|github_pat_|AIza|xox[baprs]-)[\w-]++
    |[\w-]{22,}+\.[\w-]{6}\.[\w-]{25,}+
    |(?:["']?[\w-]*(?:token|secret|password|passwd|passphrase|(?:api|secret|private)[_-]?key|authorization)["']?\s*+[:=]\s*+|bearer\s++)
    (?:"(?:\\.|[^"\\])*+"?|'(?:\\.|[^'\\])*+'?|(?:bearer\s++)?[^\s,;}]*+)
    )"""
)


def scrub(text: str) -> str:
    text = _SECRET.sub("[redacted]", text[:12000])
    for value in (Config.DISCORD_TOKEN, Config.OPENAI_API_KEY, Config.GEMINI_API_KEY):
        if value:
            text = text.replace(value, "[redacted]")
    return text


def visible(text: str) -> str:
    """Keep the formatting. `AllowedMentions.none()` already stops pings."""
    return re.sub(
        r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]",
        " ",
        text.replace("\r\n", "\n"),
    )


def message_parts(
    header: str, body: str, full_text: str, filename: str
) -> tuple[str, discord.File | None]:
    """Keep the preview inside Discord's 2,000 UTF-16 units, including the notice."""
    room = 4000 - len(header.encode("utf-16-le"))
    encoded = body.encode("utf-16-le")
    if len(encoded) <= room:
        return header + body, None
    preview = encoded[: room - 64].decode("utf-16-le", errors="ignore")
    preview = preview.rstrip("`")  # The cut may have split a fence.
    if preview.count("```") % 2:
        preview += "\n```\n"
    file = discord.File(
        io.BytesIO(full_text.encode("utf-8", errors="replace")), filename=filename
    )
    return header + preview, file


def task_channel(deps: SessionDeps):
    status = deps.ui.standby_message
    if not status:
        return None
    if Config.TASK_CARD_CHANNEL is None:
        return status.channel
    channel = deps.guild.get_channel_or_thread(Config.TASK_CARD_CHANNEL)
    if (
        isinstance(channel, discord.abc.Messageable)
        and channel.guild.id == deps.guild.id
    ):
        return channel
    return None


type Stage = (
    Delivery | Literal["pending", "writing", "queued", "denied", "not_posted", "posted"]
)
_STATUS = {
    "posted": "Posted on Discord.",
    "pending": "Sending…",
    "writing": "Sending…",
    "queued": "Pi reads it after its current step.",
    "denied": "Not sent: access or conversation ended.",
    "not_posted": "Not sent: could not post the note.",
    "read": "Pi has read it.",
    "late": "Too late: the task had already ended.",
    "unknown": "I don't know whether Pi got it. Check before you repeat it.",
}


@dataclass(slots=True)
class TaskNote:
    number: int
    text: str = field(repr=False)
    header: str = field(repr=False)
    allowed: Callable[[], bool] = field(repr=False)
    stage: Stage = "pending"
    message_id: int | None = None

    @property
    def status(self) -> str:
        return _STATUS[self.stage]

    @property
    def may_have_changed(self) -> bool:
        return self.stage in ("writing", "queued", "read", "unknown")

    def content(self, status: str) -> str:
        return f"{self.header}\n```\n{self.text}\n```\n{status}"

    def fits(self) -> bool:
        return discord_length(self.content(_STATUS["unknown"])) <= 2000

    async def publish(self, card: discord.Message) -> discord.Message:
        content = self.content(self.status)
        async with asyncio.timeout(5):
            message = await card.reply(
                content,
                allowed_mentions=discord.AllowedMentions.none(),
                suppress_embeds=True,
            )
        if message.content != content:
            raise ValueError("Task note changed")
        self.message_id = message.id
        return message

    async def update(self, message: discord.Message) -> None:
        try:
            async with asyncio.timeout(3):
                await message.edit(
                    content=self.content(self.status),
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except Exception as exc:
            log_unexpected(logger, "Task note update failed", exc=exc)


async def report_changes(
    card: discord.Message, number: int, notes: list[TaskNote]
) -> None:
    """A change without a note still needs an answer, never its contents."""
    lines = [f"Change {note.number}: {note.status}" for note in notes]
    try:
        async with asyncio.timeout(3):
            await card.reply(
                f"Task {number}\n" + "\n".join(lines),
                allowed_mentions=discord.AllowedMentions.none(),
                suppress_embeds=True,
            )
    except Exception as exc:
        log_unexpected(logger, "Task change notice failed", exc=exc)


class BoardCard(discord.ui.View):
    """One message per task. Only posting it gates execution."""

    def __init__(
        self,
        number: int,
        text: str,
        owner_id: int | None,
        act: Callable[[str, discord.Member | discord.User], str],
        author: str | None = None,
    ):
        super().__init__(timeout=None)
        self.number = number
        self.title = f"Task {number}" + (f" · **{author}**" if author else "")
        self.request = f"\n{_RESULT_NOTICE}\n```\n{text}\n```"
        self.owner_id = owner_id
        self.act = act
        self.message: discord.Message | None = None
        self._pending = ""
        self._next_edit = 0.0
        self._updater: asyncio.Task[None] | None = None
        self._ended = asyncio.Event()
        if not owner_id:
            self.remove_item(self.run)
            self.remove_item(self.reject)

    def opening(self) -> str:
        status = "Accepted"
        if self.owner_id:
            status = f"<@{self.owner_id}> Approve? {APPROVAL_MINUTES} min"
        return f"{self.title} · {status}{self.request}"

    async def publish(self, channel: discord.abc.Messageable) -> None:
        mentions = discord.AllowedMentions.none()
        if self.owner_id:
            mentions.users = [discord.Object(id=self.owner_id)]
        content = self.opening()
        async with asyncio.timeout(15):
            self.message = await channel.send(
                content,
                view=self,
                allowed_mentions=mentions,
                suppress_embeds=True,
            )
        if self.message.content != content:
            raise ValueError("Task card changed")

    def progress(self, status: str) -> None:
        if self._ended.is_set() or not self.message:
            return
        self._pending = status
        if not self._updater or self._updater.done():
            self._updater = asyncio.create_task(self._update())

    async def _update(self) -> None:
        loop = asyncio.get_running_loop()
        while self._pending and not self._ended.is_set():
            if loop.time() < self._next_edit:
                try:
                    async with asyncio.timeout_at(self._next_edit):
                        await self._ended.wait()
                    return
                except TimeoutError:
                    if self._ended.is_set():
                        return
            status, self._pending = self._pending, ""
            self._next_edit = loop.time() + EDIT_INTERVAL_S
            await self._edit(status)

    async def _edit(self, status: str) -> None:
        assert self.message
        self.run.disabled = self.reject.disabled = True
        content = f"{self.title} · {status}{self.request}"
        if discord_length(content) > 2000:
            content = f"Task {self.number} · {status}{self.request}"
        hint = "\nReply to answer an open question or change this task."
        if status != "Stopping" and discord_length(content + hint) <= 2000:
            content += hint
        try:
            async with asyncio.timeout(3):
                await self.message.edit(
                    content=content,
                    view=self,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except Exception as exc:
            log_unexpected(logger, "Task status update failed", exc=exc)

    def end_progress(self) -> None:
        self._ended.set()

    async def finish(self, first_line: str, result: str) -> bool:
        self.end_progress()
        if self._updater:
            await self._updater
        self.stop()
        if not self.message:
            return False
        header = f"{self.title} · {_RESULT_NOTICE}\n```\n{first_line}\n```\n"
        preview, file = message_parts(
            header,
            visible(result),
            result,
            f"task-{self.number}.txt",
        )
        # Discord refuses even an empty attachment list without Attach Files, so
        # only a real file names it. The second edit still shows a preview.
        for attempt in range(2):
            content = preview
            upload: dict[str, Any] = {}
            if file and not attempt:
                content += "… (full result attached)"
                upload["attachments"] = [file]
            elif file:
                content += "… (cut)"
            try:
                async with asyncio.timeout(3):
                    await self.message.edit(
                        content=content,
                        allowed_mentions=discord.AllowedMentions.none(),
                        view=None,
                        suppress=True,
                        **upload,
                    )
                return True
            except Exception as exc:
                log_unexpected(logger, "Task result card failed", exc=exc)
        return False

    async def _click(self, interaction: discord.Interaction, action: str) -> None:
        if self.is_finished():
            answer = "This task card is no longer active."
        else:
            answer = self.act(action, interaction.user)
        await interaction.response.send_message(answer, ephemeral=True)

    @discord.ui.button(label="Run", style=discord.ButtonStyle.success)
    async def run(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._click(interaction, "Run")

    @discord.ui.button(label="Reject", style=discord.ButtonStyle.danger)
    async def reject(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._click(interaction, "Reject")

    @discord.ui.button(label="Cancel", style=discord.ButtonStyle.secondary)
    async def cancel(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self._click(interaction, "Cancel")

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task button unavailable", exc=error)
