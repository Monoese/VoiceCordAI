"""Task cards and controls. Keep requests literal and results scrubbed."""

from __future__ import annotations

import asyncio
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import discord

from src.ai_services.harness.pi_rpc import Delivery
from src.bot.session.announcements import BACKGROUND, Ticket
from src.bot.session.context import SessionDeps
from src.bot.session.display_links import clip_links
from src.bot.session.notices import RECEIPT_S, discord_length
from src.config.config import Config
from src.core.tasks import RESULT_LINE_BYTES
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_MINUTES = 15
EDIT_INTERVAL_S = 5.0
_RESULT_NOTICE = "-# Voice AI may read this task."
_RETENTION = (
    "Pi keeps files and memory on the bot’s computer until /clear or session end."
)
NO_CONTINUE = "-# This round can’t be continued."


def task_label(number: int, follow_up: int) -> str:
    return f"Task {number}" + (f" · Follow-up {follow_up}" if follow_up else "")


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


def scrub(text: str, *, limit: int = 12_000) -> str:
    """Bound the input. Replacement can expand it; budget the output separately."""
    text = Config.safe_prefix(text, limit)
    for value in sorted(Config.credential_values(), key=len, reverse=True):
        text = text.replace(value, "[redacted]")
    return _SECRET.sub("[redacted]", text)


def quoted_line(
    head: str, text: str, tail: str = "", *, limit: int = RESULT_LINE_BYTES
) -> str:
    """Keep the public text quoted, even when clipping multibyte data."""
    data = json.dumps(" ".join(text.split()), ensure_ascii=False)[1:-1]
    room = limit - len((head + tail).encode()) - 2
    if len(data.encode()) > room:
        data = data.encode()[: room - 3].decode(errors="ignore").rstrip("\\") + "…"
    return f'{head}"{data}"{tail}'


def visible(text: str) -> str:
    """Keep the formatting. `AllowedMentions.none()` already stops pings."""
    return re.sub(
        r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]",
        " ",
        text.replace("\r\n", "\n"),
    )


def clip_markdown(text: str, limit: int) -> str:
    """Keep complete spans. Reserve a closing fence before Discord's footer."""
    preview = clip_links(text, limit)
    if preview.count("```") % 2:
        preview = clip_links(text, limit - 4)
        if preview.count("```") % 2:
            preview += "\n```"
    return preview


def message_parts(
    header: str,
    body: str,
    filename: str | None = None,
    *,
    spare: int = 0,
    truncated: bool = False,
    file_limit: int | None = None,
) -> tuple[str, discord.File | None]:
    """No upload: leave as much as possible on Discord, including the warning."""
    text = visible(body)
    room = 2000 - discord_length(header) - spare
    suffix = "\nText cut off." if truncated else ""
    if discord_length(text + suffix) <= room:
        return header + text + suffix, None
    if filename:
        data = body.encode("utf-8", errors="replace")
        if file_limit is not None and len(data) > file_limit:
            body = data[:file_limit].decode(errors="ignore")
            data = body.encode()
            truncated = True
        if data:
            file = discord.File(io.BytesIO(data), filename=filename)
            preview = visible(body).strip().partition("\n\n")[0]
            suffix = (
                f"\nFirst {len(body):,} characters attached."
                if truncated
                else "\nFull text attached."
            )
            return header + clip_markdown(
                preview, min(450, room - discord_length(suffix))
            ) + suffix, file
    suffix = "\nText cut off · couldn’t attach the full version."
    return header + clip_markdown(text, room - discord_length(suffix)) + suffix, None


def stopping(number: int) -> str:
    return f"Stopping task {number}. This won’t undo earlier actions."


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
    "posted": "Posted in Discord.",
    "pending": "Sending…",
    "writing": "Sending…",
    "queued": "Queued for Pi’s next step.",
    "denied": "Not sent: access or conversation ended.",
    "not_posted": "Not sent: could not post the note.",
    "read": "Pi read this.",
    "late": "Too late: the task had already ended.",
    "unknown": "Delivery unknown. Check before repeating.",
}


@dataclass(slots=True)
class TaskNote:
    number: int
    text: str = field(repr=False)
    header: str = field(repr=False)
    allowed: Callable[[], bool] = field(repr=False)
    source: Literal["voice", "text", "skip"]
    stage: Stage = "pending"
    message_id: int | None = None

    @property
    def status(self) -> str:
        return _STATUS[self.stage]

    @property
    def may_have_changed(self) -> bool:
        return self.stage in ("writing", "queued", "read", "unknown")

    def record(self, ticket: Ticket, task: str, *, answer: bool) -> None:
        assert self.message_id is not None
        if self.source == "skip":
            line = f"Question for task {task} skipped."
        else:
            action = "Answer" if answer else "Change"
            line = quoted_line(
                f"{action} for task {task}: ",
                scrub(self.text),
                limit=RESULT_LINE_BYTES - len(BACKGROUND),
            )
        ticket.note(line, background=None if self.source == "voice" else line)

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
    card: discord.Message, number: str, notes: list[TaskNote]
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
    """Only the verified request gates execution. Its result gets one reply."""

    def __init__(
        self,
        number: int,
        text: str,
        owner_id: int | None,
        act: Callable[[str, discord.Member | discord.User], str],
        author: str | None = None,
        follow_up: int = 0,
    ):
        super().__init__(timeout=None)
        self.number = number
        self.follow_up = follow_up
        self.label = task_label(number, follow_up)
        self.reply: discord.Message | None = None
        self.fallback: discord.Message | None = None
        self.author = author
        self.request = f"\n```\n{text}\n```"
        self.owner_id = owner_id
        self.act = act
        self.message: discord.Message | None = None
        self._pending: tuple[str, str] | None = None
        self._next_edit = 0.0
        self._updater: asyncio.Task[None] | None = None
        self._ended = asyncio.Event()
        if not owner_id:
            self.remove_item(self.run)
            self.remove_item(self.reject)

    def _heading(self, status: str) -> str:
        return f"**Pi · {self.label} · {status}**"

    def _content(
        self,
        status: str,
        hint: str = "",
        *,
        opening: bool = False,
        finished: bool = False,
    ) -> str:
        request = self.request if finished else f"{self.request}\n{_RESULT_NOTICE}"
        body = f" · {self.author or 'voice'}{request}"
        content = self._heading(status) + body
        if discord_length(content) > 2000:
            content = f"{self.label} · {status}{body}"
        if discord_length(content) > 2000 and not (opening and self.author):
            content = f"{self.label} · {status}{request}"
        if hint and discord_length(content + "\n" + hint) <= 2000:
            content += "\n" + hint
        return content

    def opening(self) -> str:
        if not self.owner_id:
            return self._content("Starting", opening=True)
        body = f" · {self.author or 'voice'}{self.request}\n<@{self.owner_id}>"
        deadline = f"{APPROVAL_MINUTES} min"
        content = f"{self._heading('Needs approval')}{body} Run this on the host? You have {deadline}.\n{_RESULT_NOTICE}"
        if discord_length(content) > 2000:
            # Compress only the prompt, never the request or requester.
            content = f"{self.label}{body} Approve? {deadline}\n{_RESULT_NOTICE}"
        return content

    @staticmethod
    def _notice(content: str) -> str:
        # `/help` says it too, so the longest requests can do without.
        line = content + "\n-# " + _RETENTION
        return line if discord_length(line) <= 2000 else content

    async def publish(self, channel: discord.abc.Messageable) -> None:
        mentions = discord.AllowedMentions.none()
        if self.owner_id:
            mentions.users = [discord.Object(id=self.owner_id)]
        content = self._notice(self.opening())
        async with asyncio.timeout(15):
            self.message = await channel.send(
                content,
                view=self,
                allowed_mentions=mentions,
                suppress_embeds=True,
            )
        if self.message.content != content:
            raise ValueError("Task card changed")

    def progress(self, status: str, *, question: discord.Message | None = None) -> None:
        if self._ended.is_set() or not self.message:
            return
        if question:
            hint = f"[Open question]({question.jump_url})"
        elif self.owner_id:
            hint = "Only the bot owner can answer or change this task."
        else:
            hint = "Reply to answer an open question or change this task."
        self._pending = status, hint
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
            (status, hint), self._pending = self._pending, None
            self._next_edit = loop.time() + EDIT_INTERVAL_S
            await self._edit(status, hint)

    async def _edit(self, status: str, hint: str) -> None:
        assert self.message
        self.remove_item(self.run)
        self.remove_item(self.reject)
        if status == "Stopping":
            self.clear_items()
            hint = ""
        content = self._notice(self._content(status, hint))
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

    async def _reply(
        self,
        status: str,
        parts: Callable[[str, bool], tuple[str, discord.File | None]],
        author_id: int | None,
        continuation: discord.ui.View | None,
    ) -> discord.Message:
        assert self.message
        mentions = discord.AllowedMentions.none()
        header = self._heading(status)
        if author_id:
            header = f"<@{author_id}> " + header
            mentions.users = [discord.Object(id=author_id)]
        content, file = parts(header + "\n", True)
        upload: dict[str, Any] = {"file": file} if file else {}
        if continuation:
            upload["view"] = continuation
        async with asyncio.timeout(5):
            return await self.message.reply(
                content,
                **upload,
                allowed_mentions=mentions,
                suppress_embeds=True,
            )

    async def finish(
        self,
        first_line: str,
        status: str,
        result: str,
        *,
        verified: bool,
        author_id: int | None,
        truncated: bool,
        file_limit: int,
        continuation: discord.ui.View | None = None,
    ) -> bool:
        self.end_progress()
        if self._updater:
            await self._updater
        self.stop()
        if not self.message:
            return False

        def parts(header: str, attach: bool) -> tuple[str, discord.File | None]:
            if status == "Result" and continuation is None:
                header += NO_CONTINUE + "\n"
            return message_parts(
                header,
                result,
                f"task-{self.number}.txt" if attach else None,
                spare=len(NO_CONTINUE) + 1 if continuation else 0,
                truncated=truncated,
                file_limit=file_limit,
            )

        # A timeout may have delivered the ping. Never retry the reply.
        view = None
        if verified:
            try:
                self.reply = reply = await self._reply(
                    status, parts, author_id, continuation
                )
            except Exception as exc:
                log_unexpected(logger, "Task result reply failed", exc=exc)
            else:
                view = discord.ui.View()
                view.add_item(
                    discord.ui.Button(label="View result", url=reply.jump_url)
                )
        try:
            async with asyncio.timeout(3):
                if view:
                    await self._settle(self._content(status, finished=True), view)
                else:
                    header = f"{self._heading(status)} · {self.author or 'voice'}\n```\n{first_line}\n```\n{_RESULT_NOTICE}\n"
                    # The attempted reply may have consumed or closed its file.
                    content, file = parts(header, True)
                    try:
                        self.fallback = await self._settle(content, continuation, file)
                    except discord.Forbidden:
                        if not file:
                            raise
                        content, _ = parts(header, False)
                        self.fallback = await self._settle(content, continuation)
            return True
        except Exception as exc:
            log_unexpected(logger, "Task result card failed", exc=exc)
            return False

    async def _settle(
        self,
        content: str,
        view: discord.ui.View | None,
        file: discord.File | None = None,
    ) -> discord.Message:
        assert self.message
        upload: dict[str, Any] = {"attachments": [file]} if file else {}
        return await self.message.edit(
            content=content,
            allowed_mentions=discord.AllowedMentions.none(),
            view=view,
            suppress=True,
            **upload,
        )

    async def _click(self, interaction: discord.Interaction, action: str) -> None:
        if self.is_finished():
            answer = "This task card is no longer active."
        else:
            answer = self.act(action, interaction.user)
        await interaction.response.send_message(
            answer, ephemeral=True, delete_after=RECEIPT_S
        )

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
