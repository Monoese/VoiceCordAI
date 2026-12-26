"""Task cards and controls. Keep requests literal and results scrubbed."""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import Callable
from typing import Any

import discord

from src.ai_services.interface import PublishCheck
from src.bot.session.context import SessionDeps
from src.bot.session.notices import escape_inline
from src.config.config import Config
from src.core.tasks import TaskProgress
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_MINUTES = 15
MILESTONE: dict[TaskProgress, str] = {
    "started": "Starting / 正在启动",
    "working": "Working / 处理中",
    "checking": "Checking / 核对中",
    "revising": "Revising / 修订中",
    "queued": "Queued / 已排队",
}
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


def _escaped(text: str) -> str:
    text = re.sub(
        r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069\ud800-\udfff]",
        " ",
        text,
    )
    text = "\n".join(escape_inline(line) for line in text.splitlines())
    text = text.replace("@", "@\u200b").replace("<", "‹").replace("`", "ˋ")
    return text


def safe_card(text: str) -> str:
    return (
        _escaped(scrub(text))
        .encode("utf-16-le")[:3800]
        .decode("utf-16-le", errors="ignore")
    )


async def _render(text: str) -> str:
    # Escape short milestones inline; keep full result formatting off-loop.
    return (
        await asyncio.to_thread(safe_card, text)
        if len(text) > 1900
        else safe_card(text)
    )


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


class BoardCard(discord.ui.View):
    """One message per task. Only posting it gates execution."""

    def __init__(
        self,
        number: int,
        text: str,
        owner_id: int | None,
        act: Callable[[str, discord.Member | discord.User], str],
    ):
        super().__init__(timeout=None)
        self.number = number
        self.request = f"\n```\n{text}\n```"
        self.owner_id = owner_id
        self.act = act
        self.message: discord.Message | None = None
        if not owner_id:
            self.remove_item(self.run)
            self.remove_item(self.reject)

    async def publish(self, channel: discord.abc.Messageable) -> None:
        mentions = discord.AllowedMentions.none()
        status = "Accepted"
        if self.owner_id:
            status = f"Waiting for owner approval · <@{self.owner_id}> · {APPROVAL_MINUTES} min"
            mentions.users = [discord.Object(id=self.owner_id)]
        content = f"Task {self.number} · {status}{self.request}"
        async with asyncio.timeout(15):
            self.message = await channel.send(
                content,
                view=self,
                allowed_mentions=mentions,
                suppress_embeds=True,
            )
        if self.message.content != content:
            raise ValueError("Task card changed")

    async def working(self) -> None:
        assert self.message
        self.run.disabled = self.reject.disabled = True
        try:
            async with asyncio.timeout(3):
                await self.message.edit(
                    content=f"Task {self.number} · Working{self.request}",
                    view=self,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except Exception as exc:
            log_unexpected(logger, "Task status update failed", exc=exc)

    async def finish(self, first_line: str, result: str) -> bool:
        if not self.message:
            return False
        header = f"Task {self.number}\n```\n{first_line}\n```\n"
        body = (await asyncio.to_thread(_escaped, result)).encode("utf-16-le")
        room = 4000 - len(header.encode("utf-16-le"))
        long = len(body) > room
        if long:
            body = body[: room - 64]
        preview = header + body.decode("utf-16-le", errors="ignore")
        # If attachments aren't allowed, the second edit still shows a preview.
        for attempt in range(2):
            content = preview
            files = []
            if long and not attempt:
                content += "… (full result attached)"
                files.append(
                    discord.File(
                        io.BytesIO(result.encode("utf-8", errors="replace")),
                        filename=f"task-{self.number}.txt",
                    )
                )
            elif long:
                content += "… (cut)"
            try:
                async with asyncio.timeout(3):
                    await self.message.edit(
                        content=content,
                        attachments=files,
                        allowed_mentions=discord.AllowedMentions.none(),
                        view=None,
                        suppress=True,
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


class CancelView(discord.ui.View):
    def __init__(
        self,
        job_id: str,
        guild_id: int,
        channel_id: int,
        owner_id: int,
        cancel: Callable[[int, str], bool],
    ):
        super().__init__(timeout=Config.PI_JOB_TIMEOUT_S + 30)
        self.job_id = job_id
        self.guild_id = guild_id
        self.channel_id = channel_id
        self.owner_id = owner_id
        self.message_id: int | None = None
        self.cancel_job = cancel

    @discord.ui.button(label="Cancel / 取消", style=discord.ButtonStyle.danger)
    async def cancel(
        self, interaction: discord.Interaction, button: discord.ui.Button
    ) -> None:
        if interaction.user.id != self.owner_id:
            await interaction.response.send_message(
                "Only the person who asked for this task can cancel it. / 只有发起人可以取消。",
                ephemeral=True,
            )
            return
        if (
            not self.is_finished()
            and interaction.guild_id == self.guild_id
            and interaction.channel_id == self.channel_id
            and interaction.message
            and self.message_id == interaction.message.id
        ):
            self.cancel_job(self.owner_id, self.job_id)
        await interaction.response.defer()

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task button unavailable", exc=error)


class TaskCards:
    """A single job's writer; the job's random id doubles as its generation."""

    def __init__(self, deps: SessionDeps, can_publish: PublishCheck):
        self.deps = deps
        self.allowed = can_publish
        self.message: discord.Message | None = None
        self.view: CancelView | None = None
        self.lock = asyncio.Lock()
        self.next_edit = 0.0
        self.latest: TaskProgress | None = None
        self.draining = False
        self.final = False
        self.changed = asyncio.Event()

    async def send(
        self,
        text: str,
        *,
        job_id: str = "",
        owner_id: int = 0,
        cancel: Callable[[int, str], bool] | None = None,
    ) -> bool:
        async with self.lock:
            channel = task_channel(self.deps)
            if not channel or not self.allowed():
                return False
            if cancel:
                self.view = CancelView(
                    job_id, self.deps.guild.id, channel.id, owner_id, cancel
                )
            try:
                mentions = discord.AllowedMentions.none()
                async with asyncio.timeout(3):
                    content = await _render(text)
                    if not self.allowed():
                        return False
                    self.message = await channel.send(
                        content,
                        allowed_mentions=mentions,
                        suppress_embeds=True,
                        view=self.view or discord.utils.MISSING,
                    )
                self.next_edit = asyncio.get_running_loop().time() + 2
                if self.view:
                    self.view.message_id = self.message.id
                if not self.allowed():
                    await self._delete()
                    return False
                return True
            except Exception as exc:
                log_unexpected(logger, "Task card unavailable", exc=exc)
                return False
            finally:
                if not self.message:
                    self.stop()

    def stop(self) -> None:
        self.final = True
        self.changed.set()
        if self.view:
            self.view.stop()

    async def _delete(self) -> None:
        self.stop()
        message, self.message = self.message, None
        if message:
            try:
                async with asyncio.timeout(3):
                    await message.delete()
            except Exception as exc:
                log_unexpected(logger, "Task card deletion failed", exc=exc)

    async def delete(self) -> None:
        self.stop()
        async with self.lock:
            await self._delete()

    async def finish(self, text: str) -> bool:
        """Show the final text. Editing is repeatable, so one failure is retried."""
        return await self.edit(text, final=True) or await self.edit(text, final=True)

    async def edit(self, text: str, *, final: bool) -> bool:
        if final:
            self.stop()
        async with self.lock:
            if (self.final and not final) or not self.message:
                return False
            try:
                mentions = discord.AllowedMentions.none()
                async with asyncio.timeout(3):
                    content = await _render(text)
                    if not self.allowed() or self.final and not final:
                        return False
                    await self.message.edit(
                        content=content,
                        view=None if final else self.view,
                        allowed_mentions=mentions,
                        suppress=True,
                    )
                return True
            except Exception as exc:
                log_unexpected(logger, "Task card update failed", exc=exc)
                return False
            finally:
                self.next_edit = asyncio.get_running_loop().time() + 2

    async def progress(self, progress: TaskProgress) -> None:
        if self.final:
            return
        self.latest = progress
        if self.draining:
            return
        self.draining = True
        try:
            while self.latest and not self.final:
                delay = self.next_edit - asyncio.get_running_loop().time()
                if delay > 0:
                    try:
                        async with asyncio.timeout(delay):
                            await self.changed.wait()
                    except TimeoutError:
                        continue
                    return
                latest, self.latest = self.latest, None
                await self.edit("🛠️ Working…\n" + MILESTONE[latest], final=False)
        finally:
            self.draining = False
