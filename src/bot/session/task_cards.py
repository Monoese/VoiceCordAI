"""Task cards and controls. Keep requests literal and results scrubbed."""

from __future__ import annotations

import asyncio
import io
import re
from collections.abc import Callable
from typing import Any

import discord

from src.bot.session.context import SessionDeps
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_MINUTES = 15
_RESULT_NOTICE = "Later models may see the summary."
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


def _visible(text: str) -> str:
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
        self.request = f"\n{_RESULT_NOTICE}\n```\n{text}\n```"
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
            status = f"<@{self.owner_id}> Approve? {APPROVAL_MINUTES} min"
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
        header = f"Task {self.number} · {_RESULT_NOTICE}\n```\n{first_line}\n```\n"
        preview, file = message_parts(
            header,
            _visible(result),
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
