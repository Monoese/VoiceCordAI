"""A public question belongs to one Pi request, even after the next one opens."""

import asyncio
import time
from math import inf
from collections.abc import Callable
from typing import Any

import discord

from src.bot.session.announcements import Announcement, Updates
from src.bot.tasks.task_buttons import TaskView
from src.bot.tasks.task_route import TaskRoute
from src.bot.session.conversation_memory import Line
from src.bot.session.notices import (
    RECEIPT_S,
    discord_length,
    escape_inline,
    wake_word_name,
)
from src.bot.tasks.task_cards import (
    TaskNote,
    clip_markdown,
    quoted_line,
    scrub,
    visible,
)
from src.core.tasks import RESULT_LINE_BYTES
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
WAIT_S = 1800.0
CLOSED = "That question is closed."
SKIP = "The person did not answer. Decide yourself or finish without it."


class AnswerModal(discord.ui.Modal, title="Answer publicly"):
    answer = discord.ui.TextInput(
        label="Sent to Pi and posted in the task channel",
        style=discord.TextStyle.paragraph,
        max_length=1900,
    )

    def __init__(self, question: "Question"):
        super().__init__(
            title=f"Task {question.number} · Public answer", timeout=WAIT_S
        )
        self.question = question

    async def on_submit(self, interaction: discord.Interaction) -> None:
        await self.question.respond(interaction, self.answer.value, modal=True)

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        log_unexpected(logger, "Task answer unavailable", exc=error)


class Choice(discord.ui.Button):
    def __init__(self, question: "Question", key: str, index: int, text: str):
        super().__init__(label=str(index), row=0, custom_id=f"task:option{index}:{key}")
        self.question = question
        self.text = text

    async def callback(self, interaction: discord.Interaction) -> None:
        await self.question.respond(interaction, self.text)


class Question(TaskView):
    def __init__(
        self,
        number: str,
        text: str,
        updates: Updates,
        route: TaskRoute,
        question_id: str,
        alive: Callable[[], bool],
        may_answer: Callable[[discord.Member | discord.User], bool],
        submit: Callable[[discord.Interaction, str | None], str],
        owner_only: bool,
        options: list[str],
    ):
        super().__init__(timeout=None)
        self.owner_only = owner_only
        self.number = number
        self.text = visible(scrub(text)).strip()[:1500]
        self.updates = updates
        self.route = route
        self.access = route.access
        self.answer.custom_id = f"task:answer:{question_id}"
        self.skip.custom_id = f"task:skip:{question_id}"
        self.options = tuple(options)
        if options:
            self.clear_items()
            for index, option in enumerate(options, 1):
                self.add_item(Choice(self, question_id, index, option))
            self.answer.label = "Other…"
            self.answer.row = self.skip.row = 1
            self.add_item(self.answer)
            self.add_item(self.skip)
        self.dynamic()
        self.alive = alive
        self.may_answer = may_answer
        self.submit = submit
        self.deadline = asyncio.get_running_loop().time() + WAIT_S
        self.message: discord.Message | None = None
        self.item: Announcement | None = None
        self.question_id = question_id
        self.writes = 0
        self.last_write = -inf
        self.note: TaskNote | None = None
        self.ready = asyncio.Event()
        self.closed = False

    @property
    def open(self) -> bool:
        return (
            self.message is not None
            and not self.closed
            and self.alive()
            and asyncio.get_running_loop().time() < self.deadline
        )

    def close(self) -> None:
        self.closed = True
        self.access.wake()
        self.ready.set()
        self._retire_line()

    def _retire_line(self) -> None:
        if self.item:
            self.item.ticket.news.done(self.item, "question closed")
            self.item = None

    def claim(self, note: TaskNote) -> bool:
        if self.note:
            return False
        note.stage = "posted"
        self.note = note
        self._retire_line()
        self.ready.set()
        return True

    def choices(self, *, escape: bool = False) -> str:
        lines = []
        for index, text in enumerate(self.options, 1):
            if escape:
                text = escape_inline(text)
            lines.append(f"\n{index}. {text}")
        return "".join(lines)

    async def post(self, notify: int | None) -> bool:
        if not self.text or not self.alive():
            return False
        audience = "Bot owner" if self.owner_only else "Anyone with access"
        deadline = int(time.time() + self.deadline - asyncio.get_running_loop().time())
        header = f"**Pi · Task {self.number} · Question**\n"
        mentions = discord.AllowedMentions.none()
        if notify:
            header = f"<@{notify}> " + header
            mentions.users = [discord.Object(id=notify)]
        footer = f"\n{audience}: answer publicly by <t:{deadline}:t> or skip and let Pi decide."
        choices = self.choices(escape=True)
        self.text = clip_markdown(
            self.text, 2000 - discord_length(header + choices + footer)
        )
        content = header + self.text + choices + footer
        try:
            async with asyncio.timeout(5):
                self.message = await self.route.send(
                    content,
                    view=self,
                    allowed_mentions=mentions,
                    suppress_embeds=True,
                )
            return self.open and self.message.content == content
        except Exception as exc:
            log_unexpected(logger, "Task question failed", exc=exc)
            return False

    def prompt(self, by_voice: bool, *, visiting: bool) -> str:
        head = f"Task {self.number} asks: "
        if self.owner_only:
            tail = " Say that only the bot owner can answer in Discord. Wait for them; do not ask for a spoken answer."
        elif not by_voice:
            tail = " Ask them to answer on Discord, not by voice."
        else:
            head = (
                f"The agent working on task {self.number} needs an answer from the people "
                "in this call. Don't answer it yourself. Ask them: "
            )
            wake = (
                f" Tell them to say {wake_word_name()} to answer." if visiting else ""
            )
            tail = (
                wake
                + " When somebody answers, delegate, so that the backend sends the answer with tell_task."
            )
        if self.options:
            full = quoted_line(head, self.text + self.choices(), tail, limit=None)
            if len(full.encode()) <= RESULT_LINE_BYTES:
                return full
            if by_voice and not self.owner_only:
                tail = " Ask them to choose on Discord."
        return quoted_line(head, self.text, tail)

    def needed(self, item: Announcement) -> bool:
        return (
            self.item is item
            and self.open
            and self.note is None
            and self.updates.ticket is item.ticket
        )

    def written(self) -> None:
        assert self.item
        self.writes += 1
        self.last_write = self.item.ticket.news.clock()

    def announce(self, connection: object | None = None) -> None:
        ticket = self.updates.ticket
        if not ticket or not self.open or self.note or self.writes >= 3:
            return
        if ticket.news.clock() - self.last_write < 60:
            return
        if self.item and self.item.ticket.news.valid(self.item):
            return
        self._retire_line()
        line = quoted_line(f"Task {self.number} asks: ", self.text + self.choices())
        if connection is None:
            ticket.conversation.note(line)
        if ticket.audience:
            self.item = ticket.say(
                Line("assistant", line), question=self, connection=connection
            )

    async def wait_for_answer(self) -> TaskNote | None:
        assert self.message
        self.announce()
        while self.open:
            await self.ready.wait()
            if not self.open:
                break
            note = self.note
            assert note
            self.ready.clear()
            if await self.access.wait(lambda: self.open) and note.allowed():
                try:
                    await note.publish(self.route, self.message)
                except Exception as exc:
                    log_unexpected(logger, "Task answer post failed", exc=exc)
                else:
                    if await self.access.wait(lambda: self.open) and note.allowed():
                        note.record(self.updates.ticket, self.number, answer=True)
                        self.note = None
                        return note
            self.note = None
            await self._not_sent(note)
        return None

    async def _not_sent(self, note: TaskNote) -> None:
        assert self.message
        state = "still open" if self.open else "closed"
        if note.original:
            await note.react(
                "⚠️", f"The answer did not reach Pi. The question is {state}."
            )
            return
        try:
            async with asyncio.timeout(3):
                await self.route.send(
                    f"The answer did not reach Pi. The question is {state}.",
                    reply_to=self.message,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except Exception as exc:
            log_unexpected(logger, "Task answer notice failed", exc=exc)

    async def dismiss(self) -> None:
        try:
            if self.note:  # Cancelled with an answer still pending.
                await self._not_sent(self.note)
            if self.message:
                async with asyncio.timeout(3):
                    await self.message.edit(
                        content=f"**Pi · Task {self.number} · Question closed**\n{self.text}{self.choices(escape=True)}",
                        view=None,
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
        except Exception as exc:
            log_unexpected(logger, "Task question update failed", exc=exc)
        finally:
            self.stop()

    def matches(self, interaction: discord.Interaction) -> bool:
        return bool(
            self.open
            and self.message
            and interaction.message
            and interaction.guild_id == self.access.guild_id
            and interaction.message.id == self.message.id
        )

    async def respond(
        self, interaction: discord.Interaction, text: str | None, *, modal: bool = False
    ) -> None:
        reply = (
            self.submit(interaction, text)
            if self.matches(interaction)
            or (
                modal
                and self.open
                and interaction.message is None
                and interaction.guild_id == self.access.guild_id
            )
            else CLOSED
        )
        await interaction.response.send_message(
            reply, ephemeral=True, delete_after=RECEIPT_S
        )

    @discord.ui.button(label="Answer publicly", style=discord.ButtonStyle.primary)
    async def answer(self, interaction: discord.Interaction, button: discord.ui.Button):
        if not self.matches(interaction):
            await interaction.response.send_message(
                CLOSED, ephemeral=True, delete_after=RECEIPT_S
            )
        elif not self.may_answer(interaction.user):
            await interaction.response.send_message(
                "Not allowed.", ephemeral=True, delete_after=RECEIPT_S
            )
        else:
            await interaction.response.send_modal(AnswerModal(self))

    @discord.ui.button(label="Skip")
    async def skip(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self.respond(interaction, None)

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task question unavailable", exc=error)
