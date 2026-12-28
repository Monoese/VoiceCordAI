"""One local task and its result."""

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import discord

from src.ai_services.harness.pi_rpc import PiJob, PiProcess, PiSupervisor
from src.bot.session.announcements import Ticket
from src.bot.session.conversation_memory import Conversation
from src.bot.session.task_cards import BoardCard, TaskNote, report_changes, scrub
from src.core.tasks import NOT_STARTED, OUTCOME_UNKNOWN, RESULT_LINE_BYTES
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
_FENCE = re.compile(r"\s*(?:```|~~~)[\w+#.-]*\s*")
_HEADING = re.compile(r"\s*(?:#{1,6}\s+(.+?)[\s#]*|(\*\*[^*]+\*\*))\s*")


def _cut(text: str, chars: int, size: int) -> str:
    """At most `chars` characters and `size` bytes, and visibly cut."""
    if len(text) <= chars and len(text.encode()) <= size:
        return text
    kept = text[: chars - 1].encode()[: size - 3].decode(errors="ignore")
    return kept.rstrip() + "…"


def _answer(result: str) -> str:
    """The first paragraph that says something, on one line.

    Pi may put a heading, "Here is the answer:" or a code fence before it.
    """
    said: list[str] = []
    more = True  # What we have so far only introduces the answer.
    for line in result.splitlines():
        if _FENCE.fullmatch(line):
            continue
        if not line.strip():
            if more:
                continue
            break
        if heading := _HEADING.fullmatch(line):
            if not more:
                break
            title = (heading[1] or heading[2]).strip()
            said.append(title if title.endswith((":", "：")) else title + ":")
            continue
        said.extend(line.split())
        more = line.rstrip(" *_").endswith((":", "："))
    text = " ".join(said)
    # A heading with nothing below it is the answer itself.
    return text.removesuffix(":") if more else text


@dataclass(frozen=True, slots=True)
class TaskRecord:
    number: int
    state: str
    request: str = field(repr=False)
    changes: tuple[tuple[str, str], ...] = field(repr=False)
    result: str = field(repr=False)
    conversation: Conversation = field(repr=False)

    def describe(self, *, brief: bool) -> str:
        head = f"Task {self.number} · {self.state}"
        if brief:
            return f"{head}: {_cut(self.request.lstrip().splitlines()[0], 80, 320)}"
        lines = [head, f"Request: {self.request}"]
        # Keep room for every delivery status and the result, even after ten changes.
        budget = 2600 // max(1, len(self.changes))
        for i, (change, status) in enumerate(self.changes, 1):
            if len(change) > budget:
                change = change[:budget] + "… (cut)"
            lines.append(f"Change {i}: {status} {change}")
        if self.result:
            lines.append(f"Result: {self.result}")
        return "\n".join(lines)


@dataclass(slots=True)
class Job:
    number: int
    request: PiJob
    key: str = field(repr=False)
    ticket: Ticket = field(repr=False)
    approved: bool = False
    decision: asyncio.Event = field(default_factory=asyncio.Event)
    working: bool = False
    handle: PiProcess | None = None
    result: str = field(default="", repr=False)
    prompted: bool = False
    card: discord.Message | None = None
    changes: list[TaskNote] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def record(self) -> TaskRecord:
        return TaskRecord(
            self.number,
            self.state,
            scrub(self.request.text),
            tuple(
                (scrub(note.text) if note.message_id else "", note.status)
                for note in self.changes
            ),
            self.result,
            self.ticket.conversation,
        )

    async def finish_changes(self) -> None:
        """Finish even the changes that never reached the worker."""
        missed = []
        for note in self.changes:
            if note.stage in ("pending", "writing", "queued"):
                note.stage = "unknown" if note.may_have_changed else "late"
                missed.append(note)
        if missed and self.card:
            await report_changes(self.card, self.number, missed)

    def repeat_line(self) -> str:
        if not self.prompted or any(note.may_have_changed for note in self.changes):
            return ""
        return self.result_line()

    async def _send(self, note: TaskNote, handle: PiProcess) -> None:
        assert self.card
        if not note.allowed():
            note.stage = "denied"
            await report_changes(self.card, self.number, [note])
            return
        try:
            message = await note.publish(self.card)
        except Exception as exc:
            log_unexpected(logger, "Task note failed", exc=exc)
            note.stage = "not_posted"
            await report_changes(self.card, self.number, [note])
            return

        async def queued() -> None:
            note.stage = "queued"
            await note.update(message)

        try:
            self.ticket.conversation.note(
                f'Change for task {self.number}: "{scrub(note.text)}"'
            )
            if not await handle.wait_streaming() or self.result:
                note.stage = "late"
            elif not note.allowed():
                note.stage = "denied"
            else:
                note.stage = "writing"
                note.stage = await handle.tell(
                    f"Change {note.number} to this task:\n{note.text}", on_queued=queued
                )
        except Exception as exc:
            log_unexpected(logger, "Task change failed", exc=exc)
            note.stage = "unknown" if note.may_have_changed else "late"
        await note.update(message)

    async def _send_changes(self, handle: PiProcess) -> None:
        """One writer, in admission order, through the last admitted change."""
        sent = 0
        while True:
            await self.changed.wait()
            self.changed.clear()
            while not self.result and sent < len(self.changes):
                await self._send(self.changes[sent], handle)
                sent += 1
            if self.result:
                return

    @property
    def first_line(self) -> str:
        line = scrub(self.request.text.lstrip().splitlines()[0])
        return line if len(line) <= 80 else line[:79] + "…"

    def result_line(self) -> str:
        """One plain line for history or voice. The card has the full result."""
        answer = _cut(_answer(self.result), 400, RESULT_LINE_BYTES)
        head = f"Result of task {self.number}"
        # The answer comes first when there is no room for all of the request.
        for chars in (80, 30):
            line = f'{head} ("{_cut(self.first_line, chars, 4 * chars)}"): '
            if len((line + answer).encode()) <= RESULT_LINE_BYTES:
                break
        return line + _cut(answer, 400, RESULT_LINE_BYTES - len(line.encode()))

    @property
    def state(self) -> str:
        if self.result:
            return "ended"
        if not self.approved:
            return "waiting for approval"
        return "working" if self.working else "accepted"

    def cancel(self, message: str) -> None:
        if self.result:
            return
        self.result = message
        self.decision.set()
        if self.handle:
            self.handle.abort_sync()

    async def _show_working(self, handle: PiProcess, card: BoardCard) -> None:
        if await handle.wait_streaming() and not self.result:
            self.working = True
            await card.working()

    async def execute(
        self, runner: PiSupervisor, card: BoardCard, allowed: Callable[[], bool]
    ) -> None:
        def can_send() -> bool:
            # Once started, changes require their own author's access.
            return not self.result and (
                bool(self.handle and self.handle.streaming) or allowed()
            )

        self.handle = runner.reserve(self.request, can_send=can_send)
        # An unexpected runner failure need not mean the prompt was lost.
        self.prompted = True
        async with asyncio.TaskGroup() as tasks:
            update = tasks.create_task(self._show_working(self.handle, card))
            tasks.create_task(self._send_changes(self.handle))
            result = await self.handle.run()
            if not self.working:
                update.cancel()
            self.prompted = result.detail != NOT_STARTED
            if not self.result:
                self.result = scrub(result.card_md) or "No result."
            elif result.detail == OUTCOME_UNKNOWN:
                self.result += " Check what ran before repeating it."
            self.changed.set()
