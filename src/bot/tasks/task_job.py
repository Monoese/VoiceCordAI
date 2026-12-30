"""One local task and its result."""

import asyncio
import io
import re
from typing import TYPE_CHECKING
from collections.abc import Awaitable, Callable
from contextlib import closing
from dataclasses import dataclass, field

import discord

from src.ai_services.harness.pi_rpc import (
    PiJob,
    PiProcess,
    PiSupervisor,
    RequestHandler,
)
from src.bot.session.announcements import Updates
from src.bot.tasks.task_access import TaskAccess
from src.bot.tasks.task_cards import (
    BoardCard,
    TaskNote,
    quoted_line,
    report_changes,
    scrub,
    task_label,
    visible,
)
from src.bot.tasks.task_question import Question
from src.core.tasks import MEMORY_LOST, OUTCOME_UNKNOWN, RESULT_CHARS, RESULT_LINE_BYTES
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

if TYPE_CHECKING:
    from src.bot.tasks.task_sleep import Sleeper

logger = get_logger(__name__)
PI_TURNED_OFF = "Pi was turned off."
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
    question: str = field(repr=False)

    follow_up: int
    project: str = ""

    def describe(self, *, brief: bool, continuable: bool) -> str:
        head = f"{task_label(self.number, self.follow_up)} · {self.state}"
        if self.project:
            head += " · " + self.project
        if continuable:
            head += " · can continue"
        if brief:
            return f"{head}: {_cut(self.request.lstrip().splitlines()[0], 80, 320)}"
        lines = [head, f"Request: {self.request}"]
        if self.question:
            lines.append(f"Open question: {self.question}")
        # Keep room for every delivery status and the result, even after ten changes.
        budget = (2600 - len(self.question)) // max(1, len(self.changes))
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
    updates: Updates = field(repr=False)
    access: TaskAccess = field(repr=False)
    view: BoardCard = field(repr=False)
    previous: "Sleeper | None" = None
    user_id: int | None = None
    token: object = field(default_factory=object)
    question_epoch: object = field(default_factory=object)
    cancel_after: float = 0
    completed: bool = False
    lost_memory: bool = False
    approved: bool = False
    download: asyncio.Task[str | None] | None = None
    decision: asyncio.Event = field(default_factory=asyncio.Event)
    handle: PiProcess | None = None
    result: str = field(default="", repr=False)
    full_result: str = field(default="", repr=False)
    truncated: bool = False
    terminal: str = "Ended"
    card: discord.Message | None = None
    changes: list[TaskNote] = field(default_factory=list)
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    question: Question | None = None
    questions: int = 0
    answered: bool = False
    files: int = 0
    dismissals: list[asyncio.Task[None]] = field(default_factory=list)

    @property
    def prompted(self) -> bool:
        return self.handle is not None and self.handle.prompted

    @property
    def unchanged(self) -> bool:
        return not self.prompted and not self.lost_memory

    @property
    def ref(self) -> str:
        return self.view.label.removeprefix("Task ")

    @property
    def alive(self) -> bool:
        return not self.result and self.handle is not None and self.handle.streaming

    def progress(self, status: str) -> None:
        if self.alive and not (self.question and self.question.open):
            self.view.progress(status)

    async def send_file(self, name: str, limit: int, caption: str = "") -> str:
        if self.files >= 5:
            return "File limit reached."
        self.files += 1
        assert self.handle and self.card
        try:
            data = await self.handle.read_file(name, min(limit, 25 * 1024 * 1024))
        except OverflowError:
            return "File too large."
        except (OSError, ValueError):
            return "No such file here."
        if not self.alive:
            return "Task ended."
        try:
            with (
                io.BytesIO(data) as stream,
                closing(discord.File(stream, filename=name)) as file,
            ):
                async with asyncio.timeout(30):
                    await self.view.route.send(
                        f"**Pi · {self.view.label} · File**\n{visible(scrub(caption))[:300]}".rstrip(),
                        file=file,
                        allowed_mentions=discord.AllowedMentions.none(),
                        suppress_embeds=True,
                    )
            return "Sent."
        except discord.Forbidden:
            return "I may not attach files here."
        except Exception as exc:
            log_unexpected(logger, "Task file post failed", exc=exc)
            return "Unknown whether it was sent."

    def _summary(self) -> str:
        # History and spoken updates don't have the Discord heading.
        if self.terminal in {"Cancelled", "Rejected"}:
            return f"{self.terminal}. {self.result}"
        return self.result

    def record(self) -> TaskRecord:
        return TaskRecord(
            self.number,
            self.state,
            scrub(self.request.text),
            tuple(
                (scrub(note.text) if note.message_id else "", note.status)
                for note in self.changes
            ),
            self._summary(),
            self.question.text + self.question.choices()
            if self.question and self.question.open
            else "",
            self.view.follow_up,
            self.view.project.label if self.view.project else "",
        )

    async def reap(self) -> None:
        try:
            if self.handle:
                await self.handle.aclose()
        finally:
            self.view.end_progress()
            await asyncio.gather(*self.dismissals)
            await self.finish_changes()

    async def finish_changes(self) -> None:
        """Finish even the changes that never reached the worker."""
        missed = []
        for note in self.changes:
            if note.stage in ("pending", "writing", "queued"):
                note.stage = "unknown" if note.may_have_changed else "late"
                missed.append(note)
        if missed and self.card:
            await report_changes(self.view.route, self.ref, missed)

    def repeat_line(self) -> str:
        if (
            not self.prompted
            or self.answered
            or any(note.may_have_changed for note in self.changes)
        ):
            return ""
        return self.result_line()

    async def _send(self, note: TaskNote, handle: PiProcess) -> None:
        assert self.card
        if handle.ended:
            return
        streaming = handle.streaming

        def timely() -> bool:
            # A change can also be admitted before the first prompt.
            return not handle.ended and (not streaming or handle.streaming)

        if not await self.access.wait(timely) or not note.allowed():
            note.stage = "denied" if timely() else "late"
            await report_changes(self.view.route, self.ref, [note])
            return
        try:
            message = await note.publish(self.view.route)
        except Exception as exc:
            log_unexpected(logger, "Task note failed", exc=exc)
            note.stage = "not_posted"
            await report_changes(self.view.route, self.ref, [note])
            return

        async def queued() -> None:
            note.stage = "queued"
            await note.update(message)

        try:
            note.record(self.updates.ticket, self.ref, answer=False)
            if not await handle.wait_streaming() or self.result:
                note.stage = "late"
            elif (
                not await self.access.wait(lambda: handle.streaming)
                or not note.allowed()
            ):
                note.stage = "denied" if handle.streaming else "late"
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

    def note_accepted(self) -> None:
        ticket = self.updates.ticket
        if not ticket:
            return
        typed = self.view.author is not None
        if not self.card:
            if not typed:
                ticket.conversation.note(None)
            return
        ticket.note(
            quoted_line(f"{self.view.label} accepted: ", self.first_line),
            background=quoted_line(
                f"Somebody gave Pi this task in text: {self.view.label}: ",
                self.first_line,
            )
            if typed
            else None,
        )

    def result_line(self) -> str:
        """One plain line for history or voice. The card has the full result."""
        if not self.card:
            return f"{self.view.label} did not start."
        answer = _cut(_answer(self._summary()), 400, RESULT_LINE_BYTES)
        head = f"Result of task {self.ref}"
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
        if self.question and self.question.open:
            return "has a question"
        return "working" if self.alive else "accepted"

    def stop_unstarted(self) -> None:
        if self.result or self.prompted:
            return
        self.terminal = "Not started"
        self.result = PI_TURNED_OFF
        self.decision.set()
        if self.download:
            self.download.cancel()
        if self.handle:
            self.handle.abort_sync()

    def cancel(self, message: str) -> None:
        if self.result or (self.handle and self.handle.ended):
            return
        self.terminal = "Cancelled"
        self.result = message
        self.decision.set()
        if self.download:
            self.download.cancel()
        if self.question:
            self.question.close()
        self.view.progress("Stopping")
        if self.handle:
            self.handle.abort_sync()

    async def execute(
        self,
        runner: PiSupervisor,
        before_prompt: Callable[[], Awaitable[bool]],
        on_request: RequestHandler,
    ) -> None:
        self.handle = runner.reserve(
            self.request,
            can_send=lambda: not self.result,
            before_prompt=before_prompt,
            on_progress=self.progress,
            on_request=on_request,
        )
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(self._send_changes(self.handle))
            result = await self.handle.run()
            self.access.wake()
            if not self.result:
                self.view.end_progress()
            if self.question:
                self.question.close()
            self.lost_memory |= result.detail == MEMORY_LOST
            self.completed = not self.result and not result.detail
            if not self.result:
                if not self.prompted:
                    self.terminal = "Not started"
                elif not result.detail:
                    self.terminal = "Result"
                full = scrub(result.card_md, limit=RESULT_CHARS) or "No result."
                self.truncated = (
                    result.truncated
                    or max(len(result.card_md), len(full)) > RESULT_CHARS
                )
                self.full_result = full[:RESULT_CHARS]
                # Only this short version enters records, sleepers and spoken previews.
                self.result = _cut(self.full_result, 6000, 24000)
            elif result.detail == OUTCOME_UNKNOWN:
                self.result += " Check what ran before repeating it."
            self.changed.set()
