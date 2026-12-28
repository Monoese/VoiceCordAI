"""One session's local tasks. All decisions happen synchronously on its loop."""

import asyncio
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import NamedTuple
from unicodedata import category

import discord

from src.ai_services.harness.pi_rpc import PiJob, PiProcess, PiSupervisor
from src.ai_services.events import ToolCall
from src.ai_services.local_tools import NOT_AVAILABLE, parse_task
from src.bot.session.context import SessionDeps, current_access_policy, may_interact
from src.bot.session.conversation_memory import Conversation
from src.bot.session.task_cards import APPROVAL_MINUTES, BoardCard, scrub, task_channel
from src.config.config import Config
from src.core.tasks import NOT_STARTED, OUTCOME_UNKNOWN
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_SECONDS = APPROVAL_MINUTES * 60
_UNAVAILABLE = "Local tasks are unavailable."
_KEY = re.compile(
    r"""(?ix)(?<![\w-])(?:
    (?:sk-|gh[pousr]_|github_pat_|AIza|xox[baprs]-|bearer\s+
    |[\w-]*(?:token|password|passwd|secret|passphrase|(?:api|secret|private)[_-]?key)["']?\s*[:=]\s*["']?)
    [a-z0-9_./+=-]{16,}
    |[\w-]{22,}\.[\w-]{6}\.[\w-]{25,}
    )"""
)
type ResultCallback = Callable[[str], None]


def _refusal(text: str) -> str | None:
    if not text.strip():
        return "Refused: empty task."
    if len(text.encode("utf-16-le", errors="surrogatepass")) > 3800:
        return "Keep the task under 1,900 characters."
    if "```" in text:
        return "No code fences in tasks."
    if any(c not in "\n\u200c\u200d" and category(c).startswith("C") for c in text):
        return "Remove hidden characters from the task."
    if re.match(r"\s*/[^/\s]+(?:\s|$)", text):
        return "Describe the task without a Pi command."
    keys = (Config.DISCORD_TOKEN, Config.OPENAI_API_KEY, Config.GEMINI_API_KEY)
    if _KEY.search(text) or any(k and k in text for k in keys):
        return "This looks like it contains a password or key. Ask without it."
    return None


@dataclass(slots=True)
class _Job:
    number: int
    request: PiJob
    key: str = field(repr=False)
    conversation: Conversation = field(repr=False)
    remember: ResultCallback
    notify: ResultCallback | None
    approved: bool = False
    decision: asyncio.Event = field(default_factory=asyncio.Event)
    working: bool = False
    handle: PiProcess | None = None
    result: str = field(default="", repr=False)
    prompted: bool = False

    @property
    def first_line(self) -> str:
        line = scrub(self.request.text.lstrip().splitlines()[0])
        return line if len(line) <= 80 else line[:79] + "…"

    def result_line(self) -> str:
        """One plain line for history or voice. The card has the full result."""
        paragraph = []
        for line in self.result.strip().splitlines():
            if not line.strip():
                break
            paragraph.extend(line.split())
        summary = " ".join(paragraph)
        if len(summary) > 400:
            summary = summary[:399].rstrip() + "…"
        return f'Result of task {self.number} ("{self.first_line}"): {summary}'

    @property
    def state(self) -> str:
        if self.result:
            return "finishing"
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

    async def execute(self, runner: PiSupervisor, card: BoardCard) -> None:
        self.handle = runner.reserve(self.request, can_send=lambda: not self.result)
        # An unexpected runner failure need not mean the prompt was lost.
        self.prompted = True
        async with asyncio.TaskGroup() as tasks:
            update = tasks.create_task(self._show_working(self.handle, card))
            result = await self.handle.run()
            if not self.working:
                update.cancel()
            self.prompted = result.detail != NOT_STARTED
            if not self.result:
                self.result = scrub(result.card_md)
            elif result.detail == OUTCOME_UNKNOWN:
                self.result += " Check what ran before repeating it."


class _Ended(NamedTuple):
    until: float
    conversation: Conversation
    line: str


class TaskBoard:
    """The session supplies a runner only in local mode. No call owns it."""

    def __init__(
        self, deps: SessionDeps, runner: PiSupervisor | None, *, owner_id: int | None
    ):
        self._deps = deps
        self.runner = runner
        self._owner_id = owner_id
        self._jobs: dict[int, _Job] = {}
        self._next = 1
        self._calls: set[str] = set()
        self._recent: dict[str, _Ended] = {}
        self._work: set[asyncio.Task[None]] = set()
        self._closed = False
        self.idle_since = 0.0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def owner_known(self) -> bool:
        return self._owner_id is not None

    def jobs(self) -> tuple[tuple[int, str, str], ...]:
        """Number, short request and current state for the cancel menu."""
        return tuple((j.number, j.first_line, j.state) for j in self._jobs.values())

    @property
    def running_count(self) -> int:
        return sum(j.approved for j in self._jobs.values())

    async def wait_idle(self) -> None:
        """Pending approvals alone do not keep an empty room open."""
        await self._idle.wait()

    def _results(self, *keys: str) -> str:
        """What the model may have missed. Never from a conversation it was cleared of."""
        current = self._deps.memory.current
        ended = (self._recent[key] for key in keys)
        return "".join(f" {e.line}" for e in ended if e.conversation is current)

    def submit_tool(
        self,
        call: ToolCall,
        *,
        fresh_speech: bool,
        on_result: ResultCallback | None = None,
    ) -> tuple[bool, str]:
        if call.name != "run_task":
            return False, NOT_AVAILABLE
        try:
            text = parse_task(call.arguments_json)
        except ValueError:
            return False, "Use just text, at most 1,900 characters."
        return self.submit(
            call.call_id, text, fresh_speech=fresh_speech, on_result=on_result
        )

    def submit(
        self,
        call_id: str,
        text: str,
        *,
        fresh_speech: bool,
        on_result: ResultCallback | None = None,
    ) -> tuple[bool, str]:
        """Return (accepted, reply). Snapshot fresh_speech once per utterance.

        All calls answering it share that snapshot, even across tool batches.
        """
        waiting = Config.TASK_APPROVAL != "off"
        if (
            self._closed
            or not self.runner
            or not current_access_policy().is_restricted
            or (waiting and not self._owner_id)
        ):
            return False, _UNAVAILABLE
        replay = call_id in self._calls
        self._calls.add(call_id)
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        if reason := _refusal(text):
            return False, reason
        key = " ".join(text.split()).casefold()
        for job in self._jobs.values():
            if job.key == key:
                state = "still running" if job.approved else "waiting for approval"
                return False, f"Task {job.number} is {state}."
        now = monotonic()
        self._recent = {k: v for k, v in self._recent.items() if v.until > now}
        if key in self._recent:
            ended = "That task just ended; ask again in a minute to repeat it."
            return False, ended + self._results(key)
        if replay:
            return False, "Already requested."
        if not fresh_speech:
            wait = "Wait for new speech before requesting another task."
            return False, wait + self._results(*self._recent)
        # Reserve even before posting. Approval can never overbook a slot.
        limit = Config.PI_MAX_JOBS_PER_GUILD
        if len(self._jobs) >= limit:
            return False, f"Task limit reached ({limit}). Cancel one or wait."
        channel = task_channel(self._deps)
        if not channel:
            return False, _UNAVAILABLE
        number = self._next
        self._next += 1
        job = _Job(
            number,
            PiJob(secrets.token_hex(6), text),
            key,
            conversation := self._deps.memory.current,
            conversation.task_result_sink(),
            on_result,
        )
        self._jobs[number] = job
        if not waiting:
            self._approve(job)
        task = asyncio.create_task(self._run(job, channel, self.runner))
        self._work.add(task)
        task.add_done_callback(self._work.discard)
        status = "Accepted" if job.approved else "Waiting for owner approval"
        return True, f"Task {number}: {status}."

    def _approve(self, job: _Job) -> None:
        job.approved = True
        self._idle.clear()
        job.remember(f'Task {job.number} started: "{job.first_line}"')

    def cancel(self, number: int, member: discord.Member | discord.User) -> bool:
        job = self._jobs.get(number)
        if (
            not job
            or job.result
            or not may_interact(self._deps.guild, member.id, member)
        ):
            return False
        job.cancel("Cancelled.")
        return True

    def _act(
        self, job: _Job, action: str, member: discord.Member | discord.User
    ) -> str:
        if job.result:
            return "This task has ended."
        if action == "Cancel":
            return "Cancelled." if self.cancel(job.number, member) else "Not allowed."
        if member.id != self._owner_id:
            return "Only the bot owner can decide."
        if job.approved:
            return "No longer waiting for approval."
        job.decision.set()
        if action == "Run":
            self._approve(job)
            return "Approved."
        job.result = "Rejected."
        return job.result

    async def _run(
        self,
        job: _Job,
        channel: discord.abc.Messageable,
        runner: PiSupervisor,
    ) -> None:
        card = BoardCard(
            job.number,
            job.request.text,
            self._owner_id if not job.approved else None,
            lambda action, member: self._act(job, action, member),
        )
        try:
            if not job.result:
                await card.publish(channel)
            if not job.approved and not job.result:
                try:
                    async with asyncio.timeout(APPROVAL_SECONDS):
                        await job.decision.wait()
                except TimeoutError:
                    if not job.decision.is_set():
                        job.result = "Approval expired."
            if not job.result:
                await job.execute(runner, card)
        except Exception as exc:
            log_unexpected(logger, "Local task failed", exc=exc)
            if not job.result:
                job.result = (
                    "Task may have run. Check before repeating it."
                    if job.prompted
                    else "Task did not start."
                )
        finally:
            card.stop()
            if job.handle:
                try:
                    await job.handle.aclose()
                except Exception as exc:
                    log_unexpected(logger, "Local task cleanup failed", exc=exc)
            del self._jobs[job.number]
            if job.prompted:
                self._recent[job.key] = _Ended(
                    monotonic() + 60, job.conversation, job.result_line()
                )
            if job.approved and not self.running_count:
                self.idle_since = monotonic()
                self._idle.set()
        if job.notify:
            try:
                job.notify(job.result_line())
            except Exception as exc:
                log_unexpected(logger, "Task result delivery failed", exc=exc)
        if not await card.finish(job.first_line, job.result):
            text = (
                "Could not update the task card."
                if card.message
                else "No card. Task did not start."
            )
            self._deps.notices.spawn_notice(f"Task {job.number}: {text}")

    def close_sync(self) -> None:
        self._closed = True
        for job in self._jobs.values():
            job.cancel("Stopped: the session ended.")

    async def wait_settled(self) -> None:
        while tasks := [t for t in self._work if not t.done()]:
            await asyncio.shield(asyncio.gather(*tasks))

    async def aclose(self) -> None:
        self.close_sync()
        await self.wait_settled()
        if self.runner:
            await self.runner.aclose()
