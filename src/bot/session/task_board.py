"""One session's local tasks. All decisions happen synchronously on its loop."""

import asyncio
import secrets
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic
from unicodedata import category

import discord

from src.ai_services.harness.pi_rpc import PiJob, PiProcess, PiSupervisor
from src.bot.session.context import SessionDeps, current_access_policy, may_interact
from src.bot.session.task_cards import BoardCard, scrub, task_channel
from src.config.config import Config
from src.core.tasks import OUTCOME_UNKNOWN, CancelCause
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
APPROVAL_SECONDS = 120
_UNAVAILABLE = "Local tasks are unavailable."
_REPEAT = "Already requested. Do not repeat this task."
type ResultCallback = Callable[[str, str], None]


def _refusal(text: str) -> str | None:
    # The card quotes literally in a fenced block, not Markdown. No clipping,
    # invisible controls, closing the block early or running a redacted prompt.
    if not text.strip():
        return "Refused: empty task."
    if len(text) > 1900:
        return "Refused: too long for the task card."
    if "```" in text or any(c != "\n" and category(c).startswith("C") for c in text):
        return "Refused: cannot display this text safely."
    if len(text.encode("utf-16-le")) > 3800:
        return "Refused: too long for the task card."
    if scrub(text) != text:
        return "Refused: remove secrets from the task."
    return None


@dataclass(slots=True)
class _Job:
    request: PiJob
    approved: bool
    notify: ResultCallback | None
    decision: asyncio.Event = field(default_factory=asyncio.Event)
    deadline: float = 0
    handle: PiProcess | None = None
    result: str = field(default="", repr=False)
    uncertain: bool = False

    def cancel(self, cause: CancelCause) -> None:
        if self.result:
            return
        self.result = "Cancelled."
        self.decision.set()
        if self.handle:
            self.handle.abort_sync(cause)

    async def execute(self, runner: PiSupervisor) -> None:
        self.handle = runner.reserve(
            self.request,
            on_update=lambda _: None,
            can_send=lambda: not self.result,
            can_prompt=lambda: not self.result,
        )
        result = await self.handle.run()
        self.uncertain = result.detail == OUTCOME_UNKNOWN
        if not self.result:
            self.result = scrub(result.card_md)
        elif self.uncertain:
            self.result += " Check what ran before repeating it."


class TaskBoard:
    """The session supplies a runner only in local mode. No call owns it."""

    def __init__(
        self, deps: SessionDeps, runner: PiSupervisor | None, *, owner_id: int | None
    ):
        self._deps = deps
        self.runner = runner
        self._owner_id = owner_id
        self._jobs: dict[str, _Job] = {}
        self._calls: set[str] = set()
        self._recent: dict[str, float] = {}
        self._work: set[asyncio.Task[None]] = set()
        self._closed = False
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def running_count(self) -> int:
        return sum(j.approved for j in self._jobs.values())

    async def wait_idle(self) -> None:
        """Pending approvals alone do not keep an empty room open."""
        await self._idle.wait()

    def submit(
        self,
        call_id: str,
        text: str,
        *,
        fresh_speech: bool,
        on_result: ResultCallback | None = None,
    ) -> str:
        """Use one fresh_speech snapshot for all calls in the same tool batch."""
        approval = Config.TASK_APPROVAL
        if (
            self._closed
            or not self.runner
            or not current_access_policy().is_restricted
            or approval not in ("off", "owner")
            or (approval == "owner" and not self._owner_id)
        ):
            return _UNAVAILABLE
        if call_id in self._calls:
            return _REPEAT
        self._calls.add(call_id)
        if reason := _refusal(text):
            return reason
        now = monotonic()
        self._recent = {k: v for k, v in self._recent.items() if v > now}
        key = " ".join(text.split()).casefold()
        if key in self._recent:
            return _REPEAT
        if not fresh_speech:
            return "Wait for new speech before requesting another task."
        # Reserve even before posting. Approval can never overbook a slot.
        if len(self._jobs) >= Config.PI_MAX_JOBS_PER_GUILD:
            return "Too many tasks."
        channel = task_channel(self._deps)
        if not channel:
            return _UNAVAILABLE
        job_id = secrets.token_hex(6)
        job = _Job(PiJob(job_id, text), approval == "off", on_result)
        self._jobs[job_id] = job
        self._recent[key] = float("inf")
        if job.approved:
            self._idle.clear()
        task = asyncio.create_task(self._run(job, key, channel, self.runner))
        self._work.add(task)
        task.add_done_callback(self._work.discard)
        status = "Accepted" if job.approved else "Waiting for owner approval"
        return f"{status}. Task {job_id}."

    def cancel(self, job_id: str, member: discord.Member | discord.User) -> bool:
        job = self._jobs.get(job_id)
        if (
            not job
            or job.result
            or not current_access_policy().is_restricted
            or not may_interact(self._deps.guild, member.id, member)
        ):
            return False
        job.cancel("user_cancel")
        return True

    def _act(
        self, job: _Job, action: str, member: discord.Member | discord.User
    ) -> str:
        if job.result or self._closed:
            return "This task has ended."
        if action == "Cancel":
            return (
                "Cancelled."
                if self.cancel(job.request.job_id, member)
                else "Not allowed."
            )
        if member.id != self._owner_id:
            return "Only the bot owner can decide."
        if job.approved or monotonic() >= job.deadline:
            return "No longer waiting for approval."
        job.decision.set()
        if action == "Run":
            job.approved = True
            self._idle.clear()
            return "Approved."
        job.result = "Rejected."
        return job.result

    async def _run(
        self,
        job: _Job,
        key: str,
        channel: discord.abc.Messageable,
        runner: PiSupervisor,
    ) -> None:
        req = job.request
        card = BoardCard(
            self._deps.guild.id,
            req.job_id,
            req.text,
            not job.approved,
            lambda action, member: self._act(job, action, member),
        )
        try:
            if not job.result:
                await card.publish(channel, None)
            if not job.approved and not job.result:
                job.deadline = monotonic() + APPROVAL_SECONDS
                try:
                    async with asyncio.timeout(APPROVAL_SECONDS):
                        await job.decision.wait()
                except TimeoutError:
                    if not job.decision.is_set():
                        job.result = "Approval expired."
                if not job.result:
                    card.stop()
                    previous = card.message
                    card = BoardCard(
                        self._deps.guild.id, req.job_id, req.text, False, card.act
                    )
                    await card.publish(channel, previous)
            if not job.result:
                await job.execute(runner)
        except Exception as exc:
            log_unexpected(logger, "Local task failed", exc=exc)
            job.uncertain = job.handle is not None
            if not job.result:
                job.result = (
                    "Task may have run. Check before repeating it."
                    if job.uncertain
                    else "Task did not start."
                )
        finally:
            card.stop()
            if job.handle:
                try:
                    await job.handle.aclose()
                except Exception as exc:
                    log_unexpected(logger, "Local task cleanup failed", exc=exc)
            del self._jobs[req.job_id]
            if not job.uncertain:
                self._recent[key] = monotonic() + 60
            if not self.running_count:
                self._idle.set()
        if job.notify:
            try:
                job.notify(req.job_id, job.result)
            except Exception as exc:
                log_unexpected(logger, "Task result delivery failed", exc=exc)
        if not await card.finish(req.job_id, job.result):
            text = (
                "Could not update the task card."
                if card.message
                else "No card. Task did not start."
            )
            self._deps.notices.spawn_notice(f"Task {req.job_id}: {text}")

    def close_sync(self) -> None:
        self._closed = True
        for job in self._jobs.values():
            job.cancel("session_ended")

    async def wait_settled(self) -> None:
        while tasks := [t for t in self._work if not t.done()]:
            await asyncio.shield(asyncio.gather(*tasks))

    async def aclose(self) -> None:
        self.close_sync()
        await self.wait_settled()
        if self.runner:
            await self.runner.aclose()
