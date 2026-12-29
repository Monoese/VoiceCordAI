"""A board's idle workspaces, with no process, deadline or slot."""

import asyncio
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

import discord

from src.ai_services.harness.pi_workspace import MemoryLost, PiWorkspace
from src.bot.session.notices import RECEIPT_S
from src.bot.tasks.task_cards import NO_CONTINUE, task_label
from src.bot.tasks.task_job import Job, TaskRecord
from src.bot.tasks.task_route import Recent, TaskRoute
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
MAX_SLEEPERS = 10
MAX_BYTES = 1024**3
MAX_FOLLOW_UPS = 20
GUARD_S = 3.0
CHANGED = "The task changed and nothing was sent; ask the person again."
RUNNING = "That task is already running or waiting for approval."
JUST_SETTLED = "That task just ended. Wait three seconds and ask again."


def pi_off() -> str:
    return f"Turn on Pi with `/set` → tasks: **Pi on** or type `{Config.COMMAND_PREFIX}set local` to allow host commands."


@dataclass(frozen=True, slots=True)
class Target:
    """Also distinguish two attempts at the same round after a refusal."""

    token: object
    sleeping: bool
    question: int | None = None
    too_soon: bool = False


type Targets = dict[int, Target]
type Proceed = Callable[[discord.Interaction, str], str]
type Press = Callable[[int, int, discord.Interaction], Proceed | str]


class ContinueModal(discord.ui.Modal, title="Continue publicly"):
    text = discord.ui.TextInput(
        label="Sent to Pi and posted in the task channel",
        style=discord.TextStyle.paragraph,
        max_length=1900,
    )

    def __init__(self, label: str, proceed: Proceed):
        super().__init__(title=label[:45], timeout=600)
        self.proceed = proceed

    async def on_submit(self, interaction: discord.Interaction) -> None:
        answer = self.proceed(interaction, self.text.value)
        await interaction.response.send_message(
            answer, ephemeral=True, delete_after=RECEIPT_S
        )

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        log_unexpected(logger, "Task continuation unavailable", exc=error)


class Continue(discord.ui.View):
    def __init__(self, job: Job, press: Press):
        super().__init__(timeout=None)
        self.number = job.number
        self.follow_up = job.view.follow_up
        self.route = job.view.route
        self.resume.custom_id = f"task:continue:{job.view.attempt}"
        self.press = press
        self.message: discord.Message | None = None

    @discord.ui.button(label="Continue", style=discord.ButtonStyle.primary)
    async def resume(self, interaction: discord.Interaction, button: discord.ui.Button):
        if (
            self.is_finished()
            or not self.message
            or not interaction.message
            or interaction.message.id != self.message.id
            or interaction.guild_id != self.route.access.guild_id
        ):
            action = CHANGED
        else:
            action = self.press(self.number, self.follow_up, interaction)
        if isinstance(action, str):
            await interaction.response.send_message(
                action, ephemeral=True, delete_after=RECEIPT_S
            )
        else:
            label = task_label(self.number, self.follow_up + 1)
            await interaction.response.send_modal(ContinueModal(label, action))

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "Task button unavailable", exc=error)

    async def dismiss(self) -> None:
        if self.message:
            async with asyncio.timeout(2):
                await self.message.edit(
                    content=self.message.content + "\n" + NO_CONTINUE,
                    view=None,
                    allowed_mentions=discord.AllowedMentions.none(),
                )


@dataclass(slots=True)
class Sleeper:
    workspace: PiWorkspace
    size: int
    record: TaskRecord
    view: Continue
    since: float
    token: object = field(default_factory=object)
    ready_at: float = 0.0

    @property
    def route(self) -> TaskRoute:
        return self.view.route

    def target(self, at: float) -> Target:
        return Target(self.token, True, too_soon=at < self.ready_at)


class TaskSleep:
    def __init__(self, clock: Callable[[], float], press: Press):
        self.clock = clock
        self.press = press
        self.tasks: dict[int, Sleeper] = {}
        self.finished = Recent[int, int]()  # Message IDs only. Never wake from a reply.
        self.closed = False
        self._work: set[asyncio.Task[None]] = set()

    def targets(self, jobs: dict[int, Job]) -> Targets:
        now = self.clock()
        targets = {number: task.target(now) for number, task in self.tasks.items()}
        for job in jobs.values():
            q = job.question
            question = q.message.id if q and q.open and q.message else None
            targets[job.number] = Target(job.question_epoch, False, question)
        return targets

    def button_target(self, number: int, follow_up: int, local: bool) -> Target | str:
        task = self.tasks.get(number)
        if not task or task.record.follow_up != follow_up:
            return CHANGED
        if not local:
            return pi_off()
        target = task.target(self.clock())
        return JUST_SETTLED if target.too_soon else target

    def _own(self, work: Coroutine[Any, Any, None]) -> None:
        async def run() -> None:
            try:
                await work
            except Exception as exc:
                log_unexpected(logger, "Task retirement failed", exc=exc)

        task = asyncio.create_task(run())
        self._work.add(task)
        task.add_done_callback(self._work.discard)

    async def join(self) -> None:
        if pending := [task for task in self._work if not task.done()]:
            await asyncio.shield(asyncio.gather(*pending))

    def _retire(self, view: Continue, *, replaced: bool = False) -> None:
        if not view.is_finished():
            view.stop()
            if view.message and not (
                replaced and view.route.card and view.message.id == view.route.card.id
            ):
                self._own(view.dismiss())

    def posted(self, job: Job, task: Sleeper | None) -> None:
        card = job.view
        if card.reply:
            self.finished[card.reply.id] = job.number
        if task:
            if task is not job.previous:
                task.view.message = card.reply or card.fallback
            if self.closed:
                self._own(asyncio.to_thread(task.workspace.delete))
                self._retire(task.view)
            else:
                task.route.changed()
                self._keep(task)

    def _drop(self, number: int) -> None:
        old = self.tasks[number]
        self._own(asyncio.to_thread(old.workspace.delete))
        del self.tasks[number]
        self._retire(old.view)

    def close(self) -> None:
        self.closed = True
        for number in tuple(self.tasks):
            self._drop(number)

    def take(self, number: int) -> None:
        del self.tasks[number]

    def _keep(self, task: Sleeper) -> None:
        task.ready_at = self.clock() + GUARD_S
        self.tasks[task.record.number] = task
        while (
            len(self.tasks) > MAX_SLEEPERS
            or sum(t.size for t in self.tasks.values()) > MAX_BYTES
        ):
            oldest = min(self.tasks.values(), key=lambda t: t.since)
            self._drop(oldest.record.number)

    async def settle(self, job: Job) -> Sleeper | None:
        """Handoff only after reaping and draining. Every other exit deletes."""
        workspace = job.request.workspace
        previous = job.previous
        kept = False
        try:
            await job.reap()
            if job.card:
                self.finished[job.card.id] = job.number
                for note in job.changes:
                    if note.message_id and not note.original:
                        self.finished[note.message_id] = job.number
            if self.closed:
                return None
            if previous and job.unchanged:
                previous.token = object()
                kept = True
                return previous
            if not job.completed or job.view.follow_up >= MAX_FOLLOW_UPS:
                return None
            size = await asyncio.to_thread(workspace.measure)
            if self.closed or size > MAX_BYTES:
                return None
            task = Sleeper(
                workspace, size, job.record(), Continue(job, self.press), self.clock()
            )
            kept = True
            return task
        except MemoryLost:
            return None
        except Exception as exc:
            log_unexpected(logger, "Task settlement failed", exc=exc)
            return None
        finally:
            if not kept:
                self._own(asyncio.to_thread(workspace.delete))
            if previous and not (kept and job.unchanged):
                self._retire(previous.view, replaced=True)
