"""A board's idle workspaces, with no process, deadline or slot."""

import asyncio
import threading
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

import discord

from src.ai_services.harness.pi_workspace import MemoryLost, PiWorkspace
from src.bot.session.conversation_memory import Conversation
from src.bot.session.notices import RECEIPT_S
from src.bot.session.task_cards import NO_CONTINUE, task_label
from src.bot.session.task_job import Job, TaskRecord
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
    return f"Turn on Pi first with `{Config.COMMAND_PREFIX}set local`."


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
    def __init__(self, number: int, follow_up: int, press: Press):
        super().__init__(timeout=None)
        self.number = number
        self.follow_up = follow_up
        self.press = press
        self.message: discord.Message | None = None

    @discord.ui.button(label="Continue", style=discord.ButtonStyle.primary)
    async def resume(self, interaction: discord.Interaction, button: discord.ui.Button):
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

    def target(self, at: float) -> Target:
        return Target(self.token, True, too_soon=at < self.ready_at)


class TaskSleep:
    def __init__(self, clock: Callable[[], float], press: Press):
        self.clock = clock
        self.press = press
        self.tasks: dict[int, Sleeper] = {}
        self.finished: dict[int, int] = {}  # Message IDs only. Never wake from a reply.
        self.closing = threading.Event()
        self._work: set[asyncio.Task[None]] = set()
        self._updates: set[asyncio.Task[None]] = set()

    @property
    def closed(self) -> bool:
        return self.closing.is_set()

    def targets(
        self, jobs: dict[int, Job], current: Conversation, at: float | None
    ) -> Targets:
        now = self.clock() if at is None else at
        targets = {
            number: task.target(now)
            for number, task in self.tasks.items()
            if task.record.conversation is current
        }
        for job in jobs.values():
            if job.ticket.conversation is current:
                q = job.question
                question = q.message.id if q and q.open and q.message else None
                targets[job.number] = Target(job.question_epoch, False, question)
        return targets

    def button_target(self, number: int, follow_up: int, local: bool) -> Target | str:
        task = self.tasks.get(number)
        if (
            not task
            or task.record.conversation.forgotten
            or task.record.follow_up != follow_up
        ):
            return CHANGED
        if not local:
            return pi_off()
        target = task.target(self.clock())
        return JUST_SETTLED if target.too_soon else target

    def _own(self, work: Coroutine[Any, Any, None], *, update: bool = False) -> None:
        async def run() -> None:
            try:
                await work
            except Exception as exc:
                log_unexpected(logger, "Task retirement failed", exc=exc)

        task = asyncio.create_task(run())
        owned = self._updates if update else self._work
        owned.add(task)
        task.add_done_callback(owned.discard)

    async def join(self) -> None:
        # A slow Discord edit must never hold up session teardown.
        work = self._work if self.closed else self._work | self._updates
        if pending := [task for task in work if not task.done()]:
            await asyncio.shield(asyncio.gather(*pending))

    def _retire(self, view: Continue) -> None:
        if not view.is_finished():
            view.stop()
            if view.message:
                self._own(view.dismiss(), update=True)

    def posted(self, job: Job, view: Continue | None) -> None:
        card = job.view
        if card.reply:
            self.finished[card.reply.id] = job.number
        if view:
            view.message = card.reply or card.fallback
            if view.is_finished():  # Clear or eviction during Discord's write.
                self._own(view.dismiss(), update=True)

    def _drop(self, number: int) -> None:
        old = self.tasks[number]
        self._own(asyncio.to_thread(old.workspace.delete))
        del self.tasks[number]
        self._retire(old.view)

    def forget(self, conversation: Conversation | None = None) -> None:
        for number, task in tuple(self.tasks.items()):
            if conversation is None or task.record.conversation is conversation:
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

    async def settle(self, job: Job) -> Continue | None:
        """Handoff only after reaping and draining. Every other exit deletes."""
        workspace = job.request.workspace
        previous = job.previous
        kept = False
        try:
            await job.reap()
            if job.card:
                self.finished[job.card.id] = job.number
            conversation = job.ticket.conversation
            if self.closed or conversation.forgotten:
                return None
            if previous and job.unchanged:
                previous.token = object()
                self._keep(previous)
                kept = True
                return None
            if not job.completed or job.view.follow_up >= MAX_FOLLOW_UPS:
                return None
            size = await asyncio.to_thread(workspace.measure)
            if self.closed or conversation.forgotten or size > MAX_BYTES:
                return None
            view = Continue(job.number, job.view.follow_up, self.press)
            self._keep(Sleeper(workspace, size, job.record(), view, self.clock()))
            kept = True
            return view
        except MemoryLost:
            return None
        except Exception as exc:
            log_unexpected(logger, "Task settlement failed", exc=exc)
            return None
        finally:
            if not kept:
                self._own(asyncio.to_thread(workspace.delete))
            if previous and self.tasks.get(job.number) is not previous:
                self._retire(previous.view)
