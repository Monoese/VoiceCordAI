"""A board's idle workspaces, with no process, deadline or slot."""

import asyncio
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field, replace
from typing import Any

import discord

from src.ai_services.harness.pi_workspace import MemoryLost, PiWorkspace
from src.bot.session.notices import RECEIPT_S
from src.bot.tasks.task_access import TaskAccess
from src.bot.tasks.task_buttons import TaskView
from src.bot.tasks.task_cards import NO_CONTINUE, task_label, scrub, visible
from src.bot.tasks.task_store import Saved, TaskStore, disk
from src.bot.tasks.task_job import Job, TaskRecord
from src.bot.tasks.task_route import Recent, TaskRoute
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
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
    epoch: object | None = None
    cancel_guard: bool = field(default=False, compare=False)


type Targets = dict[int, Target]
type Proceed = Callable[[discord.Interaction, str], str]
type Press = Callable[[int, int, discord.Interaction], Proceed | str]


class TaskModal(discord.ui.Modal, title="Public task"):
    def __init__(self, label: str, proceed: Proceed, *, materials: bool = False):
        super().__init__(title=label[:45], timeout=600)
        self.text = discord.ui.TextInput(
            label="What should Pi do with it?"
            if materials
            else "Sent to Pi and posted in the task channel",
            placeholder="Message and files go to Pi and stay on the host. Tasks and results are public."
            if materials
            else None,
            style=discord.TextStyle.paragraph,
            max_length=1900,
        )
        self.add_item(self.text)
        self.proceed = proceed

    async def on_submit(self, interaction: discord.Interaction) -> None:
        answer = self.proceed(interaction, self.text.value)
        await interaction.response.send_message(
            answer, ephemeral=True, delete_after=RECEIPT_S
        )

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        log_unexpected(logger, "Task form unavailable", exc=error)
        if not interaction.response.is_done():
            await interaction.response.send_message(
                "Check the task card before trying again.",
                ephemeral=True,
                delete_after=RECEIPT_S,
            )


class Continue(TaskView):
    def __init__(self, saved: Saved, route: TaskRoute, sleep: "TaskSleep"):
        super().__init__(timeout=None)
        self.saved = saved
        self.route = route
        self.sleep = sleep
        suffix = f"{saved.job_id}:{saved.round}:{saved.attempt}"
        self.resume.custom_id = f"task:continue:{suffix}"
        action = "stop" if saved.kept else "keep"
        self.keep.custom_id = f"task:{action}:{suffix}"
        self.keep.label = "Stop keeping" if saved.kept else "Keep"
        if saved.project:
            self.remove_item(self.keep)
        if not saved.continuable:
            self.remove_item(self.resume)
        self.dynamic()
        self.message: discord.Message | None = None

    def matches(self, interaction: discord.Interaction) -> bool:
        return bool(
            not self.is_finished()
            and interaction.message
            and interaction.message.id == self.saved.result
            and interaction.guild_id == self.route.access.guild_id
            and self.sleep.views.get(self.saved.job_id) is self
        )

    @discord.ui.button(label="Continue", style=discord.ButtonStyle.primary)
    async def resume(self, interaction: discord.Interaction, button: discord.ui.Button):
        saved = self.saved
        action = (
            self.sleep.press(saved.number, saved.round, interaction)
            if self.matches(interaction)
            else CHANGED
        )
        if isinstance(action, str):
            await interaction.response.send_message(
                action, ephemeral=True, delete_after=RECEIPT_S
            )
        else:
            label = task_label(saved.number, saved.round + 1)
            await interaction.response.send_modal(TaskModal(label, action))

    @discord.ui.button(label="Keep")
    async def keep(self, interaction: discord.Interaction, button: discord.ui.Button):
        await self.sleep.toggle(self, interaction)

    async def dismiss(self) -> None:
        if self.message:
            async with asyncio.timeout(2):
                await self.message.edit(
                    content=self.message.content.replace(
                        "-# " + self.saved.notice, NO_CONTINUE, 1
                    ),
                    view=None,
                    allowed_mentions=discord.AllowedMentions.none(),
                )


@dataclass(slots=True)
class Sleeper:
    workspace: PiWorkspace
    record: TaskRecord
    view: Continue
    token: object = field(default_factory=object)
    ready_at: float = 0.0

    @property
    def route(self) -> TaskRoute:
        return self.view.route

    def target(self, at: float) -> Target:
        return Target(self.token, True, too_soon=at < self.ready_at)


class TaskSleep:
    def __init__(
        self, clock: Callable[[], float], press: Press, store: TaskStore | None
    ):
        self.clock = clock
        self.press = press
        self.store = store
        self.busy = store.busy if store else set[str]()
        self.views: dict[str, Continue] = {}
        self.tasks: dict[int, Sleeper] = {}
        self.finished = Recent[int, int]()
        self.closed = False
        self._work: set[asyncio.Task[None]] = set()

    def targets(self, jobs: dict[int, Job]) -> Targets:
        now = self.clock()
        targets = {number: task.target(now) for number, task in self.tasks.items()}
        for job in jobs.values():
            q = job.question
            question = q.message.id if q and q.open and q.message else None
            targets[job.number] = Target(
                job.token,
                False,
                question,
                epoch=job.question_epoch,
                cancel_guard=now < job.cancel_after
                or bool(q and q.message and not q.open),
            )
        return targets

    def button_target(self, number: int, follow_up: int, local: bool) -> Target | str:
        task = self.tasks.get(number)
        if (
            not task
            or task.record.follow_up != follow_up
            or task.workspace.job_id in self.busy
        ):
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

    def close(self) -> None:
        self.closed = True
        self.tasks.clear()
        for view in self.views.values():
            view.stop()
        self.views.clear()

    def expire(self, saved: Saved) -> None:
        self.tasks.pop(saved.number, None)
        if view := self.views.pop(saved.job_id, None):
            view.stop()

    def take(self, number: int) -> None:
        del self.tasks[number]

    async def toggle(self, view: Continue, interaction: discord.Interaction) -> None:
        access = view.route.access
        key = view.saved.job_id
        if (
            view.saved.project
            or not view.matches(interaction)
            or self.closed
            or key in self.busy
        ):
            text = CHANGED
        elif not access.available() or not access.allowed((interaction.user.id,)):
            text = "Not allowed."
        else:
            self.busy.add(key)
            done = asyncio.Event()

            async def write() -> None:
                nonlocal text
                try:
                    old = view.saved
                    saved = replace(
                        old, kept=not old.kept, used=int(time.time()), repair=True
                    )
                    if self.store:
                        await self.store.save(saved)
                    text = saved.notice
                    message = interaction.message
                    assert message
                    new = Continue(saved, view.route, self) if saved.success else None
                    view.stop()
                    self.views.pop(key, None)
                    if new and not self.closed:
                        self.views[key] = new
                        if task := self.tasks.get(saved.number):
                            task.view = new
                    content = message.content.replace(
                        "-# " + old.notice, "-# " + saved.notice, 1
                    )
                    async with asyncio.timeout(3):
                        edited = await message.edit(
                            content=content,
                            view=new,
                            allowed_mentions=discord.AllowedMentions.none(),
                        )
                    saved = replace(saved, repair=False)
                    if self.store:
                        await self.store.save(saved)
                    if new:
                        new.message = edited
                        new.saved = saved
                    elif old.card != message.id:
                        async with asyncio.timeout(3):
                            await view.route.load()
                            card = view.route.card
                            if card:
                                await card.edit(
                                    content=card.content.replace(
                                        old.notice, saved.notice
                                    ),
                                    allowed_mentions=discord.AllowedMentions.none(),
                                )
                except Exception as exc:
                    log_unexpected(logger, "Pi retention update failed", exc=exc)
                    text += " Check the host; the message may be out of date."
                finally:
                    self.busy.discard(key)
                    done.set()

            text = "Could not confirm storage."
            self._own(write())
            await interaction.response.defer(ephemeral=True, thinking=True)
            await done.wait()
            await interaction.followup.send(text, ephemeral=True)
            return
        await interaction.response.send_message(
            text, ephemeral=True, delete_after=RECEIPT_S
        )

    async def posting(self, job: Job) -> None:
        if not self.store:
            return
        workspace = job.request.workspace
        if job.previous:
            old = job.previous.view.saved
            await self.store.save(replace(old, phase="posting", pending=job.view.token))
        else:
            channel = job.view.route.channel
            if not isinstance(
                channel,
                (discord.abc.GuildChannel, discord.Thread, discord.PartialMessageable),
            ):
                raise ValueError("Missing task destination")
            saved = Saved(
                job.access.guild_id,
                workspace.job_id,
                job.number,
                channel.id,
                int(time.time()),
                pending=job.view.token,
                project=workspace.project,
            )
            await self.store.create(workspace, saved)

    async def stage(self, job: Job, phase: str) -> None:
        if self.store:
            old = self.store.saved[job.request.job_id]
            assert job.view.message
            await self.store.save(
                replace(
                    old,
                    phase=phase,
                    project=job.request.workspace.project,
                    card=job.view.message.id,
                    thread=job.view.route.thread_id or 0,
                    used=int(time.time()) if phase == "running" else old.used,
                )
            )

    async def settle(
        self, job: Job
    ) -> tuple[Sleeper | None, Continue | None, Saved | None]:
        """Drain before releasing descriptors; commit before offering buttons."""
        workspace = job.request.workspace
        old = job.previous
        can_continue = False
        size = 0
        try:
            try:
                await job.reap()
            finally:
                if job.request.inputs:
                    await disk(job.request.inputs.close, job.prompted)
            if job.card:
                self.finished[job.card.id] = job.number
                for note in job.changes:
                    if note.message_id and not note.original:
                        self.finished[note.message_id] = job.number
            if job.completed and job.view.follow_up < MAX_FOLLOW_UPS:
                size = await disk(workspace.measure)
                can_continue = True
            elif self.store and not job.unchanged:
                size = await disk(workspace.bytes_used)
        except MemoryLost:
            pass
        except Exception as exc:
            log_unexpected(logger, "Task settlement failed", exc=exc)
        finally:
            workspace.release()
        if (project := job.view.project) and not (old and job.unchanged):
            if project.verified:
                try:
                    job.view.summary = await disk(project.summary, workspace.workdir)
                except Exception as exc:
                    log_unexpected(logger, "Project status unavailable", exc=exc)
                    job.view.summary = "Worktree status unknown. Check the host."
                else:
                    try:
                        size += await disk(workspace.bytes_used, workspace.cwd)
                    except Exception as exc:
                        log_unexpected(logger, "Worktree size unavailable", exc=exc)
        if old and not job.unchanged:
            self.views.pop(workspace.job_id, None)
            old.view.stop()
            if old.view.message and old.view.message.id != old.view.saved.card:
                self._own(old.view.dismiss())
        saved = self.store.saved.get(workspace.job_id) if self.store else None
        if old and job.unchanged:
            if self.store and saved and saved.phase != "settled":
                await self.store.save(old.view.saved)
            old.token = object()
            return old, None, None
        if not saved:
            if self.store or not job.card:
                return None, None, None
            saved = Saved(
                job.access.guild_id,
                workspace.job_id,
                job.number,
                0,
                0,
                card=job.card.id,
            )
        saved = replace(
            saved,
            phase="settled",
            project=job.view.project,
            attempt=job.view.token,
            pending="",
            round=job.view.follow_up,
            terminal=job.terminal,
            approved=job.approved and bool(job.card),
            preview=visible(scrub(job.result))[:350],
            continuable=can_continue,
            size=size,
            used=int(time.time()),
            result=0,
            repair=True,
        )
        if self.store:
            await self.store.save(saved)
            self.store.warn_size()
        view = Continue(saved, job.view.route, self) if saved.buttons else None
        task = Sleeper(workspace, job.record(), view) if can_continue and view else None
        return task, view, saved

    async def posted(
        self,
        job: Job,
        task: Sleeper | None,
        view: Continue | None,
        saved: Saved | None,
        *,
        updated: bool,
    ) -> None:
        card = job.view
        message = card.reply or card.fallback
        if message:
            self.finished[message.id] = job.number
        if saved and message:
            saved = replace(saved, result=message.id, repair=not updated)
            if self.store:
                await self.store.save(saved)
            if view:
                view.saved = saved
                view.message = message
                if not self.closed:
                    self.views[saved.job_id] = view
        if task and not self.closed:
            task.route.changed(message)
            task.ready_at = self.clock() + GUARD_S
            self.tasks[job.number] = task

    async def restore(self, saved: Saved, access: TaskAccess) -> None:
        assert self.store
        guild = access.guild
        if not guild or not saved.card:
            return
        channel = guild.get_channel_or_thread(saved.channel)
        if not channel:
            async with asyncio.timeout(3):
                channel = await guild.fetch_channel(saved.channel)
        if (
            not isinstance(channel, discord.abc.Messageable)
            or channel.guild.id != guild.id
        ):
            return
        route = TaskRoute(access, channel)
        route.thread_id = saved.thread or None
        route.card_id = saved.card
        self.finished[saved.card] = saved.number
        if saved.result:
            self.finished[saved.result] = saved.number
        if saved.repair and self.store.valid:
            try:
                async with asyncio.timeout(6):
                    await route.load()
                    assert route.card
                    if self.closed:
                        return
                    updated = replace(saved, repair=False, result=saved.card)
                    button = Continue(updated, route, self) if updated.buttons else None
                    content = f"**Pi · {task_label(saved.number, saved.round)} · {saved.terminal}**\n-# {saved.notice}\n{visible(scrub(saved.preview))}"
                    route.card = await route.card.edit(
                        content=content,
                        view=button,
                        allowed_mentions=discord.AllowedMentions.none(),
                    )
                await self.store.save(updated)
                saved = updated
            except Exception as exc:
                log_unexpected(logger, "Task card recovery failed", exc=exc)
        if self.closed or not saved.buttons:
            return
        view = Continue(saved, route, self)
        self.views[saved.job_id] = view
        if saved.continuable:
            workspace = PiWorkspace(self.store.root, saved.job_id, reopen=True)
            workspace.project = saved.project
            guard = max(0, min(GUARD_S, saved.used + GUARD_S - time.time()))
            self.tasks[saved.number] = Sleeper(
                workspace, record_of(saved), view, ready_at=self.clock() + guard
            )


def record_of(saved: Saved) -> TaskRecord:
    return TaskRecord(
        saved.number,
        "ended",
        "See the Discord task card.",
        (),
        scrub(saved.preview),
        "",
        saved.round,
        saved.project.label if saved.project else "",
    )
