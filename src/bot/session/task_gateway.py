"""One guild's task boundary. A voice lease is narrower than a job lease."""

from __future__ import annotations

import asyncio
import re
import secrets
import time
import threading
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field, replace
from typing import Any, cast
from weakref import WeakSet

import discord

from src.ai_services.interface import ClientDelegationSession
from src.ai_services.events import (
    CloseReason,
    ControlEvent,
    DelegationStartedEvent,
    DelegationFinishedEvent,
    ToolBatchRequestedEvent,
    ToolOutput,
    TranscriptDeltaEvent,
)
from src.ai_services.interface import LocalTaskRunner, LocalTaskHandle
from src.ai_services.local_tools import (
    parse_card,
    parse_task,
    POST_CARD,
    RUN_LOCAL_TASK,
)
from src.bot.session.context import (
    SessionDeps,
    SessionFlags,
    current_access_policy,
    in_voice_channel,
)
from src.bot.session.live_window import TaskAdmission, TaskWindow
from src.bot.session.task_cards import TaskCards, MILESTONE, scrub
from src.config.config import Config
from src.core.consent import ConsentGrant, is_local_disclosure
from src.core.tasks import (
    Principal,
    CancelCause,
    TaskRequest,
    TaskUpdate,
    TaskResult,
    NOT_STARTED,
    TranscriptLine,
    TaskAction,
)
from src.core.tool_policy import authorize, ToolPolicy, Capability
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
_REPEAT = "Please repeat the task. / 请再说一次任务。"
_BUSY = "A task is already running. / 任务进行中。"
_FAILED = "Task unavailable. Please retry. / 任务失败，请重试。"
_UNCLEAR = (
    "The task stopped and may have run partly. Check before repeating it. / "
    "任务已中断，可能执行了一部分，重试前请先检查。"
)
# The task's own result follows and says whether anything ran.
_CHANGE_UNCLEAR = (
    "The change could not be confirmed and the task was stopped. / "
    "无法确认修改是否生效，任务已停止。"
)
_RUNNING = "The task is still running. / 任务仍在进行。"
_NOTHING_NEW = (
    "I heard no new task. Check the last result before asking for it again. / "
    "没有听到新的任务，重说之前请先看上次的结果。"
)


def _others() -> str:
    clear = f"{Config.COMMAND_PREFIX}clear"
    return (
        "No task was started: this conversation holds words of other people, and a "
        f"task must come from you alone. Use {clear}, then ask again. / "
        f"没有开始任务：对话里还有其他人说的话。请先用 {clear} 清空对话，再说一次。"
    )


WORDS_WAIT_S = 2.0  # How long a call waits for the transcript of its request.


def amendment(text: str) -> TaskAction:
    return (
        "follow_up"
        if re.match(r"^(?:also\b|after that\b|另外|再查|还有)", text.strip(), re.I)
        else "steer"
    )


class Transcript:
    """Delivery order is authoritative; never guess across a missing boundary."""

    def __init__(self):
        self.offset = 0
        self.lines: deque[TranscriptDeltaEvent] = deque()
        self.ids: set[str] = set()
        self.size = 0
        self.dropped_until = 0

    def add(self, event: TranscriptDeltaEvent) -> None:
        start, end = event.start_ms, event.end_ms
        if start is None or end is None or not 0 <= start < end or not event.delta:
            return
        if event.event_id:
            if event.event_id in self.ids:
                return
            self.ids.add(event.event_id)
        self.lines.append(event)
        self.size += len(event.delta.encode(errors="replace"))
        while self.lines and (
            len(self.lines) > 512
            or self.size > 32768
            or end - (self.lines[0].start_ms or 0) > 30000
        ):
            old = self.lines.popleft()
            self.size -= len(old.delta.encode(errors="replace"))
            self.dropped_until = max(self.dropped_until, old.end_ms or 0)
            if old.event_id:
                self.ids.discard(old.event_id)

    def reserve(self, upper: int | None) -> tuple[int, int] | None:
        if upper is None or upper <= self.offset:
            return None
        lower, self.offset = self.offset, upper
        return lower, upper

    def skip(self) -> None:
        """No later request may use what was said until now."""
        ends = (event.end_ms or 0 for event in self.lines)
        self.offset = max(self.offset, *ends, 0)

    def select(
        self, interval: tuple[int, int]
    ) -> tuple[str, tuple[TranscriptLine, ...]]:
        lower, upper = interval
        lower = max(lower, upper - 30000)
        pieces: list[str] = []
        previous = 0
        first = upper
        for event in self.lines:
            start, end = event.start_ms or 0, event.end_ms or 0
            if end <= lower or start >= upper:
                continue
            if event.role == "assistant":
                pieces.clear()
                continue
            if start < lower or end > upper or start < previous:
                return "", ()
            if start - previous >= 1500:
                pieces.clear()
            if not pieces:
                first = start
            previous = end
            pieces.append(event.delta)
        if (
            not pieces
            or self.dropped_until > lower
            and first - self.dropped_until < 1500
        ):
            return "", ()
        return "".join(pieces).strip(), self.context(first, since=upper - 30000)

    def context(
        self, before: int | None = None, *, since: int = 0
    ) -> tuple[TranscriptLine, ...]:
        lines = []
        remaining = 1500
        for event in reversed(self.lines):
            if (
                (event.start_ms or 0) < since
                or before is not None
                and (event.end_ms or 0) > before
            ):
                continue
            text = event.delta[-remaining:]
            lines.append(TranscriptLine(event.role, text, event.start_ms or 0))
            remaining -= len(text)
            if not remaining or len(lines) == 6:
                break
        return tuple(reversed(lines))


@dataclass(slots=True)
class _Ticket:
    request_id: str
    interval: tuple[int, int] | None = None
    batch: ToolBatchRequestedEvent | None = None
    text: str = field(default="", repr=False)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    timer: asyncio.TimerHandle | None = None
    context: tuple[TranscriptLine, ...] = ()


@dataclass(slots=True, eq=False)
class _Asked:
    """The last task of a call. Only new words of its owner allow another."""

    speech_count: int
    again: asyncio.Event = field(default_factory=asyncio.Event)
    waiting: int = 0  # Calls that wait for the words of new speech.


@dataclass(slots=True)
class _Job:
    id: str
    principal: Principal
    window: TaskWindow
    root: _Ticket
    provider_epoch: int
    voice_epoch: int
    latest: str
    newest_at: float
    cards: TaskCards = field(init=False)
    handle: LocalTaskHandle | None = None
    voice: bool = True
    work: bool = True
    finishing: bool = False
    pending: list[_Ticket] = field(default_factory=list)
    serial: asyncio.Lock = field(default_factory=asyncio.Lock)
    thinking_at: float = 0
    thinking: asyncio.TimerHandle | None = None
    progress: str = ""
    unsafe: bool = False
    texts: set[str] = field(default_factory=set)  # Every call it was asked with.


class TaskGateway:
    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        runner: LocalTaskRunner | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        settle_s: float = 0.6,
    ):
        self.deps = deps
        self.flags = flags
        self.runner = runner
        self.clock = clock
        self.settle_s = settle_s
        self.loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self.jobs: dict[int, _Job] = {}
        self._timelines: dict[TaskWindow, Transcript] = {}
        self._static: dict[TaskWindow, deque[float]] = {}
        self._seen: dict[TaskWindow, set[str]] = {}
        self._acted: set[TaskWindow] = set()  # Calls with a task that may have run.
        self._asked: dict[TaskWindow, _Asked] = {}
        self._posted: dict[TaskWindow, set[str]] = {}
        self._admissions: WeakSet[TaskAdmission] = WeakSet()
        self._reply_rights: dict[TaskWindow, object] = {}
        self._owned: set[asyncio.Task] = set()
        self._shutdown: asyncio.Task | None = None
        self.closed = False
        self.lock = deps.consent.publication_lock
        deps.consent.subscribe(self._revoked)
        deps.consent.subscribe_clear(self.revoke_tasks_sync)

    def _spawn(self, coro: Coroutine[Any, Any, None], *, control: bool = False) -> None:
        task = self.loop.create_task(coro)
        self._owned.add(task)
        if control:
            self.deps.tasks.track_control(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task) -> None:
        self._owned.discard(task)
        if not task.cancelled() and (exc := task.exception()):
            log_unexpected(logger, "Task operation failed", exc=exc)

    def _roles(self, uid: int) -> frozenset[int]:
        member = self.deps.guild.get_member(uid)
        return frozenset(r.id for r in member.roles) if member else frozenset()

    def _principal(self, w: TaskWindow) -> Principal:
        o = w.owner
        return Principal(
            o.guild_id,
            o.user_id,
            w.channel_id,
            o.consent_source,
            o.grant_token,
            o.disclosure_epoch,
            o.disclosure_version,
            self._roles(o.user_id),
        )

    def _authorized(self, p: Principal, capability: Capability) -> bool:
        f = self.flags
        channel = self.deps.voice.current_channel()
        if (
            self.closed
            or f.closed
            or f.control_lost
            or not f.voice_ok
            or channel is None
            or cast(discord.abc.Snowflake, channel).id != p.voice_channel_id
            or p.guild_id != self.deps.guild.id
            or self.deps.consent.disclosure_epoch != p.disclosure_epoch
            or not in_voice_channel(self.deps.voice, p.user_id)
        ):
            return False
        current = replace(p, role_ids=self._roles(p.user_id))
        return (
            authorize(current, capability, ToolPolicy(current_access_policy()))
            == "allow"
        )

    def _allowed(self, j: _Job, cap: Capability = "publish_result") -> bool:
        with self.lock:
            if not j.work or self.jobs.get(j.principal.user_id) is not j:
                return False
            if (
                j.provider_epoch != self.flags.provider_epoch
                or j.voice_epoch != self.flags.voice_epoch
                or not self._authorized(j.principal, cap)
            ):
                self._abort(j, "access_lost")
                return False
            return True

    def _voice(self, j: _Job) -> bool:
        return j.voice and j.window.current() and self._allowed(j)

    def _revoked(self, grant: ConsentGrant) -> None:
        if grant.source == "wake_word":
            self.revoke_tasks_sync(grant.user_id)

    def revoke_tasks_sync(
        self, user_id: int | None = None, cause: CancelCause = "consent_revoked"
    ) -> None:
        with self.lock:
            for admission in self._admissions:
                if user_id is None or admission.owner.user_id == user_id:
                    admission.revoked = True
                    admission.early.clear()
            for job in tuple(self.jobs.values()):
                if user_id is None or job.principal.user_id == user_id:
                    self._abort(job, cause)
            for w in self._timelines.keys() | self._seen.keys():
                if user_id is None or w.owner.user_id == user_id:
                    self._forget(w)

    def cancel_task(self, user_id: int, job_id: str | None = None) -> bool:
        with self.lock:
            waiting = False
            for w, asked in tuple(self._asked.items()):
                if job_id is None and asked.waiting and w.owner.user_id == user_id:
                    self._asked[w] = _Asked(w.speech().count)
                    asked.again.set()  # The call sees that it was replaced.
                    waiting = True
            j = self.jobs.get(user_id)
            if not j or job_id is not None and j.id != job_id:
                return waiting
            self._abort(j, "card_button" if job_id else "user_cancel")
            return True

    def _abort(self, j: _Job, cause: CancelCause) -> None:
        if not j.work:
            return
        j.work = j.voice = False
        logger.info("Local task %s cancelled cause=%s.", j.id[:8], cause)
        self._reply_rights.pop(j.window, None)
        self.jobs.pop(j.principal.user_id, None)
        if j.window in self._asked:  # Words from before the stop ask for nothing.
            self._asked[j.window] = _Asked(j.window.speech().count)
        if timeline := self._timelines.get(j.window):
            timeline.skip()
        if j.handle:
            j.handle.abort_sync(cause)
        if threading.get_ident() == self._loop_thread:
            self._discard(j)
        else:
            self.loop.call_soon_threadsafe(self._discard, j)

    def _discard(self, j: _Job) -> None:
        for ticket in j.pending:
            if ticket.timer:
                ticket.timer.cancel()
            ticket.ready.set()
        self._release(j)
        self._spawn(j.cards.delete(), control=True)

    def _hold(self, w: TaskWindow, key: str) -> None:
        w.apply(
            DelegationFinishedEvent(
                w.window_epoch, w.socket_epoch, key, None, "completed"
            )
        )

    @staticmethod
    def _close_calls(w: TaskWindow, batch: ToolBatchRequestedEvent) -> None:
        """No output will follow, so the model must not wait for one."""
        for call in batch.calls:
            w.session.finish_client_delegation(call.call_id)

    def _release(self, j: _Job) -> None:
        if j.thinking:
            j.thinking.cancel()
        open_requests = {j.root.request_id, j.latest}
        open_requests.update(ticket.request_id for ticket in j.pending)
        for request_id in open_requests:
            j.window.session.finish_client_delegation(request_id)
        self._hold(j.window, j.root.request_id)

    def _forget(self, w: TaskWindow) -> None:
        self._reply_rights.pop(w, None)
        self._timelines.pop(w, None)
        self._static.pop(w, None)
        self._seen.pop(w, None)
        self._acted.discard(w)
        self._asked.pop(w, None)
        self._posted.pop(w, None)

    def on_task_start(self, admission: TaskAdmission) -> None:
        # Register before provider I/O. Abandoned handoffs need no explicit cleanup.
        with self.lock:
            self._admissions.add(admission)

    def on_task_end(self, w: TaskWindow, reason: CloseReason, quarantine: bool) -> None:
        with self.lock:
            j = self.jobs.get(w.owner.user_id)
            if j and j.window is w:
                j.voice = False
                # `/clear` is about the conversation. The job goes on, on its card.
                if reason != "cleared" and (
                    quarantine
                    or reason
                    in ("consent_revoked", "member_left", "voice_lost", "channel_moved")
                ):
                    self._abort(j, "consent_revoked")
                else:
                    for ticket in tuple(j.pending):
                        self._freeze(j, ticket)
            self._forget(w)

    def _freeze(self, j: _Job, t: _Ticket) -> None:
        with self.lock:
            if not j.work or t.ready.is_set():
                return
            if t.timer:
                t.timer.cancel()
            timeline = self._timelines.get(j.window)
            if timeline and t.interval:
                t.text, t.context = timeline.select(t.interval)
            self.loop.call_soon_threadsafe(t.ready.set)

    def on_task_event(self, w: TaskWindow, event: ControlEvent) -> None:
        with self.lock:
            if (
                self.closed
                or not w.current()
                or event.socket_epoch != w.socket_epoch
                or event.window_epoch != w.window_epoch
            ):
                return
            if w.admission.revoked:
                if (
                    isinstance(event, DelegationStartedEvent)
                    and event.background
                    and event.target != "tool"
                ):
                    w.session.finish_client_delegation(event.delegation_id)
                    self._hold(w, event.delegation_id)
                elif isinstance(event, ToolBatchRequestedEvent):
                    if is_local_disclosure(w.owner.disclosure_version):
                        self._close_calls(w, event)
                    else:
                        self._spawn(self._cloud(w, event), control=True)
                return
            local = is_local_disclosure(w.owner.disclosure_version)
            if isinstance(event, DelegationFinishedEvent) and event.status == "expired":
                j = self.jobs.get(w.owner.user_id)
                if j and j.window is w and j.root.request_id == event.delegation_id:
                    j.voice = False
                    if j.thinking:
                        j.thinking.cancel()
                    if j.root.batch:
                        self._close_calls(w, j.root.batch)
                return
            if isinstance(event, TranscriptDeltaEvent):
                asked = self._asked.get(w)
                # A transcript can be late: these may still be the old words.
                if asked and event.role == "user" and event.delta.strip():
                    speech = w.speech()
                    if speech.speaking or speech.count > asked.speech_count:
                        asked.again.set()
                if local:
                    self._timelines.setdefault(w, Transcript()).add(event)
                return
            if (
                isinstance(event, DelegationStartedEvent)
                and event.background
                and local
                and event.target != "tool"
            ):
                timeline = self._timelines.setdefault(w, Transcript())
                interval = timeline.reserve(event.offset_ms)
                t = _Ticket(event.delegation_id, interval)
                if not interval:
                    # Asking for a repeat while the task runs could run it twice.
                    j = self.jobs.get(w.owner.user_id)
                    text = _RUNNING if j and j.window is w else self._unheard(w)
                    heard = 0 < (event.offset_ms or 0) <= timeline.offset
                    self._reject(w, t, text, silent=heard)
                    return
            elif isinstance(event, ToolBatchRequestedEvent) and event.calls:
                seen = self._seen.setdefault(w, set())
                if event.batch_id in seen:
                    return
                seen.add(event.batch_id)
                if not local:
                    self._spawn(self._cloud(w, event), control=True)
                    return
                t = _Ticket(event.calls[0].call_id, batch=event)
                if (
                    len(event.calls) != 1
                    or event.calls[0].name != RUN_LOCAL_TASK["name"]
                ):
                    acted = w in self._acted
                    self._reject(w, t, _NOTHING_NEW if acted else _FAILED)
                    return
                try:
                    t.text = parse_task(event.calls[0].arguments_json)
                except ValueError:
                    self._reject(w, t, self._unheard(w))
                    return
                t.context = self._timelines.setdefault(w, Transcript()).context()
            else:
                return
            self._admit(w, t)

    def _unheard(self, w: TaskWindow) -> str:
        """The model asked for a task, but the user said nothing we can pass on.

        It may be asking again for one that already ran, so repeating is not safe.
        """
        return _NOTHING_NEW if w in self._acted else _REPEAT

    def _admit(self, w: TaskWindow, t: _Ticket) -> None:
        p = self._principal(w)
        j = self.jobs.get(p.user_id)
        if j and not self._allowed(j):
            self._reject(w, t, _FAILED, silent=True)
            return
        if (
            not self.runner
            or not self._authorized(p, "run_task")
            or self.flags.switching_provider
        ):
            self._reject(w, t, _FAILED)
            return
        if w.knows_others:  # Their words could be what the model acts on.
            self._reject(w, t, _others())
            return
        if (
            j
            and (j.window is not w or j.finishing or not j.voice)
            or not j
            and len(self.jobs) >= Config.PI_MAX_JOBS_PER_GUILD
        ):
            self._reject(w, t, _BUSY)
            return
        root = j is None
        asked = self._asked.get(w)
        spoke = asked is None or w.speech().count > asked.speech_count
        if root and t.batch and asked:
            # The model may repeat a call after its result. Nobody asked for that.
            if w.one_question or not spoke:
                self._reject(w, t, _NOTHING_NEW)
                return
            if not asked.again.is_set():
                asked.waiting += 1
                self._spawn(self._await_words(w, t, asked))
                return
        if not j:
            j = _Job(
                secrets.token_hex(16),
                p,
                w,
                t,
                self.flags.provider_epoch,
                self.flags.voice_epoch,
                t.request_id,
                self.clock(),
            )
            j.cards = TaskCards(self.deps, lambda: self._allowed(j))
            self.jobs[p.user_id] = j
            logger.info("Local task %s started guild=%s.", j.id[:8], p.guild_id)
            if t.batch:
                w.apply(
                    DelegationStartedEvent(
                        w.window_epoch,
                        w.socket_epoch,
                        t.request_id,
                        None,
                        "tool",
                        None,
                        True,
                    )
                )
        elif t.batch and t.text in j.texts and not spoke:
            self._reject(w, t, _RUNNING)  # The same call again, in the same turn.
            return
        else:
            j.newest_at = self.clock()
            if not t.batch:
                self._hold(w, t.request_id)
        # A change uses up the words that asked for it, like the task itself.
        self._asked[w] = _Asked(w.speech().count)
        j.texts.add(t.text)
        j.pending.append(t)
        if t.interval:
            t.timer = self.loop.call_later(self.settle_s, self._freeze, j, t)
        else:
            t.ready.set()
        self._spawn(self._run(j) if root else self._amend(j, t))

    async def _await_words(self, w: TaskWindow, t: _Ticket, asked: _Asked) -> None:
        """The owner has spoken again, but what they said is not known yet."""
        try:
            async with asyncio.timeout(WORDS_WAIT_S):
                await asked.again.wait()
        except TimeoutError:
            pass
        with self.lock:
            asked.waiting -= 1
            if self.closed or not w.current():
                return
            j = self.jobs.get(w.owner.user_id)
            # Another call of the same turn may have started the task meanwhile.
            valid = self._asked.get(w) is asked or j is not None and j.window is w
            if w.admission.revoked:
                if t.batch:
                    self._close_calls(w, t.batch)
            elif asked.again.is_set() and valid:
                self._admit(w, t)
            else:
                self._reject(w, t, _NOTHING_NEW)

    def _reject(
        self, w: TaskWindow, t: _Ticket, text: str, *, silent: bool = False
    ) -> None:
        # A PTT window can survive a hard revoke (or cancellation). Window
        # identity alone cannot authorize an already queued response.
        right = self._reply_rights.setdefault(w, object())

        def current() -> bool:
            with self.lock:
                return (
                    not silent
                    and not self.closed
                    and not self.flags.closed
                    and not self.flags.control_lost
                    and self._reply_rights.get(w) is right
                    and not w.admission.revoked
                    and w.current()
                )

        async def notify() -> None:
            try:
                await self._reply(w, t, text, current)
            finally:
                if t.batch:
                    self._close_calls(w, t.batch)
                else:
                    w.session.finish_client_delegation(t.request_id)
                    self._hold(w, t.request_id)

        self._spawn(notify(), control=True)

    async def _reply(
        self, w: TaskWindow, t: _Ticket, text: str, check: Callable[[], bool]
    ) -> None:
        if not check():
            return
        async with asyncio.timeout(3):
            if t.batch:
                outputs = tuple(
                    ToolOutput(c.call_id, scrub(text)) for c in t.batch.calls
                )
                await w.session.submit_tool_outputs(
                    t.batch.batch_id, outputs, can_publish=check
                )
            elif isinstance(w.session, ClientDelegationSession):
                await w.session.append_commentary(
                    scrub(text), delegation_id=t.request_id, can_publish=check
                )

    def _request(self, j: _Job, t: _Ticket, action: TaskAction) -> TaskRequest:
        return TaskRequest(
            j.id,
            j.principal,
            j.provider_epoch,
            j.voice_epoch,
            j.window.window_epoch,
            j.window.socket_epoch,
            t.request_id,
            t.text,
            t.context,
            action,
        )

    async def _ack_amendment(self, j: _Job, t: _Ticket, accepted: bool) -> None:
        if t.batch:
            try:
                await self._reply(
                    j.window,
                    t,
                    "Queued" if accepted else _CHANGE_UNCLEAR if j.handle else _REPEAT,
                    lambda: self._voice(j),
                )
            finally:
                self._close_calls(j.window, t.batch)
        elif accepted:
            j.window.session.finish_client_delegation(j.latest)
            j.latest = t.request_id
        else:
            j.window.session.finish_client_delegation(t.request_id)

    async def _amend(self, j: _Job, t: _Ticket) -> None:
        async with j.serial:
            if t not in j.pending:  # already incorporated before reservation
                return
            await t.ready.wait()
            action = amendment(t.text)
            if not self._allowed(j, "follow_up" if action == "follow_up" else "steer"):
                return
            accepted = False
            handle = j.handle
            if t.text and handle and not j.unsafe:
                try:
                    async with asyncio.timeout(3):
                        if await handle.wait_streaming() and self._allowed(j):
                            accepted = await handle.amend(self._request(j, t, action))
                except TimeoutError:
                    pass
                except Exception as exc:
                    log_unexpected(logger, "Amendment failed", exc=exc)
            if not self._allowed(j):
                return
            if not accepted:
                j.unsafe = True
                j.finishing = True
                if handle:
                    handle.abort_sync("runner_lost")
            j.pending.remove(t)
            await self._ack_amendment(j, t, accepted)

    async def _prepare(self, j: _Job) -> bool:
        t = j.root
        await t.ready.wait()
        j.pending.remove(t)
        if not self._allowed(j, "run_task"):
            return False
        if not t.text or not await j.cards.send(
            "🛠️ Working…",
            job_id=j.id,
            owner_id=j.principal.user_id,
            cancel=self.cancel_task,
        ):
            await self._reply(
                j.window,
                t,
                _FAILED if t.text else self._unheard(j.window),
                lambda: self._voice(j),
            )
            return False

        # Take every known correction in admission order, even one still
        # settling when Discord returns. No yield from the last check to reserve.
        while j.pending:
            correction = j.pending[0]
            await correction.ready.wait()
            action = amendment(correction.text)
            if not self._allowed(j, "follow_up" if action == "follow_up" else "steer"):
                return False
            j.pending.remove(correction)
            if not correction.text or len(t.text) + len(correction.text) > 12000:
                j.unsafe = True
                j.finishing = True
                await self._ack_amendment(j, correction, False)
                return True
            label = (
                "Additional request"
                if action == "follow_up"
                else "Correction (supersedes conflicting instructions)"
            )
            t.text += f"\n{label}: {correction.text}"
            await self._ack_amendment(j, correction, True)
        with self.lock:
            if not self.runner or not self._allowed(j, "run_task"):
                return False
            j.handle = self.runner.reserve(
                self._request(j, t, "start"),
                on_update=lambda update: self._progress(j, update),
                can_send=lambda: self._allowed(j, "run_task"),
                # A cold start may outlast the amendment settle timer. Never
                # enqueue the frozen request once any correction is pending.
                can_prompt=lambda: not j.pending,
            )
            if j.window.current():  # A call that ended has been forgotten already.
                self._acted.add(j.window)
        return True

    async def _run(self, j: _Job) -> None:
        t = j.root
        started_at = self.clock()
        try:
            try:
                async with j.serial:
                    if not await self._prepare(j):
                        return
                if j.handle:
                    result = await j.handle.run()
                else:
                    result = TaskResult(j.id, "failed", _REPEAT, _REPEAT)
            except Exception as exc:
                log_unexpected(logger, "Local task unavailable", exc=exc)
                text = _UNCLEAR if j.handle else _FAILED
                result = TaskResult(j.id, "failed", text, text)
            if j.work:  # Otherwise its cancellation is already logged.
                logger.info(
                    "Local task %s finished status=%s detail=%s after_s=%.1f.",
                    j.id[:8],
                    result.status,
                    result.detail or None,
                    self.clock() - started_at,
                )
            j.finishing = True
            async with j.serial:
                if not self._allowed(j):
                    return
                if j.pending or j.unsafe or result.job_id != j.id:
                    ran = j.handle and result.detail != NOT_STARTED
                    text = _UNCLEAR if ran else _REPEAT
                    result = TaskResult(j.id, "failed", text, text)
                fallback = _UNCLEAR if j.handle else _FAILED
                if not await j.cards.finish(result.card_md or fallback) and j.work:
                    logger.warning("Local task %s result not delivered.", j.id[:8])
                if self._voice(j):
                    await self._reply(
                        j.window,
                        replace(t, request_id=j.latest),
                        result.spoken or fallback,
                        lambda: self._voice(j),
                    )
        finally:
            with self.lock:
                j.cards.stop()
                if j.work:
                    self.jobs.pop(j.principal.user_id, None)
                    j.work = False
                    self._release(j)
                for item in j.pending:
                    if item.timer:
                        item.timer.cancel()
                    item.ready.set()
            if j.handle:
                await j.handle.aclose()

    def _progress(self, j: _Job, update: TaskUpdate) -> None:
        if update.job_id != j.id or j.finishing or not self._allowed(j):
            return
        self._spawn(j.cards.progress(update.progress), control=True)
        j.progress = MILESTONE[update.progress]
        if not j.root.batch and not j.thinking:
            self._think(j)

    def _think(self, j: _Job) -> None:
        j.thinking = None
        if j.finishing or not self._voice(j):
            return
        delay = max(j.newest_at + 2.5, j.thinking_at) - self.clock()
        if delay > 0:
            j.thinking = self.loop.call_later(delay, self._think, j)
            return
        j.thinking_at = self.clock() + 15
        session = j.window.session
        if not isinstance(session, ClientDelegationSession):
            return

        async def append() -> None:
            async with asyncio.timeout(3):
                await session.append_thinking(
                    j.progress,
                    delegation_id=j.latest,
                    can_publish=lambda: (
                        not j.finishing
                        and self._voice(j)
                        and self.clock() >= j.newest_at + 2.5
                    ),
                )

        self._spawn(append(), control=True)

    async def _cloud(self, w: TaskWindow, event: ToolBatchRequestedEvent) -> None:
        p = self._principal(w)

        def current() -> bool:
            return w.current() and not self.closed

        def allowed() -> bool:
            with self.lock:
                return (
                    current()
                    and w in self._seen
                    and not w.admission.revoked
                    and self._authorized(p, "post_card")
                )

        # A withdrawal stops the cards, but the model still waits for every output.
        outputs = []
        for call in event.calls:
            if not current():
                return
            status = "Unavailable"
            if len(event.calls) <= 4 and call.name == POST_CARD["name"]:
                try:
                    card = parse_card(call.arguments_json)
                    if self._reserve_card(w, call.call_id, allowed):
                        async with asyncio.timeout(10):
                            if await TaskCards(self.deps, allowed).send(
                                card.title + "\n" + card.body
                            ):
                                status = "Posted"
                except (ValueError, TimeoutError):
                    pass
            outputs.append(ToolOutput(call.call_id, status))
        if current():
            async with asyncio.timeout(3):
                await w.session.submit_tool_outputs(
                    event.batch_id, tuple(outputs), can_publish=current
                )

    def _reserve_card(
        self, w: TaskWindow, call_id: str, allowed: Callable[[], bool]
    ) -> bool:
        with self.lock:
            if not allowed():
                return False  # Nothing may be kept for a call that was forgotten.
            times = self._static.setdefault(w, deque())
            while times and times[0] <= self.clock() - 60:
                times.popleft()
            posted = self._posted.setdefault(w, set())
            if len(times) >= 3 or call_id in posted:
                return False
            posted.add(call_id)
            times.append(self.clock())
            return True

    async def wait_settled(self) -> None:
        await asyncio.sleep(0)
        while self._owned:
            await asyncio.shield(asyncio.gather(*self._owned, return_exceptions=True))
            await asyncio.sleep(0)

    async def _close(self) -> None:
        await self.wait_settled()
        if self.runner:
            await self.runner.aclose()

    async def aclose(self) -> None:
        if not self._shutdown:
            self.closed = True
            self.revoke_tasks_sync(cause="session_ended")
            self.deps.consent.unsubscribe(self._revoked)
            self.deps.consent.unsubscribe_clear(self.revoke_tasks_sync)
            self._admissions.clear()
            self._shutdown = self.loop.create_task(self._close())
        await asyncio.shield(self._shutdown)
