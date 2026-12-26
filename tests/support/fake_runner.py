"""Controllable tasks, Discord cards and a real GuildSession for offline contracts."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pytest import MonkeyPatch
from src.config.config import Config
from src.bot.session.guild_session import GuildSession
from src.bot.session.task_gateway import TaskGateway
from src.bot.session.live_window import LiveWindowRuntime
from src.core.consent import live_disclosure
from src.core.tasks import TaskResult, TaskUpdate
from tests.support.call_only_provider import CallOnlyProvider
from tests.support.live_harness import (
    FakeOutput,
    FakePump,
    FakeClock,
    FakeSession,
    FakeProvider,
)
from src.ai_services.events import DelegationStartedEvent, TranscriptDeltaEvent
from tests.support.sessions import make_guild_and_channel, wait_until


class FakeHandle:
    def __init__(self, request, on_update, can_send):
        self.job_id = request.job_id
        self.request = request
        self.on_update = on_update
        self.can_send = can_send
        self.streaming = False
        self.amendments = []
        self.abort = None
        self.closed = False
        self.done = asyncio.Event()
        self.ready = asyncio.Event()
        self.spawned = asyncio.Event()
        self.start = asyncio.Event()
        self.start.set()
        self.on_abort = lambda: None
        self.closing = asyncio.Event()
        self.close_allowed = asyncio.Event()
        self.close_allowed.set()
        self.result = TaskResult(self.job_id, "completed", "Done", "Done")

    async def wait_streaming(self):
        await self.ready.wait()
        return self.streaming

    async def run(self):
        self.spawned.set()
        await self.start.wait()
        if not self.abort:
            assert self.can_send()
            self.streaming = True
            self.ready.set()
            await self.done.wait()
        return self.result

    async def amend(self, request):
        assert self.streaming and self.can_send()
        self.amendments.append(request)
        return True

    def progress(self):
        self.on_update(TaskUpdate(self.job_id, "working"))

    def finish(self):
        self.streaming = False
        self.done.set()
        self.ready.set()

    def abort_sync(self, cause):
        self.abort = cause
        self.on_abort()
        self.start.set()
        self.finish()

    async def aclose(self):
        self.closing.set()
        await self.close_allowed.wait()
        self.closed = True


class FakeRunner:
    def __init__(self):
        self.jobs = []
        self.configure = lambda job: None
        self.closed = False

    def reserve(self, request, *, on_update, can_send, can_prompt):
        job = FakeHandle(request, on_update, can_send)
        # This fake's start gate models the wait *after* prompt enqueue.
        assert can_prompt()
        self.configure(job)
        self.jobs.append(job)
        return job

    async def started(self):
        await wait_until(lambda: self.jobs and self.jobs[-1].streaming)
        return self.jobs[-1]

    async def aclose(self):
        self.closed = True
        assert all(j.closed for j in self.jobs)


class ClientSession(FakeSession):
    def __init__(self, provider, emit, **kwargs):
        super().__init__(provider, **kwargs)
        self.emit = emit
        self.spoken = []
        self.after_gate = []
        self.offset = 0

    def delegate(self, text, *, late=False):
        self.offset += 100
        key = str(self.offset)
        delta = TranscriptDeltaEvent(
            self.window_epoch, 1, "user", text, self.offset - 100, self.offset, key
        )
        request = DelegationStartedEvent(
            self.window_epoch, 1, key, None, "client", self.offset, True
        )
        for event in (request, delta) if late else (delta, request):
            self.emit(event)

    def finish_client_delegation(self, key):
        pass

    async def submit_tool_outputs(self, *args, **kwargs):
        raise AssertionError

    async def append_commentary(self, content, *, delegation_id, can_publish):
        if not can_publish():
            return False
        if self.gated:
            self.after_gate.append(content)
        self.spoken.append(content)
        return True

    async def append_thinking(self, content, *, delegation_id, can_publish):
        if can_publish() and self.gated:
            self.after_gate.append(content)
        return can_publish()


class ClientProvider(FakeProvider):
    async def open_window(self, **kwargs):
        session = ClientSession(
            self,
            kwargs["events"],
            window_epoch=kwargs["window_epoch"],
            session_id="client",
            owner=kwargs["owner"],
            stored=False,
        )
        self.sessions.append(session)
        return session


class CheckedGateway(TaskGateway):
    """Surface failures even if a completed task left the owned set before drain."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.errors = []

    def _finished(self, task):
        if not task.cancelled() and task.exception():
            self.errors.append(task.exception())
        super()._finished(task)


class TaskHarness:
    def __init__(self, *, local=True, provider=None, settle_s=0):
        self.config = MonkeyPatch()
        if local:
            self.config.setattr(Config, "ALLOWED_USER_IDS", frozenset({42, 43}))
        guild, self.voice, self.channel, self.member, _ = make_guild_and_channel()
        self.voice.voice_states[43] = None
        self.member.roles = []
        self.session = s = GuildSession(guild, MagicMock(), {})
        s.origin_channel_id = self.voice.id
        self.consent = s.consent_registry
        self.consent.advance_disclosure_epoch(
            live_disclosure(stored=False, local=local)
        )
        s.voice_connection.current_channel = lambda: self.voice
        s.ui_manager.standby_message = SimpleNamespace(channel=self.channel)
        self.cards = []
        self.sending = asyncio.Event()
        self.sent = asyncio.Event()
        self.sent.set()

        async def send(content, **kwargs):
            self.sending.set()
            await self.sent.wait()
            msg = SimpleNamespace(
                id=100 + len(self.cards),
                content=content,
                kwargs=kwargs,
                edit=AsyncMock(),
                delete=AsyncMock(),
            )
            self.cards.append(msg)
            return msg

        self.channel.send = AsyncMock(side_effect=send)
        self.clock = FakeClock()
        self.runner = FakeRunner()
        s.live.gateway = self.gateway = CheckedGateway(
            s.deps,
            s.flags,
            self.runner if local else None,
            clock=self.clock,
            settle_s=settle_s,
        )
        self.provider = provider or CallOnlyProvider(self.consent)
        s.live.turns = self.rt = LiveWindowRuntime(
            guild_id=guild.id,
            provider=self.provider,
            output=FakeOutput(),
            consent=self.consent,
            memory=s.deps.memory,
            clock=self.clock,
            tick_interval_s=None,
            on_task_start=self.gateway.on_task_start,
            on_task_event=self.gateway.on_task_event,
            on_task_end=self.gateway.on_task_end,
        )
        self.pump = FakePump(asyncio.get_running_loop())
        self.rt.attach_capture(
            self.pump,
            guild_session_id=1,
            voice_epoch=0,
            reader_epoch=0,
            channel_id=self.voice.id,
        )

    async def open(self, uid=42, *, wake=False):
        if wake:
            token = self.consent.grant(uid).token
            assert self.rt.on_wake_word_detected(uid, token) == "opened"
        else:
            self.consent.issue_ptt_permit(uid)
            assert self.rt.on_ptt_added(uid) == "opened"
        await wait_until(lambda: self.rt.session is not None)
        return self.rt.session

    async def close(self):
        self.sent.set()
        await self.gateway.aclose()
        await self.rt.shutdown()
        await self.provider.aclose()
        await self.session.wait_quiescent()
        self.config.undo()
        assert not self.gateway.errors
