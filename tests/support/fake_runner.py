"""Controllable tasks, Discord cards and a real GuildSession for offline contracts."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pytest import MonkeyPatch
from src.config.config import Config
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowRuntime
from src.core.tasks import NOT_STARTED, TaskResult
from tests.support.discord_payload import check_payload
from tests.support.call_only_provider import CallOnlyProvider
from tests.support.live_harness import (
    FakeOutput,
    FakePump,
    FakeClock,
    chunk,
)
from tests.support.sessions import make_guild_and_channel, wait_until


class FakeHandle:
    def __init__(self, request, can_send, on_request, on_progress):
        self.on_request = on_request
        self.on_progress = on_progress
        self.requests = []
        self.job_id = request.job_id
        self.request = request
        self.can_send = can_send
        self.streaming = False
        self.prompted = False
        self.abort = False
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
        self.result = TaskResult(self.job_id, "Done")
        self.changes = []
        self.delivery = AsyncMock(return_value="read")

    @property
    def ended(self):
        return self.done.is_set()

    async def tell(self, text, *, on_queued):
        assert self.streaming and self.can_send()
        self.changes.append(text)
        return await self.delivery()

    def tool(self, tool="discord_ask", **args):
        task = asyncio.create_task(self.on_request(tool, args))
        self.requests.append(task)
        return task

    async def wait_streaming(self):
        await self.ready.wait()
        return self.streaming

    async def run(self):
        self.spawned.set()
        await self.start.wait()
        if not self.abort:
            assert self.can_send()
            self.prompted = True
            self.streaming = True
            self.on_progress("Working")
            self.ready.set()
            await self.done.wait()
        if not self.prompted:
            return TaskResult(self.job_id, "Not started", NOT_STARTED)
        return self.result

    def finish(self):
        self.streaming = False
        self.done.set()
        self.ready.set()
        for task in self.requests:
            if not task.cancelling():
                task.cancel()

    def abort_sync(self):
        self.abort = True
        self.on_abort()
        self.start.set()
        self.finish()

    async def aclose(self):
        self.closing.set()
        await asyncio.gather(*self.requests, return_exceptions=True)
        await self.close_allowed.wait()
        self.closed = True


class FakeWorkspace:
    job_id = "fake"
    size = 100
    deleted = False

    def measure(self):
        assert not self.deleted
        return self.size

    def delete(self):
        assert not self.deleted
        self.deleted = True


class FakeRunner:
    def workspace(self):
        return FakeWorkspace()

    def __init__(self):
        self.jobs = []
        self.configure = lambda job: None
        self.closed = False

    def reserve(self, request, *, can_send, on_request, on_progress):
        job = FakeHandle(request, can_send, on_request, on_progress)
        assert can_send()
        self.configure(job)
        self.jobs.append(job)
        return job

    async def started(self):
        await wait_until(lambda: self.jobs and self.jobs[-1].streaming)
        return self.jobs[-1]

    async def aclose(self):
        self.closed = True
        assert all(j.closed for j in self.jobs)


class TaskHarness:
    def __init__(self, *, local=True, provider=None):
        self.config = MonkeyPatch()
        if local:
            self.config.setattr(Config, "ALLOWED_USER_IDS", frozenset({42, 43}))
        guild, self.voice, self.channel, self.member, _ = make_guild_and_channel()
        self.voice.voice_states[43] = None
        self.member.roles = []
        self.clock = FakeClock()
        self.session = s = GuildSession(guild, MagicMock(), {}, clock=self.clock)
        s.origin_channel_id = self.voice.id
        self.consent = s.consent_registry
        s.voice_connection.current_channel = lambda: self.voice
        s.ui_manager.standby_message = SimpleNamespace(
            channel=self.channel, jump_url="https://discord.com/channels/1/7/80"
        )
        self.cards = []
        self.sending = asyncio.Event()
        self.sent = asyncio.Event()
        self.sent.set()

        async def send(content, **kwargs):
            check_payload(content, **kwargs)
            self.sending.set()
            await self.sent.wait()
            msg = SimpleNamespace(
                id=100 + len(self.cards),
                jump_url=f"https://discord.com/channels/1/7/{100 + len(self.cards)}",
                reply=AsyncMock(side_effect=send),
                content=content,
                kwargs=kwargs,
                edit=AsyncMock(side_effect=lambda **kwargs: check_payload(**kwargs)),
                delete=AsyncMock(),
            )
            self.cards.append(msg)
            return msg

        self.channel.send = AsyncMock(side_effect=send)
        self.runner = FakeRunner()
        self.board = s.board
        self.board.runner = self.runner if local else None
        self.provider = provider or CallOnlyProvider(self.consent)
        s.live.turns = self.rt = LiveWindowRuntime(
            guild_id=guild.id,
            provider=self.provider,
            output=FakeOutput(),
            consent=self.consent,
            memory=s.deps.memory,
            clock=self.clock,
            tick_interval_s=None,
            board=self.board,
        )
        self.pump = FakePump(asyncio.get_running_loop())
        self.rt.attach_capture(
            self.pump,
            voice_epoch=0,
            reader_epoch=0,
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

    async def ask(self, uid=42):
        window = await self.open(uid)
        assert self.pump.feed(chunk(1))
        assert self.rt.on_ptt_released(uid)
        self.pump.end(speech=True)
        await wait_until(lambda: window.ended_after is not None)
        return window

    async def close(self):
        self.sent.set()
        await self.board.aclose()
        await self.rt.shutdown()
        await self.provider.aclose()
        await self.session.wait_quiescent()
        self.config.undo()
