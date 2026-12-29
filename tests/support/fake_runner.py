"""Controllable tasks, Discord cards and a real GuildSession for offline contracts."""

import asyncio
from contextlib import nullcontext
import secrets
import sys
from pathlib import Path
import discord
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pytest import MonkeyPatch

from tests.support.sessions import session_with_board
from tests.support.settings import Scenario
from src.ai_services.harness.pi_rpc import DialogAnswer, PiLaunch, PiSupervisor
from src.core.tasks import NOT_STARTED, TaskResult
from tests.support.discord_payload import check_payload
from tests.support.live_harness import FakeClock, FakeProvider
from tests.support.sessions import make_guild_and_channel, wait_until


def runner(path, scenario="remember"):
    peer = Path(__file__).with_name("fake_pi.py")
    cmd = (sys.executable, str(peer), scenario, str(path / "trace"))
    return PiSupervisor(PiLaunch(cmd, path, {}, "vendor/model", 6))


class FakeHandle:
    def __init__(self, request, can_send, on_request, on_progress, before_prompt):
        self.before_prompt = before_prompt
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

    pause_for_answer = staticmethod(lambda _: nullcontext())

    def tool(self, tool="discord_ask", **args):
        async def respond():
            answer = await self.on_request(tool, args)
            if isinstance(answer, DialogAnswer):
                answer.delivered(True)
                return answer.text
            return answer

        task = asyncio.create_task(respond())
        self.requests.append(task)
        return task

    async def wait_streaming(self):
        await self.ready.wait()
        return self.streaming

    async def run(self):
        self.spawned.set()
        await self.start.wait()
        if not self.abort and await self.before_prompt():
            assert self.can_send()
            self.prompted = True
            self.streaming = True
            self.on_progress("Working")
            self.ready.set()
            await self.done.wait()
        if not self.prompted:
            self.finish()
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
    def __init__(self):
        self.job_id = secrets.token_hex(6)

    size = 100
    deleted = False

    def measure(self):
        assert not self.deleted
        return self.size

    def release(self):
        assert not self.deleted


class FakeRunner:
    def workspace(self):
        return FakeWorkspace()

    def __init__(self, launch=None):
        self.launch = launch
        self.jobs = []
        self.configure = lambda job: None
        self.closed = False

    def reserve(self, request, *, can_send, on_request, on_progress, before_prompt):
        job = FakeHandle(request, can_send, on_request, on_progress, before_prompt)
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
    def __init__(self, *, local=True):
        self.config = MonkeyPatch()
        if local:
            self.config.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({42, 43}))
        guild, self.voice, self.channel, self.member, _ = make_guild_and_channel()
        self.voice.voice_states[43] = None
        self.member.roles = []
        self.clock = FakeClock()
        self.session = s = session_with_board(guild, MagicMock(), {}, clock=self.clock)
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
                created_at=discord.utils.utcnow(),
                edited_at=None,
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
        self.provider = FakeProvider(self.consent)

    async def close(self):
        self.sent.set()
        await self.board.aclose()
        await self.provider.aclose()
        await self.session.wait_quiescent()
        self.config.undo()
