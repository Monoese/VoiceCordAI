"""Two distinct transports sharing one real runtime and gateway."""

from contextlib import asynccontextmanager, AsyncExitStack
from dataclasses import replace
from unittest.mock import MagicMock

from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.ai_services.local_tools import POST_CARD
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.fake_runner import TaskHarness
from tests.support.call_only_provider import FunctionCall
from tests.support.live_windows import Window
from tests.support.sessions import wait_until


class Transport:
    def __init__(self, h, server, window):
        self.h = h
        self.server = server
        self.window = window
        self.offset = 0

    async def request(self, text, *, late=False):
        self.offset += 100
        key = str(self.offset)
        if self.server:
            await self.server.delegate(key, text, self.offset, late=late)
            await self.server.send(
                {"type": "session.usage.updated", "usage": {"seconds": self.offset}}
            )
            await wait_until(lambda: self.h.rt.status.usage_seconds == self.offset)
        else:
            self.window.request(FunctionCall(key, "run_task", {"text": text}))

    def replies(self):
        if self.server:
            return [
                f["content"]
                for f in self.server.frames
                if f["type"] == "session.commentary.append"
            ]
        responses = [
            batch for session in self.h.provider.sessions for batch in session.responses
        ]
        for response in responses:
            assert all(
                r.behavior == "NON_BLOCKING" and r.scheduling == "WHEN_IDLE"
                for r in response
            )
        return [r.output for batch in responses for r in batch]

    async def delivered(self):
        await self.h.gateway.wait_settled()
        await wait_until(lambda: bool(self.replies()))
        return self.replies()


@asynccontextmanager
async def contract(transport, *, local=True, settle_s=0.01, open_window=True):
    async with AsyncExitStack() as stack:
        server = provider = None
        if transport == "loopback":
            server = await stack.enter_async_context(FakeLiveWSServer())
            settings = replace(
                Window(server).config,
                delegation_mode="local" if local else "cloud",
                tools=() if local else (POST_CARD,),
            )
            provider = OpenAILiveProvider(MagicMock(), settings)
        h = TaskHarness(local=local, provider=provider, settle_s=settle_s)
        try:
            window = await h.open() if open_window else None
            yield Transport(h, server, window)
        finally:
            await h.close()
            assert not h.gateway.jobs and all(j.closed for j in h.runner.jobs)
            if not server:
                assert all(not s.invalid_calls for s in h.provider.sessions)
