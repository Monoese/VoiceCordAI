"""Several background tasks in one open conversation, started by the wake word."""

from functools import partial

import pytest

from src.ai_services.local_tools import RUN_LOCAL_TASK
from src.audio.contracts import PlaybackStreamHandle
from tests.support.live_harness import FakeOutput
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.bot.session.live_policy import LiveWindowState as S
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.support.fake_runner import TaskHarness
from tests.support.providers import gemini_settings
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


class Call:
    """A real adapter on a loopback server, inside an open call."""

    def __init__(self, settings=gemini_settings):
        self.settings = settings

    async def __aenter__(self):
        self.server = await FakeGeminiLiveServer().__aenter__()
        settings = self.settings(base_url=self.server.base_url, tools=(RUN_LOCAL_TASK,))
        self.h = TaskHarness(provider=GeminiLiveProvider(settings))
        await self.h.open(wake=True)
        await wait_until(lambda: self.h.rt.state is S.ACTIVE)
        return self

    async def __aexit__(self, *exc):
        await self.h.close()
        await self.server.__aexit__(*exc)

    async def request(self, call_id, text):
        call = {"call_id": call_id, "name": "run_task", "arguments": {"text": text}}
        await self.server.send({"event_type": "function_call", **call})

    def hears(self, speaking):
        return self.h.rt.policy.owner_speaking is speaking

    async def sound(self, seconds=0.5):
        """The local detector hears the owner."""
        for speaking in (True, False):
            assert self.h.pump.vad(speaking, self.h.clock.now)
            await wait_until(partial(self.hears, speaking))
            self.h.clock.advance(seconds)

    @property
    def outputs(self):
        return [frame["result"] for frame in self.server.of_type("function_result")]


@pytest.mark.parametrize("speaks_between", [False, True])
async def test_one_question_can_start_two_jobs_even_if_gemini_speaks_between_them(
    monkeypatch, speaks_between
):
    def begin(self, stream, fmt, *, profile):
        return PlaybackStreamHandle(stream, 1, fmt, profile)

    monkeypatch.setattr(FakeOutput, "begin", begin)
    monkeypatch.setattr(FakeOutput, "get_played_ms", lambda self, stream: 40)
    async with Call() as call:
        await call.request("early", "early")
        await wait_until(lambda: call.outputs)
        assert "speech" in call.outputs[0]
        await call.sound()
        await call.request("a", "tidy up")
        await wait_until(lambda: len(call.outputs) == 2)
        if speaks_between:
            await call.server.send(
                {"event_type": "output.audio.append", "stream_id": "s", "data": "AQI="}
            )
            await call.server.send(
                {"event_type": "output.transcript.delta", "text": "Sure, I'll do both."}
            )
            await call.server.send(
                {
                    "event_type": "interaction.status_update",
                    "interaction_id": "int_1",
                    "status": "idle",
                }
            )
            await wait_until(lambda: call.h.session.conversation_memory.current.lines)
        await call.request("b", "count files")
        await wait_until(lambda: len(call.outputs) == 3)
        assert all("posting card" in out for out in call.outputs[1:])
        await wait_until(lambda: len(call.h.runner.jobs) == 2)
        call.h.clock.advance(31)
        call.h.rt.tick()
        await wait_until(lambda: call.h.rt.state is S.STANDBY)
        assert call.h.board.running_count == 2
        for job in call.h.runner.jobs:
            job.finish()
        await call.h.board.wait_settled()
        assert len(call.outputs) == 3
