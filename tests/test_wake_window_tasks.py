"""Several background tasks in one open conversation, started by the wake word."""

import asyncio
from functools import partial

import pytest

from src.ai_services.local_tools import NO_RESULT, RUN_LOCAL_TASK
from src.ai_services.providers.gemini_live import session as duplex_session
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.bot.session import task_gateway
from src.bot.session.live_policy import LiveWindowState as S
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.support.fake_runner import TaskHarness
from tests.support.providers import gemini_live_settings, gemini_settings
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

    async def ask(self, call_id="c1", text="tidy up"):
        await self.request(call_id, text)
        return await self.h.runner.started()

    def hears(self, speaking):
        return self.h.rt.policy.owner_speaking is speaking

    async def sound(self, seconds=0.5):
        """The local detector hears the owner."""
        for speaking in (True, False):
            assert self.h.pump.vad(speaking, self.h.clock.now)
            await wait_until(partial(self.hears, speaking))
            self.h.clock.advance(seconds)

    async def words(self, key, text):
        kind, tid = "output.transcript.", {"transcript_id": key}
        delta = {"text": text, "transcription_type": "final"}
        for name, fields in (("start", {"source": "user"}), ("delta", delta)):
            await self.server.send({"event_type": kind + name, **tid, **fields})
        await self.server.send({"event_type": kind + "stop", **tid})

    async def cancel_during_card(self, call_id, text):
        self.h.sending.clear()
        self.h.sent.clear()
        await self.request(call_id, text)
        await self.h.sending.wait()
        assert self.h.session.live.cancel_task(42)
        self.h.sent.set()
        await self.h.gateway.wait_settled()

    async def refused(self, before):
        await wait_until(lambda: any("no new task" in out for out in self.outputs))
        assert len(self.h.runner.jobs) == before

    @property
    def outputs(self):
        return [frame["result"] for frame in self.server.of_type("function_result")]


async def test_a_quick_result_is_spoken_in_the_call():
    async with Call() as call:
        job = await call.ask()
        assert job.request.text == "tidy up"
        job.finish()
        await wait_until(lambda: call.outputs == ["Done"])
        await call.h.gateway.wait_settled()
        call.h.cards[0].edit.assert_awaited_once()
        assert call.h.rt.state is S.ACTIVE  # The conversation goes on.


async def test_a_model_that_cannot_wait_leaves_the_result_to_the_card(monkeypatch):
    monkeypatch.setattr(duplex_session, "TOOL_WAIT_S", 0.05)
    async with Call(gemini_live_settings) as call:
        job = await call.ask()
        await wait_until(lambda: call.outputs == [NO_RESULT])
        assert not job.abort
        job.finish()
        await call.h.gateway.wait_settled()
        call.h.cards[0].edit.assert_awaited_once()
        assert call.outputs == [NO_RESULT] and call.h.rt.state is S.ACTIVE


async def test_a_cancelled_task_ends_the_wait_without_its_result():
    async with Call() as call:
        job = await call.ask()
        assert call.h.session.live.cancel_task(42)
        assert job.abort == "user_cancel"
        await wait_until(lambda: call.outputs == [NO_RESULT])
        await call.h.gateway.wait_settled()
        call.h.cards[0].delete.assert_awaited_once()


async def test_a_withdrawal_closes_the_call_and_drops_the_task():
    async with Call() as call:
        job = await call.ask()
        await call.h.session.handle_consent_reaction(42, False)
        assert job.abort == "consent_revoked"
        await wait_until(lambda: call.h.rt.state is S.STANDBY)
        await call.h.gateway.wait_settled()
        assert not call.outputs
        call.h.cards[0].delete.assert_awaited_once()


@pytest.mark.parametrize("between", ["nothing", "late words", "a click", "a cough"])
async def test_a_task_stopped_before_it_began_does_not_begin_again(
    between, monkeypatch
):
    monkeypatch.setattr(task_gateway, "WORDS_WAIT_S", 0.05)
    async with Call() as call:
        await call.sound()
        if between != "late words":
            await call.words("u1", "tidy up")
        await call.cancel_during_card("c1", "tidy up")
        if between == "late words":
            await call.words("u1", "tidy up")
        elif between != "nothing":
            await call.sound(0.05 if between == "a click" else 0.5)
        await call.request("c2", "tidy up")
        await call.refused(0)


async def test_words_from_before_a_stop_do_not_ask_again():
    async with Call() as call:
        (await call.ask()).finish()
        await call.h.gateway.wait_settled()
        await call.sound()
        await call.words("u2", "now the photos")
        await call.cancel_during_card("c2", "photos")
        await call.request("c3", "photos")
        await call.refused(1)


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("late", [False, True])
async def test_a_new_request_starts_even_if_its_words_come_late(stopped, late):
    async with Call() as call:
        if stopped:
            await call.cancel_during_card("c1", "tidy up")
        else:
            (await call.ask()).finish()
            await call.h.gateway.wait_settled()
        before = len(call.h.runner.jobs)
        await call.sound()
        if not late:
            await call.words("u2", "the photos")
        await call.request("c2", "the photos")
        if late:
            await wait_until(lambda: len(call.server.creates) == 1)
            assert len(call.h.runner.jobs) == before
            await call.words("u2", "the photos")
        await wait_until(lambda: len(call.h.runner.jobs) == before + 1)
        assert call.h.runner.jobs[-1].request.text == "the photos"


async def test_a_withdrawal_while_waiting_for_the_words_starts_nothing():
    async with Call() as call:
        (await call.ask()).finish()
        await call.h.gateway.wait_settled()
        await call.sound()
        await call.request("c2", "the photos")
        await asyncio.sleep(0.05)  # The call now waits for its transcript.
        assert len(call.h.runner.jobs) == 1
        await call.h.session.handle_consent_reaction(42, False)
        await call.words("u2", "the photos")
        await call.h.gateway.wait_settled()
        assert len(call.h.runner.jobs) == 1


async def test_a_spoken_change_does_not_pay_for_a_second_task():
    async with Call() as call:
        job = await call.ask()
        await call.sound()
        await call.words("u2", "actually the photos")
        await call.request("c2", "actually the photos")
        await wait_until(lambda: job.amendments)
        job.finish()
        await call.h.gateway.wait_settled()
        await call.request("c3", "the photos")
        await call.refused(1)


async def test_the_same_call_again_does_not_change_the_running_task():
    async with Call() as call:
        job = await call.ask()
        await call.request("c2", "tidy up")
        await wait_until(lambda: any("still running" in out for out in call.outputs))
        assert not job.amendments
        # A second part of the same sentence is not a repeat.
        await call.request("c3", "also the photos")
        await wait_until(lambda: job.amendments)
        job.finish()
        await call.h.gateway.wait_settled()


async def test_a_cancel_while_waiting_for_the_words_starts_nothing():
    async with Call() as call:
        (await call.ask()).finish()
        await call.h.gateway.wait_settled()
        await call.sound()
        await call.request("c2", "the photos")
        await wait_until(lambda: call.h.session.live.cancel_task(42))
        await call.words("u2", "the photos")
        await call.refused(1)
        assert not call.h.session.live.cancel_task(42)


async def test_an_empty_transcript_asks_for_nothing(monkeypatch):
    monkeypatch.setattr(task_gateway, "WORDS_WAIT_S", 0.05)
    async with Call() as call:
        await call.cancel_during_card("c1", "tidy up")
        await call.sound()
        await call.words("u1", "  ")
        await call.request("c2", "tidy up")
        await call.refused(0)


async def test_words_that_arrive_early_in_a_sentence_count():
    async with Call() as call:
        (await call.ask()).finish()
        await call.h.gateway.wait_settled()
        assert call.h.pump.vad(True, call.h.clock.now)
        await wait_until(partial(call.hears, True))
        await call.words("u2", "the photos")
        await wait_until(lambda: bool(call.h.session.conversation_memory.current))
        call.h.clock.advance(0.35)
        assert call.h.pump.vad(False, call.h.clock.now)
        await call.request("c2", "the photos")
        await wait_until(lambda: len(call.h.runner.jobs) == 2)
