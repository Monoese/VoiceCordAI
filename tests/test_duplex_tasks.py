"""Background tasks in an open `gemini-live` call, which must not wait for long."""

import pytest

from src.ai_services.local_tools import NO_RESULT, RUN_LOCAL_TASK
from src.ai_services.providers.gemini_live import session as duplex_session
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.bot.session.live_policy import LiveWindowState as S
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.support.fake_runner import TaskHarness
from tests.support.live_harness import FakeOutput
from tests.support.providers import gemini_live_settings
from tests.support.sessions import wait_until

pytestmark = pytest.mark.asyncio


class Call:
    """A real adapter on a loopback server, inside an open call."""

    async def __aenter__(self):
        self.server = await FakeGeminiLiveServer().__aenter__()
        settings = gemini_live_settings(
            base_url=self.server.base_url, tools=(RUN_LOCAL_TASK,)
        )
        self.h = TaskHarness(provider=GeminiLiveProvider(FakeOutput(), settings))
        await self.h.open()
        await wait_until(lambda: self.h.rt.state is S.ACTIVE)
        return self

    async def __aexit__(self, *exc):
        await self.h.close()
        await self.server.__aexit__(*exc)

    async def ask(self, call_id="c1", text="tidy up"):
        call = {"call_id": call_id, "name": "run_task", "arguments": {"text": text}}
        await self.server.send({"event_type": "function_call", **call})
        return await self.h.runner.started()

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


async def test_a_slow_task_reports_on_its_card_only(monkeypatch):
    monkeypatch.setattr(duplex_session, "TOOL_WAIT_S", 0.05)
    async with Call() as call:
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
        call.h.consent.revoke_ptt_permit_sync(42)
        await call.h.session.handle_consent_reaction(42, False)
        assert job.abort == "consent_revoked"
        await wait_until(lambda: call.h.rt.state is S.STANDBY)
        await call.h.gateway.wait_settled()
        assert not call.outputs
        call.h.cards[0].delete.assert_awaited_once()
