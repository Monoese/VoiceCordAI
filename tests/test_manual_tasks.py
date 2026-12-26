"""A press whose answer is a background task: the window waits, then it speaks."""

import asyncio
import os
import random
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from src.ai_services.events import (
    DelegationFinishedEvent,
    DelegationStartedEvent,
    ReplyFinishedEvent,
)
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_realtime.provider import OpenAIRealtimeProvider
from src.ai_services.local_tools import RUN_LOCAL_TASK
from src.bot.session.live_policy import LiveWindowPolicy
from src.bot.session.live_policy import LiveWindowState as S
from src.config.config import Config
from src.core.tasks import TaskResult
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.call_only_provider import CallOnlyProvider, FunctionCall
from tests.support.fake_runner import TaskHarness
from tests.support.live_harness import MANUAL_CAPS, chunk, owner
from tests.support.providers import gemini_settings, openai_realtime_settings
from tests.support.realtime_windows import COMMIT, CREATE
from tests.support.sessions import wait_until

ITEM = "conversation.item.create"


class OpenAIPeer(RealtimeServer):
    def provider(self):
        settings = openai_realtime_settings(
            websocket_base_url=self.url, delegation_mode="local"
        )
        return OpenAIRealtimeProvider(settings)

    async def call(self, *tasks):
        """Hear the question, then ask for `tasks`."""
        await wait_until(lambda: COMMIT in self.types)
        await self.committed()
        await wait_until(lambda: CREATE in self.types)
        await self.created()
        await self.user()
        await self.calls("1", *tasks)

    @property
    def outputs(self):
        return [
            frame["item"]["output"]
            for frame in self.frames
            if frame["type"] == ITEM and frame["item"]["type"] == "function_call_output"
        ]

    async def speak_result(self):
        """Answer the output that was just sent."""
        await wait_until(lambda: self.types[-1] == CREATE)
        metadata = self.frames[-1]["response"]["metadata"]
        await self.created("2", metadata=metadata)
        await self.assistant("2", text="All done.")
        await self.done("2")


class GeminiPeer(FakeGeminiLiveServer):
    def provider(self):
        settings = gemini_settings(base_url=self.base_url, tools=(RUN_LOCAL_TASK,))
        return GeminiLiveProvider(settings)

    async def say(self, *events):
        for kind, fields in events:
            await self.send({"event_type": kind, **fields})

    async def status(self, value):
        fields = {"interaction_id": "int_1", "status": value}
        await self.say(("interaction.status_update", fields))

    async def transcript(self, key, source, text):
        kind, tid = "output.transcript.", {"transcript_id": key}
        await self.say(
            (kind + "start", tid | {"source": source}),
            (kind + "delta", tid | {"text": text, "transcription_type": "final"}),
            (kind + "stop", tid),
        )

    async def call(self, *tasks):
        await self.wait_for("input.audio.activity_end")
        await self.status("in_progress")
        await self.transcript("u1", "user", "question")
        for index, text in enumerate(tasks):
            fields = {"call_id": f"c{index}", "name": "run_task"}
            await self.say(("function_call", fields | {"arguments": {"text": text}}))
        await self.status("requires_action")

    @property
    def outputs(self):
        return [frame["result"] for frame in self.of_type("function_result")]

    async def speak_result(self):
        await self.status("in_progress")
        await self.transcript("a1", "assistant", "All done.")
        await self.status("idle")


async def press_and_ask(h, server, *tasks):
    await h.open()
    assert h.pump.feed(chunk(1))
    assert h.rt.on_ptt_released(42)
    h.pump.end(speech=True)
    await server.call(*tasks)


@asynccontextmanager
async def asked(peer, *tasks):
    """A real adapter on a loopback server, asked for `tasks` by one press."""
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            await press_and_ask(h, server, *tasks)
            yield h, server
        finally:
            await h.close()


both = pytest.mark.parametrize("peer", [OpenAIPeer, GeminiPeer])


def closed(h):
    h.rt.tick()
    return h.rt.state is S.STANDBY


@pytest.mark.asyncio
@both
async def test_the_window_waits_for_the_task_and_speaks_its_result(peer):
    async with asked(peer, "tidy up") as (h, server):
        job = await h.runner.started()
        assert job.request.text == "tidy up" and not job.request.context
        h.clock.advance(60)  # Longer than an answer or a silence may take.
        h.rt.tick()
        assert h.rt.state is S.ACTIVE and not server.outputs
        job.finish()
        await wait_until(lambda: server.outputs == ["Done"])
        h.clock.advance(20)  # The model gets its time from now on.
        h.rt.tick()
        assert h.rt.state is S.ACTIVE
        await server.speak_result()
        await wait_until(lambda: closed(h))
        assert h.rt.status.last_close_reason == "answered"
        h.cards[0].edit.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_refused_task_is_said_in_the_same_window():
    async with asked(OpenAIPeer, "one", "two") as (h, server):
        await wait_until(lambda: len(server.outputs) == 2)
        await server.speak_result()
        await wait_until(lambda: closed(h))
        assert not h.runner.jobs and not h.cards
        assert h.rt.status.last_close_reason == "answered"


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("known", ["others", "own", "withdrawn"])
async def test_a_task_comes_from_the_words_of_one_person_only(peer, known):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            said = h.session.deps.memory.current
            speaker = 42 if known == "own" else 43
            if known != "withdrawn":  # Otherwise the model is not told.
                h.consent.grant(speaker)
            said.record("user", "delete the old photos", speakers=(speaker,), now=0)
            said.record("assistant", "Which ones?", now=0)
            await press_and_ask(h, server, "tidy up")
            if known in ("own", "withdrawn"):
                assert (await h.runner.started()).request.text == "tidy up"
                return
            await wait_until(lambda: server.outputs)
            assert "/clear" in server.outputs[0]
            await server.speak_result()
            await wait_until(lambda: closed(h))
            assert not h.runner.jobs and not h.cards
        finally:
            await h.close()


@pytest.mark.asyncio
@both
async def test_cancelling_the_task_ends_the_window(peer):
    async with asked(peer, "tidy up") as (h, server):
        job = await h.runner.started()
        assert h.session.live.cancel_task(42)
        await wait_until(lambda: closed(h))
        assert job.abort == "user_cancel" and not server.outputs
        assert h.rt.status.last_close_reason == "answered"


@pytest.mark.asyncio
@both
async def test_a_task_longer_than_the_hold_reports_on_its_card(peer):
    async with asked(peer, "tidy up") as (h, server):
        job = await h.runner.started()
        h.clock.advance(Config.LIVE_DELEGATION_MAX_WAIT_S)
        await wait_until(lambda: closed(h))
        assert h.rt.status.last_close_reason == "answered" and not job.abort
        job.finish()
        await h.gateway.wait_settled()
        h.cards[0].edit.assert_awaited_once()
        assert not server.outputs


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("trigger", ["again", "press", "wake"])
async def test_a_new_speaker_leaves_the_task_running(peer, trigger):
    async with asked(peer, "tidy up") as (h, server):
        job = await h.runner.started()
        if trigger == "wake":
            grant = h.consent.grant(43)
            assert h.rt.on_wake_word_detected(43, grant.token) == "handoff"
        else:
            uid = 42 if trigger == "again" else 43
            if uid == 42:
                h.consent.revoke_ptt_permit_sync(uid)
            h.consent.issue_ptt_permit(uid)
            assert h.rt.on_ptt_added(uid) == "handoff"
        await wait_until(lambda: h.rt.state is S.ACTIVE)
        assert not job.abort
        job.finish()
        await h.gateway.wait_settled()
        h.cards[0].edit.assert_awaited_once()
        assert not server.outputs


@pytest.mark.asyncio
async def test_a_tool_request_from_the_closing_connection_cannot_start_a_task():
    provider = CallOnlyProvider(None)
    h = TaskHarness(provider=provider)
    provider.consent = h.consent
    try:
        window = await h.open()
        assert h.rt.on_ptt_released(42)
        provider.may_close.clear()
        h.consent.issue_ptt_permit(43)
        assert h.rt.on_ptt_added(43) == "handoff"
        window.request(FunctionCall("late", "run_task", {"text": "tidy up"}))
        await h.gateway.wait_settled()
        assert not h.runner.jobs and not window.responses
    finally:
        provider.may_close.set()
        await h.close()


@pytest.mark.asyncio
async def test_one_press_never_runs_a_task_twice():
    provider = CallOnlyProvider(None)
    provider.capabilities = MANUAL_CAPS
    h = TaskHarness(provider=provider)
    provider.consent = h.consent
    try:
        window = await h.open()
        for call in ("a", "b"):  # The same task again, after its result.
            window.request(FunctionCall(call, "run_task", {"text": "tidy up"}))
            if call == "a":
                (await h.runner.started()).finish()
            await h.gateway.wait_settled()
        (first,), (second,) = window.responses
        assert first.output == "Done" and "no new task" in second.output
        assert len(h.runner.jobs) == 1
    finally:
        await h.close()


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("stop", ["ear", "leave"])
async def test_a_withdrawal_during_the_wait_says_nothing(peer, stop):
    async with asked(peer, "tidy up") as (h, server):
        job = await h.runner.started()
        if stop == "ear":
            await h.session.handle_consent_reaction(42, False)
        else:
            await h.session.handle_member_voice_update(
                h.member, h.member.voice, SimpleNamespace(channel=None)
            )
        assert job.abort
        job.finish()
        await h.gateway.wait_settled()
        assert not server.outputs
        h.cards[0].delete.assert_awaited_once()


def manual_policy(*, background=True):
    """A released press that waits for one delegation since second 0."""
    policy = LiveWindowPolicy()
    policy.request_open(owner(source="ptt"), 0)
    policy.on_open_succeeded(1, 0)
    policy.release_manual(owner().user_id, 0)
    policy.answer_requested(0)
    policy.on_event(
        DelegationStartedEvent(1, 1, "d", None, "tool", None, background), 0
    )
    return policy


@pytest.mark.parametrize("background", [True, False])
def test_the_question_can_be_replaced_even_during_a_task(background):
    policy = manual_policy(background=background)
    policy.observe_output("playing", False, 0)
    assert policy.request_open(owner(2, token=22), 0).admission == "handoff"


def test_a_result_gives_the_model_new_time_to_answer():
    policy = manual_policy()
    assert not policy.tick(100)
    policy.on_event(DelegationFinishedEvent(1, 1, "d", None, "completed"), 100)
    assert not policy.tick(129.9)
    (close,) = policy.tick(130)
    assert close.reason == "no_answer"
    policy = manual_policy()
    policy.on_event(DelegationFinishedEvent(1, 1, "d", None, "completed"), 100)
    policy.on_event(ReplyFinishedEvent(1, 1), 101)
    assert policy.tick(101)[0].reason == "answered"


def test_only_a_background_expiry_counts_as_the_answer():
    expired, close = manual_policy().tick(120)
    assert expired.background and close.reason == "answered"
    expired, close = manual_policy(background=False).tick(120)
    assert not expired.background and close.reason == "no_answer"


async def _seed(seed):
    rng = random.Random(seed)
    provider = CallOnlyProvider(None)
    provider.capabilities = MANUAL_CAPS
    h = TaskHarness(provider=provider)
    provider.consent = h.consent
    asked_by = {}  # Task text -> the window that asked for it.
    silenced = {}  # Windows whose owner withdrew -> outputs until then.

    def said(window):
        return [response.output for batch in window.responses for response in batch]

    def check(step):
        assert not provider.violations, (seed, step, provider.violations)
        for window in provider.sessions:
            assert not window.invalid_calls
            if window in silenced:
                assert len(window.responses) == silenced[window], (seed, step)
            for text in said(window):
                assert asked_by.get(text, window) is window, (seed, step, text)
        for job in h.runner.jobs:
            if job.abort:
                assert all(job.request.text not in said(w) for w in provider.sessions)

    async def withdraw(uid):
        for window in provider.sessions:
            if window.owner.user_id == uid:
                silenced.setdefault(window, len(window.responses))
        await h.session.handle_consent_reaction(uid, False)

    try:
        for step in range(50):
            window = h.rt.session if h.rt.state is S.ACTIVE else None
            uid = rng.choice([42, 42, 43])
            running = [job for job in h.runner.jobs if not job.closed]
            match rng.randrange(14):
                case 12:
                    grant = h.consent.grant(uid)
                    h.rt.on_wake_word_detected(uid, grant.token)
                case 13:
                    h.pump.vad(rng.choice([True, False]), h.clock())
                case 0 | 1:
                    h.rt.on_ptt_removed(uid)
                    h.consent.revoke_ptt_permit_sync(uid)
                    h.consent.issue_ptt_permit(uid)
                    h.rt.on_ptt_added(uid)
                case 2 if h.pump.identity and h.pump.identity.consent_source == "ptt":
                    h.pump.feed(chunk(step))
                    h.rt.on_ptt_released(h.pump.identity.user_id)
                    h.pump.end(speech=True)
                case 3 | 4 if window and window.ended_after is not None:
                    text = f"task {seed} {step}"
                    asked_by[text] = window
                    window.request(FunctionCall(text, "run_task", {"text": text}))
                case 5 | 6 if running:
                    job = rng.choice(running)
                    text = job.request.text
                    job.result = TaskResult(job.job_id, "completed", text, text)
                    job.finish()
                case 7 if window and window.ended_after is not None:
                    if not window.batches:
                        window.emit(ReplyFinishedEvent(window.window_epoch, 1))
                case 8:
                    h.clock.advance(rng.choice([1, 9, 31, 121]))
                    h.rt.tick()
                case 9:
                    h.session.live.cancel_task(uid)
                case 10 if rng.random() < 0.4:
                    await withdraw(uid)
                case 11:
                    if provider.may_close.is_set():
                        provider.may_close.clear()
                    else:
                        provider.may_close.set()
            for _ in range(rng.choice([0, 1, 3, 20])):
                await asyncio.sleep(0)
            check(step)
        provider.may_close.set()
        h.runner.configure = lambda job: job.finish()  # Admitted, not yet started.
        for job in h.runner.jobs:
            job.finish()
        await h.gateway.wait_settled()
        check("end")
        assert not h.gateway.jobs
        for window in provider.sessions:  # The gateway settles every call.
            assert window.gated or not window.batches, seed
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_random_interleavings_speak_results_only_where_they_were_asked_for():
    start = int(os.getenv("VCAI_FUZZ_START", "0"))
    for seed in range(start, start + int(os.getenv("VCAI_FUZZ_SEEDS", "60"))):
        await _seed(seed)
