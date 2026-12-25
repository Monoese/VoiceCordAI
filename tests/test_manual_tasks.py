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
from src.ai_services.providers.openai_realtime.provider import OpenAIRealtimeProvider
from src.bot.session.live_policy import LiveWindowPolicy
from src.bot.session.live_policy import LiveWindowState as S
from src.config.config import Config
from src.core.tasks import TaskResult
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.call_only_provider import CallOnlyProvider, FunctionCall
from tests.support.fake_runner import TaskHarness
from tests.support.live_harness import MANUAL_CAPS, FakeOutput, chunk, owner
from tests.support.providers import openai_realtime_settings
from tests.support.realtime_windows import COMMIT, CREATE
from tests.support.sessions import wait_until

ITEM = "conversation.item.create"


@asynccontextmanager
async def asked(*tasks):
    """The real `openai` adapter on a loopback server, asked for `tasks`."""
    async with RealtimeServer() as server:
        settings = openai_realtime_settings(
            websocket_base_url=server.url, delegation_mode="local"
        )
        h = TaskHarness(provider=OpenAIRealtimeProvider(FakeOutput(), settings))
        try:
            await h.open()
            assert h.pump.feed(chunk(1))
            assert h.rt.on_ptt_released(42)
            h.pump.end(speech=True)
            await wait_until(lambda: COMMIT in server.types)
            await server.committed()
            await wait_until(lambda: CREATE in server.types)
            await server.created()
            await server.user()
            await server.calls("1", *tasks)
            yield h, server
        finally:
            await h.close()


def outputs(server):
    return [
        frame["item"]["output"]
        for frame in server.frames
        if frame["type"] == ITEM and frame["item"]["type"] == "function_call_output"
    ]


async def speak_result(server, key="2"):
    """The server answers the output it was just sent."""
    await wait_until(lambda: server.types[-1] == CREATE)
    await server.created(key, metadata=server.frames[-1]["response"]["metadata"])
    await server.assistant(key, text="All done.")
    await server.done(key)


def closed(h):
    h.rt.tick()
    return h.rt.state is S.STANDBY


@pytest.mark.asyncio
async def test_the_window_waits_for_the_task_and_speaks_its_result():
    async with asked("tidy up") as (h, server):
        job = await h.runner.started()
        assert job.request.text == "tidy up" and not job.request.context
        h.clock.advance(60)  # Longer than an answer or a silence may take.
        h.rt.tick()
        assert h.rt.state is S.ACTIVE and not outputs(server)
        job.finish()
        await wait_until(lambda: outputs(server) == ["Done"])
        h.clock.advance(20)  # The model gets its time from now on.
        h.rt.tick()
        assert h.rt.state is S.ACTIVE
        await speak_result(server)
        await wait_until(lambda: closed(h))
        assert h.rt.status.last_close_reason == "answered"
        h.cards[0].edit.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_refused_task_is_said_in_the_same_window():
    async with asked("one", "two") as (h, server):
        await wait_until(lambda: len(outputs(server)) == 2)
        await speak_result(server)
        await wait_until(lambda: closed(h))
        assert not h.runner.jobs and not h.cards
        assert h.rt.status.last_close_reason == "answered"


@pytest.mark.asyncio
async def test_cancelling_the_task_ends_the_window():
    async with asked("tidy up") as (h, server):
        job = await h.runner.started()
        assert h.session.live.cancel_task(42)
        await wait_until(lambda: closed(h))
        assert job.abort == "user_cancel" and not outputs(server)
        assert h.rt.status.last_close_reason == "answered"


@pytest.mark.asyncio
async def test_a_task_longer_than_the_hold_reports_on_its_card():
    async with asked("tidy up") as (h, server):
        job = await h.runner.started()
        h.clock.advance(Config.LIVE_DELEGATION_MAX_WAIT_S)
        await wait_until(lambda: closed(h))
        assert h.rt.status.last_close_reason == "answered" and not job.abort
        job.finish()
        await h.gateway.wait_settled()
        h.cards[0].edit.assert_awaited_once()
        assert not outputs(server)


@pytest.mark.asyncio
async def test_a_new_press_leaves_the_task_running():
    async with asked("tidy up") as (h, server):
        job = await h.runner.started()
        h.rt.on_ptt_removed(42)
        h.consent.revoke_ptt_permit_sync(42)
        first = h.provider
        h.consent.issue_ptt_permit(42)
        assert h.rt.on_ptt_added(42) == "handoff" and h.provider is first
        await wait_until(lambda: h.rt.state is S.ACTIVE)
        assert not job.abort
        job.finish()
        await h.gateway.wait_settled()
        h.cards[0].edit.assert_awaited_once()
        assert not outputs(server)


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
@pytest.mark.parametrize("stop", ["ear", "leave"])
async def test_a_withdrawal_during_the_wait_says_nothing(stop):
    async with asked("tidy up") as (h, server):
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
        assert not outputs(server)
        h.cards[0].delete.assert_awaited_once()


def manual_policy(*, background=True):
    """A released press that waits for one delegation since second 0."""
    policy = LiveWindowPolicy(manual_ptt=True)
    policy.request_open(owner(source="ptt"), 0)
    policy.on_open_succeeded(1, 0)
    policy.release_manual(owner().user_id)
    policy.answer_requested(0)
    policy.on_event(
        DelegationStartedEvent(1, 1, "d", None, "tool", None, background), 0
    )
    return policy


def test_someone_else_may_speak_while_a_press_only_waits_for_a_task():
    policy = manual_policy()
    assert not policy.can_handoff(7.9) and policy.can_handoff(8)
    policy.observe_output("playing", False, 9)
    assert not policy.can_handoff(9)
    policy.observe_output("idle", False, 10)
    assert not policy.can_handoff(17.9) and policy.can_handoff(18)
    policy.on_event(DelegationFinishedEvent(1, 1, "d", None, "completed"), 20)
    assert not policy.can_handoff(40)  # The result is about to be spoken.
    assert not manual_policy(background=False).can_handoff(60)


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
            match rng.randrange(12):
                case 0 | 1:
                    h.rt.on_ptt_removed(uid)
                    h.consent.revoke_ptt_permit_sync(uid)
                    h.consent.issue_ptt_permit(uid)
                    h.rt.on_ptt_added(uid)
                case 2 if window and window.ended_after is None:
                    h.pump.feed(chunk(step))
                    h.rt.on_ptt_released(window.owner.user_id)
                    h.pump.end(speech=True)
                case 3 | 4 if window and window.ended_after is not None:
                    text = f"task {seed} {step}"
                    asked_by[text] = window
                    window.request(FunctionCall(text, "run_task", {"text": text}))
                case 5 | 6 if running:
                    job = rng.choice(running)
                    text = job.request.text
                    job.result = TaskResult(job.job_id, "completed", text, text, 0)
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
