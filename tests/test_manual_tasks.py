"""A question hands off tasks and gets an acknowledgement, never a spoken result."""

import asyncio
import json
import os
import random
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.ai_services.events import ReplyFinishedEvent
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_realtime.provider import OpenAIRealtimeProvider
from src.ai_services.local_tools import LOCAL_TOOLS
from src.bot.session.live_policy import LiveWindowState as S
from src.config.config import Config
from src.core.tasks import TaskResult
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_openai_realtime_server import RealtimeServer
from tests.support.call_only_provider import CallOnlyProvider, FunctionCall
from tests.support.fake_runner import TaskHarness
from tests.support.live_harness import MANUAL_CAPS, chunk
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
        settings = gemini_settings(base_url=self.base_url, tools=LOCAL_TOOLS)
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
async def test_three_tasks_share_one_question_and_the_answer_does_not_wait(peer):
    async with asked(peer, "one", "two", "three") as (h, server):
        await wait_until(lambda: len(server.outputs) == 3)
        assert all("posting card" in text for text in server.outputs)
        await wait_until(lambda: len(h.runner.jobs) == 3)
        assert [j.request.text for j in h.runner.jobs] == ["one", "two", "three"]
        assert [
            line.text
            for line in h.session.deps.memory.current.lines
            if line.role == "assistant"
        ] == [
            'Task 1 accepted: "one"',
            'Task 2 accepted: "two"',
            'Task 3 accepted: "three"',
        ]
        await server.speak_result()
        await wait_until(lambda: closed(h))
        assert (
            h.rt.status.last_close_reason == "answered" and h.board.running_count == 3
        )
        for job in h.runner.jobs:
            assert not job.abort
            job.finish()
        await h.board.wait_settled()
        assert len(server.outputs) == 3
        assert sum("Done" in c.content for c in h.cards) == len(h.runner.jobs)


@pytest.mark.asyncio
@both
async def test_each_refusal_gets_its_own_answer(peer):
    async with asked(peer, "/skill:move", "one", "one") as (h, server):
        await wait_until(lambda: len(server.outputs) == 3)
        assert (
            "slash command" in server.outputs[0] and "posting card" in server.outputs[1]
        )
        assert "still running" in server.outputs[2]
        (await h.runner.started()).finish()
        await server.speak_result()
        await wait_until(lambda: closed(h))
        assert len(h.runner.jobs) == 1


@pytest.mark.asyncio
@both
async def test_a_task_can_follow_somebody_elses_words(peer):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            h.consent.grant(43)
            h.session.deps.memory.current.record("user", "the notes", now=0)
            await press_and_ask(h, server, "tidy up")
            job = await h.runner.started()
            assert job.request.text == "tidy up"
            job.finish()
        finally:
            await h.close()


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
        await h.board.wait_settled()
        assert "Done" in h.cards[0].reply.await_args.args[0]
        assert all("Done" not in reply for reply in server.outputs)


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
        await h.board.wait_settled()
        assert not h.runner.jobs and not window.responses
    finally:
        provider.may_close.set()
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event", ["hangup", "leave", "withdraw", "voice", "gateway", "reader"]
)
async def test_an_accepted_task_outlives_the_call(event, monkeypatch):
    h = TaskHarness()
    try:
        h.consent.grant(42)
        window = await h.ask()
        window.request(FunctionCall("a", "run_task", {"text": "tidy up"}))
        job = await h.runner.started()
        if event == "hangup":
            h.rt.hangup()
        elif event == "leave":
            await h.session.handle_member_voice_update(
                h.member, h.member.voice, SimpleNamespace(channel=None)
            )
        elif event == "withdraw":
            await h.session.handle_consent_reaction(42, False)
        elif event == "voice":
            await h.session.handle_voice_connection_update(h.voice.id, None)
        elif event == "gateway":
            monkeypatch.setattr("src.bot.session.link_recovery.GATEWAY_GRACE_S", 0)
            h.session.links.gateway_lost()
            await wait_until(lambda: h.session.flags.control_link_down)
        else:
            h.session.live.on_capture_lost()
        await h.session.wait_quiescent()
        assert not job.abort and h.board.running_count == 1
        job.finish()
        await h.board.wait_settled()
        assert "Done" in h.cards[0].reply.await_args.args[0]
    finally:
        await h.close()


async def wake_speech(h, number):
    assert h.pump.feed(chunk(number))
    for speaking in (True, False):
        assert h.pump.vad(speaking, h.clock())
        await wait_until(lambda edge=speaking: h.rt.policy.owner_speaking is edge)
        h.clock.advance(0.7)


async def begin_answer(server, key):
    if isinstance(server, OpenAIPeer):
        await server.speech(key)
        await server.committed(key)
        await server.created(key)
        await server.user(key)
    else:
        await server.status("in_progress")
        await server.transcript(key, "user", "question " + key)


async def request_tool(server, key, name, **args):
    before = len(server.outputs)
    call = {"call_id": "call_" + key, "name": name}
    if isinstance(server, OpenAIPeer):
        call.update(type="function_call", arguments=json.dumps(args))
        await server.done(key, output=[call])
    else:
        await server.say(("function_call", call | {"arguments": args}))
        await server.status("requires_action")
    await wait_until(lambda: len(server.outputs) > before)
    return server.outputs[-1]


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("when", ["before", "after", "guard"])
async def test_wake_can_continue_only_a_task_already_asleep_at_onset(peer, when):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            assert h.board.submit("task", "Sea", fresh_speech=True)[0]
            job = await h.runner.started()
            await h.open(wake=True)
            if when != "after":
                job.finish()
                await h.board.wait_settled()
                h.clock.advance(4 if when == "before" else 1)
            await wake_speech(h, 1)
            if when == "after":
                job.finish()
                await h.board.wait_settled()
            h.clock.advance(4)
            await begin_answer(server, "next")
            reply = await request_tool(
                server, "next", "tell_task", number=1, text="Mountains"
            )
            if when == "before":
                assert "Follow-up 1" in reply
                assert (
                    await h.runner.started()
                ).request.workspace is job.request.workspace
            else:
                assert (
                    "three seconds" if when == "guard" else "ask the person"
                ) in reply
                assert len(h.runner.jobs) == 1
        finally:
            await h.close()


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("second", ["answer", "answered_elsewhere", "change"])
async def test_each_wake_utterance_has_its_own_questions(peer, second):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            if second == "change":
                assert h.board.submit("task", "Book dinner", fresh_speech=True)[0]
                job = await h.runner.started()
                answer = job.tool(question="How many?")
                await wait_until(lambda: h.board.targets()[1].question)
            await h.open(wake=True)
            await wake_speech(h, 1)
            await begin_answer(server, "first")
            if second == "change":
                reply = await request_tool(
                    server, "first", "tell_task", number=1, text="four"
                )
                assert "Answer queued" in reply and await answer == "four"
            else:
                reply = await request_tool(
                    server, "first", "run_task", text="Book dinner"
                )
                assert "posting card" in reply
            await server.speak_result()
            h.clock.advance(3)
            if second != "change":
                job = await h.runner.started()
                answer = job.tool(question="How many?")
                await wait_until(lambda: h.board.targets()[1].question)
            await wake_speech(h, 2)
            if second == "answered_elsewhere":
                assert h.board.tell(1, "two", by=h.member, source_id=2).accepted
                assert await answer == "two"
            await begin_answer(server, "second")
            text = "Outside" if second == "change" else "four"
            reply = await request_tool(
                server, "second", "tell_task", number=1, text=text
            )
            if second == "answered_elsewhere":
                assert "ask the person" in reply and not job.changes
            elif second == "change":
                assert "Change 1 queued" in reply
                await wait_until(lambda: job.changes)
            else:
                assert "Answer queued" in reply and await answer == text
        finally:
            await h.close()


@pytest.mark.asyncio
@both
async def test_wake_refuses_a_recently_closed_answer_even_after_another_onset(peer):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            assert h.board.submit("task", "Book dinner", fresh_speech=True)[0]
            job = await h.runner.started()
            answer = job.tool(question="How many?")
            await wait_until(lambda: h.board.targets()[1].question)
            await h.open(wake=True)
            await wake_speech(h, 1)
            await begin_answer(server, "first")
            await wait_until(
                lambda: h.session.deps.memory.current.lines[-1].text == "question first"
            )
            assert h.board.tell(1, "two", by=h.member, source_id=2).accepted
            assert await answer == "two"
            await wake_speech(h, 2)
            if isinstance(server, OpenAIPeer):
                await server.speech("second")
            else:
                # Gemini can announce the tool before delivering its arguments.
                await server.status("requires_action")
            reply = await request_tool(
                server, "first", "tell_task", number=1, text="four"
            )
            assert "ask the person" in reply and not job.changes
        finally:
            await h.close()


@pytest.mark.asyncio
@both
@pytest.mark.parametrize("precursor", ["noise", "aside", "interrupted"])
@pytest.mark.parametrize("competes", [False, True])
async def test_latest_wake_onset_wins_even_without_a_previous_answer(
    peer, precursor, competes
):
    async with peer() as server:
        h = TaskHarness(provider=server.provider())
        try:
            assert h.board.submit("job", "Book dinner", fresh_speech=True)[0]
            job = await h.runner.started()
            await h.open(wake=True)
            if precursor == "noise":
                assert h.pump.vad(True, h.clock())
                assert h.pump.vad(False, h.clock.advance(0.12))
            else:
                await wake_speech(h, 1)
            if precursor == "interrupted":
                await begin_answer(server, "first")
            h.clock.advance(4)
            answer = job.tool(question="How many?")
            await wait_until(lambda: h.board.targets()[1].question)
            await wake_speech(h, 2)
            if precursor == "interrupted":
                if isinstance(server, OpenAIPeer):
                    await server.done("first", status="cancelled")
                else:
                    await server.say(("output.interrupted", {}))
                    await server.status("idle")
            if competes:
                assert h.board.tell(1, "two", by=h.member, source_id=2).accepted
                assert await answer == "two"
                h.clock.advance(
                    4
                )  # The question closed after this onset, not recently.
            await begin_answer(server, "second")
            reply = await request_tool(
                server, "second", "tell_task", number=1, text="four"
            )
            if competes:
                assert "ask the person" in reply and not job.changes
            else:
                assert "Answer queued" in reply and await answer == "four"
        finally:
            await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before", "after"])
async def test_press_targets_the_task_at_press_not_at_release(when):
    h = TaskHarness()
    try:
        assert h.board.submit("first", "Sea", fresh_speech=True)[0]
        job = await h.runner.started()
        if when == "after":
            window = await h.open()
        job.finish()
        await h.board.wait_settled()
        h.clock.advance(4)
        if when == "before":
            window = await h.open()
        assert h.pump.feed(chunk(1))
        assert h.rt.on_ptt_released(42)
        h.pump.end(speech=True)
        await wait_until(lambda: window.ended_after is not None)
        window.request(
            FunctionCall("later", "tell_task", {"number": 1, "text": "Mountains"})
        )
        await wait_until(lambda: window.responses)
        reply = window.responses[0][0].output
        if when == "before":
            assert "Follow-up 1" in reply
            assert (await h.runner.started()).request.workspace is job.request.workspace
        else:
            assert "task changed" in reply and len(h.runner.jobs) == 1
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("wake", [False, True])
async def test_manual_answer_stays_bound_to_the_question_at_capture(wake):
    h = TaskHarness()
    try:
        assert h.board.submit("task", "Pick a color", fresh_speech=True)[0]
        job = await h.runner.started()
        pending = job.tool(question="Which color?")
        await wait_until(lambda: len(h.cards) == 2)
        window = await h.open(wake=wake)
        assert h.pump.feed(chunk(1))
        if wake:
            h.pump.vad(True, h.clock())
        assert h.board.tell(1, "red", by=h.member, source_id=1).accepted
        assert await pending == "red"
        if wake:
            h.clock.advance(1)
        else:
            assert h.rt.on_ptt_released(42)
            h.pump.end(speech=True)
            await wait_until(lambda: window.ended_after is not None)
        window.request(FunctionCall("late", "tell_task", {"number": 1, "text": "blue"}))
        await wait_until(lambda: window.responses)
        assert "ask the person" in window.responses[0][0].output
        assert not job.changes and not any("blue" in card.content for card in h.cards)
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_no_work_before_release_or_after_withdrawal_even_after_regrant():
    h = TaskHarness()
    try:
        window = await h.open()
        window.request(FunctionCall("early", "run_task", {"text": "too early"}))
        await wait_until(lambda: window.responses)
        assert "speech" in window.responses[0][0].output
        h.consent.revoke_sync(42)
        h.consent.issue_ptt_permit(42)
        window.request(FunctionCall("late", "run_task", {"text": "too late"}))
        assert not h.board.jobs() and not h.runner.jobs
    finally:
        await h.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [False, True])
async def test_a_late_result_goes_to_the_card_and_only_the_original_conversation(
    clear, monkeypatch
):
    h = TaskHarness()
    try:
        monkeypatch.setattr(Config, "OPENAI_API_KEY", "private-value")
        talk = h.session.conversation_memory.current
        talk.record("user", "notes", now=h.clock())
        h.consent.grant(43)
        window = await h.ask()
        window.request(FunctionCall("a", "run_task", {"text": "count changes"}))
        job = await h.runner.started()
        await h.session.wait_quiescent()
        if clear:
            await h.session.live.clear_history(SimpleNamespace(send=AsyncMock()))
        else:
            h.rt.hangup()
        await h.session.wait_quiescent()
        job.result = TaskResult(job.job_id, "Two changes. private-value\n\nFull list.")
        job.finish()
        await h.board.wait_settled()
        card = h.cards[0].reply.await_args.args[0]
        assert "Full list." in card and "private-value" not in card
        assert len(window.responses) == len(h.provider.calls) == 1
        assert "Two changes" not in repr(window.responses)
        h.clock.advance(3600)  # After a long job, even a late follow-up should work.
        await h.open(43, wake=True)
        replay = [line.text for line in h.provider.calls[-1]["history"]]
        if clear:
            assert talk.forgotten and not talk and not replay
        else:
            assert replay == [
                "notes",
                'Task 1 accepted: "count changes"',
                'Result of task 1 ("count changes"): Two changes. [redacted]',
            ]
    finally:
        await h.close()


async def _seed(seed):
    rng = random.Random(seed)
    provider = CallOnlyProvider(None)
    provider.capabilities = MANUAL_CAPS
    h = TaskHarness(provider=provider)
    provider.consent = h.consent
    cancelled = set()
    silenced = {}  # Windows whose owner withdrew -> outputs until then.

    def said(window):
        return [response.output for batch in window.responses for response in batch]

    def check(step):
        assert not provider.violations, (seed, step, provider.violations)
        for window in provider.sessions:
            if window in silenced:
                assert len(window.responses) == silenced[window], (seed, step)
            assert all(not text.startswith("task ") for text in said(window))
        assert len(h.board.jobs()) <= Config.PI_MAX_JOBS_PER_GUILD
        assert all(not j.abort or j.request.text in cancelled for j in h.runner.jobs)

    async def withdraw(uid):
        for window in provider.sessions:
            if (
                window.owner.user_id == uid
                and window.owner.consent_source == "wake_word"
            ):
                silenced.setdefault(window, len(window.responses))
        await h.session.handle_consent_reaction(uid, False)

    try:
        if seed % 60 == 0:  # Start some histories with a verified, live follow-up.
            assert h.board.submit("first", "Sea", fresh_speech=True)[0]
            first = await h.runner.started()
            first.finish()
            await h.board.wait_settled()
            h.clock.advance(4)
            window = await h.ask(rng.choice([42, 43]))
            window.request(
                FunctionCall("second", "tell_task", {"number": 1, "text": "Mountains"})
            )
            second = await h.runner.started()
            assert second is not first and first.closed
            assert second.request.workspace is first.request.workspace
            assert h.board.jobs()[0].label == "Task 1 · Follow-up 1"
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
                    if h.board.sleeping() and rng.choice([True, False]):
                        number = rng.choice(h.board.sleeping())
                        window.request(
                            FunctionCall(
                                text, "tell_task", {"number": number, "text": text}
                            )
                        )
                    else:
                        window.request(FunctionCall(text, "run_task", {"text": text}))
                case 5 | 6 if running:
                    job = rng.choice(running)
                    text = job.request.text
                    job.result = TaskResult(job.job_id, text)
                    job.finish()
                case 7 if window and window.ended_after is not None:
                    if not window.batches:
                        window.emit(ReplyFinishedEvent(window.window_epoch, 1))
                case 8:
                    h.clock.advance(rng.choice([1, 9, 31, 121]))
                    h.rt.tick()
                case 9:
                    if jobs := h.board.jobs():
                        chosen = rng.choice(jobs)
                        if h.board.cancel(chosen.number, h.member) and chosen.card:
                            card = next(c for c in h.cards if c.jump_url == chosen.card)
                            cancelled.add(card.content.split("\n```\n")[1])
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
        await h.board.wait_settled()
        await h.session.wait_quiescent()
        check("end")
        assert not h.board.jobs()
        for window in provider.sessions:
            assert window.gated or not window.batches, seed
    finally:
        await h.close()


@pytest.mark.asyncio
async def test_random_interleavings_never_speak_results_or_drop_an_accepted_job():
    start = int(os.getenv("VCAI_FUZZ_START", "0"))
    for seed in range(start, start + int(os.getenv("VCAI_FUZZ_SEEDS", "60"))):
        await _seed(seed)
