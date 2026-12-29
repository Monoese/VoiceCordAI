"""Calls with the real provider adapters on loopback servers."""

import asyncio
import base64
import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import discord
import numpy as np
import pytest
from google.genai.interactions import APIWebSocketError, InteractionWebSocketConnection
from openai.resources.live.live import AsyncLiveSessionThinkingResource

from src.ai_services.providers.openai_live.config import WHEN_TO_SAY
from src.ai_services.registry import PROVIDERS
from src.audio.contracts import CallChunk
from src.bot.session import show_text
from src.bot.session.live_call import CallFailed
from src.bot.session.call_settings import LiveWindowState as S
from src.bot.session.show_text import TextChannel
from tests.support.sessions import attached_board
from tests.support.settings import Scenario
from tests.support.fake_runner import FakeRunner
from tests.support.live_harness import FakeClock
from tests.support.sessions import make_session, wait_until
from tests.support.shared_call import ALICE, BOB, CallHarness
from tests.support.stack import GeminiLive, OpenAILive, stack

pytestmark = pytest.mark.asyncio
BOTH = pytest.mark.parametrize("model", [OpenAILive, GeminiLive])


@asynccontextmanager
async def wire(model, *, provider_close_s=2.0, start_s=5.0, board=None, **settings):
    async with model.Server() as server:
        config = replace(
            model(server).settings(),
            close_timeout_s=provider_close_s,
            start_timeout_s=start_s,
        )
        if "preroll_max_ms" in settings:
            config = replace(config, preroll_max_ms=settings["preroll_max_ms"])
        if board:
            config = replace(config, delegation_mode="local", enable_web_search=False)
        provider = PROVIDERS[model.name].factory(service_config=config)
        h = CallHarness(provider=provider, board=board, **settings)
        try:
            yield h, server
        finally:
            for name in (
                "allow_closed",
                "allow_completed",
                "allow_started",
                "allow_create",
            ):
                if (barrier := getattr(server, name, None)) is not None:
                    barrier.set()
            await h.close()
            await provider.aclose()


def sounds(server) -> list[bool]:
    """For every piece of audio the vendor got: was there any sound in it?"""
    kinds = "session.input_audio.append", "input.audio.append"
    pieces = [
        f.get("audio") or f.get("data")
        for f in server.frames
        if (f.get("type") or f.get("event_type")) in kinds
    ]
    return [bool(np.frombuffer(base64.b64decode(p), "<i2").any()) for p in pieces]


@BOTH
async def test_after_clearing_the_new_connection_hears_nothing_old(model):
    async with wire(model) as (h, server):
        assert await h.join(ALICE) == "joined"
        h.speak(ALICE, frames=16)
        await wait_until(lambda: any(sounds(server)))
        h.speak(ALICE, frames=16)
        h.call.forget()
        server.frames.clear()
        await wait_until(lambda: h.call.state is S.ACTIVE)
        h.speak(frames=40)
        await wait_until(lambda: len(sounds(server)) >= 20)
        assert not any(sounds(server))
        h.speak(ALICE, frames=16)
        await wait_until(lambda: any(sounds(server)))
        assert len(server.connections) == 2


@BOTH
async def test_a_long_sentence_during_the_connecting_arrives_as_a_whole(model):
    async with wire(model) as (h, server):
        gate = getattr(server, "allow_started", None) or server.allow_connected
        gate.clear()
        joining = h.join(ALICE)
        await wait_until(lambda: server.connections)
        for _ in range(80):
            h.speak(ALICE, frames=2)
            await h.settle()
        gate.set()
        assert await joining == "joined"
        await wait_until(lambda: len(sounds(server)) >= 78)


async def test_openai_that_asks_for_a_tool_at_once_gets_an_answer():
    async with wire(OpenAILive) as (h, server):
        server.allow_started.clear()
        joining = h.join(ALICE)
        await server.wait_frames(1)
        session = {"id": "sess_1", "status": "active", "model": "gpt-live-1.1"}
        await server.send(
            {"type": "session.started", "event_id": "start", "session": session}
        )
        await server.parallel_cards(2)
        assert await joining == "joined"
        await wait_until(
            lambda: any(f["type"] == "response.create" for f in server.frames)
        )


async def test_text_and_a_job_in_one_batch_start_together(monkeypatch):
    sending, release = asyncio.Event(), asyncio.Event()

    async def post(content, **kwargs):
        if "view" not in kwargs:
            sending.set()
            await release.wait()
        return SimpleNamespace(
            id=1,
            content=content,
            edit=AsyncMock(),
            created_at=discord.utils.utcnow(),
            edited_at=None,
        )

    board, runner, deps = await local_tasks(monkeypatch, send=post)
    try:
        async with wire(
            OpenAILive,
            board=board,
            text_channel=TextChannel(deps),
            deps=deps,
        ) as (h, server):
            await h.join(ALICE)
            await h.join(BOB, "word")
            await h.talk(ALICE)
            await wait_until(lambda: any(sounds(server)))
            await server.mixed_tools(
                [
                    ("show_text", {"title": "Steps", "text": "Try these"}),
                    ("run_task", {"text": "Count files"}),
                ]
            )
            await asyncio.wait_for(sending.wait(), 1)
            job = await runner.started()
            assert not OpenAILive(server).outputs
            assert h.call.stop_user(BOB)  # The silent listener leaves, not the speaker.
            release.set()
            await wait_until(
                lambda: any(f["type"] == "response.create" for f in server.frames)
            )
            first, second = OpenAILive(server).outputs
            assert first == "Shown in the text channel." and "posting card" in second
            assert sum(f["type"] == "response.create" for f in server.frames) == 1
            job.finish()
    finally:
        await board.aclose()


async def test_displays_do_not_need_speech_but_share_a_limit_across_calls(monkeypatch):
    now = 100.0
    monkeypatch.setattr(show_text, "time", SimpleNamespace(monotonic=lambda: now))
    async with stack(OpenAILive, "join", monkeypatch, TASK_CARD_CHANNEL=1234) as bot:
        await bot.open()
        bot.text.send = AsyncMock()
        body = "1. **First**\npassword:hunter2\n" + "🐙" * 2000 + "\nBearer secretvalue"
        data = {"title": "News sk-topsecret", "text": body}
        await bot.model.server.parallel_tools("show_text", [data] * 4)
        await wait_until(lambda: len(bot.model.outputs) == 4)
        assert bot.model.outputs == ["Shown in the text channel."] * 3 + [
            "Could not be shown."
        ]
        assert bot.text.send.await_count == 3
        sent = bot.text.send.await_args
        preview = sent.args[0]
        assert len(preview.encode("utf-16-le")) <= 4000
        assert preview.startswith(
            "**Voice AI · News [redacted]**\n1. **First**\n[redacted]"
        )
        file = sent.kwargs["file"]
        assert file.fp.getvalue().decode() == body.replace(
            "password:hunter2", "[redacted]"
        ).replace("Bearer secretvalue", "[redacted]")
        lines = bot.session.conversation_memory.current.lines
        assert len(lines) == 3 and all(
            "[redacted]" in line.text and len(line.text) < 300 for line in lines
        )
        await bot.withdraw()
        await wait_until(lambda: bot.standby)
        await bot.open()
        assert "Shown in the text channel" in bot.model.told
        await bot.model.request_text(**data)
        await wait_until(lambda: len(bot.model.outputs) == 5)
        assert bot.model.outputs[-1] == "Could not be shown."
        assert bot.text.send.await_count == 3
        await bot.withdraw()
        await wait_until(lambda: bot.standby)
        now += 60
        await bot.open()
        await bot.model.request_text(**data)
        await wait_until(lambda: len(bot.model.outputs) == 6)
        assert bot.model.outputs[-1] == "Shown in the text channel."
        assert bot.text.send.await_count == 4


async def test_web_sources_are_inline_scrubbed_and_clickable_in_post_and_preview(
    monkeypatch,
):
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        bot.text.send = AsyncMock()
        good = "[Site](https://example.org/news?year=2026&month=5)"
        marker = "\ue200cite\ue202turn1\ue202turn2\ue201"
        bad = "[secret](https://example.org/?token=secret)"
        await bot.model.request_text(
            title="News\ue200cite\ue202turn3\ue201",
            text=f"First.{marker} {bad}{good}\n" + "🐙" * 1300,
        )
        await wait_until(lambda: bot.model.outputs)
        sent = bot.text.send.await_args
        assert sent.kwargs["suppress_embeds"]
        attached = sent.kwargs["file"].fp.getvalue().decode()
        (line,) = bot.session.conversation_memory.current.lines
        for text in (sent.args[0], attached, line.text):
            assert f"First. [redacted]{good}" in text
            assert "secret" not in text and "\ue200" not in text and "turn" not in text


async def test_display_drops_unsafe_destinations_and_never_displays_a_false_host(
    monkeypatch,
):
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        bot.text.send = AsyncMock()
        await bot.model.request_text(
            title="[fake.org](https://real.org)",
            text=(
                "[fake.org](http://real.org/page) [Topic](https://real.org/Foo_(bar)) "
                "[FTP](ftp://bad.org) [local](file:///private) [relative](//bad.org) "
                "[nested [label]](ftp://bad.org) [fake.org\\]](https://real.org) "
                "[masked](https://fake.org@bad.org) [slash](https://fake.org\\@bad.org) "
                "[spoof](https://fake.org\u202ebad.org)"
            ),
        )
        await wait_until(lambda: bot.model.outputs)
        sent = bot.text.send.await_args.args[0]
        assert "[real.org](https://real.org)" in sent
        assert "[real.org](http://real.org/page)" in sent
        assert "[Topic](https://real.org/Foo_%28bar%29)" in sent
        assert all(word not in sent for word in ("fake", "bad.org", "file:", "ftp:"))


async def test_no_partial_markdown_link_in_any_display_cut(monkeypatch):
    denied = discord.Forbidden(
        SimpleNamespace(status=403, reason="Forbidden"), "denied"
    )
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        bot.text.send = AsyncMock(side_effect=[denied, None])
        source = "[Site](https://example.org/article)"
        body = "🐙" * 95 + source
        body += "x" * (440 - 190 - len(source)) + source
        body += "x" * (1920 - 440 - len(source)) + source + "x" * 120
        await bot.model.request_text(title="Report", text=body)
        await wait_until(lambda: bot.model.outputs)
        first, retry = bot.text.send.await_args_list
        (line,) = bot.session.conversation_memory.current.lines
        for count, text in enumerate((line.text, first.args[0], retry.args[0])):
            assert text.count(source) == count
            assert "[Site" not in text.replace(source, "")


async def test_invalid_text_requests_do_not_post_or_use_up_the_limit(monkeypatch):
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        bot.text.send = AsyncMock()
        good = {"title": "Steps", "text": "First"}
        await bot.model.server.parallel_tools(
            "show_text",
            [
                {"title": "Steps"},
                good | {"title": "   "},
                good | {"text": "X" * 12001},
                good | {"extra": "value"},
                good,
            ],
        )
        await wait_until(lambda: len(bot.model.outputs) == 5)
        assert bot.model.outputs == ["Could not be shown."] * 4 + [
            "Shown in the text channel."
        ]
        bot.text.send.assert_awaited_once()


async def test_forbidden_attachment_shows_only_the_beginning(monkeypatch):
    denied = discord.Forbidden(
        SimpleNamespace(status=403, reason="Forbidden"), "denied"
    )
    async with stack(GeminiLive, "join", monkeypatch) as bot:
        await bot.open()
        bot.text.send = AsyncMock(side_effect=[denied, None])
        body = "1. **Jump** @everyone\npassword:secret\n" + " " * 2100 + "Hidden tail"
        await bot.model.request_text(title="Steps", text=body)
        await wait_until(lambda: bot.model.outputs)
        assert bot.model.outputs == [
            "Only the beginning could be shown in the text channel."
        ]
        first, retry = bot.text.send.await_args_list
        assert first.kwargs["file"] and "file" not in retry.kwargs
        assert "Full text attached." in first.args[0]
        assert "Text cut off" in retry.args[0]
        assert len(first.args[0]) < len(retry.args[0]) <= 2000

        assert "[redacted]" in retry.args[0] and "secret" not in retry.args[0]
        assert (
            retry.kwargs["allowed_mentions"].to_dict()
            == discord.AllowedMentions.none().to_dict()
        )
        assert retry.kwargs["suppress_embeds"]
        (line,) = bot.session.conversation_memory.current.lines
        assert "Only the beginning" in line.text and "Steps" in line.text
        assert "Hidden tail" not in line.text


@pytest.mark.parametrize("attached", [True, False])
async def test_no_retry_for_uncertain_send_or_forbidden_plain_text(
    monkeypatch, attached
):
    async with stack(GeminiLive, "join", monkeypatch) as bot:
        await bot.open()
        error = (
            TimeoutError()
            if attached
            else discord.Forbidden(
                SimpleNamespace(status=403, reason="Forbidden"), "denied"
            )
        )
        bot.text.send = AsyncMock(side_effect=error)
        await bot.model.request_text(
            title="Steps", text="x" * (3000 if attached else 10)
        )
        await wait_until(lambda: bot.model.outputs)
        assert bot.model.outputs == ["Could not be shown."]
        bot.text.send.assert_awaited_once()
        assert not bot.session.conversation_memory.current.lines


async def local_tasks(monkeypatch, *, send=None):
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset({ALICE, BOB}))
    deps = (await make_session(clock=FakeClock())).deps

    async def post(content, **kwargs):
        return SimpleNamespace(
            id=1,
            content=content,
            edit=AsyncMock(),
            created_at=discord.utils.utcnow(),
            edited_at=None,
        )

    deps.guild.get_member = lambda _: None  # The explicit user IDs suffice.
    deps.ui.standby_message = SimpleNamespace(
        channel=SimpleNamespace(send=send or post)
    )
    runner = FakeRunner()
    board = attached_board(deps, runner, owner_id=ALICE)
    return board, runner, deps


@pytest.mark.parametrize("delegation", ["d", None])
async def test_repeated_request_starts_one_job_that_outlives_the_speakers_mic(
    monkeypatch, delegation, caplog
):
    caplog.set_level("INFO")
    board, runner, deps = await local_tasks(monkeypatch)
    try:
        async with wire(OpenAILive, board=board, deps=deps) as (
            h,
            server,
        ):
            assert await h.join(ALICE, "word") == "joined"
            assert await h.join(BOB) == "joined"
            await h.talk(ALICE)
            await wait_until(lambda: any(sounds(server)))
            await server.parallel_tools(
                "run_task", [{"text": "Write my notes"}, {"text": "Write my notes "}]
            )
            job = await runner.started()
            await wait_until(
                lambda: any(f["type"] == "response.create" for f in server.frames)
            )
            replies = [
                f["item"]["output"]
                for f in server.frames
                if f["type"] == "response.item.create"
            ]
            assert (
                len(replies) == 2
                and "posting card" in replies[0]
                and "still running" in replies[1]
            )
            assert runner.jobs == [job]
            h.consent.revoke_sync(ALICE)
            assert h.people == {BOB} and not job.abort
            job.finish()
            await board.wait_settled()
            await server.send(
                {
                    "type": "response.event",
                    "delegation_id": delegation,
                    "event": {
                        "type": "response.completed",
                        "response": {"id": "next", "output": []},
                    },
                }
            )
            await h.settle()
            await h.let(5)
            await wait_until(
                lambda: any(
                    f["type"] == "session.commentary.append" for f in server.frames
                )
            )
            started, result = h.memory.current.lines
            assert started.text == 'Task 1 accepted: "Write my notes"'
            assert [
                f["content"]
                for f in server.frames
                if f["type"] == "session.commentary.append"
            ] == [WHEN_TO_SAY + result.text]
            assert "Done" in result.text
            assert "accepted=1 refused=1" in caplog.text
            assert (
                caplog.text.count("task result sent") == 1
                and "waited_s=" in caplog.text
            )
            assert "Write my notes" not in caplog.text and "Done" not in caplog.text
    finally:
        await board.aclose()


@pytest.mark.parametrize("when", ["before", "opening", "active", "refused"])
async def test_task_in_text_reaches_the_model_once_without_speech_or_credit(
    monkeypatch, caplog, when
):
    board, runner, deps = await local_tasks(monkeypatch)
    member = SimpleNamespace(id=BOB, display_name="PrivateName", roles=[])
    deps.guild.get_member = lambda _: member

    async def submit():
        assert board.submit(
            100,
            'Write "verse" token=MARKER',
            by=member,
            channel=deps.ui.standby_message.channel,
            fresh_speech=True,
        )[0]
        await runner.started()

    try:
        async with wire(OpenAILive, board=board, deps=deps) as (h, server):
            if when == "before":
                await submit()
            server.allow_started.clear()
            joining = h.join(ALICE)
            await server.wait_frames(1)
            if when == "opening":
                await submit()
            server.allow_started.set()
            assert await joining == "joined"
            if when in ("active", "refused"):
                await submit()
            await h.call.wait_idle()
            if when == "before":
                assert "verse" in OpenAILive(server).told
            else:
                assert "verse" not in OpenAILive(server).told
                await server.wait_frames(2)
                note = server.frames[1]
                assert note["type"] == "session.thinking.append"
                assert note["content"] == (
                    "Background, not a request. Somebody gave Pi this task in text: "
                    'Task 1: "Write \\"verse\\" [redacted]"'
                )
                assert note["delegation_id"] is None
                if when == "refused":
                    await server.send(
                        {
                            "type": "error",
                            "error": {
                                "code": "invalid_value",
                                "message": "MARKER",
                                "client_event_id": note["event_id"],
                            },
                        }
                    )
                    await wait_until(lambda: "background note refused" in caplog.text)
                else:
                    await accept_message(server, note)
            assert len(h.memory.current.lines) == 1
            await server.parallel_tools("run_task", [{"text": "Unasked"}])
            model = OpenAILive(server)
            await wait_until(lambda: model.outputs)
            assert "new speech" in model.outputs[0] and len(runner.jobs) == 1
            await h.let(6)
            assert not h.notices and h.call.state is S.ACTIVE
            assert sum(
                f["type"] == "session.thinking.append" for f in server.frames
            ) == (when != "before")
            assert "MARKER" not in caplog.text and "verse" not in caplog.text
    finally:
        await board.aclose()


async def accept_message(server, frame):
    await server.send(
        {
            "type": "session.thinking.appended",
            "event_id": "ack",
            "client_event_id": frame["event_id"],
            "start_ms": 0,
            "end_ms": 0,
        }
    )


@BOTH
async def test_typing_sends_one_message_without_a_name_or_a_microphone(model, caplog):
    caplog.set_level("INFO")
    async with wire(model) as (h, server):
        assert await h.join(BOB) == "joined"
        text = 'Read "我的 notes" \\ please'
        if model is GeminiLive:
            assert "doesn’t support" in await h.call.say(ALICE, text)
            assert not server.of_type("input") and not h.memory.current.lines
            return
        pending = asyncio.create_task(h.call.say(ALICE, text))
        await wait_until(lambda: len(server.frames) >= 2)
        assert not pending.done() and not h.memory.current.lines
        frame = server.frames[1]
        assert frame["event_id"]
        await accept_message(server, frame)
        assert server.frames[1:] == [
            {
                "type": "session.thinking.append",
                "event_id": frame["event_id"],
                "delegation_id": None,
                "content": "Somebody in the call typed this message (JSON string): "
                + json.dumps(text, ensure_ascii=False)
                + ". Reply aloud now.",
            }
        ]
        assert await pending == "Sent to the call. Listen for the answer."
        assert h.people == {BOB} and len(server.connections) == 1
        assert "notes" not in caplog.text


async def test_a_leave_while_waiting_for_the_submit_lock_voids_the_write(monkeypatch):
    async with wire(OpenAILive) as (h, server):
        await h.join(ALICE)
        await h.join(BOB)
        append = AsyncLiveSessionThinkingResource.append
        release = asyncio.Event()
        writes = []

        async def blocked(resource, **kwargs):
            writes.append(kwargs)
            await release.wait()
            await append(resource, **kwargs)

        monkeypatch.setattr(AsyncLiveSessionThinkingResource, "append", blocked)
        first = asyncio.create_task(h.call.say(BOB, "First"))
        await wait_until(lambda: writes)
        second = asyncio.create_task(h.call.say(ALICE, "Too late"))
        await h.settle()
        h.call.stop_user(ALICE)
        await h.join(ALICE)
        release.set()
        await server.wait_frames(2)
        assert "Not sent" in await asyncio.wait_for(second, 1)
        await accept_message(server, server.frames[1])
        assert "Sent to the call" in await first
        assert len(writes) == 1 and "First" in server.frames[1]["content"]
        assert [line.text for line in h.memory.current.lines] == ["First"]


@pytest.mark.parametrize("outcome", ["accepted", "refused", "timeout", "closed"])
async def test_only_an_accepted_message_retains_credit(monkeypatch, caplog, outcome):
    caplog.set_level("INFO")
    board, runner, deps = await local_tasks(monkeypatch)
    try:
        async with wire(OpenAILive, board=board, deps=deps) as (
            h,
            server,
        ):
            await h.join(ALICE)
            pending = asyncio.create_task(h.call.say(ALICE, "a1" * 500))
            await server.wait_frames(2)
            frame = server.frames[1]
            if outcome == "closed":
                server.allow_closed.clear()
                h.call.hangup()
                assert "can’t confirm" in await asyncio.wait_for(pending, 1)
                assert not h.memory.current.lines
                return
            if outcome == "timeout":
                assert "can’t confirm" in await asyncio.wait_for(pending, 5)
            if outcome == "refused":
                await server.send(
                    {
                        "type": "error",
                        "event_id": "err",
                        "error": {
                            "client_event_id": frame["event_id"],
                            "code": "invalid_value",
                            "message": "PrivateMarker",
                            "type": "invalid_request_error",
                        },
                    }
                )
            # The next delegation can already be buffered. A late or duplicate
            # acknowledgement must not give credit for a timeout or refusal.
            await accept_message(server, frame)
            await server.parallel_tools("run_task", [{"text": "Count files"}])
            await server.wait_frames(4)
            reply = await pending
            assert h.call.state is S.ACTIVE and not h.notices
            assert "PrivateMarker" not in caplog.text
            assert (
                sum(f["type"] == "session.thinking.append" for f in server.frames) == 1
            )
            if outcome == "accepted":
                assert reply.startswith("Sent to the call")
                assert (await runner.started()).request.text == "Count files"
                assert h.memory.current.lines[0].text == "a1" * 500
            else:
                if outcome == "refused":
                    assert reply.startswith("Not sent")
                assert not runner.jobs and not h.memory.current.lines
                assert "new speech" in OpenAILive(server).outputs[0]
    finally:
        await board.aclose()


@pytest.mark.parametrize("accepted", [True, False])
async def test_a_delegation_can_spend_the_write_before_acknowledgement(
    monkeypatch, accepted
):
    board, runner, deps = await local_tasks(monkeypatch)
    try:
        async with wire(OpenAILive, board=board, deps=deps) as (h, server):
            await h.join(ALICE)
            pending = asyncio.create_task(h.call.say(BOB, "Count files"))
            await server.wait_frames(2)
            frame = server.frames[1]
            await server.parallel_tools("run_task", [{"text": "Count files"}])
            job = await runner.started()
            assert not pending.done() and "Count files" not in [
                m.text for m in h.memory.current.lines
            ]
            if accepted:
                await accept_message(server, frame)
                assert "Sent to the call" in await pending
            else:
                await server.send(
                    {
                        "type": "error",
                        "client_event_id": frame["event_id"],
                        "error": {"message": "No", "code": "invalid_value"},
                    }
                )
                assert "Not sent" in await pending
            assert not job.abort and len(runner.jobs) == 1
            assert [m.text for m in h.memory.current.lines] == [
                *(["Count files"] if accepted else []),
                'Task 1 accepted: "Count files"',
            ]
            job.finish()
            await board.wait_settled()
    finally:
        await board.aclose()


@pytest.mark.parametrize("already_speaking", [True, False])
async def test_late_acceptances_keep_write_order_without_splitting_an_answer(
    already_speaking,
):
    async with wire(OpenAILive) as (h, server):
        await h.join(ALICE)
        talk = h.memory.current

        async def say(words):
            await server.send(
                {"type": "session.output_transcript.delta", "delta": words}
            )
            await wait_until(lambda: any(m.text.endswith(words) for m in talk.lines))

        if already_speaking:
            await say("Already speaking")
        first = asyncio.create_task(h.call.say(ALICE, "One"))
        await server.wait_frames(2)
        second = asyncio.create_task(h.call.say(BOB, "Two"))
        await server.wait_frames(3)
        if not already_speaking:
            await say("Which colour")
        assert len(talk.lines) == 1
        await accept_message(server, server.frames[2])
        assert "Sent to the call" in await second and not first.done()
        await say(" do you like?")
        await accept_message(server, server.frames[1])
        assert "Sent to the call" in await first
        expected = ["One", "Two"]
        expected.insert(
            0 if already_speaking else 2,
            ("Already speaking" if already_speaking else "Which colour")
            + " do you like?",
        )
        assert [m.text for m in talk.lines] == expected
        assert [m.text for m in talk.begin()] == expected


@pytest.mark.parametrize("newer", [True, False])
async def test_refusal_releases_only_its_own_answer_deadline(newer):
    async with wire(OpenAILive) as (h, server):
        await h.join(ALICE)
        await h.let(6)
        first = asyncio.create_task(h.call.say(ALICE, "First"))
        await server.wait_frames(2)
        if newer:
            second = asyncio.create_task(h.call.say(BOB, "Second"))
            await server.wait_frames(3)
            await accept_message(server, server.frames[2])
            assert "Sent to the call" in await second and not first.done()
        await server.send(
            {
                "type": "error",
                "client_event_id": server.frames[1]["event_id"],
                "error": {"message": "No", "code": "invalid_value"},
            }
        )
        assert "Not sent" in await first
        ticket = h.news.expect(h.memory.current)
        ticket.result("Previous result")
        h.news.close(ticket)
        await h.let(1)
        await h.call.wait_idle()
        assert (h.news.peek() is not None) is newer


async def test_uncertain_typed_write_is_not_retried_or_logged(monkeypatch, caplog):
    caplog.set_level("INFO")
    async with wire(OpenAILive) as (h, server):
        await h.join(ALICE)
        attempt = AsyncMock(side_effect=OSError("PrivateMarker"))
        monkeypatch.setattr(AsyncLiveSessionThinkingResource, "append", attempt)
        reply = await h.call.say(ALICE, "PrivateMarker")
        assert reply == "I can’t confirm delivery. I won’t resend it."
        await h.let(20)
        attempt.assert_awaited_once()
        assert not h.memory.current.lines and "PrivateMarker" not in caplog.text


async def test_a_visit_sends_only_silence_and_one_commentary_then_closes():
    async with wire(OpenAILive) as (h, server):
        assert await h.join(ALICE, "word") == "joined"
        ticket = h.news.expect(h.memory.current)
        await h.let(31)
        await h.call.wait_idle()
        assert not h.people
        server.frames.clear()
        ticket.result("All done.")
        h.news.close(ticket)
        await h.let(1)
        await wait_until(lambda: h.call.state is S.ACTIVE)
        h.speak(ALICE, BOB, frames=12)
        await wait_until(lambda: sounds(server))
        await h.let(1)
        await wait_until(
            lambda: any(f["type"] == "session.commentary.append" for f in server.frames)
        )
        await h.let(11)
        await h.call.wait_idle()
        assert not any(sounds(server)) and len(server.connections) == 2
        instructions = server.frames[0]["session"]["instructions"]
        assert (
            "Backchannel policy:" in instructions
            and "Interruption policy:" in instructions
        )
        assert "commentary" in instructions and "do not guess it" in instructions
        assert [
            f["type"]
            for f in server.frames
            if f["type"] != "session.input_audio.append"
        ] == ["session.start", "session.commentary.append", "session.close"]
        assert h.call.state is S.STANDBY


async def test_a_known_continuation_can_confirm_an_idless_second_task(monkeypatch):
    board, runner, deps = await local_tasks(monkeypatch)
    try:
        async with wire(OpenAILive, board=board, deps=deps) as (
            h,
            server,
        ):
            await h.join(ALICE)
            await h.talk(ALICE)
            await wait_until(lambda: any(sounds(server)))
            await server.parallel_tools("run_task", [{"text": "First"}])
            await runner.started()
            await wait_until(
                lambda: any(f["type"] == "response.create" for f in server.frames)
            )

            async def send(**event):
                await server.send(
                    {"type": "response.event", "delegation_id": None, "event": event}
                )

            item = {
                "type": "function_call",
                "name": "run_task",
                "call_id": "next-call",
                "arguments": '{"text":"Second"}',
            }
            await send(type="response.created", response={"id": "next"})
            await send(type="response.output_item.done", item=item)
            await send(
                type="response.completed", response={"id": "next", "output": [item]}
            )
            await wait_until(lambda: len(runner.jobs) == 2 or h.notices)
            assert [job.request.text for job in runner.jobs] == ["First", "Second"]
            assert not h.notices
    finally:
        await board.aclose()


@pytest.mark.parametrize(
    "code", ["unmatched_tool", "server_error", "response_failed", None]
)
async def test_openai_only_warns_about_lost_tools_and_failed_steps(
    monkeypatch, caplog, code
):
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        server = bot.model.server
        bot.text.send = AsyncMock()
        await server.parallel_tools("show_text", [{"title": "A", "text": "B"}])
        await wait_until(
            lambda: any(f["type"] == "response.create" for f in server.frames)
        )

        async def send(key=None, **event):
            await server.send(
                {"type": "response.event", "delegation_id": key, "event": event}
            )

        if code in {"server_error", "response_failed"}:
            error = {
                "code": "server_error" if code == "server_error" else "private words",
                "message": "private words",
            }
            await send(
                "d", type="response.failed", response={"id": "next", "error": error}
            )
        else:
            item = {"type": "message"}
            if code:
                item = {
                    "type": "function_call",
                    "name": "run_task",
                    "call_id": "private-id",
                    "arguments": '{"text":"private words"}',
                }
            await send(type="response.created", response={"id": "next"})
            await send(type="response.output_item.done", item=item)
            await send(type="response.completed", response={"id": "next", "output": []})
        await server.send({"type": "session.input_transcript.delta", "delta": "after"})
        await wait_until(
            lambda: bot.session.conversation_memory.current.lines[-1].text == "after"
        )
        await bot.session.wait_quiescent()
        assert bot.active and len(bot.model.outputs) == 1
        assert "private" not in caplog.text
        if code:
            (post,) = bot.notices
            assert "Check the task card" in post and "before repeating" in post

            assert caplog.text.count("code=" + code) == 1
        else:
            assert not bot.notices


async def test_openai_never_has_two_connections_even_if_one_does_not_close():
    async with wire(OpenAILive, provider_close_s=0.5, close_timeout_s=0.05) as (
        h,
        server,
    ):
        assert await h.join(ALICE) == "joined"
        server.allow_closed.clear()
        h.call.stop_user(ALICE)
        assert await h.join(BOB) == "failed"
        assert len(server.connections) == 1
        await h.call.wait_idle()  # The adapter gave up and dropped the socket.
        assert await h.join(BOB) == "joined"
        assert [c.state.name for c in server.connections] == ["CLOSED", "OPEN"]


@pytest.mark.parametrize("kind", ["input.audio.append", "function_result"])
async def test_gemini_drops_while_the_writer_is_waiting(monkeypatch, caplog, kind):
    async with wire(GeminiLive) as (h, server):
        # Break the real socket on a write. Let the writer report the loss first.
        dropped, written = asyncio.Event(), asyncio.Event()
        send = InteractionWebSocketConnection.send
        receive = InteractionWebSocketConnection.receive

        async def interrupted(conn, frame):
            if frame["event_type"] == kind and not dropped.is_set():
                await server.drop()
                await dropped.wait()
                try:
                    return await send(conn, frame)
                finally:
                    written.set()
            return await send(conn, frame)

        async def read_later(conn):
            try:
                async for event in receive(conn):
                    yield event
            except APIWebSocketError:
                dropped.set()
                await written.wait()
                raise

        monkeypatch.setattr(InteractionWebSocketConnection, "send", interrupted)
        monkeypatch.setattr(InteractionWebSocketConnection, "receive", read_later)
        assert await h.join(ALICE) == "joined"
        if kind == "input.audio.append":
            h.speak(ALICE)
        else:
            call = {"call_id": "c", "name": "run_task", "arguments": {}}
            await server.send({"event_type": "function_call"} | call)
        await wait_until(written.is_set)
        await h.call.wait_idle()
        assert h.people == {ALICE} and "APIWebSocketError" not in caplog.text
        await h.let(1)
        await wait_until(lambda: h.call.state is S.ACTIVE)
        assert len(server.connections) == 2


@pytest.mark.parametrize(
    "case", ["retry", "leave", "cancel_failed", "unconfirmed", "rejoin", "clear"]
)
async def test_a_late_create_is_retired_before_another_one_starts(case):
    async with wire(GeminiLive, start_s=0.3, open_timeout_s=0.5) as (h, server):
        server.allow_create.clear()
        joining = h.join(ALICE)
        await server.wait_for_create()
        await asyncio.sleep(0.55)
        assert not joining.done() and len(server.creates) == 1
        if case in ("leave", "rejoin"):
            h.call.stop_user(ALICE)
            await asyncio.wait_for(h.call.wait_idle(), 0.3)
            assert await joining == "left"
            if case == "rejoin":
                joining = h.join(ALICE)
                await h.settle()
                assert not joining.done() and len(server.creates) == 1
        if case == "clear":
            h.call.forget()
        if case == "cancel_failed":
            server.fail_cancel = True
        if case == "unconfirmed":
            server.cancel_status = "in_progress"
        server.allow_create.set()
        assert await server.wait_for_cancel(1) == "int_1"
        if case == "leave":
            assert len(server.creates) == 1
        elif case in ("cancel_failed", "unconfirmed"):
            assert await joining == "failed" and len(server.creates) == 1
        else:
            assert await joining == "joined"
            assert len(server.creates) == 2


@pytest.mark.parametrize(
    ("status", "attempts"), [(503, 2), (400, 1), (429, 1), (409, 1)]
)
async def test_gemini_create_retries_only_a_server_failure(status, attempts):
    async with wire(GeminiLive) as (h, server):
        server.fail_create_status = status
        assert await h.join(ALICE) == "failed"
        assert len(server.creates) == attempts


@pytest.mark.parametrize("quiet", [True, False])
async def test_openai_renews_in_a_pause_or_just_before_expiry(quiet):
    async with wire(OpenAILive) as (h, server):
        assert await h.join(ALICE) == "joined"
        h.clock.now = time.monotonic()  # This server announces a 600 s expiry.
        server.allow_closed.clear()
        await h.let(580)
        assert h.call.state is S.ACTIVE
        h.speak(ALICE, frames=32)
        await h.settle()
        await h.let(6)
        assert h.call.state is S.ACTIVE  # Within the margin, but Alice is talking.
        if quiet:
            h.speak(frames=40)
            await h.settle()
            await h.let(1)
            assert h.call.state is S.ACTIVE  # The model is still thinking.
            h.output.state = "playing"
            await h.let(1)
            assert h.call.state is S.ACTIVE  # The answer is playing.
            h.output.state = "idle"
            await h.let(2)
            assert h.call.state is S.ACTIVE
            await h.let(1)
        else:
            await h.let(12)
        assert h.call.state is S.CLOSING and h.people == {ALICE}
        await wait_until(server.close_received.is_set)
        assert len(server.connections) == 1
        server.frames.clear()
        h.speak(ALICE, frames=16)
        await h.settle()
        server.allow_closed.set()
        await wait_until(lambda: h.call.state is S.ACTIVE and any(sounds(server)))
        assert [c.state.name for c in server.connections] == ["CLOSED", "OPEN"]


async def test_a_content_refusal_while_renewing_is_final():
    async with wire(OpenAILive) as (h, server):
        h.clock.now = time.monotonic()
        assert await h.join(ALICE) == "joined"
        server.allow_closed.clear()
        await h.let(590)
        assert h.call.state is S.CLOSING
        await wait_until(server.close_received.is_set)
        await server.send(
            {
                "type": "session.closed",
                "event_id": "closed",
                "session": {
                    "id": "sess_1",
                    "status": "active",
                    "model": "gpt-live-1.1",
                    "expires_at": int(time.time()) + 600,
                },
                "reason": "content",
                "usage": {"seconds": 590},
            }
        )
        await h.call.wait_idle()
        assert not h.people and len(server.connections) == 1
        assert CallFailed("content", True) in h.notices


async def test_gemini_that_wants_a_new_connection_takes_nobody_in_on_the_old_one():
    async with wire(GeminiLive) as (h, server):
        assert await h.join(ALICE) == "joined"
        server.allow_completed.clear()
        h.speak(ALICE, frames=32)
        await h.settle()
        await server.send({"event_type": "interaction.requires_reconnection"})
        await wait_until(lambda: h.call.state is S.CLOSING)
        joining = h.join(BOB)
        await server.wait_for("interaction.complete")
        assert not joining.done()
        assert h.people == {ALICE, BOB} and len(server.connections) == 1
        server.allow_completed.set()
        assert await joining == "joined" and len(server.connections) == 2


@pytest.mark.parametrize(
    ("status", "advice"),
    [
        (401, "denied access; check `GEMINI_API_KEY` and permissions"),
        (403, "denied access; check `GEMINI_API_KEY` and permissions"),
        (404, "couldn't find the requested resource; check `GEMINI_LIVE_MODEL`"),
        (429, "is rate-limiting or the account is out of quota"),
    ],
)
async def test_gemini_refuses_the_websocket_upgrade(monkeypatch, status, advice):
    async with stack(GeminiLive, "join", monkeypatch) as bot:
        bot.model.server.fail_upgrade_status = status
        await bot.click("Join")
        await bot.session.wait_quiescent()
        (notice,) = bot.notices
        assert f"Google Gemini {advice}" in notice


@BOTH
async def test_initial_socket_timeout_gets_only_one_retry_after_retirement(model):
    async with wire(model, start_s=0.4) as (h, server):
        gate = server.allow_started if model is OpenAILive else server.allow_connected
        gate.clear()
        joining = h.join(ALICE)
        await wait_until(lambda: len(server.connections) == 2)
        if model is GeminiLive:
            assert server.cancels == ["int_1"]
        else:
            assert server.connections[0].state.name == "CLOSED"
        gate.set()
        assert await joining == "joined" and not h.notices


@pytest.mark.parametrize(
    ("status", "attempts"), [(503, 2), (401, 1), (403, 1), (429, 1), (422, 1)]
)
async def test_openai_socket_upgrade_retry_is_limited_to_server_errors(
    status, attempts
):
    async with wire(OpenAILive) as (h, server):
        server.fail_upgrade = status
        assert await h.join(ALICE) == "failed"
        assert len(server.paths) == attempts and not server.connections


async def test_openai_says_why_it_refuses_to_start():
    async with wire(OpenAILive) as (h, server):
        server.allow_started.clear()
        joining = h.join(ALICE)
        await server.wait_frames(1)
        error = {"type": "x", "code": "insufficient_quota", "message": "secret"}
        await server.send({"type": "error", "event_id": "e", "error": error})
        assert await joining == "failed"
        await h.settle()
        assert h.notices == [CallFailed("connection", False, "insufficient_quota")]


async def test_openai_starts_each_call_with_text_and_storage_off(monkeypatch):
    async with stack(OpenAILive, "join", monkeypatch) as bot:
        await bot.open()
        await bot.ask("remember the blue key", "Noted.")
        await bot.session.live.hangup_live_window(bot.ctx)
        await wait_until(lambda: bot.standby)
        await bot.open()
        server = bot.model.server
        assert server.paths == ["/v1/live/sessions"] * 2
        first, second = [
            f["session"] for f in server.frames if f["type"] == "session.start"
        ]
        assert first["store"] is second["store"] is False
        assert "input" not in first
        assert [item["content"][0]["text"] for item in second["input"]] == [
            "remember the blue key",
            "Noted.",
        ]


async def test_openai_that_wants_to_store_is_refused_and_the_reason_is_told():
    async with wire(OpenAILive) as (h, server):
        server.echo_store = True
        server.allow_started.clear()
        joining = h.join(ALICE)
        await server.wait_frames(1)
        h.speak(ALICE, frames=16)
        await h.settle()
        server.allow_started.set()
        assert await joining == "failed"
        await h.settle()
        assert h.notices == [CallFailed("storage", False)]
        assert not sounds(server)


async def test_openai_gets_an_answer_to_every_request_for_a_tool():
    async with wire(OpenAILive) as (h, server):
        assert await h.join(ALICE) == "joined"
        await server.parallel_cards(2)
        kinds = lambda: [f["type"] for f in server.frames]  # noqa: E731
        await wait_until(lambda: "response.create" in kinds())
        assert kinds().count("response.item.create") == 2


async def test_gemini_gets_an_answer_to_every_request_for_a_tool():
    async with wire(GeminiLive) as (h, server):
        assert await h.join(ALICE) == "joined"
        call = {"call_id": "c", "name": "run_task", "arguments": {}}
        await server.send({"event_type": "function_call"} | call)
        await server.wait_for("function_result")
        await asyncio.sleep(0.02)
        assert len(server.of_type("function_result")) == 1


@pytest.mark.parametrize("count", [100, 250])
async def test_the_entire_preroll_precedes_live_audio(count):
    async with wire(OpenAILive, preroll_max_ms=count * 40) as (h, server):
        server.allow_started.clear()
        joining = h.join(ALICE)
        await asyncio.wait_for(server.start_received.wait(), 3)
        token = h.consent.snapshot.calls[ALICE].token

        async def feed(i):
            chunk = CallChunk(((token, bytes([i]) * 1920),), 1920, frozenset({token}))
            h.mixer.chunks.push(chunk)
            await h.settle()

        for i in range(count):
            await feed(i)
        server.allow_started.set()
        assert await joining == "joined"
        await wait_until(lambda: len(sounds(server)) == count)
        await feed(254)
        await wait_until(lambda: len(sounds(server)) == count + 1)
        sent = [base64.b64decode(f["audio"])[0] for f in server.frames if "audio" in f]
        assert sent == [*range(count), 254]
