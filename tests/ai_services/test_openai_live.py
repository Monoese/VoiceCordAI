"""Wire and lifecycle tests against the installed SDK, without an API endpoint."""

import asyncio
import inspect
import re
import time
from dataclasses import replace
from typing import get_args

import openai
import pytest
import pytest_asyncio
from openai.resources.live.live import AsyncLive, AsyncLiveConnection
from openai.types import live
from pydantic import TypeAdapter

from src.ai_services.events import (
    ContinuityMessage,
    DelegationFinishedEvent,
    DelegationSearchEvent,
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
    TranscriptDeltaEvent,
    UsageUpdatedEvent,
    WindowClosedEvent,
    WindowClosingEvent,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.interface import LiveProvider, LiveWindowSession
from src.ai_services.local_tools import (
    LOCAL_TOOLS,
    RUN_LOCAL_TASK,
    SHOW_TEXT,
    LEAVE_CALL,
)
from src.ai_services.providers.openai_live.config import (
    BACKEND,
    SOURCES,
    WHEN_TO_SAY,
    compute_safety_identifier,
    effective_instructions,
)
from src.ai_services.providers.openai_live.provider import (
    OpenAILiveProvider,
)
from src.ai_services.providers.openai_live.response_steps import ResponseSteps
from src.ai_services.providers.window_provider import WindowOpenCancelledError
from src.audio.contracts import PlaybackStreamHandle
from src.exceptions import AIConnectionError, ConfigurationError
from src.core.preferences import SessionPreferences
from src.ai_services.providers.openai_live.config import (
    OpenAILiveSettings,
    build_delegation_param,
)
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_windows import OWNER, Window

FRESH = "/v1/live/sessions"
HISTORY = (
    ContinuityMessage("developer", "be brief"),
    ContinuityMessage("user", "hello"),
    ContinuityMessage("assistant", "hi"),
)
AUDIO_FORMAT = {"type": "audio/pcm", "rate": 24000}
DELEGATION = {
    "type": "responses",
    "responses": {
        "model": "gpt-6-luna",
        "tools": [SHOW_TEXT, LEAVE_CALL, {"type": "web_search"}],
        "instructions": BACKEND
        + SOURCES
        + "\nA typed message to the assistant is a request like a spoken one.",
        "parallel_tool_calls": True,
        "reasoning": {"effort": "low"},
    },
    "acknowledgement_delay_ms": 123,
}
OUTPUT = {"type": "session.output_audio.delta", "delta": "AQI="}


@pytest_asyncio.fixture
async def window():
    async with FakeLiveWSServer() as server:
        window = Window(server)
        try:
            yield window
        finally:
            server.allow_started.set()
            server.allow_closed.set()
            server.allow_upgrade.set()
            if window.provider is not None:
                await window.provider.aclose()


@pytest.mark.asyncio
async def test_storage_contradiction_quarantines_before_activation(window):
    window.server.echo_store = True
    with pytest.raises(AIConnectionError, match="storage"):
        await window.open()
    assert not window.of_type(WindowStartedEvent)
    (notice,) = window.of_type(WindowHealthEvent)
    assert (notice.kind, notice.detail) == ("open_failed", "storage")
    (closed,) = window.of_type(WindowClosedEvent)
    assert closed.result.quarantined and closed.result.finalized
    assert closed.result.session_id == "sess_1"
    assert window.types == ["session.start", "session.close"]


@pytest.mark.asyncio
async def test_omitted_store_preserves_requested_off(window):
    window.server.echo_store = None
    session = await window.open()
    assert window.server.frames[0]["session"]["store"] is False
    assert window.of_type(WindowStartedEvent)
    assert session.push(bytes(960))
    await window.server.wait_frames(2)
    assert window.types[-1] == "session.input_audio.append"
    result = await session.close("idle")
    assert result.finalized


@pytest.mark.parametrize("owner", [False, True])
def test_projects_are_per_connection_and_do_not_change_plain_prompts(owner):
    from copy import deepcopy
    from src.ai_services.local_tools import parse_task

    plain = replace(
        OpenAILiveSettings.from_config(), delegation_mode="local", owner_approval=owner
    )
    before = deepcopy(build_delegation_param(plain))
    front = effective_instructions(plain)
    assert "optional project" not in front
    with pytest.raises(ValueError):
        parse_task('{"text":"Test","project":"app"}')
    scoped = replace(plain, projects=("app", "docs"))
    backend = build_delegation_param(scoped)["responses"]
    run = next(t for t in backend["tools"] if t["name"] == "run_task")
    assert run["parameters"]["properties"]["project"]["enum"] == ["app", "docs"]
    assert run["parameters"]["required"] == ["text"]
    assert parse_task('{"text":"Test","project":"docs"}', scoped.projects) == (
        "Test",
        "docs",
    )
    for raw in (
        '{"project":"unknown","text":"Test"}',
        '{"project":"app","project":"docs","text":"Test"}',
        '{"project":null,"text":"Test"}',
    ):
        with pytest.raises(ValueError):
            parse_task(raw, scoped.projects)
    for prompt in [effective_instructions(scoped), backend["instructions"]]:
        assert "app, docs" in prompt and "ask first" in prompt
    assert effective_instructions(plain) == front
    assert build_delegation_param(plain) == before
    assert "project" not in RUN_LOCAL_TASK["parameters"]["properties"]


def test_owner_policy_reaches_front_backend_and_tool_description(monkeypatch):
    from src.core.preferences import GuildSettings

    settings = OpenAILiveSettings.from_config(
        SessionPreferences("openai-live", "local", GuildSettings(TASK_APPROVAL="owner"))
    )
    front = effective_instructions(settings)
    backend = build_delegation_param(settings)["responses"]
    tool = next(t for t in backend["tools"] if t["name"] == "tell_task")
    for prompt in (front, backend["instructions"], tool["description"]):
        assert "bot owner" in prompt and "Discord" in prompt
        assert (
            "continue" in prompt
            and "even one word" not in prompt
            and "always delegate" not in prompt
        )
    assert "with tell_task at once" not in backend["instructions"]
    assert "put the question to the people" not in front
    assert "spoken answers" in front
    assert "cancel_task" in front and "cancel_task" in backend["instructions"]
    assert any(t["name"] == "cancel_task" for t in backend["tools"])


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [False, True])
async def test_local_wire_and_privacy(window, search, caplog):
    caplog.set_level("DEBUG", logger="src")
    window.config = replace(
        window.config,
        delegation_mode="local",
        enable_web_search=search,
    )
    session = await window.open(HISTORY)
    server = window.server
    params = server.frames[0]["session"]
    assert params["store"] is False
    assert params["delegation"]["type"] == "responses"
    backend = params["delegation"]["responses"]
    assert backend["tools"] == [SHOW_TEXT, LEAVE_CALL, *LOCAL_TOOLS] + (
        [{"type": "web_search"}] if search else []
    )
    assert backend["parallel_tool_calls"]
    for name in ("run_task", "tell_task", "read_task", "cancel_task"):
        assert name in backend["instructions"] and name in params["instructions"]
    assert "typed message to the assistant" in backend["instructions"]
    assert "self-contained" in backend["instructions"]
    assert "Several people" in backend["instructions"]
    assert "asked the assistant" in backend["instructions"]
    assert ("- Web search:" in params["instructions"]) is search
    assert "- run_task: give a task to Pi" in params["instructions"]
    assert "The result comes later." in RUN_LOCAL_TASK["description"]
    assert "commentary" in params["instructions"]
    await server.parallel_tools(
        "run_task", [{"text": f"SECRETMARKER {i}"} for i in range(3)]
    )
    batch = await window.wait_for(ToolBatchRequestedEvent)
    assert [call.call_id for call in batch.calls] == ["0", "1", "2"]
    outputs = tuple(ToolOutput(c.call_id, "Accepted") for c in batch.calls)
    assert await session.submit_tool_outputs(
        batch.batch_id, outputs, can_publish=lambda: True
    )
    await server.wait_frames(5)
    assert window.types[1:] == ["response.item.create"] * 3 + ["response.create"]
    assert [f["item"]["call_id"] for f in server.frames[1:4]] == ["0", "1", "2"]
    assert not window.of_type(WindowHealthEvent)
    await window.server.send(
        {"type": "error", "error": {"code": "bad", "message": "SECRETMARKER"}}
    )
    await window.server.send({"type": "SECRETMARKER"})
    await window.wait_for(WindowHealthEvent, 2)
    assert "SECRETMARKER" not in repr(window.events) + caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [False, True])
async def test_parallel_steps(window, stop):
    session = await window.open()
    server = window.server
    await server.send(
        {
            "type": "session.delegation.created",
            "delegation": {"id": "d", "response_id": "r", "target": "responses"},
        }
    )

    async def send(**event):
        await server.send(
            {"type": "response.event", "delegation_id": "d", "event": event}
        )

    items = [
        dict(type="function_call", name="lookup", arguments="{}", call_id=str(i))
        for i in range(3)
    ]
    for i in [1, 0, 1]:
        await send(type="response.output_item.done", output_index=i, item=items[i])
    await send(type="response.completed", response={"id": "r", "output": items})
    batch = await window.wait_for(ToolBatchRequestedEvent)
    assert [c.call_id for c in batch.calls] == ["0", "1", "2"]
    assert not window.of_type(DelegationFinishedEvent)
    outputs = tuple(ToolOutput(c.call_id, "ok") for c in batch.calls)
    checks = iter([True, True, True, False])
    assert not await session.submit_tool_outputs(
        batch.batch_id, outputs[::-1], can_publish=lambda: True
    )
    assert (
        await session.submit_tool_outputs(
            batch.batch_id, outputs, can_publish=lambda: not stop or next(checks)
        )
        is not stop
    )
    assert not await session.submit_tool_outputs(
        batch.batch_id, outputs, can_publish=lambda: True
    )
    await server.wait_frames(3 if stop else 5)
    assert window.types[1:] == (
        ["response.item.create"] * 2
        if stop
        else ["response.item.create"] * 3 + ["response.create"]
    )
    if stop:
        return
    await send(type="response.created", response={"id": "next"})
    await send(type="response.completed", response={"id": "r", "output": items})
    await send(type="response.completed", response={"id": "next", "output": []})
    assert (await window.wait_for(DelegationFinishedEvent)).response_id == "next"
    assert len(window.of_type(ToolBatchRequestedEvent)) == 1


@pytest.mark.asyncio
async def test_expired_delegation_cannot_start_a_late_task(window):
    session = await window.open()
    server = window.server
    await server.send(
        {
            "type": "session.delegation.created",
            "delegation": {"id": "d", "target": "responses", "response_id": "r"},
        }
    )
    await window.wait_for(DelegationStartedEvent)
    session.finish_delegation("d")
    assert (await window.wait_for(DelegationFinishedEvent)).status == "expired"
    await server.parallel_cards(1)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 1}})
    await window.wait_for(UsageUpdatedEvent)
    assert not window.of_type(ToolBatchRequestedEvent)


@pytest.mark.asyncio
async def test_announcement_is_independent_and_preserves_links_and_punctuation(window):
    session = await window.open()
    content = "结果: https://a.test/b?q=3&n=1 — 4/5 + $7 = #1 ✅"
    assert await session.announce(content, can_publish=lambda: True)
    assert await session.announce("查" * 500, can_publish=lambda: True)
    assert not await session.announce("no", can_publish=lambda: False)
    session.gate_close_sync()
    assert not await session.announce("late", can_publish=lambda: True)
    await session.close("idle")
    assert window.types == [
        "session.start",
        "session.commentary.append",
        "session.commentary.append",
        "session.close",
    ]
    frame = window.server.frames[1].copy()
    assert frame.pop("event_id")
    assert frame == {
        "type": "session.commentary.append",
        "content": WHEN_TO_SAY + content,
        "delegation_id": None,
    }
    assert window.server.frames[2]["content"] == WHEN_TO_SAY + "查" * 399 + "…"


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [True, False])
async def test_only_server_replies_confirm_or_refuse_commentary(window, caplog, nested):
    caplog.set_level("DEBUG", logger="src")
    window.config = replace(window.config, delegation_mode="local")
    session = await window.open()
    server = window.server
    for _ in range(2):
        assert await session.announce("SECRETMARKER", can_publish=lambda: True)
    await server.wait_frames(3)
    first, second = (frame["event_id"] for frame in server.frames[1:])
    assert first and second and first != second
    assert "commentary accepted" not in caplog.text

    error = {
        "code": "invalid_value",
        "type": "invalid_request_error",
        "message": "SECRETMARKER",
    }
    await server.send(
        {
            "type": "error",
            "event_id": "other",
            "client_event_id": "commentary_other",
            "error": error,
        }
    )
    refused = {"type": "error", "event_id": "refused", "error": error}
    (error if nested else refused)["client_event_id"] = second
    await server.send(refused)
    await server.send(
        {
            "type": "session.commentary.appended",
            "event_id": "accepted",
            "client_event_id": first,
            "start_ms": 20,
            "end_ms": 20,
        }
    )
    await session.close("idle")
    assert caplog.text.count("commentary accepted") == 1
    assert caplog.text.count("commentary refused") == 1
    assert caplog.text.count("server error") == 1
    assert "SECRETMARKER" not in caplog.text


@pytest.mark.parametrize("search", [True, False])
def test_local_mode_requires_backend_with_or_without_search(search):
    from tests.support.providers import openai_live_settings

    settings = openai_live_settings(
        delegation_mode="local", backend_model="", enable_web_search=search
    )
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL"):
        settings.validate()
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL"):
        OpenAILiveProvider(settings).validate_ready()


def test_sdk_drift_guard():
    version_parts = tuple(int(p) for p in openai.__version__.split(".")[:2])
    assert version_parts >= (3, 65)
    for cls, literal in (
        (live.SessionStartedEvent, "session.started"),
        (live.SessionClosedEvent, "session.closed"),
        (live.SessionUsageUpdatedEvent, "session.usage.updated"),
        (live.DelegationCreatedEvent, "session.delegation.created"),
        (live.OutputAudioDeltaEvent, "session.output_audio.delta"),
        (live.InputTranscriptDeltaEvent, "session.input_transcript.delta"),
        (live.OutputTranscriptDeltaEvent, "session.output_transcript.delta"),
        (live.ResponseEvent, "response.event"),
        (live.ErrorEvent, "error"),
    ):
        assert get_args(cls.model_fields["type"].annotation) == (literal,)
    assert "delta" in live.OutputAudioDeltaEvent.model_fields
    assert "input" in live.SessionConfigParam.__annotations__
    # The SDK serializes unchecked dictionaries: validate the request schema too.
    params = {
        "model": "gpt-live-1.1",
        "audio": {"format": AUDIO_FORMAT, "output": {"voice": "marin"}},
        "store": False,
    }
    assert TypeAdapter(live.SessionConfigParam).validate_python(params) == params
    assert {"on_reconnecting", "websocket_connection_options"} <= set(
        inspect.signature(AsyncLive.connect).parameters
    )
    assert callable(AsyncLiveConnection.recv) and callable(
        AsyncLiveConnection.parse_event
    )


@pytest.mark.asyncio
async def test_fresh_audio_transcript_usage_and_concurrent_close(window):
    server = window.server
    server.allow_started.clear()
    opening = asyncio.create_task(window.open())
    await asyncio.wait_for(server.start_received.wait(), 3)
    assert not opening.done() and not window.events
    assert server.paths == [FRESH] and server.queries == [{}]
    assert {k.lower(): v for k, v in server.headers[0].items()}[
        "authorization"
    ] == "Bearer local-only"
    safety = compute_safety_identifier(OWNER.guild_id, OWNER.channel_id, b"test-secret")
    assert str(OWNER.channel_id) not in safety
    assert server.frames == [
        {
            "type": "session.start",
            "session": {
                "model": "gpt-live-1.1",
                "instructions": effective_instructions(window.config),
                "audio": {"format": AUDIO_FORMAT, "output": {"voice": "marin"}},
                "store": False,
                "safety_identifier": safety,
                "delegation": DELEGATION,
            },
        }
    ]
    server.allow_started.set()
    session = await opening
    assert isinstance(window.provider, LiveProvider)
    assert isinstance(session, LiveWindowSession)
    (started,) = window.events
    assert isinstance(started, WindowStartedEvent)
    assert started.expires_at_mono == pytest.approx(time.monotonic() + 600, abs=2)
    assert (started.window_epoch, started.socket_epoch, started.session_id) == (
        45,
        1,
        "sess_1",
    )
    assert session.push(b"\x00\x01")
    await server.wait_frames(2)
    assert server.frames[1] == {"type": "session.input_audio.append", "audio": "AAE="}
    for direction, text in (("input", "hello"), ("output", "howdy")):
        await server.send(
            {
                "type": f"session.{direction}_transcript.delta",
                "delta": text,
                "start_ms": 1,
                "end_ms": 42,
            }
        )
        await server.send(OUTPUT)
    for seconds in (1, 3.5):
        await server.send(
            {"type": "session.usage.updated", "usage": {"seconds": seconds}}
        )
    await window.wait_for(UsageUpdatedEvent, 2)
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(45, 1, "user", "hello", 1, 42),
        TranscriptDeltaEvent(45, 1, "assistant", "howdy", 1, 42),
    ]
    assert [event.seconds for event in window.of_type(UsageUpdatedEvent)] == [1, 3.5]
    handle = PlaybackStreamHandle("live-45-1", 1, (24000, 1))
    window.output.begin.assert_called_once_with("live-45-1", (24000, 1))
    assert [call.args for call in window.output.enqueue.call_args_list] == [
        (handle, b"\x01\x02")
    ] * 2
    first, second = await asyncio.gather(
        session.close("idle"), session.close("user_hangup")
    )
    assert first is second is await session.close("idle")
    assert first.finalized and first.server_reason == "close_requested"
    assert first.usage_seconds == 7.25
    assert window.types == [
        "session.start",
        "session.input_audio.append",
        "session.close",
    ]
    assert window.of_type(WindowClosedEvent) == [WindowClosedEvent(45, 1, first)]


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", ["upgrade", "started"])
async def test_log_shows_which_opening_step_was_slow(window, slow, caplog):
    server = window.server
    gate = getattr(server, f"allow_{slow}")
    # Delay only the selected step; connection setup can itself take time.
    gate.wait = lambda: asyncio.sleep(0.2)
    with caplog.at_level("INFO"):
        await window.open()
    connect_ms, start_ms = (
        int(re.search(rf"{step}_ms=(\d+)", caplog.text)[1])
        for step in ("connect", "start")
    )
    assert (connect_ms >= 150, start_ms >= 150) == (
        slow == "upgrade",
        slow == "started",
    )


@pytest.mark.asyncio
async def test_server_error_log_names_the_cause_but_never_the_content(window, caplog):
    await window.open()
    known = {
        "code": "item_not_found",
        "type": "invalid_request_error",
        "param": "item.call_id",
    }
    no_code = {"code": None, "type": "moderation_error"}
    odd = {"code": "Said: hello", "type": "hello there", "param": 3}
    for fields in (known, no_code, odd):
        await window.server.send(
            {"type": "error", "error": {"message": "private transcript", **fields}}
        )
    await window.wait_for(WindowHealthEvent, 3)
    details = [event.detail for event in window.of_type(WindowHealthEvent)]
    assert details == ["item_not_found", "moderation_error", "error"]
    assert (
        "code=item_not_found type=invalid_request_error param=item.call_id"
        in caplog.text
    )
    assert "code=None type=None param=None" in caplog.text
    assert "hello" not in caplog.text and "private transcript" not in caplog.text


@pytest.mark.asyncio
async def test_an_error_message_is_neither_logged_nor_passed_on(window, caplog):
    caplog.set_level("DEBUG", logger="src")
    await window.open()
    await window.server.send(
        {"type": "error", "error": {"code": None, "message": "Audio was cut off."}}
    )
    await window.wait_for(WindowHealthEvent, 1)
    assert "server error code=None" in caplog.text
    assert "Audio was cut off." not in caplog.text
    assert "Audio was cut off." not in repr(window.events)  # Never sent to Discord.


@pytest.mark.asyncio
async def test_unknown_and_malformed_frames_are_not_sdk_class_matches(window):
    server = window.server
    server.allow_started.clear()
    opening = asyncio.create_task(window.open())
    await asyncio.wait_for(server.start_received.wait(), 3)
    await server.send({"type": "future.unknown.event", "foo": 1})
    await server.send({"type": "session.started", "session": None})
    await server.send({"type": "session.started", "session": {"id": ""}})
    await window.wait_for(WindowHealthEvent, 3)
    assert not window.of_type(WindowStartedEvent) and not opening.done()
    server.allow_started.set()
    session = await opening
    for event in (
        {"type": "session.output_audio.delta", "delta": "!"},
        {"type": "session.output_audio.delta", "delta": [1]},
        {"type": "session.input_transcript.delta"},
        {"type": "session.usage.updated", "usage": {"seconds": "bad"}},
        {"type": "session.delegation.created", "delegation": None},
        {
            "type": "response.event",
            "event": {"type": "response.output_item.done", "item": {}},
        },
        {"type": "session.closed", "session": None},
    ):
        await server.send(event)
    await server.send(OUTPUT)
    await server.send(
        {"type": "error", "error": {"code": "bad", "message": "private transcript"}}
    )
    await window.wait_for(WindowHealthEvent, 11)
    assert [e.kind for e in window.of_type(WindowHealthEvent)] == [
        "unknown_event"
    ] * 10 + ["error"]
    assert "private transcript" not in repr(window.events)
    assert (
        len(window.of_type(WindowStartedEvent)) == window.output.enqueue.call_count == 1
    )
    assert (await session.close("idle")).finalized


@pytest.mark.asyncio
@pytest.mark.parametrize("during_upgrade", [False, True])
async def test_cancel_before_wire(window, during_upgrade):
    server = window.server
    server.allow_upgrade.clear()
    opening = asyncio.create_task(window.open())
    if during_upgrade:
        await asyncio.wait_for(server.upgrade_requested.wait(), 3)
    window.signal.cancel("consent_revoked", quarantine=True)
    with pytest.raises(WindowOpenCancelledError) as caught:
        await asyncio.wait_for(opening, 2)
    result = caught.value.result
    assert result.session_id is None and not result.finalized and result.quarantined
    assert result.local_reason == "consent_revoked"
    assert window.events == [
        WindowClosingEvent(45, 1, result.local_reason),
        WindowClosedEvent(45, 1, result),
    ]
    assert server.frames == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["signal", "ready", "task"])
async def test_cancel_in_flight_finishes_billing_before_return(window, mode):
    server = window.server
    server.allow_started.clear()
    server.allow_closed.clear()
    opening = asyncio.create_task(window.open(ready=lambda: mode != "ready"))
    await asyncio.wait_for(server.start_received.wait(), 3)
    if mode == "signal":
        window.signal.cancel("consent_revoked", quarantine=True)
    if mode == "task":
        opening.cancel()
    assert not opening.done()
    server.allow_started.set()
    await asyncio.wait_for(server.close_received.wait(), 3)
    assert not opening.done() and not window.of_type(WindowClosedEvent)
    server.allow_closed.set()
    error = asyncio.CancelledError if mode == "task" else WindowOpenCancelledError
    with pytest.raises(error) as caught:
        await opening
    (closed,) = window.of_type(WindowClosedEvent)
    assert closed.result.finalized and closed.result.session_id == "sess_1"
    assert closed.result.quarantined == (mode == "signal")
    if mode != "task":
        assert caught.value.result is closed.result
    assert window.types == ["session.start", "session.close"]
    assert not window.output.begin.called


@pytest.mark.asyncio
async def test_history_is_text_on_one_new_connection(window, monkeypatch):
    connect = AsyncLive.connect

    def connect_once(self, **kwargs):
        assert kwargs["on_reconnecting"] is None
        return connect(self, **kwargs)

    monkeypatch.setattr(AsyncLive, "connect", connect_once)
    session = await window.open(HISTORY)
    server = window.server
    assert server.paths == [FRESH]
    params = server.frames[0]["session"]
    assert params["store"] is False
    assert params["input"] == [
        {
            "role": role,
            "type": "message",
            "content": [{"type": kind, "text": value}],
        }
        for role, kind, value in (
            ("developer", "input_text", "be brief"),
            ("user", "input_text", "hello"),
            ("assistant", "output_text", "hi"),
        )
    ]
    assert (await session.close("idle")).finalized


@pytest.mark.asyncio
async def test_cancel_with_missing_started_is_bounded(window):
    server = window.server
    window.config = replace(window.config, start_timeout_s=0.2)
    server.allow_started.clear()
    opening = asyncio.create_task(window.open())
    await asyncio.wait_for(server.start_received.wait(), 3)
    window.signal.cancel(quarantine=True)
    with pytest.raises(WindowOpenCancelledError) as caught:
        await asyncio.wait_for(opening, 2)
    result = caught.value.result
    assert result.session_id is None and not result.finalized and result.quarantined
    assert window.types == ["session.start"]
    assert window.events == [
        WindowClosingEvent(45, 1, result.local_reason),
        WindowClosedEvent(45, 1, result),
    ]
    await asyncio.wait_for(server.connections[-1].wait_closed(), 1)


@pytest.mark.asyncio
async def test_cancelled_close_waiter_does_not_cancel_settlement(window):
    session = await window.open()
    server = window.server
    server.allow_closed.clear()
    first = asyncio.create_task(session.close("idle"))
    await asyncio.wait_for(server.close_received.wait(), 3)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    server.allow_closed.set()
    result = await session.close("disconnect", quarantine=True)
    assert result.local_reason == "idle" and result.finalized and result.quarantined
    assert window.of_type(WindowClosedEvent) == [WindowClosedEvent(45, 1, result)]
    assert window.types == ["session.start", "session.close"]


@pytest.mark.asyncio
async def test_shutdown_suppresses_callbacks_and_releases_opening_socket(window):
    server = window.server
    server.allow_started.clear()
    opening = asyncio.create_task(window.open())
    await asyncio.wait_for(server.start_received.wait(), 3)
    window.provider.suppress_callbacks()
    shutdown = asyncio.create_task(window.provider.aclose())
    server.allow_started.set()
    with pytest.raises(WindowOpenCancelledError) as caught:
        await opening
    await shutdown
    assert (
        caught.value.result.finalized
        and caught.value.result.local_reason == "disconnect"
    )
    assert not window.events
    assert window.types == ["session.start", "session.close"]
    assert window.provider._client.is_closed()


@pytest.mark.asyncio
async def test_nested_parallel_searches_reveal_only_activity(window, caplog):
    await window.open()
    server = window.server
    await server.send(
        {
            "type": "session.delegation.created",
            "delegation": {"id": "d", "target": "responses", "response_id": "r"},
        }
    )
    for item, state in (
        ("a", "searching"),
        ("b", "searching"),
        ("a", "completed"),
        ("b", "completed"),
    ):
        await server.send(
            {
                "type": "response.event",
                "event": {
                    "type": "response.web_search_call." + state,
                    "response_id": "r",
                    "item_id": item,
                    "query": "SECRETMARKER",
                },
            }
        )
    await server.send(
        {
            "type": "response.event",
            "delegation_id": "d",
            "event": {"type": "response.completed", "response": {"id": "r"}},
        }
    )
    await window.wait_for(DelegationFinishedEvent)
    assert window.of_type(DelegationSearchEvent) == [
        DelegationSearchEvent(45, 1, "d", True),
        DelegationSearchEvent(45, 1, "d", False),
    ]
    assert "SECRETMARKER" not in repr(window.events) + caplog.text
    assert not window.of_type(ToolBatchRequestedEvent)


@pytest.mark.asyncio
async def test_delegation_tool_and_instructions(window):
    server = window.server
    session = await window.open()
    for i, status in enumerate(("completed", "failed", "incomplete", "error"), start=1):
        delegation, response = f"d{i}", f"r{i}"
        await server.send(
            {
                "type": "session.delegation.created",
                "offset_ms": 40,
                "delegation": {
                    "id": delegation,
                    "type": "delegation",
                    "target": "responses",
                    "response_id": response,
                },
            }
        )
        if i == 1:
            await server.send(
                {
                    "type": "response.event",
                    "delegation_id": delegation,
                    "event": {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "function_call",
                            "name": "lookup",
                            "call_id": "tool",
                            "arguments": '{"city":"Tokyo"}',
                        },
                    },
                }
            )
            await server.send(
                {
                    "type": "response.event",
                    "delegation_id": delegation,
                    "event": {
                        "type": "response.completed",
                        "response": {"id": response},
                    },
                }
            )
            batch = await window.wait_for(ToolBatchRequestedEvent)
            assert batch == ToolBatchRequestedEvent(
                45,
                1,
                batch.batch_id,
                "d1",
                "r1",
                (ToolCall("tool", "lookup", '{"city":"Tokyo"}'),),
            )
            assert not window.of_type(DelegationFinishedEvent)
            assert await session.submit_tool_outputs(
                batch.batch_id, (ToolOutput("tool", "sunny"),), can_publish=lambda: True
            )
            response = "continued"
        await server.send(
            {
                "type": "response.event",
                "delegation_id": delegation,
                "event": {
                    "type": f"response.{status}" if status != "error" else "error",
                    "response": {
                        "id": response,
                        "output": [
                            {
                                "type": "message",
                                "content": [{"type": "output_text", "text": "done"}],
                            }
                        ],
                    },
                },
            }
        )
        finished = await window.wait_for(DelegationFinishedEvent, i)
        assert finished == DelegationFinishedEvent(45, 1, delegation, response, status)
        assert window.of_type(DelegationStartedEvent)[-1] == DelegationStartedEvent(
            45, 1, delegation, f"r{i}", "responses", 40
        )
    await server.wait_frames(3)
    assert server.frames[1:] == [
        {
            "type": "response.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "tool",
                "output": "sunny",
            },
        },
        {"type": "response.create"},
    ]


@pytest.mark.asyncio
async def test_without_search_only_responses_can_request_tools(window):
    window.config = replace(window.config, enable_web_search=False)
    session = await window.open()
    server = window.server
    delegation = server.frames[0]["session"]["delegation"]
    assert delegation["type"] == "responses"
    assert delegation["responses"]["tools"] == [SHOW_TEXT, LEAVE_CALL]
    await server.delegate("d", "question", 200)
    await window.wait_for(WindowHealthEvent)
    await session.close("idle")
    assert not window.of_type(DelegationStartedEvent)
    assert window.types == ["session.start", "session.close"]


@pytest.mark.asyncio
async def test_gate_flushes_and_silences_both_directions_in_same_step(window):
    session = await window.open()
    server = window.server
    await server.send(OUTPUT)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 1}})
    await window.wait_for(UsageUpdatedEvent)
    assert session.push(b"unsent")
    assert not all(session.push(b"more") for _ in range(1000))
    session.gate_close_sync(quarantine=True)
    assert not session.push(b"late")
    window.output.flush.assert_called_once_with(window.output.enqueue.call_args.args[0])
    await server.send(OUTPUT)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 2}})
    await window.wait_for(UsageUpdatedEvent, 2)
    assert window.output.enqueue.call_count == 1
    assert (await session.close("consent_revoked")).quarantined
    assert window.types == ["session.start", "session.close"]


@pytest.mark.asyncio
async def test_eof_settles_once_without_reconnecting(window):
    session = await window.open()
    server = window.server
    await server.send(OUTPUT)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 2}})
    await window.wait_for(UsageUpdatedEvent)
    server.drop()
    closed = await window.wait_for(WindowClosedEvent)
    assert (await session.close("idle")) is closed.result
    assert closed.result.usage_seconds == 2
    assert not closed.result.finalized and closed.result.server_reason is None
    assert window.of_type(WindowHealthEvent) == [
        WindowHealthEvent(45, 1, "eof_without_closed")
    ]
    assert server.paths == [FRESH] and not session.push(b"late")
    window.output.end_stream.assert_called_once_with(
        window.output.enqueue.call_args.args[0]
    )


@pytest.mark.asyncio
async def test_remote_expiry_and_close_timeout(window):
    window.config = replace(window.config, close_timeout_s=0.1)
    first = await window.open()
    await window.server.send(
        {
            "type": "session.closed",
            "session": {"id": first.session_id, "status": "active"},
            "reason": "expired",
            "usage": {"seconds": 2},
        }
    )
    event = await window.wait_for(WindowClosedEvent)
    assert event.result.finalized and event.result.local_reason == "expired"
    window.server.allow_closed.clear()
    second = await window.open()
    assert second.socket_epoch == 2
    result = await asyncio.wait_for(second.close("expired"), 2)
    assert not result.finalized and result.error == "TimeoutError"
    assert window.types == ["session.start", "session.start", "session.close"]


@pytest.mark.asyncio
@pytest.mark.parametrize("history", [(), HISTORY])
async def test_speech_eagerness_sent_with_or_without_history(window, history):
    window.config = replace(window.config, model="gpt-live-1.2", speech_eagerness="low")
    session = await window.open(history)
    params = window.server.frames[0]["session"]
    assert params["model"] == "gpt-live-1.2"
    assert params["speech_eagerness"] == "low"
    await session.close("idle")


@pytest.mark.asyncio
async def test_settings_and_validation(window):
    config = window.config
    provider = OpenAILiveProvider(config)
    provider.validate_ready()
    for key, expected in (
        ("api_key", "OPENAI_API_KEY"),
        ("backend_model", "LIVE_BACKEND_MODEL"),
    ):
        invalid = OpenAILiveProvider(replace(config, **{key: " "}))
        with pytest.raises(ConfigurationError, match=expected):
            invalid.validate_ready()
    assert compute_safety_identifier(1, 23, b"k") != compute_safety_identifier(
        12, 3, b"k"
    )
    await provider.aclose()


@pytest.mark.parametrize("orphan", ["snapshot", "nothing_open", "expired"])
def test_an_unmatched_tool_is_not_replayed_with_somebody_elses_id(orphan, caplog):
    events = []
    steps = ResponseSteps((1, 1), events.append)
    if orphan == "expired":
        assert steps.start("earlier", "old")
    item = {
        "type": "function_call",
        "call_id": "private-id",
        "name": "run_task",
        "arguments": "{}",
    }
    done = {"type": "response.completed", "response": {"id": "r", "output": [item]}}
    if orphan == "snapshot":
        assert steps.receive("unknown", done)
    else:
        assert steps.receive(None, {"type": "response.output_item.done", "item": item})
    assert steps.start("d", "r")
    if orphan == "expired":
        assert not events
        steps.expire("earlier")  # A later delegation cannot extend the wait.
    assert caplog.text.count("code=unmatched_tool") == 1
    assert steps.receive("d", done)
    assert not any(isinstance(e, ToolBatchRequestedEvent) for e in events)
    assert sum(e.status == "failed" for e in events) == 1
    assert (
        caplog.text.count("code=unmatched_tool") == 1 and "private" not in caplog.text
    )


def test_an_idless_item_belongs_to_the_response_that_lists_it():
    events = []
    steps = ResponseSteps((1, 1), events.append)
    assert steps.start("a", "first") and steps.start("b", "second")
    item = {
        "type": "function_call",
        "name": "run_task",
        "call_id": "c",
        "arguments": "{}",
    }
    assert steps.receive(None, {"type": "response.output_item.done", "item": item})
    assert not events
    assert steps.receive(
        None, {"type": "response.completed", "response": {"id": "first", "output": []}}
    )
    assert events == [DelegationFinishedEvent(1, 1, "a", "first", "completed")]
    assert steps.receive(
        None,
        {"type": "response.completed", "response": {"id": "second", "output": [item]}},
    )
    _, batch = events
    assert isinstance(batch, ToolBatchRequestedEvent)
    assert batch.delegation_id == "b" and batch.calls[0].call_id == "c"


def test_a_new_delegation_is_not_assumed_to_continue_an_earlier_one(caplog):
    caplog.set_level("INFO")
    events = []
    steps = ResponseSteps((1, 1), events.append)
    for key in ("private-a", "private-b"):
        assert steps.start(key, key)
        item = {
            "type": "function_call",
            "call_id": key,
            "name": "lookup",
            "arguments": "{}",
        }
        assert steps.receive(
            key,
            {"type": "response.completed", "response": {"id": key, "output": [item]}},
        )
        batch = events[-1]
        assert steps.claim(batch.batch_id, (ToolOutput(key, "ok"),)) == key
        assert steps.continue_step(key, batch.batch_id)
    assert "new delegation while waiting for a continuation" in caplog.text
    assert "private" not in caplog.text
    reply = {"type": "response.completed", "response": {"id": "next", "output": []}}
    assert not steps.receive(None, reply)  # Two candidates. Do not guess.
    assert steps.receive("private-a", reply)
    assert steps.receive(None, {"type": "response.created", "response": {"id": "last"}})
    assert steps.receive(
        None, {"type": "response.completed", "response": {"id": "last"}}
    )
    assert [
        e.delegation_id for e in events if isinstance(e, DelegationFinishedEvent)
    ] == ["private-a", "private-b"]


@pytest.mark.parametrize("call_id,index", [("b", 0), ("a", 1)])
def test_conflicting_explicit_positions_retire_entire_step(call_id, index, caplog):
    caplog.set_level("INFO")
    events = []
    steps = ResponseSteps((1, 1), events.append)
    assert steps.start("d", "r")

    def receive(key, position):
        return steps.receive(
            "d",
            {
                "type": "response.output_item.done",
                "output_index": position,
                "item": {
                    "type": "function_call",
                    "call_id": key,
                    "name": "post_card",
                    "arguments": "{}",
                },
            },
        )

    assert receive("a", None)
    assert receive("a", 0)
    assert not receive(call_id, index)
    steps.receive(
        "d", {"type": "response.completed", "response": {"id": "r", "output": []}}
    )
    assert len(events) == 1 and isinstance(events[0], DelegationFinishedEvent)
    assert events[0].status == "failed"
    assert "window=1.1 delegation finished status=failed after_ms=" in caplog.text
