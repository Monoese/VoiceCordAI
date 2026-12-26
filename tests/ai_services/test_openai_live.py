"""Wire and lifecycle tests against the installed SDK, without an API endpoint."""

import re
import asyncio
import inspect
import time
from typing import get_args

import openai
import pytest
from src.ai_services.providers.window_provider import WindowOpenCancelledError
from src.ai_services.providers.openai_live.response_steps import ResponseSteps
import pytest_asyncio
from openai.resources.live.forks import AsyncForks, AsyncForksConnection
from openai.resources.live.live import AsyncLive, AsyncLiveConnection
from openai.types import live
from pydantic import TypeAdapter

from src.ai_services.events import (
    ContinuityMessage,
    ContinuityPlan,
    DelegationFinishedEvent,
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
from src.ai_services.providers.openai_live.provider import (
    OpenAILiveProvider,
)
from src.ai_services.providers.openai_live.config import (
    build_delegation_param,
    compute_config_fingerprint,
    compute_safety_identifier,
)
from src.audio.contracts import OutputProfile, PlaybackStreamHandle
from src.exceptions import AIConnectionError, ConfigurationError
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_windows import FRESH_PLAN, OWNER, Window
from dataclasses import replace


FRESH = "/v1/live/sessions"
FORK = FRESH + "/prior/fork"
FORK_PLAN = ContinuityPlan(
    "fork",
    fork_session_id="prior",
    store=True,
    initial_input=(
        ContinuityMessage("developer", "be brief"),
        ContinuityMessage("user", "hello"),
        ContinuityMessage("assistant", "hi"),
    ),
)
AUDIO_FORMAT = {"type": "audio/pcm", "rate": 24000}
DELEGATION = {
    "type": "responses",
    "responses": {
        "model": "gpt-6-luna",
        "tools": [{"type": "web_search"}],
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
    (started,) = window.of_type(WindowStartedEvent)
    assert not started.stored
    assert session.push(bytes(960))
    await window.server.wait_frames(2)
    assert window.types[-1] == "session.input_audio.append"
    result = await session.close("idle")
    assert result.finalized and not result.stored


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [FRESH_PLAN, FORK_PLAN])
async def test_local_wire_and_privacy(window, plan, caplog):
    window.config = replace(
        window.config,
        delegation_mode="local",
        backend_model="",
        log_provider_content=True,
    )
    session = await window.open(plan)
    params = window.server.frames[0]["session"]
    if plan.mode == "fork":
        assert set(params) == {"audio", "store"}
    else:
        assert params["delegation"] == {
            "type": "client",
            "acknowledgement_delay_ms": 123,
        }
    await window.server.send({"type": "session.thinking.appended"})
    await window.server.send(
        {
            "type": "session.delegation.created",
            "offset_ms": 200,
            "delegation": {"id": "client1", "target": "client"},
        }
    )
    assert (await window.wait_for(DelegationStartedEvent)).background
    assert await session.append_thinking(
        "查找中", delegation_id="client1", can_publish=lambda: True
    )
    assert await session.append_commentary(
        "好了。" + "你" * 500, delegation_id="client1", can_publish=lambda: True
    )
    session.finish_client_delegation("client1")
    assert not await session.append_commentary(
        "no", delegation_id="client1", can_publish=lambda: True
    )
    await window.server.wait_frames(3)
    assert window.server.frames[-1]["content"] == "好了。"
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
    assert await session.append_commentary(
        "查" * 500, delegation_id="d", can_publish=lambda: True
    )
    await server.wait_frames(6)
    assert server.frames[-1]["delegation_id"] is None
    assert len(server.frames[-1]["content"].encode()) == 480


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
    assert "input" not in live.ForkSessionConfigParam.__annotations__
    # The SDK serializes unchecked dictionaries, so matching frames alone
    # wouldn't catch an invalid audio format or a silently ignored voice.
    for schema, params in (
        (
            live.SessionConfigParam,
            {
                "model": "gpt-live-1.1",
                "audio": {"format": AUDIO_FORMAT, "output": {"voice": "marin"}},
            },
        ),
        (live.ForkSessionConfigParam, {"audio": {"format": AUDIO_FORMAT}}),
    ):
        assert TypeAdapter(schema).validate_python(params) == params
    for resource, connection in (
        (AsyncLive, AsyncLiveConnection),
        (AsyncForks, AsyncForksConnection),
    ):
        assert {"on_reconnecting", "websocket_connection_options"} <= set(
            inspect.signature(resource.connect).parameters
        )
        assert callable(connection.recv) and callable(connection.parse_event)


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
    safety = compute_safety_identifier(OWNER.guild_id, OWNER.user_id, b"test-secret")
    assert str(OWNER.user_id) not in safety
    assert server.frames == [
        {
            "type": "session.start",
            "session": {
                "model": "gpt-live-1.1",
                "instructions": "Be helpful",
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
    handle = PlaybackStreamHandle("live-45-1", 1, (24000, 1), OutputProfile.LIVE)
    window.output.begin.assert_called_once_with(
        "live-45-1", (24000, 1), profile=OutputProfile.LIVE
    )
    assert [call.args for call in window.output.enqueue.call_args_list] == [
        (handle, b"\x01\x02")
    ] * 2
    first, second = await asyncio.gather(
        session.close("idle"), session.close("user_hangup")
    )
    assert first is second is await session.close("idle")
    assert first.finalized and first.server_reason == "close_requested"
    assert first.usage_seconds == 7.25 and not first.stored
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
    gate.clear()
    asyncio.get_running_loop().call_later(0.2, gate.set)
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
async def test_error_message_is_logged_only_when_the_operator_opted_in(window, caplog):
    caplog.set_level("DEBUG")
    window.config = replace(window.config, log_provider_content=True)
    await window.open()
    await window.server.send(
        {"type": "error", "error": {"code": None, "message": "Audio was cut off."}}
    )
    await window.wait_for(WindowHealthEvent, 1)
    assert "Audio was cut off." in caplog.text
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
@pytest.mark.parametrize("failure", [None, 400, 404, "error", "timeout"])
async def test_fork_and_single_fallback_without_reconnect(window, failure, monkeypatch):
    server = window.server
    server.fork_failure = failure
    if failure == "timeout":
        window.config = replace(window.config, fork_timeout_ms=150)
    calls = []

    def record_connect(original):
        def connect(self, **kwargs):
            calls.append(kwargs)
            return original(self, **kwargs)

        return connect

    for resource in (AsyncLive, AsyncForks):
        monkeypatch.setattr(resource, "connect", record_connect(resource.connect))
    session = await window.open(FORK_PLAN)
    assert server.paths == ([FORK, FRESH] if failure else [FORK])
    assert len(calls) == len(server.paths)
    assert calls[0]["session_id"] == "prior"
    assert all(call["on_reconnecting"] is None for call in calls)
    if failure not in (400, 404):
        assert server.frames[0] == {
            "type": "session.start",
            "session": {
                "audio": {"format": AUDIO_FORMAT},
                "delegation": DELEGATION,
                "store": True,
            },
        }
    if failure:
        assert server.frames[-1]["session"]["input"] == [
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
    assert session.socket_epoch == (2 if failure else 1)
    assert not window.of_type(WindowClosedEvent)
    result = await session.close("idle")
    assert result.stored and result.finalized


@pytest.mark.asyncio
async def test_cancelled_fork_cannot_fall_back(window):
    server = window.server
    server.fork_failure = "timeout"
    opening = asyncio.create_task(window.open(FORK_PLAN))
    await asyncio.wait_for(server.start_received.wait(), 3)
    window.signal.cancel("user_hangup")
    await server.send(
        {"type": "error", "error": {"message": "rejected", "code": "bad"}}
    )
    with pytest.raises(WindowOpenCancelledError) as caught:
        await opening
    assert not caught.value.result.finalized and server.paths == [FORK]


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
@pytest.mark.parametrize("search", [False, True])
async def test_client_request_is_refused_once_and_bound_only_without_responses(
    window, search
):
    if not search:
        window.config = replace(
            window.config, enable_web_search=False, backend_model=""
        )
    session = await window.open()
    server = window.server
    assert (server.frames[0]["session"]["delegation"] is not None) == search
    for key in (" ", "d", "d"):
        await server.delegate(key, "question", 200)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 1}})
    await window.wait_for(UsageUpdatedEvent)
    assert not window.of_type(DelegationStartedEvent)
    if not search:
        assert not await session.append_commentary(
            "result", delegation_id="d", can_publish=lambda: True
        )
        assert not await session.append_thinking(
            "thinking", delegation_id="d", can_publish=lambda: True
        )

    session.gate_close_sync()
    await server.delegate("late", "question", 400)
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 2}})
    await window.wait_for(UsageUpdatedEvent, 2)
    await session.close("idle")
    assert window.types == [
        "session.start",
        "session.commentary.append",
        "session.close",
    ]
    refusal = server.frames[1]
    assert refusal["delegation_id"] == (None if search else "d")
    assert (
        refusal["content"]
        == "Web search and external tools are unavailable in this mode."
    )


@pytest.mark.asyncio
async def test_refusals_outlive_the_task_limit_but_do_not_repeat(window):
    window.config = replace(window.config, enable_web_search=False, backend_model="")
    session = await window.open()
    server = window.server
    ids = [f"d{i}" for i in range(513)]
    for key in [*ids, ids[0], ids[-1]]:
        await server.send(
            {
                "type": "session.delegation.created",
                "delegation": {"id": key, "target": "client", "type": "delegation"},
            }
        )
    await server.send({"type": "session.usage.updated", "usage": {"seconds": 1}})
    await window.wait_for(UsageUpdatedEvent)
    await session.close("idle")
    assert not window.of_type(DelegationStartedEvent)
    assert [frame["delegation_id"] for frame in server.frames[1:-1]] == ids


@pytest.mark.asyncio
async def test_refusal_waiting_for_a_send_rechecks_the_gate(window, monkeypatch):
    sending, resume, requested = asyncio.Event(), asyncio.Event(), asyncio.Event()
    send, recv = AsyncLiveConnection.send, AsyncLiveConnection.recv

    async def hold(connection, event):
        await send(connection, event)
        if event["type"] == "session.thinking.append":
            sending.set()
            await resume.wait()

    async def receive(connection):
        event = await recv(connection)
        if event.type == "session.delegation.created":
            requested.set()  # The reader now runs until the refusal needs the lock.
        return event

    monkeypatch.setattr(AsyncLiveConnection, "send", hold)
    monkeypatch.setattr(AsyncLiveConnection, "recv", receive)
    session = await window.open()
    first = asyncio.create_task(
        session.append_thinking("busy", delegation_id=None, can_publish=lambda: True)
    )
    try:
        await asyncio.wait_for(sending.wait(), 3)
        await window.server.delegate("d", "question", 200)
        await asyncio.wait_for(requested.wait(), 3)
        session.gate_close_sync()
    finally:
        resume.set()
        await first
    await window.wait_for(WindowHealthEvent)  # Client requested on a Responses socket.
    await session.close("idle")
    assert window.types == ["session.start", "session.thinking.append", "session.close"]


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
    result = await asyncio.wait_for(second.close("window_cap"), 2)
    assert not result.finalized and result.error == "TimeoutError"
    assert window.types == ["session.start", "session.start", "session.close"]


@pytest.mark.asyncio
@pytest.mark.parametrize("plan", [FRESH_PLAN, FORK_PLAN])
async def test_speech_eagerness_only_sent_for_fresh_sessions(window, plan):
    window.config = replace(window.config, model="gpt-live-1.2", speech_eagerness="low")
    session = await window.open(plan)
    params = window.server.frames[0]["session"]
    if plan.mode == "fresh":
        assert params["model"] == "gpt-live-1.2"
        assert params["speech_eagerness"] == "low"
    else:
        assert "speech_eagerness" not in params
    await session.close("idle")


@pytest.mark.asyncio
async def test_settings_and_validation(window):
    config = window.config
    provider = OpenAILiveProvider(config)
    provider.validate_ready()
    fingerprint = provider.config_fingerprint()
    assert len(fingerprint) == 64 and fingerprint == compute_config_fingerprint(config)
    assert fingerprint == compute_config_fingerprint(
        replace(config, api_key="rotated", safety_hmac_key=b"rotated")
    )
    for key, value in (
        ("model", "other"),
        ("voice", "cedar"),
        ("instructions", "other"),
        ("speech_eagerness", "high"),
        ("backend_model", "other"),
        ("backend_reasoning_effort", "high"),
        ("enable_web_search", False),
        ("tools", ({"type": "file_search"},)),
        ("safety_key_version", 2),
    ):
        assert fingerprint != compute_config_fingerprint(
            replace(config, **{key: value})
        )
    for key, expected in (
        ("api_key", "OPENAI_API_KEY"),
        ("backend_model", "LIVE_BACKEND_MODEL"),
    ):
        invalid = OpenAILiveProvider(replace(config, **{key: " "}))
        with pytest.raises(ConfigurationError, match=expected):
            invalid.validate_ready()
    disabled = replace(config, enable_web_search=False, backend_model="")
    assert build_delegation_param(disabled) is None
    OpenAILiveProvider(disabled).validate_ready()
    assert compute_safety_identifier(1, 23, b"k") != compute_safety_identifier(
        12, 3, b"k"
    )
    await provider.aclose()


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
