"""Gemini duplex contract and lifecycle tests through the installed SDK."""

import re
import asyncio
import base64
import threading
from dataclasses import replace
from typing import get_args
from unittest.mock import Mock, call

import pytest
import pytest_asyncio
from google import genai
from google.genai import interactions
from packaging.version import Version

from src.ai_services.events import (
    AttemptCancelSignal,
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
    WindowHealthEvent,
    WindowOwner,
    WindowStartedEvent,
)
from src.ai_services.interface import LiveProvider, LiveWindowSession
from src.ai_services.local_tools import NO_RESULT
from src.ai_services.providers.window_provider import WindowOpenCancelledError
from src.ai_services.providers.gemini_live import session as duplex_session
from src.ai_services.providers.gemini_live.provider import (
    GeminiLiveProvider,
)
from src.ai_services.providers.gemini_live.config import (
    build_create_params,
    build_gemini_live_tools,
    compute_config_fingerprint,
)
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.audio.output import OutputController
from src.exceptions import AIConnectionError, ConfigurationError
from tests.support.providers import gemini_live_settings
from tests.support.sessions import make_guild_and_channel, wait_until
from tests.ai_services.fake_gemini_live_server import (
    FakeGeminiLiveServer,
    find_pydantic_extras,
)


pytestmark = pytest.mark.asyncio
OWNER = WindowOwner(12, 34, "owner", "ptt", 1, 2, "v1")
FRESH = ContinuityPlan("fresh")
HISTORY = ContinuityPlan(
    "input",
    store=True,
    initial_input=(
        ContinuityMessage("developer", "briefly"),
        ContinuityMessage("user", "hello"),
        ContinuityMessage("assistant", "hi"),
    ),
)
AUDIO = "input.audio.append"
APPEND = {"event_type": "output.audio.append", "stream_id": "a", "data": "AQI="}


class Window:
    def __init__(self, server):
        self.server = server
        self.config = gemini_live_settings(
            base_url=server.base_url,
            model="gemini-live-duplex-1",
            voice="Kore",
            instructions="Be helpful",
            enable_google_search=True,
            log_provider_content=False,
            close_timeout_s=1,
        )
        self.output = Mock(spec=OutputPort)
        self.output.begin.side_effect = lambda stream, fmt, profile: (
            PlaybackStreamHandle(stream, self.output.begin.call_count, fmt, profile)
        )
        self.signal = AttemptCancelSignal()
        self.events = []
        self.changed = asyncio.Event()
        self.provider = None

    def emit(self, event):
        self.events.append(event)
        self.changed.set()

    def of_type(self, cls):
        return [event for event in self.events if isinstance(event, cls)]

    async def wait_for(self, cls, count=1):
        async with asyncio.timeout(3):
            while len(self.of_type(cls)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of_type(cls)[count - 1]

    async def open(self, plan=FRESH, ready=None):
        if self.provider is None:
            self.provider = GeminiLiveProvider(self.config)
        return await self.provider.open_window(
            window_epoch=45,
            continuity=plan,
            output=self.output,
            events=self.emit,
            owner=OWNER,
            cancel_signal=self.signal,
            on_ready_check=ready,
        )


@pytest_asyncio.fixture
async def window():
    async with FakeGeminiLiveServer() as server:
        window = Window(server)
        try:
            yield window
        finally:
            server.allow_create.set()
            if window.provider is not None:
                await window.provider.aclose()


async def test_sdk_contract(window):
    assert Version(genai.__version__) >= Version("3.11")
    for plan in (FRESH, HISTORY):
        body = build_create_params(window.config, plan)
        model = interactions.CreateModelInteraction.model_validate(body)
        assert find_pydantic_extras(model) == []
        assert model.model_dump(exclude_none=True) == body

    def tags(union):
        return {get_args(variant)[1].tag for variant in get_args(get_args(union)[0])}

    assert {
        "interaction.connect",
        AUDIO,
        "interaction.complete",
        "interaction.cancel",
        "input",
        "function_result",
    } <= tags(interactions.ClientEvent)
    assert {
        "interaction.connected",
        "interaction.created",
        "output.audio.start",
        "output.audio.append",
        "output.audio.stop",
        "output.interrupted",
        "output.transcript.start",
        "output.transcript.delta",
        "output.transcript.stop",
        "step.start",
        "step.delta",
        "step.stop",
        "function_call",
        "media.standby",
        "media.active",
        "interaction.status_update",
        "interaction.requires_reconnection",
        "interaction.completed",
        "interaction.cancelled",
        "error",
    } <= tags(interactions.ServerEvent)
    client = genai.Client(
        api_key="local-only",
        http_options={"base_url": window.server.base_url, "api_version": "v1beta"},
    )
    async with client.aio as aio:
        assert callable(aio.interactions.connect)


async def test_config_and_readiness(window):
    config = window.config
    provider = GeminiLiveProvider(config)
    assert isinstance(provider, LiveProvider) and isinstance(provider, LiveProvider)
    assert provider.processing_audio_format == (16000, 1)
    assert provider.response_audio_format == (24000, 1)
    provider.validate_ready()
    fingerprint = provider.config_fingerprint()
    assert len(fingerprint) == 64
    assert fingerprint == compute_config_fingerprint(
        replace(config, api_key="different")
    )
    for key, value in [
        ("voice", "Aoede"),
        ("model", "another"),
        ("instructions", ""),
        ("enable_google_search", False),
        ("tools", ({"type": "code_execution"},)),
    ]:
        assert fingerprint != compute_config_fingerprint(
            replace(config, **{key: value})
        )
    extra = ({"type": "code_execution"},)
    assert build_gemini_live_tools(replace(config, tools=extra)) == [
        {"type": "google_search"},
        *extra,
    ]
    assert build_gemini_live_tools(
        replace(config, enable_google_search=False, tools=extra)
    ) == [*extra]
    for key in ("model", "api_key"):
        with pytest.raises(ConfigurationError):
            GeminiLiveProvider(replace(config, **{key: " "})).validate_ready()
    await provider.aclose()


async def test_duplex(window):
    server = window.server
    server.allow_connected.clear()
    opening = asyncio.create_task(window.open())
    assert await server.wait_for("interaction.connect") == {
        "event_type": "interaction.connect",
        "id": "int_1",
    }
    assert not opening.done() and not window.events and not server.of_type(AUDIO)
    assert server.creates == [
        {
            "model": "gemini-live-duplex-1",
            "store": False,
            "tools": [{"type": "google_search"}],
            "system_instruction": "Be helpful",
            "generation_config": {
                "audio_config": {
                    "input_stream": "audio/pcm;rate=16000",
                    "vad_mode": "auto",
                },
                "speech_config": [{"voice": "Kore"}],
            },
            "response_format": {
                "type": "audio",
                "mime_type": "audio/l16",
                "sample_rate": 24000,
                "delivery": "inline",
            },
        }
    ]
    server.allow_connected.set()
    session = await opening
    assert isinstance(session, LiveWindowSession)
    assert window.events == [
        WindowStartedEvent(45, 1, "int_1", None, False, "gemini-live-duplex-1")
    ]
    pcm = b"\x01\x00" * 640
    assert session.push(pcm)
    assert base64.b64decode((await server.wait_for(AUDIO))["data"]) == pcm
    for event in [
        {"event_type": "output.audio.start", "stream_id": "a"},
        APPEND,
        {"event_type": "output.audio.stop", "stream_id": "a"},
        {
            "event_type": "output.transcript.start",
            "transcript_id": "t",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "t",
            "text": "h",
            "transcription_type": "interim",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "t",
            "text": "hi",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "t"},
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "t",
            "text": "hello",
        },
        {
            "event_type": "step.start",
            "index": 2,
            "step": {
                "id": "s",
                "type": "google_search_call",
                "arguments": {"queries": ["weather"]},
            },
        },
        {
            "event_type": "step.stop",
            "index": 2,
            "step_usage": {"total_audio_seconds": 3},
        },
    ]:
        await server.send(event)
    assert await window.wait_for(UsageUpdatedEvent) == UsageUpdatedEvent(45, 1, 3)
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(45, 1, "user", "hi", None, None),
        TranscriptDeltaEvent(45, 1, "assistant", "hello", None, None),
    ]
    assert window.of_type(DelegationStartedEvent) == [
        DelegationStartedEvent(45, 1, "s", None, "google_search_call", None)
    ]
    assert window.of_type(DelegationFinishedEvent) == [
        DelegationFinishedEvent(45, 1, "s", None, "completed")
    ]
    handle = PlaybackStreamHandle("gemini-45-1", 1, (24000, 1), OutputProfile.LIVE)
    assert window.output.method_calls == [
        call.begin(handle.stream_id, (24000, 1), profile=OutputProfile.LIVE),
        call.enqueue(handle, b"\x01\x02"),
    ]
    a, b = await asyncio.gather(session.close("idle"), session.close("idle"))
    assert a is b and a.finalized and not a.stored and not a.quarantined
    assert a.local_reason == "idle" and a.server_reason == "close_requested"
    assert a.usage_seconds == 7 and a.error is None
    assert window.of_type(WindowClosedEvent) == [WindowClosedEvent(45, 1, a)]
    assert not window.of_type(WindowHealthEvent)
    assert len(server.of_type("interaction.complete")) == 1
    assert not server.of_type("interaction.cancel")
    assert server.connections[0].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("slow", ["create", "connected"])
async def test_log_shows_which_opening_step_was_slow(window, slow, caplog):
    gate = getattr(window.server, f"allow_{slow}")
    gate.clear()
    asyncio.get_running_loop().call_later(0.4, gate.set)
    with caplog.at_level("INFO"):
        await window.open()
    create_ms, connect_ms, ack_ms = (
        int(re.search(rf"{step}_ms=(\d+)", caplog.text)[1])
        for step in ("create", "connect", "ack")
    )
    # Relative, because the machine may be slow as well.
    assert (
        max(create_ms, connect_ms, ack_ms)
        == {
            "create": create_ms,
            "connected": ack_ms,
        }[slow]
    )


async def test_segments_sound_like_continuous_speech_until_interrupted(window):
    guild, _, _, _, vc = make_guild_and_channel()
    output = window.output = OutputController(guild)
    session = await window.open()

    def segment(stream, pcm):
        return [
            {"event_type": "output.audio.start", "stream_id": stream},
            APPEND | {"stream_id": stream, "data": base64.b64encode(pcm).decode()},
            {"event_type": "output.audio.stop", "stream_id": stream},
        ]

    async def send(*events):
        count = len(window.of_type(TranscriptDeltaEvent))
        for event in events:
            await window.server.send(event)
        await window.server.send(
            {"event_type": "output.transcript.delta", "text": "done"}
        )
        await window.wait_for(TranscriptDeltaEvent, count + 1)

    def play():
        assert vc.is_playing() and output.snapshot().speech_state == "playing"
        assert output.snapshot().queued_ms == 320
        # Read 16 Discord frames and let the trailing fade finish.
        return [vc.source.read() for _ in range(18)]

    first, second = b"\x00\x10" * 3840, b"\x00\xf0" * 3840  # 160 ms each.
    a, b = segment("a", first), segment("b", second)
    # A late chunk and stop for the first segment must not disturb the second.
    await send(*a, b[0], a[1], a[2], *b[1:])
    split = play()
    assert all(any(frame) for frame in split[:16])

    c = segment("c", first)
    await send(*c, {"event_type": "output.interrupted"}, c[1], a[1])
    assert output.snapshot().active_handle is None and not output.snapshot().queued_ms
    await send(*segment("d", first + second))
    assert play() == split
    await wait_until(lambda: output.snapshot().speech_state == "idle")
    await session.close("idle")
    await output.stop()


async def test_gate_closed_during_begin_flushes_without_playing(window):
    session = await window.open()
    output = window.output
    begin = output.begin.side_effect

    def begin_then_close(*args, **kwargs):
        handle = begin(*args, **kwargs)
        session.gate_close_sync()
        return handle

    output.begin.side_effect = begin_then_close
    await window.server.send(APPEND)
    await window.server.send({"event_type": "output.transcript.delta", "text": "done"})
    await window.wait_for(TranscriptDeltaEvent)
    output.flush.assert_called_once()
    output.enqueue.assert_not_called()
    await session.close("idle")


async def test_interrupted_and_inline_audio(window):
    session = await window.open()
    for event in [
        {"event_type": "output.audio.start", "stream_id": "a"},
        {"event_type": "output.audio.append", "data": "AQI="},  # No stream ID.
        {"event_type": "output.interrupted"},
        APPEND | {"data": "BQY="},  # A delayed frame from the interrupted stream.
        {"event_type": "output.audio.start", "stream_id": "a"},
        APPEND,  # An explicit start can reuse the same ID.
        {
            "event_type": "step.delta",
            "index": 1,
            "delta": {"type": "text", "text": "ignored"},
        },
        {
            "event_type": "step.delta",
            "index": 2,
            "delta": {"type": "audio", "data": "AwQ="},
        },
        {"event_type": "output.audio.stop", "stream_id": "a"},
        {"event_type": "output.interrupted"},  # Its end may still be playing.
        {"event_type": "output.transcript.delta", "text": "done"},
    ]:
        await window.server.send(event)
    await window.wait_for(TranscriptDeltaEvent)
    first = PlaybackStreamHandle("gemini-45-1", 1, (24000, 1), OutputProfile.LIVE)
    second = replace(first, token=2)
    assert window.output.method_calls == [
        call.begin(first.stream_id, (24000, 1), profile=OutputProfile.LIVE),
        call.enqueue(first, b"\x01\x02"),
        call.flush(first),
        call.begin(second.stream_id, (24000, 1), profile=OutputProfile.LIVE),
        call.enqueue(second, b"\x01\x02"),
        call.enqueue(second, b"\x03\x04"),
        call.flush(second),
    ]
    await session.close("idle")


@pytest.mark.parametrize(
    "stage", ["before", "creating", "connecting", "ready", "task_cancel"]
)
async def test_open_cancellation(window, stage):
    server = window.server
    if stage == "before":
        window.signal.cancel(quarantine=True)
    if stage in ("creating", "task_cancel"):
        server.allow_create.clear()
    if stage == "connecting":
        server.allow_connected.clear()
    opening = asyncio.create_task(window.open(ready=lambda: stage != "ready"))
    if stage in ("creating", "task_cancel"):
        await asyncio.wait_for(server.create_received.wait(), 3)
        if stage == "task_cancel":
            opening.cancel()
            await asyncio.sleep(0)
        else:
            window.signal.cancel("consent_revoked", quarantine=True)
        server.allow_create.set()
    if stage == "connecting":
        await server.wait_for("interaction.connect")
        window.signal.cancel(quarantine=True)
    expected = (
        asyncio.CancelledError if stage == "task_cancel" else WindowOpenCancelledError
    )
    with pytest.raises(expected) as exc:
        await asyncio.wait_for(opening, 3)
    (closed,) = window.of_type(WindowClosedEvent)
    if stage != "task_cancel":
        assert exc.value.result is closed.result
    assert not closed.result.finalized
    assert closed.result.quarantined == (stage not in ("ready", "task_cancel"))
    assert not server.of_type(AUDIO) and not server.of_type("interaction.disconnect")
    if stage == "before":
        assert not server.creates and not server.connections
    elif stage in ("creating", "task_cancel"):
        assert server.cancels == ["int_1"] and not server.connections
    else:
        assert len(server.of_type("interaction.cancel")) == 1
        assert server.connections[0].closed


async def test_history_is_silent_text_and_google_stores_nothing(window):
    """Google refuses a duplex session with `store`, and would answer spoken input."""
    session = await window.open(HISTORY)
    (body,) = window.server.creates
    assert body["store"] is False and "previous_interaction_id" not in body
    assert body["input_mode"] == "silent"
    assert body["input"].splitlines()[1:-1] == [
        "Context: briefly",
        "User: hello",
        "Assistant: hi",
    ]
    result = await session.close("idle")
    assert result.finalized and not result.stored


async def test_preroll_then_steady_state(window):
    session = await window.open()
    chunks = [i.to_bytes(2, "little") * 640 for i in range(251)]
    for chunk in chunks:
        assert session.push(chunk)
    await window.server.wait_for(AUDIO, len(chunks))
    assert [
        base64.b64decode(frame["data"]) for frame in window.server.of_type(AUDIO)
    ] == chunks
    assert all(session.push(b"ab") for _ in range(64))
    assert not session.push(b"cd")
    await session.close("idle")


async def test_thread_safe_gate(window):
    session = await window.open()
    server = window.server
    loop_thread = threading.get_ident()
    threads = []
    window.output.flush.side_effect = lambda handle: threads.append(
        threading.get_ident()
    )
    await server.send(APPEND)
    await server.send({"event_type": "output.audio.stop", "stream_id": "a"})
    await server.send({"event_type": "output.transcript.delta", "text": "first"})
    await window.wait_for(TranscriptDeltaEvent)

    # Join before yielding so the writer cannot drain the queued chunk.
    assert session.push(b"ab")
    thread = threading.Thread(
        target=session.gate_close_sync, kwargs={"quarantine": True}
    )
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive() and not session.push(b"cd")
    session.gate_close_sync()
    await server.send(APPEND | {"stream_id": "late"})
    await server.send({"event_type": "output.transcript.delta", "text": "second"})
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert threads == [loop_thread]
    window.output.enqueue.assert_called_once()
    window.output.flush.assert_called_once_with(window.output.enqueue.call_args.args[0])
    result = await session.close("consent_revoked")
    assert result.quarantined and not result.finalized
    assert [f["event_type"] for f in server.frames] == [
        "interaction.connect",
        "interaction.cancel",
    ]


async def test_function_health_and_expiry(window):
    server = window.server
    session = await window.open()
    for event in [
        {"event_type": "media.standby", "reason": "idle_timeout"},
        {"event_type": "media.active", "reason": "client_input"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": session.session_id,
            "status": "in_progress",
        },
        {
            "event_type": "function_call",
            "call_id": "c",
            "name": "weather",
            "arguments": {"city": "Tokyo"},
        },
    ]:
        await server.send(event)
    assert await window.wait_for(ToolBatchRequestedEvent) == ToolBatchRequestedEvent(
        45, 1, "c", None, None, (ToolCall("c", "weather", '{"city": "Tokyo"}'),)
    )
    outputs = (ToolOutput("c", "sunny"),)
    assert not await session.submit_tool_outputs(
        "c", outputs, can_publish=lambda: False
    )
    for sent in (True, False):  # Only once.
        assert sent is await session.submit_tool_outputs(
            "c", outputs, can_publish=lambda: True
        )
    assert await server.wait_for("function_result") == {
        "event_type": "function_result",
        "call_id": "c",
        "name": "weather",
        "is_error": False,
        "result": "sunny",
    }
    await server.send(
        {"event_type": "error", "error": {"code": "bad", "message": "sensitive"}}
    )
    await server.send({"event_type": "future.event"})
    await server.send({"event_type": "interaction.requires_reconnection"})
    result = (await window.wait_for(WindowClosedEvent)).result
    assert (
        result.local_reason == "expired" and result.finalized and not result.quarantined
    )
    assert window.of_type(WindowHealthEvent) == [
        WindowHealthEvent(45, 1, "error", "bad"),
        WindowHealthEvent(45, 1, "unknown_event", "future.event"),
        WindowHealthEvent(45, 1, "error", "requires_reconnection"),
    ]


async def test_completion_timeout_aborts(window):
    window.config = replace(window.config, close_timeout_s=0.1)
    window.server.allow_completed.clear()
    session = await window.open()
    result = await session.close("idle")
    assert not result.finalized and result.error == "TimeoutError"
    assert [f["event_type"] for f in window.server.frames] == [
        "interaction.connect",
        "interaction.complete",
        "interaction.cancel",
    ]
    assert window.server.connections[0].closed
    assert not window.of_type(WindowHealthEvent)


async def test_cancelled_close_waiter_and_late_quarantine(window):
    window.server.allow_completed.clear()
    session = await window.open()
    waiter = asyncio.create_task(session.close("idle"))
    await window.server.wait_for("interaction.complete")
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    result = await session.close("consent_revoked", quarantine=True)
    assert result.quarantined and not result.finalized and result.error is None
    assert result.local_reason == "idle"
    assert len(window.server.of_type("interaction.cancel")) == 1
    assert window.of_type(WindowClosedEvent) == [WindowClosedEvent(45, 1, result)]


async def test_hangup_while_opening_opens_nothing_else(window):
    window.server.allow_connected.clear()
    opening = asyncio.create_task(window.open(HISTORY))
    await window.server.wait_for("interaction.connect")
    window.signal.cancel("user_hangup")
    with pytest.raises(WindowOpenCancelledError) as error:
        await opening
    assert error.value.result.local_reason == "user_hangup"
    assert not error.value.result.quarantined
    assert len(window.server.creates) == 1
    assert len(window.server.of_type("interaction.cancel")) == 1


async def test_missing_acknowledgement_aborts_billed_interaction(window):
    window.config = replace(window.config, start_timeout_s=0.25)
    window.server.allow_connected.clear()
    with pytest.raises(TimeoutError):
        await window.open()
    assert [frame["event_type"] for frame in window.server.frames] == [
        "interaction.connect",
        "interaction.cancel",
    ]
    assert window.server.connections[0].closed


@pytest.mark.parametrize(
    "kind", ["interaction.cancelled", "interaction.canceled", "eof"]
)
async def test_remote_abort(window, kind):
    session = await window.open()
    if kind == "eof":
        await window.server.drop()
    else:
        await window.server.send(
            {"event_type": kind, "usage": {"total_audio_seconds": 4}}
        )
    result = (await window.wait_for(WindowClosedEvent)).result
    assert not result.finalized and result is await session.close("idle")
    assert len(window.of_type(WindowClosedEvent)) == 1
    if kind == "eof":
        assert window.of_type(WindowHealthEvent) == [
            WindowHealthEvent(45, 1, "eof_without_closed")
        ]
        assert result.server_reason is None and window.server.cancels == ["int_1"]
    else:
        assert result.server_reason == "cancelled" and result.usage_seconds == 4
        assert not window.of_type(WindowHealthEvent)


async def test_shutdown_suppresses_callbacks_and_fences_audio(window):
    session = await window.open()
    window.provider.suppress_callbacks()
    assert not session.push(b"ab")
    await window.provider.aclose()
    assert window.server.connections[0].closed
    assert not window.of_type(WindowClosedEvent)
    with pytest.raises(AIConnectionError):
        await window.open()


async def test_fresh_create_timeout_reaps_late_interaction(window):
    """B1 regression (R1): a fresh create() that completes after start_timeout_s is reaped via HTTP cancel."""
    window.config = replace(window.config, start_timeout_s=0.15)
    window.server.allow_create.clear()
    with pytest.raises(TimeoutError):
        await window.open()
    assert len(window.server.creates) == 1
    assert window.server.cancels == []
    # Now the slow POST finally returns int_1: the reaper must cancel it!
    window.server.allow_create.set()
    assert await window.server.wait_for_cancel(1) == "int_1"
    assert window.server.cancels == ["int_1"]


async def test_activate_is_monotonic_after_quarantine(window):
    """N5 regression: activate() cannot reopen a quarantined session gate."""
    session = await window.open()
    session.gate_close_sync(quarantine=True)
    session.activate()
    assert not session.push(b"ab")
    await session.close("consent_revoked", quarantine=True)


async def test_a_long_task_leaves_the_result_to_its_card(window, monkeypatch):
    """The duplex model invents a result if it waits too long for one."""
    monkeypatch.setattr(duplex_session, "TOOL_WAIT_S", 0.05)
    session = await window.open()
    call = {"event_type": "function_call", "name": "run_task", "arguments": {}}
    await window.server.send({**call, "call_id": "quick"})
    await window.wait_for(ToolBatchRequestedEvent)
    assert await session.submit_tool_outputs(
        "quick", (ToolOutput("quick", "Done"),), can_publish=lambda: True
    )
    await window.server.send({**call, "call_id": "long"})
    assert await window.wait_for(DelegationFinishedEvent) == DelegationFinishedEvent(
        45, 1, "long", None, "expired"
    )
    await window.server.wait_for("function_result", 2)
    assert not await session.submit_tool_outputs(
        "long", (ToolOutput("long", "Done"),), can_publish=lambda: True
    )
    session.finish_client_delegation("long")
    await asyncio.sleep(0.05)
    assert [
        (frame["call_id"], frame["result"])
        for frame in window.server.of_type("function_result")
    ] == [("quick", "Done"), ("long", NO_RESULT)]


async def test_a_withdrawal_ends_the_wait_for_a_task(window, monkeypatch):
    monkeypatch.setattr(duplex_session, "TOOL_WAIT_S", 0.05)
    session = await window.open()
    await window.server.send(
        {
            "event_type": "function_call",
            "call_id": "c",
            "name": "run_task",
            "arguments": {},
        }
    )
    await window.wait_for(ToolBatchRequestedEvent)
    session.gate_close_sync()
    await asyncio.sleep(0.1)
    assert not window.server.of_type("function_result")
    assert not window.of_type(DelegationFinishedEvent)


async def test_a_function_step_is_not_reported_twice(window):
    await window.open()
    for index, kind in enumerate(("function_call", "google_search_call")):
        step = {"type": kind, "id": kind, "arguments": {}}
        if kind == "function_call":
            step["name"] = "run_task"
        await window.server.send(
            {"event_type": "step.start", "index": index, "step": step}
        )
    await window.wait_for(DelegationStartedEvent)
    assert [e.target for e in window.of_type(DelegationStartedEvent)] == [
        "google_search_call"
    ]
