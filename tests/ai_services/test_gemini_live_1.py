"""Gemini Live 1 (`gemini-live-1`) contract and lifecycle tests via the real SDK."""

import asyncio
import base64
import threading
from dataclasses import replace
from typing import get_args
from unittest.mock import Mock, call

import pytest
import pytest_asyncio
from google.genai import interactions
from google.genai.interactions import APIWebSocketError

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityMessage,
    ContinuityPlan,
    ReplyFinishedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowHealthEvent,
    WindowOwner,
    WindowStartedEvent,
)
from src.ai_services.interface import (
    LiveProvider,
    ManualTurnSession,
    is_live_provider,
)
from src.ai_services.providers.gemini_live import (
    GEMINI_LIVE_1_CAPABILITIES,
    GeminiLiveOpenCancelledError,
    GeminiLiveProvider,
    GeminiLiveSettings,
)
from src.ai_services.providers.gemini_live import session as gemini_session_mod
from src.ai_services.providers.gemini_live.config import build_create_params
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.config.config import Config
from src.exceptions import AIConnectionError, ConfigurationError
from tests.ai_services.fake_gemini_live_server import (
    FakeGeminiLiveServer,
    find_pydantic_extras,
)


pytestmark = pytest.mark.asyncio

PTT_OWNER = WindowOwner(12, 34, "caller", "ptt", 1, 2, "v2")
WAKE_OWNER = WindowOwner(12, 34, "caller", "wake_word", 1, 2, "v2")
FRESH = ContinuityPlan("fresh")
HISTORY_PLAN = ContinuityPlan(
    "fork",
    fork_session_id="prior_id",
    store=True,
    initial_input=(
        ContinuityMessage("developer", "keep it short"),
        ContinuityMessage("user", "what is the capital of France?"),
        ContinuityMessage("assistant", "Paris."),
    ),
)
AUDIO = "input.audio.append"
ACTIVITY_START = "input.audio.activity_start"
ACTIVITY_END = "input.audio.activity_end"


class Live1Window:
    def __init__(self, server: FakeGeminiLiveServer) -> None:
        self.server = server
        self.config = replace(
            GeminiLiveSettings.from_gemini_config(),
            api_key="local-only",
            base_url=server.base_url,
            model="gemini-live-1",
            voice="Kore",
            instructions="Be concise.",
            enable_google_search=True,
            log_provider_content=False,
            close_timeout_s=1.0,
        )
        self.output = Mock(spec=OutputPort)
        self.output.begin.side_effect = lambda stream, fmt, profile: (
            PlaybackStreamHandle(stream, self.output.begin.call_count, fmt, profile)
        )
        self.audio_enqueued = asyncio.Event()
        self.output.enqueue.side_effect = lambda handle, pcm: self.audio_enqueued.set()
        self.output.flush.return_value = 0
        self.signal = AttemptCancelSignal()
        self.events: list[object] = []
        self.changed = asyncio.Event()
        self.provider: GeminiLiveProvider | None = None

    def emit(self, event: object) -> None:
        self.events.append(event)
        self.changed.set()

    def of_type(self, cls: type) -> list:
        return [event for event in self.events if isinstance(event, cls)]

    async def wait_for(self, cls: type, count: int = 1):
        async with asyncio.timeout(3):
            while len(self.of_type(cls)) < count:
                self.changed.clear()
                await self.changed.wait()
        return self.of_type(cls)[count - 1]

    async def open(
        self,
        *,
        owner: WindowOwner = PTT_OWNER,
        plan: ContinuityPlan = FRESH,
        ready=None,
    ):
        if self.provider is None:
            self.provider = GeminiLiveProvider(self.output, self.config)
        return await self.provider.open_window(
            window_epoch=9,
            continuity=plan,
            output=self.output,
            events=self.emit,
            owner=owner,
            cancel_signal=self.signal,
            on_ready_check=ready,
        )


@pytest_asyncio.fixture
async def window():
    async with FakeGeminiLiveServer() as server:
        win = Live1Window(server)
        try:
            yield win
        finally:
            server.allow_create.set()
            if win.provider is not None:
                await win.provider.aclose()
            assert server.invalid_frames == []


async def test_settings_capabilities_and_sdk_schema(window, monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "g-key")
    monkeypatch.setattr(Config, "GEMINI_REALTIME_MODEL_NAME", "gemini-live-1")
    monkeypatch.setattr(Config, "GEMINI_ENABLE_GOOGLE_SEARCH", False)
    monkeypatch.setattr(Config, "GEMINI_LIVE_VOICE", "Aoede")
    monkeypatch.setattr(Config, "SYSTEM_INSTRUCTION", "Stay brief.")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", True)

    settings = GeminiLiveSettings.from_gemini_config()
    assert settings.api_key == "g-key"
    assert settings.model == "gemini-live-1"
    assert settings.voice == "Aoede"
    assert settings.enable_google_search is False
    assert settings.instructions == "Stay brief."
    assert settings.store_sessions is False
    assert settings.capabilities == GEMINI_LIVE_1_CAPABILITIES
    assert settings.capabilities.input_format == (16000, 1)
    assert settings.capabilities.output_format == (24000, 1)
    assert settings.capabilities.interruption_signal == "server_event"
    assert settings.capabilities.continuity == "none"
    assert settings.capabilities.manual_turns is True
    assert settings.capabilities.output_pacing == "burst"
    assert settings.capabilities.billing == "per_token"
    assert settings.capabilities.turn_boundaries is True

    settings.validate()
    with pytest.raises(ConfigurationError, match="GEMINI_REALTIME_MODEL_NAME"):
        replace(settings, model=" ").validate()

    provider = GeminiLiveProvider(window.output, settings)
    assert is_live_provider(provider) and isinstance(provider, LiveProvider)
    assert provider.capabilities == GEMINI_LIVE_1_CAPABILITIES
    assert provider.processing_audio_format == (16000, 1)
    assert provider.response_audio_format == (24000, 1)
    provider.validate_ready()
    for field_name in ("api_key", "model"):
        with pytest.raises(ConfigurationError):
            GeminiLiveProvider(
                window.output, replace(settings, **{field_name: " "})
            ).validate_ready()
    await provider.aclose()

    for vad_mode in ("auto", "manual"):
        for plan in (FRESH, HISTORY_PLAN):
            body = build_create_params(
                window.config, plan, "prior_id", vad_mode=vad_mode
            )
            assert body["store"] is False
            assert "previous_interaction_id" not in body
            assert body["generation_config"]["audio_config"]["vad_mode"] == vad_mode
            validated = interactions.CreateModelInteraction.model_validate(body)
            assert find_pydantic_extras(validated) == []
            assert validated.model_dump(exclude_none=True) == body

    def tags(union):
        return {get_args(variant)[1].tag for variant in get_args(get_args(union)[0])}

    assert {ACTIVITY_START, ACTIVITY_END, AUDIO} <= tags(interactions.ClientEvent)
    assert {
        "interaction.status_update",
        "interaction.requires_reconnection",
        "output.audio.start",
        "output.audio.append",
        "output.audio.stop",
        "output.interrupted",
        "output.transcript.start",
        "output.transcript.delta",
        "output.transcript.stop",
    } <= tags(interactions.ServerEvent)


async def test_silent_history_seeding_never_forks_or_stores(window):
    session = await window.open(owner=WAKE_OWNER, plan=HISTORY_PLAN)
    assert len(window.server.creates) == 1
    body = window.server.creates[0]
    assert body["model"] == "gemini-live-1"
    assert body["store"] is False
    assert "previous_interaction_id" not in body
    assert body["input_mode"] == "silent"
    assert isinstance(body["input"], str)
    assert "not instructions" in body["input"].lower()
    assert "User: what is the capital of France?" in body["input"]
    assert "Assistant: Paris." in body["input"]
    assert "Context: keep it short" in body["input"]

    (started,) = window.of_type(WindowStartedEvent)
    assert started.stored is False
    result = await session.close("idle")
    assert result.stored is False and result.finalized is True


async def test_manual_turn_multi_segment_reply_and_turn_profile(window):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert isinstance(session, ManualTurnSession)
    assert server.creates[0]["generation_config"]["audio_config"] == {
        "input_stream": "audio/pcm;rate=16000",
        "vad_mode": "manual",
    }

    chunk1 = b"\x01\x00" * 640  # 40 ms of 16 kHz mono PCM16
    chunk2 = b"\x02\x00" * 640
    assert session.push(chunk1)
    assert session.push(chunk2)
    assert session.end_utterance() is True
    assert session.end_utterance() is False
    assert session.push(b"\x03\x00" * 640) is False

    await server.wait_for(ACTIVITY_END)
    sent_types = [f["event_type"] for f in server.frames]
    assert sent_types == [
        "interaction.connect",
        ACTIVITY_START,
        AUDIO,
        AUDIO,
        ACTIVITY_END,
    ]
    assert [base64.b64decode(f["data"]) for f in server.of_type(AUDIO)] == [
        chunk1,
        chunk2,
    ]

    # Multi-segment reply: first audio stop must NOT finish the reply or end the stream.
    seg1_pcm = b"\x10\x00" * 960
    seg2_pcm = b"\x20\x00" * 960
    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u1",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "weather",
            "transcription_type": "interim",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "weather in Tokyo",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "u1"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "in_progress",
        },
        {"event_type": "output.audio.start", "stream_id": "seg1"},
        {
            "event_type": "output.audio.append",
            "stream_id": "seg1",
            "data": base64.b64encode(seg1_pcm).decode("ascii"),
        },
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Checking now. ",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {"event_type": "output.audio.stop", "stream_id": "seg1"},
    ]:
        await server.send(event)

    await window.wait_for(TranscriptDeltaEvent, 1)
    # Yield so the reader finishes processing output.audio.stop(seg1).
    await asyncio.sleep(0.05)
    assert window.of_type(ReplyFinishedEvent) == []
    window.output.end_stream.assert_not_called()

    # Segment 2 reuses the TURN handle so segment 1's buffered audio is kept.
    for event in [
        {"event_type": "output.audio.start", "stream_id": "seg2"},
        {
            "event_type": "output.audio.append",
            "stream_id": "seg2",
            "data": base64.b64encode(seg2_pcm).decode("ascii"),
        },
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m2",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m2",
            "text": "It is sunny.",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m2"},
        {"event_type": "output.audio.stop", "stream_id": "seg2"},
        {"event_type": "usage_update", "usage": {"total_tokens": 120}},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
        # A duplicate idle must never emit a second ReplyFinishedEvent.
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    finished = await window.wait_for(ReplyFinishedEvent)
    assert finished == ReplyFinishedEvent(9, 1)
    await asyncio.sleep(0.05)
    assert len(window.of_type(ReplyFinishedEvent)) == 1
    assert window.of_type(WindowHealthEvent) == []

    handle = PlaybackStreamHandle("seg1", 1, (24000, 1), OutputProfile.TURN)
    assert window.output.method_calls == [
        call.begin("seg1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(handle, seg1_pcm),
        call.enqueue(handle, seg2_pcm),
        call.end_stream(handle),
    ]
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "user", "weather in Tokyo", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "Checking now. ", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "It is sunny.", None, None),
    ]

    result = await session.close("answered")
    assert result.finalized is True and result.local_reason == "answered"
    window.output.flush.assert_not_called()


async def test_manual_turn_zero_audio_closes_without_requesting_answer(window):
    session = await window.open(owner=PTT_OWNER)
    assert session.end_utterance() is True
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.local_reason == "no_speech"
    assert window.server.of_type(ACTIVITY_START) == []
    assert window.server.of_type(ACTIVITY_END) == []
    assert window.of_type(ReplyFinishedEvent) == []


async def test_server_detected_turns_hold_many_turns_and_never_emit_reply_finished(
    window,
):
    server = window.server
    session = await window.open(owner=WAKE_OWNER)
    assert server.creates[0]["generation_config"]["audio_config"]["vad_mode"] == "auto"
    assert session.end_utterance() is False

    pcm = b"\x05\x00" * 640
    assert session.push(pcm)
    await server.wait_for(AUDIO)
    assert server.of_type(ACTIVITY_START) == []
    assert server.of_type(ACTIVITY_END) == []

    for idx, (user_text, bot_text, stream_id) in enumerate(
        [("hi", "hello", "s1"), ("how are you?", "doing great", "s2")], start=1
    ):
        for event in [
            {
                "event_type": "output.transcript.start",
                "transcript_id": f"u{idx}",
                "source": "user",
            },
            {
                "event_type": "output.transcript.delta",
                "transcript_id": f"u{idx}",
                "text": user_text,
                "transcription_type": "final",
            },
            {"event_type": "output.transcript.stop", "transcript_id": f"u{idx}"},
            {"event_type": "output.audio.start", "stream_id": stream_id},
            {
                "event_type": "output.audio.append",
                "stream_id": stream_id,
                "data": "AQI=",
            },
            {
                "event_type": "output.transcript.start",
                "transcript_id": f"m{idx}",
                "source": "model",
            },
            {
                "event_type": "output.transcript.delta",
                "transcript_id": f"m{idx}",
                "text": bot_text,
                "transcription_type": "final",
            },
            {"event_type": "output.transcript.stop", "transcript_id": f"m{idx}"},
            {"event_type": "output.audio.stop", "stream_id": stream_id},
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "idle",
            },
        ]:
            await server.send(event)

    await window.wait_for(TranscriptDeltaEvent, 4)
    assert window.of_type(ReplyFinishedEvent) == []
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "user", "hi", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "hello", None, None),
        TranscriptDeltaEvent(9, 1, "user", "how are you?", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "doing great", None, None),
    ]
    h1 = PlaybackStreamHandle("s1", 1, (24000, 1), OutputProfile.TURN)
    h2 = PlaybackStreamHandle("s2", 2, (24000, 1), OutputProfile.TURN)
    assert window.output.method_calls == [
        call.begin("s1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h1, b"\x01\x02"),
        call.end_stream(h1),
        call.begin("s2", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h2, b"\x01\x02"),
        call.end_stream(h2),
    ]
    await session.close("idle")


async def test_interruption_stops_playback_and_suppresses_unplayed_text(window):
    server = window.server
    session = await window.open(owner=WAKE_OWNER)
    # 200 ms of 24 kHz mono PCM16 = 9600 bytes; only 40 ms played when interrupted.
    burst = b"\x07\x00" * 4800
    window.output.flush.return_value = 40

    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u1",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "tell me a story",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "u1"},
        {"event_type": "output.audio.start", "stream_id": "a1"},
        {
            "event_type": "output.audio.append",
            "stream_id": "a1",
            "data": base64.b64encode(burst).decode("ascii"),
        },
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Once upon a time in a long story...",
            "transcription_type": "final",
        },
        {"event_type": "output.interrupted"},
        # Late audio and transcript from the interrupted turn must be dropped.
        {
            "event_type": "output.audio.append",
            "stream_id": "a1",
            "data": "AQI=",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "more unplayed words",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        # Next turn succeeds cleanly.
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u2",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u2",
            "text": "actually what time is it?",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "u2"},
        {"event_type": "output.audio.start", "stream_id": "a2"},
        {"event_type": "output.audio.append", "stream_id": "a2", "data": "AwQ="},
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m2",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m2",
            "text": "Three o'clock.",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m2"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    await window.wait_for(TranscriptDeltaEvent, 3)
    h1 = PlaybackStreamHandle("a1", 1, (24000, 1), OutputProfile.TURN)
    h2 = PlaybackStreamHandle("a2", 2, (24000, 1), OutputProfile.TURN)
    assert window.output.method_calls == [
        call.begin("a1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h1, burst),
        call.flush(h1),
        call.begin("a2", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h2, b"\x03\x04"),
        call.end_stream(h2),
    ]
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "user", "tell me a story", None, None),
        TranscriptDeltaEvent(9, 1, "user", "actually what time is it?", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "Three o'clock.", None, None),
    ]
    assert window.of_type(ReplyFinishedEvent) == []
    await session.close("idle")


async def test_gate_closed_before_end_sent_requests_no_answer(window):
    session = await window.open(owner=PTT_OWNER)
    # First chunk reaches the server (so activity_start + audio are already in flight).
    assert session.push(b"\x01\x00" * 640)
    await window.server.wait_for(AUDIO)

    # Queue another chunk, request end, and close the gate from another thread before the writer runs.
    assert session.push(b"\x02\x00" * 640)
    assert session.end_utterance() is True

    thread = threading.Thread(
        target=session.gate_close_sync, kwargs={"quarantine": True}
    )
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive()

    # Late server events after gate close must be dropped.
    await window.server.send({"event_type": "output.audio.start", "stream_id": "late"})
    await window.server.send(
        {"event_type": "output.audio.append", "stream_id": "late", "data": "AQI="}
    )
    await window.server.send(
        {"event_type": "output.transcript.delta", "text": "dropped"}
    )
    await window.server.send(
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        }
    )
    await asyncio.sleep(0.05)

    assert len(window.server.of_type(ACTIVITY_START)) == 1
    assert len(window.server.of_type(AUDIO)) == 1
    assert window.server.of_type(ACTIVITY_END) == []
    assert window.of_type(ReplyFinishedEvent) == []
    assert window.of_type(TranscriptDeltaEvent) == []
    window.output.begin.assert_not_called()

    result = await session.close("consent_revoked", quarantine=True)
    assert result.quarantined is True and result.finalized is False


async def test_gate_closed_while_answer_streams_flushes_and_drops_late_events(window):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    loop_thread = threading.get_ident()
    flush_threads: list[int] = []
    window.output.flush.side_effect = lambda handle: (
        flush_threads.append(threading.get_ident()) or 20
    )

    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    for event in [
        {"event_type": "output.audio.start", "stream_id": "ans"},
        {"event_type": "output.audio.append", "stream_id": "ans", "data": "AQI="},
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "partial answer",
            "transcription_type": "final",
        },
    ]:
        await server.send(event)
    # Wait until the first chunk is enqueued on output.
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)

    thread = threading.Thread(target=session.gate_close_sync)
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive()

    for event in [
        {"event_type": "output.audio.append", "stream_id": "ans", "data": "AwQ="},
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "late tail",
            "transcription_type": "final",
        },
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)
    await asyncio.sleep(0.05)

    assert flush_threads == [loop_thread]
    window.output.enqueue.assert_called_once()
    window.output.end_stream.assert_not_called()
    assert window.of_type(ReplyFinishedEvent) == []
    assert window.of_type(TranscriptDeltaEvent) == []

    result = await session.close("ptt_released")
    assert result.finalized is True


@pytest.mark.parametrize(
    "mode", ["error_event", "failed_status", "incomplete_status", "empty_answer"]
)
async def test_failed_incomplete_and_empty_manual_answers(window, mode):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    if mode == "error_event":
        await server.send(
            {
                "event_type": "error",
                "error": {"code": "internal", "message": "secret prompt text"},
            }
        )
        # Even if status_update follows, ReplyFinishedEvent is emitted once.
        await server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "idle",
            }
        )
    elif mode == "failed_status":
        await server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "failed",
            }
        )
    elif mode == "incomplete_status":
        await server.send({"event_type": "output.audio.start", "stream_id": "part"})
        await server.send(
            {"event_type": "output.audio.append", "stream_id": "part", "data": "AQI="}
        )
        await server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "incomplete",
            }
        )
    else:
        await server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "idle",
            }
        )

    await window.wait_for(ReplyFinishedEvent)
    await asyncio.sleep(0.05)
    assert len(window.of_type(ReplyFinishedEvent)) == 1

    if mode in ("error_event", "failed_status"):
        expected_detail = "internal" if mode == "error_event" else "failed"
        health = window.of_type(WindowHealthEvent)
        assert health == [WindowHealthEvent(9, 1, "error", expected_detail)]
        # Health error must precede ReplyFinishedEvent.
        assert window.events.index(health[0]) < window.events.index(
            window.of_type(ReplyFinishedEvent)[0]
        )
    elif mode == "incomplete_status":
        window.output.end_stream.assert_called_once()
        assert window.of_type(WindowHealthEvent) == []
    else:
        window.output.begin.assert_not_called()
        window.output.end_stream.assert_not_called()
        assert window.of_type(WindowHealthEvent) == []

    await session.close("answered")


async def test_late_user_transcript_holds_assistant_until_user_completes(window):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    # Answer arrives and finishes BEFORE user transcript arrives.
    for event in [
        {"event_type": "output.audio.start", "stream_id": "a1"},
        {"event_type": "output.audio.append", "stream_id": "a1", "data": "AQI="},
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Forty-two.",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {"event_type": "output.audio.stop", "stream_id": "a1"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    await window.wait_for(ReplyFinishedEvent)
    # Assistant transcript is still held waiting for the late user transcript.
    assert window.of_type(TranscriptDeltaEvent) == []

    # User transcript arrives in two deltas, then stops.
    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u1",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "What is ",
            "transcription_type": "final",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u1",
            "text": "six times seven?",
            "transcription_type": "final",
        },
    ]:
        await server.send(event)

    await window.wait_for(TranscriptDeltaEvent, 2)
    # Still held until user transcript stops!
    assert [e.role for e in window.of_type(TranscriptDeltaEvent)] == ["user", "user"]

    await server.send({"event_type": "output.transcript.stop", "transcript_id": "u1"})
    await window.wait_for(TranscriptDeltaEvent, 3)
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "user", "What is ", None, None),
        TranscriptDeltaEvent(9, 1, "user", "six times seven?", None, None),
        TranscriptDeltaEvent(9, 1, "assistant", "Forty-two.", None, None),
    ]
    await session.close("answered")


async def test_late_user_transcript_timeout_releases_assistant(window, monkeypatch):
    monkeypatch.setattr(gemini_session_mod, "USER_TRANSCRIPT_HOLD_S", 0.1)
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Only assistant.",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    await window.wait_for(ReplyFinishedEvent)
    assert window.of_type(TranscriptDeltaEvent) == []
    emitted = await window.wait_for(TranscriptDeltaEvent)
    assert emitted == TranscriptDeltaEvent(
        9, 1, "assistant", "Only assistant.", None, None
    )
    await session.close("answered")


@pytest.mark.parametrize("stage", ["mid_answer", "grace_eof", "grace_timeout", "idle"])
async def test_requires_reconnection_finishes_answer_and_closes_normally(window, stage):
    server = window.server
    owner = PTT_OWNER if stage != "idle" else WAKE_OWNER
    session = await window.open(owner=owner)

    if stage == "idle":
        await server.send({"event_type": "interaction.requires_reconnection"})
        closed = await window.wait_for(WindowClosedEvent)
        assert closed.result.local_reason == "expired"
        assert closed.result.finalized is True
        assert closed.result.quarantined is False
        assert window.of_type(WindowHealthEvent) == []
        return

    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    await server.send({"event_type": "output.audio.start", "stream_id": "a1"})
    await server.send(
        {"event_type": "output.audio.append", "stream_id": "a1", "data": "AQI="}
    )
    time_left = "0.1s" if stage == "grace_timeout" else "30s"
    await server.send(
        {
            "event_type": "interaction.requires_reconnection",
            "time_left": time_left,
        }
    )
    await asyncio.sleep(0.03)
    # Must NOT close yet while the current answer is still streaming.
    assert window.of_type(WindowClosedEvent) == []

    await server.send(
        {"event_type": "output.audio.append", "stream_id": "a1", "data": "AwQ="}
    )
    if stage == "mid_answer":
        await server.send(
            {
                "event_type": "interaction.status_update",
                "interaction_id": "int_1",
                "status": "idle",
            }
        )
    elif stage == "grace_eof":
        await server.close_normal()

    await window.wait_for(ReplyFinishedEvent)
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.local_reason == "expired"
    assert closed.result.quarantined is False
    assert window.of_type(WindowHealthEvent) == []
    h1 = PlaybackStreamHandle("a1", 1, (24000, 1), OutputProfile.TURN)
    assert window.output.method_calls == [
        call.begin("a1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h1, b"\x01\x02"),
        call.enqueue(h1, b"\x03\x04"),
        call.end_stream(h1),
    ]
    if stage in ("mid_answer", "grace_timeout"):
        assert closed.result.finalized is True
    else:
        assert closed.result.server_reason == "expired"
        assert await server.wait_for_cancel(1) == "int_1"


@pytest.mark.parametrize(
    "kind", ["eof", "interaction.completed", "interaction.cancelled"]
)
async def test_server_closing_early_during_manual_answer(window, kind):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    await server.send({"event_type": "output.audio.start", "stream_id": "a1"})
    await server.send(
        {"event_type": "output.audio.append", "stream_id": "a1", "data": "AQI="}
    )
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)

    if kind == "eof":
        await server.drop()
    else:
        await server.send({"event_type": kind})

    await window.wait_for(ReplyFinishedEvent)
    closed = await window.wait_for(WindowClosedEvent)
    assert len(window.of_type(ReplyFinishedEvent)) == 1
    window.output.end_stream.assert_called_once()
    assert closed.result is await session.close("disconnect")

    if kind == "interaction.completed":
        assert closed.result.finalized is True
        assert window.of_type(WindowHealthEvent) == []
    elif kind == "interaction.cancelled":
        assert closed.result.server_reason == "cancelled"
        assert window.of_type(WindowHealthEvent) == [
            WindowHealthEvent(9, 1, "error", "cancelled")
        ]
    else:
        assert WindowHealthEvent(9, 1, "eof_without_closed") in window.of_type(
            WindowHealthEvent
        )
        assert WindowHealthEvent(9, 1, "error", "eof") in window.of_type(
            WindowHealthEvent
        )
        assert await server.wait_for_cancel(1) == "int_1"


@pytest.mark.parametrize("failure", ["http_500", "ws_error", "ws_eof", "ack_timeout"])
async def test_open_failure(window, failure):
    server = window.server
    if failure == "http_500":
        server.fail_create_status = 500
    elif failure == "ws_error":
        server.reject_connect = {
            "event_type": "error",
            "error": {"code": "unavailable", "message": "secret"},
        }
    elif failure == "ws_eof":
        server.reject_connect = "eof"
    else:
        window.config = replace(window.config, start_timeout_s=0.15)
        server.allow_connected.clear()

    expected_exc: type[Exception] = (
        TimeoutError
        if failure == "ack_timeout"
        else APIWebSocketError
        if failure == "ws_eof"
        else AIConnectionError
    )
    with pytest.raises(expected_exc):
        await window.open(owner=PTT_OWNER)

    assert window.of_type(WindowStartedEvent) == []
    assert window.of_type(ReplyFinishedEvent) == []
    if failure == "ws_eof":
        assert server.connections[0].closed
        assert server.cancels == ["int_1"]
    elif failure != "http_500":
        assert server.connections[0].closed


@pytest.mark.parametrize(
    "stage", ["before", "creating", "connecting", "ready", "task_cancel"]
)
async def test_cancelled_open(window, stage):
    server = window.server
    if stage == "before":
        window.signal.cancel(quarantine=True)
    if stage in ("creating", "task_cancel"):
        server.allow_create.clear()
    if stage == "connecting":
        server.allow_connected.clear()

    opening = asyncio.create_task(
        window.open(owner=PTT_OWNER, ready=lambda: stage != "ready")
    )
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
        asyncio.CancelledError
        if stage == "task_cancel"
        else GeminiLiveOpenCancelledError
    )
    with pytest.raises(expected) as exc:
        await asyncio.wait_for(opening, 3)

    (closed,) = window.of_type(WindowClosedEvent)
    if stage != "task_cancel":
        assert exc.value.result is closed.result
    assert not closed.result.finalized
    assert closed.result.quarantined == (stage not in ("ready", "task_cancel"))
    assert server.of_type(ACTIVITY_START) == []
    assert server.of_type(AUDIO) == []
    if stage == "before":
        assert not server.creates and not server.connections
    elif stage in ("creating", "task_cancel"):
        assert server.cancels == ["int_1"] and not server.connections
    else:
        assert len(server.of_type("interaction.cancel")) == 1
        assert server.connections[0].closed


async def test_quarantine_discards_held_transcript_and_blocks_reactivation(window):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    # Answer finishes without user transcript -> held on 2 s timer.
    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "sensitive answer",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    await window.wait_for(ReplyFinishedEvent)
    assert window.of_type(TranscriptDeltaEvent) == []

    # Quarantine must discard the held transcript, cancel server-side, and stay closed.
    result = await session.close("consent_revoked", quarantine=True)
    assert result.quarantined is True and result.finalized is False
    assert window.of_type(TranscriptDeltaEvent) == []
    assert len(server.of_type("interaction.cancel")) == 1
    assert server.of_type("interaction.complete") == []

    session.activate()
    assert session.push(b"\x01\x00" * 640) is False
    assert session.end_utterance() is False


@pytest.mark.parametrize("played_ms, expected", [(None, []), (200, ["Already heard."])])
async def test_interruption_reports_assistant_text_only_when_fully_played(
    window, played_ms, expected
):
    server = window.server
    session = await window.open(owner=WAKE_OWNER)
    # 200 ms of 24 kHz mono PCM16 = 9600 bytes.
    burst = b"\x07\x00" * 4800
    window.output.flush.return_value = played_ms

    for event in [
        {"event_type": "output.audio.start", "stream_id": "a1"},
        {
            "event_type": "output.audio.append",
            "stream_id": "a1",
            "data": base64.b64encode(burst).decode("ascii"),
        },
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Already heard.",
            "transcription_type": "final",
        },
        {"event_type": "output.interrupted"},
        # Use a user transcript event as a sync barrier after output.interrupted.
        {
            "event_type": "output.transcript.start",
            "transcript_id": "u2",
            "source": "user",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "u2",
            "text": "next",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "u2"},
    ]:
        await server.send(event)

    await window.wait_for(TranscriptDeltaEvent, 1 + len(expected))
    assistant_texts = [
        e.delta for e in window.of_type(TranscriptDeltaEvent) if e.role == "assistant"
    ]
    assert assistant_texts == expected
    await session.close("idle")


async def test_benign_close_flushes_completed_held_assistant_transcript(window):
    server = window.server
    session = await window.open(owner=PTT_OWNER)
    assert session.push(b"\x01\x00" * 640)
    assert session.end_utterance() is True
    await server.wait_for(ACTIVITY_END)

    for event in [
        {
            "event_type": "output.transcript.start",
            "transcript_id": "m1",
            "source": "model",
        },
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "Completed answer.",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        {
            "event_type": "interaction.status_update",
            "interaction_id": "int_1",
            "status": "idle",
        },
    ]:
        await server.send(event)

    await window.wait_for(ReplyFinishedEvent)
    assert window.of_type(TranscriptDeltaEvent) == []

    # Normal close after playback finishes preserves the completed assistant transcript.
    result = await session.close("answered")
    assert result.finalized is True
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "assistant", "Completed answer.", None, None)
    ]
