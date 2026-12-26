"""Gemini Live 1 (`gemini-live-1`) contract and lifecycle tests via the real SDK."""

import asyncio
import base64
import threading
from dataclasses import replace
from typing import get_args
from unittest.mock import AsyncMock, Mock, call

import pytest
import pytest_asyncio
from google.genai import interactions
from google.genai.interactions import APIWebSocketError, InteractionWebSocketConnection

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityMessage,
    ContinuityPlan,
    ReplyFinishedEvent,
    ToolBatchRequestedEvent,
    ToolCall,
    ToolOutput,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowHealthEvent,
    WindowOwner,
    WindowStartedEvent,
)
from src.ai_services.interface import (
    LiveProvider,
    ManualTurnSession,
    TaskWindowSession,
)
from src.ai_services.local_tools import NO_RESULT
from src.ai_services.providers.window_provider import WindowOpenCancelledError
from src.ai_services.providers.gemini_live.config import (
    GEMINI_LIVE_1_CAPABILITIES,
    GeminiLiveSettings,
)
from src.ai_services.providers.gemini_live.provider import (
    GeminiLiveProvider,
)
from src.ai_services.providers.gemini_live import turn_session
from src.ai_services.providers.gemini_live.config import build_create_params
from src.audio.contracts import OutputPort, OutputProfile, PlaybackStreamHandle
from src.config.config import Config
from src.bot.session.live_window import classify_open_error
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


def audio(stream: str, pcm: bytes = b"\x01\x02") -> list[dict]:
    data = base64.b64encode(pcm).decode("ascii")
    return [
        {"event_type": "output.audio.start", "stream_id": stream},
        {"event_type": "output.audio.append", "stream_id": stream, "data": data},
    ]


def said(tid: str, source: str, *texts: str, stop: bool = True) -> list[dict]:
    kind = "output.transcript."
    events: list[dict] = [
        {"event_type": kind + "start", "transcript_id": tid, "source": source}
    ]
    for text in texts:
        events.append(
            {
                "event_type": kind + "delta",
                "transcript_id": tid,
                "text": text,
                "transcription_type": "final",
            }
        )
    if stop:
        events.append({"event_type": kind + "stop", "transcript_id": tid})
    return events


def status(value: str) -> dict:
    return {
        "event_type": "interaction.status_update",
        "interaction_id": "int_1",
        "status": value,
    }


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
        self.stream_ended = asyncio.Event()
        self.output.end_stream.side_effect = lambda handle: self.stream_ended.set()
        self.output.flush.return_value = 0
        self.output.get_played_ms.return_value = 1_000_000  # All of it.
        self.output.stream_overflowed.return_value = False
        self.output.snapshot.side_effect = lambda: Mock(active_handle=self.playing)
        self.playing: PlaybackStreamHandle | None = None
        self.signal = AttemptCancelSignal()
        self.events: list[object] = []
        self.changed = asyncio.Event()
        self.provider: GeminiLiveProvider | None = None

    def emit(self, event: object) -> None:
        self.events.append(event)
        self.changed.set()

    def of_type(self, cls: type) -> list:
        return [event for event in self.events if isinstance(event, cls)]

    @property
    def said(self) -> list[tuple[str, str]]:
        return [(e.role, e.delta) for e in self.of_type(TranscriptDeltaEvent)]

    @property
    def writes(self) -> list:
        """Output calls, without the reads."""
        reads = ("get_played_ms", "snapshot", "stream_overflowed")
        return [c for c in self.output.method_calls if c[0] not in reads]

    async def ask(self):
        """Open a push-to-talk window and send one short question."""
        session = await self.open()
        assert session.push(b"\x01\x00" * 640)
        assert session.end_utterance() is True
        await self.server.wait_for(ACTIVITY_END)
        return session

    async def send(self, *events: dict) -> None:
        for event in events:
            await self.server.send(event)

    async def heard(self, played_ms: int) -> None:
        """Let playback of the active stream reach `played_ms`."""
        self.playing = self.output.begin.call_args and PlaybackStreamHandle(
            self.output.begin.call_args.args[0],
            self.output.begin.call_count,
            (24000, 1),
            OutputProfile.TURN,
        )
        self.output.get_played_ms.return_value = played_ms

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
            self.provider = GeminiLiveProvider(self.config)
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
    assert settings.capabilities == GEMINI_LIVE_1_CAPABILITIES
    assert settings.capabilities.input_format == (16000, 1)
    assert settings.capabilities.output_format == (24000, 1)
    assert settings.capabilities.interruption_signal == "server_event"
    assert settings.capabilities.continuity == "none"
    assert settings.capabilities.manual_turns is True
    assert settings.capabilities.turn_boundaries is True

    settings.validate()
    with pytest.raises(ConfigurationError, match="GEMINI_REALTIME_MODEL_NAME"):
        replace(settings, model=" ").validate()

    provider = GeminiLiveProvider(settings)
    assert isinstance(provider, LiveProvider) and isinstance(provider, LiveProvider)
    assert provider.capabilities == GEMINI_LIVE_1_CAPABILITIES
    assert provider.processing_audio_format == (16000, 1)
    assert provider.response_audio_format == (24000, 1)
    provider.validate_ready()
    for field_name in ("api_key", "model"):
        with pytest.raises(ConfigurationError):
            GeminiLiveProvider(replace(settings, **{field_name: " "})).validate_ready()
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
    assert window.writes == [
        call.begin("seg1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(handle, seg1_pcm),
        call.enqueue(handle, seg2_pcm),
        call.end_stream(handle),
    ]
    assert window.of_type(TranscriptDeltaEvent) == [
        TranscriptDeltaEvent(9, 1, "user", "weather in Tokyo", None, None),
        TranscriptDeltaEvent(
            9, 1, "assistant", "Checking now. It is sunny.", None, None
        ),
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
    assert window.writes == [
        call.begin("s1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h1, b"\x01\x02"),
        call.end_stream(h1),
        call.begin("s2", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h2, b"\x01\x02"),
        call.end_stream(h2),
    ]
    await session.close("idle")


@pytest.mark.parametrize(
    "played_ms, expected",
    [
        (None, []),
        (0, []),
        (100, [("assistant", "one two")]),
        (200, [("assistant", "one two three four")]),
    ],
)
async def test_interruption_keeps_only_what_was_heard(window, played_ms, expected):
    session = await window.open(owner=WAKE_OWNER)
    burst = b"\x07\x00" * 4800  # 200 ms of 24 kHz mono PCM16.
    window.output.flush.return_value = played_ms
    late = audio("a1")[1]
    await window.send(
        *said("u1", "user", "count"),
        *audio("a1", burst),
        *said("m1", "model", "one two three four", stop=False),
        {"event_type": "output.interrupted"},
        late,
        {
            "event_type": "output.transcript.delta",
            "transcript_id": "m1",
            "text": "never played",
            "transcription_type": "final",
        },
        {"event_type": "output.transcript.stop", "transcript_id": "m1"},
        *said("u2", "user", "stop"),
        *audio("a2", b"\x03\x04"),
        *said("m2", "model", "OK."),
        status("idle"),
    )
    await window.wait_for(TranscriptDeltaEvent, 3 + len(expected))
    assert window.said == [
        ("user", "count"),
        *expected,
        ("user", "stop"),
        ("assistant", "OK."),
    ]
    h1 = PlaybackStreamHandle("a1", 1, (24000, 1), OutputProfile.TURN)
    h2 = PlaybackStreamHandle("a2", 2, (24000, 1), OutputProfile.TURN)
    assert window.writes == [
        call.begin("a1", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h1, burst),
        call.flush(h1),
        call.begin("a2", (24000, 1), profile=OutputProfile.TURN),
        call.enqueue(h2, b"\x03\x04"),
        call.end_stream(h2),
    ]
    assert window.of_type(ReplyFinishedEvent) == []
    await session.close("idle")


async def test_next_answer_replaces_one_that_still_plays(window):
    """The model answers faster than it plays, so its next turn can come early."""
    session = await window.open(owner=WAKE_OWNER)
    window.output.flush.return_value = 100
    await window.heard(0)
    window.output.begin.side_effect = lambda stream, fmt, profile: (
        setattr(
            window, "playing", handle := PlaybackStreamHandle(stream, 1, fmt, profile)
        )
        or (handle)
    )
    # The same stream name again: its audio must not count as a late frame.
    await window.send(
        *said("u1", "user", "count"),
        *audio("a", b"\x07\x00" * 4800),
        *said("m1", "model", "one two three four"),
        status("idle"),
    )
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    await window.heard(100)
    await window.send(
        *said("u2", "user", "stop"),
        *audio("a", b"\x03\x04"),
    )
    await window.wait_for(TranscriptDeltaEvent, 3)
    async with asyncio.timeout(3):
        while window.output.enqueue.call_count < 2:
            window.audio_enqueued.clear()
            await window.audio_enqueued.wait()
    assert window.said == [
        ("user", "count"),
        ("assistant", "one two"),  # Heard before the next question.
        ("user", "stop"),
    ]
    window.output.flush.assert_called_once()
    await session.close("idle")


async def test_answer_is_reported_while_it_plays_and_finishes_with_it(window):
    session = await window.ask()
    await window.send(*audio("a1", b"\x07\x00" * 4800))
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)
    await window.heard(100)
    await window.send(
        *said("u1", "user", "count"),
        *said("m1", "model", "one two three four"),
        status("idle"),
    )
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert window.said == [("user", "count"), ("assistant", "one two")]
    assert window.of_type(ReplyFinishedEvent) == []
    await window.heard(200)
    await window.wait_for(ReplyFinishedEvent)
    assert window.said[2:] == [("assistant", " three four")]
    assert (await session.close("answered")).finalized is True


async def test_stopped_playback_finishes_without_claiming_the_rest(window):
    session = await window.ask()
    await window.send(*audio("a1", b"\x07\x00" * 4800))
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)
    await window.heard(100)
    window.playing = None
    await window.send(
        *said("u1", "user", "count"),
        *said("m1", "model", "one two three four"),
        status("idle"),
    )
    await window.wait_for(ReplyFinishedEvent)
    assert window.said == [("user", "count"), ("assistant", "one two")]
    await session.close("answered")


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

    # The rest of the answer is not wanted, so the server stops at once.
    result = await session.close("ptt_released")
    assert result.finalized is False and result.quarantined is False
    assert len(server.of_type("interaction.cancel")) == 1
    assert server.of_type("interaction.complete") == []


@pytest.mark.parametrize(
    "events, detail",
    [
        (
            [{"event_type": "error", "error": {"code": "internal", "message": "x"}}],
            "internal",
        ),
        ([status("failed")], "failed"),
        ([status("budget_exceeded")], "budget_exceeded"),
        ([status("cancelled")], "cancelled"),
        ([*audio("part"), status("incomplete")], None),
        ([status("in_progress"), status("idle")], None),
    ],
)
async def test_failed_incomplete_and_empty_manual_answers(window, events, detail):
    session = await window.ask()
    # Whatever ends the answer, a late idle must not end it twice.
    await window.send(*events, status("idle"))
    await window.wait_for(ReplyFinishedEvent)
    await asyncio.sleep(0.05)
    assert len(window.of_type(ReplyFinishedEvent)) == 1
    health = [] if detail is None else [WindowHealthEvent(9, 1, "error", detail)]
    assert window.of_type(WindowHealthEvent) == health
    if health:
        assert window.events.index(health[0]) < window.events.index(
            ReplyFinishedEvent(9, 1)
        )
    assert window.output.end_stream.call_count == window.output.begin.call_count
    await session.close("answered")


async def test_connection_lost_before_any_answer_is_an_error(window):
    session = await window.ask()
    await window.server.drop()
    await window.wait_for(ReplyFinishedEvent)
    assert WindowHealthEvent(9, 1, "error", "eof") in window.events
    await session.close("answered")


@pytest.mark.parametrize("notice", [False, True])
async def test_an_answer_that_never_came_is_an_error(window, notice):
    session = await window.ask()
    if notice:
        await window.send({"event_type": "interaction.requires_reconnection"})
        await window.server.close_normal()
    else:
        await window.send({"event_type": "interaction.completed"})
    await window.wait_for(ReplyFinishedEvent)
    detail = "eof" if notice else "close_requested"
    assert window.of_type(WindowHealthEvent) == [
        WindowHealthEvent(9, 1, "error", detail)
    ]
    await session.close("answered")


@pytest.mark.parametrize("ending", ["eof", "completed"])
async def test_a_failed_microphone_write_lets_the_answer_play_out(
    window, ending, monkeypatch
):
    session = await window.open(owner=WAKE_OWNER)
    await window.send(
        *said("u1", "user", "count"),
        *audio("a", b"\x07\x00" * 4800),
        *said("m1", "model", "one two three four"),
    )
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)
    await window.heard(0)
    await window.send(status("idle"))
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    broken = AsyncMock(side_effect=RuntimeError("closed"))
    monkeypatch.setattr(InteractionWebSocketConnection, "send", broken)
    assert session.push(b"\x01\x00" * 640)
    await asyncio.sleep(0.05)
    if ending == "eof":
        await window.server.drop()
    else:
        await window.send({"event_type": "interaction.completed"})
    await asyncio.sleep(0.05)
    assert window.of_type(WindowClosedEvent) == []
    window.output.flush.assert_not_called()
    await window.heard(200)
    await window.wait_for(WindowClosedEvent)
    assert window.said[-1] == ("assistant", "one two three four")


async def test_connection_lost_after_the_answer_is_not_an_error(window):
    await window.ask()
    await window.send(status("in_progress"), status("idle"))
    await window.wait_for(ReplyFinishedEvent)
    await window.server.drop()
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.local_reason == "answered"
    assert WindowHealthEvent(9, 1, "error", "eof") not in window.events


async def test_hangup_during_playback_still_completes_the_interaction(window):
    session = await window.ask()
    await window.send(*audio("a1"))
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)
    await window.heard(0)
    await window.send(status("idle"))
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    assert (await session.close("user_hangup")).finalized is True
    window.output.flush.assert_called_once()


async def test_stream_name_may_be_used_again_after_an_interruption(window):
    session = await window.open(owner=WAKE_OWNER)
    await window.send(
        *audio("a"), {"event_type": "output.interrupted"}, *audio("a"), status("idle")
    )
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    assert window.output.enqueue.call_count == 2
    await session.close("idle")


async def test_idle_from_before_the_question_does_not_end_its_answer(window):
    session = await window.ask()
    await window.send(status("idle"))
    await asyncio.sleep(0.05)
    assert window.of_type(ReplyFinishedEvent) == []
    await window.send(
        status("in_progress"), *said("u1", "user", "hi"), *audio("a1"), status("idle")
    )
    await window.wait_for(ReplyFinishedEvent)
    window.output.begin.assert_called_once()
    await session.close("answered")


async def test_answer_waits_for_the_transcript_of_its_question(window):
    session = await window.ask()
    await window.send(*audio("a1"), *said("m1", "model", "Forty-two."), status("idle"))
    await window.send(*said("u1", "user", "What is ", "six times seven?", stop=False))
    await window.wait_for(TranscriptDeltaEvent, 2)
    await asyncio.sleep(0.05)
    assert [role for role, _ in window.said] == ["user", "user"]
    assert window.of_type(ReplyFinishedEvent) == []

    await window.send({"event_type": "output.transcript.stop", "transcript_id": "u1"})
    await window.wait_for(ReplyFinishedEvent)
    assert window.said == [
        ("user", "What is "),
        ("user", "six times seven?"),
        ("assistant", "Forty-two."),
    ]
    await session.close("answered")


async def test_a_short_answer_without_text_waits_for_an_open_question(window):
    session = await window.ask()
    await window.send(*said("u1", "user", stop=False), *audio("a1"), status("idle"))
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    await asyncio.sleep(0.05)
    assert window.of_type(ReplyFinishedEvent) == []
    await window.send(*said("u1", "user", "late question")[1:])
    await window.wait_for(ReplyFinishedEvent)
    assert window.said == [("user", "late question")]
    await session.close("answered")


async def test_missing_question_transcript_does_not_hold_the_answer_forever(
    window, monkeypatch
):
    monkeypatch.setattr(turn_session, "TRANSCRIPT_WAIT_S", 0.1)
    session = await window.ask()
    await window.send(*audio("a1"), *said("m1", "model", "Only this."), status("idle"))
    await window.wait_for(ReplyFinishedEvent)
    assert window.said == [("assistant", "Only this.")]
    await session.close("answered")


async def test_requires_reconnection_while_listening_closes_normally(window):
    await window.open(owner=WAKE_OWNER)
    await window.send({"event_type": "interaction.requires_reconnection"})
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.local_reason == "expired"
    assert closed.result.finalized is True
    assert window.of_type(WindowHealthEvent) == []


@pytest.mark.parametrize("owner", [PTT_OWNER, WAKE_OWNER])
@pytest.mark.parametrize("ending", ["idle", "eof"])
async def test_requires_reconnection_finishes_the_answer_first(window, ending, owner):
    if owner is PTT_OWNER:
        session = await window.ask()
    else:
        session = await window.open(owner=owner)
    start, first = audio("a1")
    await window.send(*said("u1", "user", "hi"), start, first)
    await asyncio.wait_for(window.audio_enqueued.wait(), 2)
    await window.heard(0)
    await window.send(
        {"event_type": "interaction.requires_reconnection"},
        audio("a1", b"\x03\x04")[1],
        *said("m1", "model", "hello"),
    )
    if ending == "idle":
        await window.send(status("idle"))
    elif ending == "eof":
        await window.server.close_normal()
    await asyncio.wait_for(window.stream_ended.wait(), 2)
    # The caller goes on talking, into a connection that no longer listens.
    session.push(b"\x02\x00" * 640)
    await asyncio.sleep(0.05)
    assert window.of_type(WindowClosedEvent) == []  # The answer still plays.
    assert window.of_type(ReplyFinishedEvent) == []

    await window.heard(1000)
    if owner is PTT_OWNER:
        await window.wait_for(ReplyFinishedEvent)
        result = await session.close("answered")
    else:
        result = (await window.wait_for(WindowClosedEvent)).result
        assert result.local_reason == "expired"
    assert window.said == [("user", "hi"), ("assistant", "hello")]
    # An answer that never ended may be cut short, and its owner is told.
    cut = ending == "eof" and owner is PTT_OWNER
    assert window.of_type(WindowHealthEvent) == (
        [WindowHealthEvent(9, 1, "error", "eof")] if cut else []
    )
    window.output.flush.assert_not_called()
    if ending == "eof":
        assert await window.server.wait_for_cancel(1) == "int_1"
    else:
        assert result.finalized is True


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
    window.output.end_stream.assert_called_once()
    result = await session.close("answered")
    assert len(window.of_type(ReplyFinishedEvent)) == 1

    if kind == "interaction.completed":
        assert result.finalized is True
        assert window.of_type(WindowHealthEvent) == []
    elif kind == "interaction.cancelled":
        assert result.server_reason == "cancelled"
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
    ("status_code", "category"),
    [(401, "auth"), (404, "not_found"), (429, "rate_limited"), (500, "connection")],
)
async def test_open_failure_keeps_the_http_status_for_the_advice(
    window, status_code, category
):
    window.server.fail_create_status = status_code
    with pytest.raises(AIConnectionError) as failed:
        await window.open()
    assert classify_open_error(failed.value) == category
    assert failed.value.__cause__ is None


async def test_withdrawal_before_the_request_starts_keeps_history_here(window):
    plan = replace(
        FRESH, mode="input", initial_input=(ContinuityMessage("user", "private"),)
    )
    window.provider = GeminiLiveProvider(window.config)
    opening = asyncio.create_task(window.open(plan=plan))

    def request_waits() -> bool:
        return any(
            task.get_coro().__qualname__.endswith("start.<locals>.create")
            for task in asyncio.all_tasks()
        )

    for _ in range(20):
        if request_waits():
            break
        await asyncio.sleep(0)
    assert request_waits() and not window.server.creates
    window.signal.cancel("consent_revoked", quarantine=True)
    with pytest.raises(WindowOpenCancelledError):
        await asyncio.wait_for(opening, 3)
    assert not window.server.creates and not window.server.cancels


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
        asyncio.CancelledError if stage == "task_cancel" else WindowOpenCancelledError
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
    session = await window.ask()
    await window.send(*audio("a1"), *said("m1", "model", "secret"), status("idle"))
    await asyncio.wait_for(window.stream_ended.wait(), 2)

    result = await session.close("consent_revoked", quarantine=True)
    await asyncio.sleep(0.05)
    assert result.quarantined is True and result.finalized is False
    assert window.said == [] and window.of_type(ReplyFinishedEvent) == []
    window.output.flush.assert_called_once()  # It was still playing.
    assert len(window.server.of_type("interaction.cancel")) == 1
    assert window.server.of_type("interaction.complete") == []

    session.activate()
    assert session.push(b"\x01\x00" * 640) is False
    assert session.end_utterance() is False


FUNCTION_CALL = {
    "event_type": "function_call",
    "call_id": "c1",
    "name": "run_task",
    "arguments": {"text": "整理 tidy"},
}
RESULT = (ToolOutput("c1", "Done"),)


def yes() -> bool:
    return True


async def calling(window, *before: dict, owner=PTT_OWNER):
    """A question whose answer is a tool call."""
    if owner is PTT_OWNER:
        session = await window.ask()
    else:
        session = await window.open(owner=owner)
    await window.send(status("in_progress"), *before, FUNCTION_CALL)
    await window.wait_for(ToolBatchRequestedEvent)
    return session


# The documentation does not say which status surrounds a call.
@pytest.mark.parametrize("pause", ["idle", "requires_action", None])
@pytest.mark.parametrize("resume", ["in_progress", None])
async def test_a_manual_answer_ends_after_the_result_was_spoken(window, pause, resume):
    session = await calling(window, *said("u", "user", "tidy up"))
    assert isinstance(session, TaskWindowSession)
    assert window.of_type(ToolBatchRequestedEvent) == [
        ToolBatchRequestedEvent(
            9,
            1,
            "c1",
            None,
            None,
            (ToolCall("c1", "run_task", '{"text": "整理 tidy"}'),),
        )
    ]
    if pause:
        await window.send(status(pause))
    await asyncio.sleep(0.05)
    assert not window.of_type(ReplyFinishedEvent)
    assert await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    assert await window.server.wait_for("function_result") == {
        "event_type": "function_result",
        "call_id": "c1",
        "name": "run_task",
        "is_error": False,
        "result": "Done",
    }
    await asyncio.sleep(0.05)
    assert not window.of_type(ReplyFinishedEvent)
    if resume:
        await window.send(status(resume))
    await window.send(*audio("a"), *said("m", "model", "It is done."), status("idle"))
    await window.wait_for(ReplyFinishedEvent)
    assert window.said == [("user", "tidy up"), ("assistant", "It is done.")]
    assert len(window.of_type(ReplyFinishedEvent)) == 1


@pytest.mark.parametrize("pause", ["idle", "requires_action"])
async def test_first_words_and_result_are_two_replies(window, pause, monkeypatch):
    # Nothing here has to wait for a transcript.
    monkeypatch.setattr(turn_session, "TRANSCRIPT_WAIT_S", 30)
    question = said("u", "user", "tidy up")
    session = await calling(
        window, *question, *audio("a"), *said("m1", "model", "On it.")
    )
    await window.send(status(pause))
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert not window.of_type(ReplyFinishedEvent)
    assert await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    await window.send(*audio("b"), *said("m2", "model", "Done."), status("idle"))
    await window.wait_for(ReplyFinishedEvent)
    assert window.said[1:] == [("assistant", "On it."), ("assistant", "Done.")]
    assert window.output.begin.call_count == 2


async def test_a_task_without_a_result_ends_the_manual_answer(window):
    session = await calling(window)
    await window.send(status("idle"))
    await asyncio.sleep(0.05)
    assert not await session.submit_tool_outputs(
        "c1", RESULT, can_publish=lambda: False
    )
    assert not window.of_type(ReplyFinishedEvent)
    session.finish_client_delegation("other")
    assert not window.of_type(ReplyFinishedEvent)
    session.finish_client_delegation("c1")
    session.finish_client_delegation("c1")
    assert len(window.of_type(ReplyFinishedEvent)) == 1
    await asyncio.sleep(0.05)
    assert not window.server.of_type("function_result")


async def test_a_pause_reported_before_its_call_does_not_end_the_answer(window):
    session = await window.ask()
    await window.send(status("in_progress"), status("requires_action"), FUNCTION_CALL)
    await window.wait_for(ToolBatchRequestedEvent)
    assert await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    await asyncio.sleep(0.05)
    assert not window.of_type(ReplyFinishedEvent)
    await window.send(*audio("a"), status("idle"))
    await window.wait_for(ReplyFinishedEvent)


async def test_cancelling_before_any_pause_ends_the_answer(window):
    session = await calling(window, *said("u", "user", "tidy up"))
    session.finish_client_delegation("c1")
    await window.wait_for(ReplyFinishedEvent)
    # The model goes on, but nobody waits for it.
    await window.send(status("in_progress"), *audio("a"), *said("m", "model", "Hm."))
    await window.send(status("idle"), *said("u2", "user", "late"))
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert window.said == [("user", "tidy up"), ("user", "late")]
    window.output.begin.assert_not_called()
    assert len(window.of_type(ReplyFinishedEvent)) == 1


async def test_a_call_after_the_task_was_stopped_is_ignored(window):
    session = await window.ask()
    await window.send(*said("u", "user", "tidy up"), *audio("a"))
    await window.audio_enqueued.wait()
    await window.heard(0)
    await window.send(FUNCTION_CALL)
    await window.wait_for(ToolBatchRequestedEvent)
    session.finish_client_delegation("c1")
    await window.send(FUNCTION_CALL | {"call_id": "c2"}, *said("u2", "user", "late"))
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert len(window.of_type(ToolBatchRequestedEvent)) == 1
    await window.heard(1000)
    await window.wait_for(ReplyFinishedEvent)


async def test_cancelling_while_the_first_words_play_lets_them_end(window):
    session = await window.ask()
    await window.send(*said("u", "user", "tidy up"), *audio("a"))
    await window.audio_enqueued.wait()
    await window.heard(0)
    await window.send(*said("m1", "model", "On it."), FUNCTION_CALL)
    await window.wait_for(ToolBatchRequestedEvent)
    session.finish_client_delegation("c1")
    late = said("m2", "model", "Something else.")
    await window.send(status("requires_action"), *late, *said("u2", "user", "late"))
    await window.wait_for(TranscriptDeltaEvent, 2)
    assert not window.of_type(ReplyFinishedEvent)
    await window.heard(1000)
    await window.wait_for(ReplyFinishedEvent)
    assert window.said[2:] == [("assistant", "On it.")]


@pytest.mark.parametrize("how", ["cancelled", "timeout"])
@pytest.mark.parametrize("owner", [PTT_OWNER, WAKE_OWNER])
async def test_a_result_given_up_during_its_write_settles_the_call(
    window, monkeypatch, how, owner
):
    session = await calling(window, owner=owner)
    await window.send(status("requires_action"))
    written, release = asyncio.Event(), asyncio.Event()
    send = InteractionWebSocketConnection.send

    async def hold(self, event):
        if event["event_type"] == "function_result":
            written.set()
            await release.wait()
        await send(self, event)

    monkeypatch.setattr(InteractionWebSocketConnection, "send", hold)
    allowed = True
    submit = asyncio.create_task(
        session.submit_tool_outputs("c1", RESULT, can_publish=lambda: allowed)
    )
    await written.wait()
    session.finish_client_delegation("c1")
    if how == "timeout":
        submit.cancel()
        await asyncio.gather(submit, return_exceptions=True)
        release.set()
    else:
        allowed = False
        release.set()
        assert not await submit
    await asyncio.sleep(0.05)
    assert len(window.of_type(ReplyFinishedEvent)) == (owner is PTT_OWNER)
    assert len(window.server.of_type("function_result")) == (how == "cancelled")


async def test_a_stopped_task_is_told_to_a_running_conversation(window):
    session = await calling(window, owner=WAKE_OWNER)
    session.finish_client_delegation("c1")
    assert (await window.server.wait_for("function_result"))["result"] == NO_RESULT
    assert not await session.submit_tool_outputs("c1", RESULT, can_publish=yes)


async def test_a_closed_gate_sends_no_result(window):
    session = await calling(window)
    session.gate_close_sync()
    assert not await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    session.finish_client_delegation("c1")
    await asyncio.sleep(0.05)
    assert not window.server.of_type("function_result")
    assert not window.of_type(ReplyFinishedEvent)


@pytest.mark.parametrize("sent", [False, True])
async def test_connection_lost_before_the_result_was_spoken(window, sent):
    session = await calling(window)
    await window.send(status("idle"))
    if sent:
        assert await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
        await window.server.wait_for("function_result")
    await window.server.close_normal()
    closed = await window.wait_for(WindowClosedEvent) if not sent else None
    if sent:
        # The answer is known to be missing. The caller closes the window.
        await window.wait_for(ReplyFinishedEvent)
        assert [e.kind for e in window.of_type(WindowHealthEvent)][0] == "error"
    else:
        assert closed.result.local_reason == "disconnect"


async def test_a_result_that_cannot_be_sent_closes_the_call(window, monkeypatch):
    session = await calling(window, owner=WAKE_OWNER)
    await window.send(status("idle"))
    await asyncio.sleep(0.05)
    monkeypatch.setattr(
        InteractionWebSocketConnection, "send", AsyncMock(side_effect=OSError("x"))
    )
    assert not await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.error == "OSError"


@pytest.mark.parametrize(
    "reaction",
    [
        [status("in_progress"), status("idle")],
        [*said("m", "model", "Done."), status("idle")],
        [{"event_type": "error", "error": {"code": "bad", "message": "x"}}],
        [status("failed")],
    ],
)
async def test_any_end_after_a_result_ends_the_manual_answer(window, reaction):
    session = await calling(window)
    await window.send(status("idle"))
    await asyncio.sleep(0.05)
    assert await session.submit_tool_outputs("c1", RESULT, can_publish=yes)
    await window.send(*reaction)
    await window.wait_for(ReplyFinishedEvent)


async def test_a_call_alone_counts_as_the_reaction(window):
    session = await window.ask()
    await window.send(FUNCTION_CALL, status("idle"))
    await window.wait_for(ToolBatchRequestedEvent)
    await asyncio.sleep(0.05)
    session.finish_client_delegation("c1")
    await window.wait_for(ReplyFinishedEvent)


async def test_connection_lost_while_the_first_words_play(window):
    await window.ask()
    await window.send(*audio("a"))
    await window.audio_enqueued.wait()
    await window.heard(0)
    await window.send(FUNCTION_CALL, status("idle"))
    await window.wait_for(ToolBatchRequestedEvent)
    await window.server.close_normal()
    await asyncio.sleep(0.1)
    assert not window.of_type(WindowClosedEvent)
    await window.heard(1000)
    closed = await window.wait_for(WindowClosedEvent)
    assert closed.result.local_reason == "disconnect"
