"""Phase 0 & Phase 1a contracts: OutputPort inversion, frozen audio types, telemetry, and config."""

from __future__ import annotations

import ast
import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.ai_services.providers.gemini.event_handler import (
    GeminiEventHandlerAdapter,
    TurnEndEvent,
    TurnMessageEvent,
    TurnStartEvent,
)
from src.ai_services.providers.openai.event_mapper import OpenAIEventHandlerAdapter
from src.audio.contracts import (
    CaptureIdentity,
    OutputPort,
    OutputProfile,
    OutputStateSnapshot,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.audio.playback import AudioPlaybackManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.config.config import Config, parse_positive_int_env
from src.exceptions import ConfigurationError
from src.utils.telemetry import TurnLatencyTracker


class FakeSyncOutputPort:
    """Minimal synchronous OutputPort with NO legacy async playback methods."""

    def __init__(self) -> None:
        self._next_token = 0
        self.live_tokens: dict[str, int] = {}
        self.chunks: dict[int, list[bytes]] = {}
        self.ended: set[int] = set()
        self.flushed: list[PlaybackStreamHandle | None] = []
        self.played_ms_by_id: dict[str, int] = {}

    def begin(
        self,
        stream_id: str,
        response_format: tuple[int, int],
        *,
        profile: OutputProfile = OutputProfile.TURN,
    ) -> PlaybackStreamHandle:
        self._next_token += 1
        token = self._next_token
        self.live_tokens[stream_id] = token
        self.chunks[token] = []
        self.played_ms_by_id[stream_id] = 0
        return PlaybackStreamHandle(stream_id, token, response_format, profile)

    def enqueue(self, handle: PlaybackStreamHandle, pcm: bytes) -> None:
        if self.live_tokens.get(handle.stream_id) == handle.token:
            self.chunks[handle.token].append(pcm)

    def end_stream(self, handle: PlaybackStreamHandle) -> None:
        if self.live_tokens.get(handle.stream_id) == handle.token:
            self.ended.add(handle.token)

    def flush(self, handle: PlaybackStreamHandle | None = None) -> int | None:
        self.flushed.append(handle)
        if handle is None:
            return None
        if self.live_tokens.get(handle.stream_id) != handle.token:
            return None
        self.live_tokens.pop(handle.stream_id, None)
        return self.played_ms_by_id.get(handle.stream_id, 0)

    def get_played_ms(self, stream_id: str) -> int | None:
        return self.played_ms_by_id.get(stream_id)

    def stream_overflowed(self, stream_id: str) -> bool:
        return False

    def is_playing_cue(self) -> bool:
        return False

    def prewarm_cue(self, cue_name: str = "start_recording") -> None:
        return None

    async def play_cue(self, cue_name: str) -> None:
        return None

    def on_owner_vad(self, event: OwnerVadChanged) -> None:
        return None

    def snapshot(self) -> OutputStateSnapshot:
        return OutputStateSnapshot("idle", None, 0.0, None, 0)

    def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


def test_ai_services_never_import_audio_playback_manager():
    """Phase 1a gate: src/ai_services/ depends strictly on OutputPort, never AudioPlaybackManager."""
    root = Path(__file__).resolve().parent.parent / "src" / "ai_services"
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "src.audio.playback":
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "src.audio.playback":
                        violations.append(f"{path.relative_to(root)}:{node.lineno}")
            elif isinstance(node, ast.Name) and node.id == "AudioPlaybackManager":
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert violations == []


def test_audio_playback_manager_conforms_to_sync_output_port():
    guild = SimpleNamespace(id=1, voice_client=None)
    pm = AudioPlaybackManager(guild)
    assert isinstance(pm, OutputPort)

    h1 = pm.begin("same-id", (24000, 1), profile=OutputProfile.TURN)
    pm.enqueue(h1, b"\x01\x02" * 10)
    h2 = pm.begin("same-id", (24000, 1), profile=OutputProfile.TURN)
    assert h1.token != h2.token

    # Stale handle operations must not touch h2's stream.
    pm.enqueue(h1, b"stale")
    pm.end_stream(h1)
    assert pm.flush(h1) is None

    pm.enqueue(h2, b"fresh")
    pm.end_stream(h2)
    q = pm._stream_queues["same-id"]
    assert q.get_nowait() == b"fresh"
    assert q.get_nowait() is None
    assert pm.snapshot().state == "priming"
    assert pm.flush(h2) == 0


@pytest.mark.asyncio
async def test_openai_and_gemini_adapters_drive_pure_sync_output_port():
    port = FakeSyncOutputPort()
    assert isinstance(port, OutputPort)

    # OpenAI adapter
    oa = OpenAIEventHandlerAdapter(port, (24000, 1))
    pcm = b"\x11\x22" * 20
    await oa.dispatch_event(
        {
            "type": "response.output_audio.delta",
            "response_id": "r1",
            "item_id": "i1",
            "content_index": 0,
            "delta": base64.b64encode(pcm).decode("ascii"),
        }
    )
    await oa.dispatch_event(
        {
            "type": "response.output_audio.done",
            "response_id": "r1",
            "item_id": "i1",
        }
    )
    assert port.chunks[1] == [pcm]
    assert 1 in port.ended

    # Gemini adapter
    ga = GeminiEventHandlerAdapter(port, (24000, 1))
    await ga.dispatch_event(TurnStartEvent("t1"))
    await ga.dispatch_event(
        TurnMessageEvent(
            SimpleNamespace(
                server_content=SimpleNamespace(interrupted=False),
                data=b"gem-pcm",
                text=None,
            )
        )
    )
    await ga.dispatch_event(TurnEndEvent("t1"))
    assert port.chunks[2] == [b"gem-pcm"]
    assert 2 in port.ended


def test_stop_playback_also_stops_paused_voice_client():
    vc = MagicMock()
    vc.is_playing.return_value = False
    vc.is_paused.return_value = True
    guild = SimpleNamespace(id=1, voice_client=vc)
    vcm = VoiceConnectionManager(guild, MagicMock())
    vcm._owned_client = vc

    vcm.stop_playback()
    vc.stop_playing.assert_called_once()


def test_turn_latency_tracker_and_capture_identity():
    tracker = TurnLatencyTracker(guild_id=1, turn_id="t1", provider="openai")
    tracker.mark("speech_end", 10.0)
    tracker.mark("first_wire_byte", 10.05)
    tracker.mark("commit_ack", 10.15)
    tracker.mark("first_audio_delta", 10.40)
    tracker.mark("first_discord_read", 10.46)
    summary = tracker.summary()
    assert summary["speech_end_to_first_wire_ms"] == 50.0
    assert summary["first_wire_to_commit_ack_ms"] == 100.0
    assert summary["e2e_speech_end_to_discord_read_ms"] == 460.0

    ident = CaptureIdentity(
        guild_session_id=1,
        voice_epoch=1,
        reader_epoch=1,
        user_id=42,
        consent_source="wake_word",
        grant_token=7,
        disclosure_epoch=1,
        captured_at=10.0,
        seq=1,
    )
    vad = OwnerVadChanged(identity=ident, speaking=True, observed_at=10.02)
    assert vad.identity.user_id == 42


def test_phase0_config_defaults_and_int_env_validation(monkeypatch):
    assert Config.VAD_GRACE_PERIOD_MS == 3000
    assert Config.VAD_SILENCE_TIMEOUT_MS == 1000
    assert Config.LIVE_MODEL == "gpt-live-1.2"
    assert Config.LIVE_BACKEND_MODEL == "gpt-6-luna"
    assert Config.LIVE_STORE_SESSIONS is False
    assert Config.LIVE_WINDOW_IDLE_SECONDS == 30.0
    assert Config.AUDIO_OUTPUT_BACKEND in ("ffmpeg", "pcm")

    monkeypatch.setenv("TEST_POS_INT", "0")
    with pytest.raises(ConfigurationError):
        parse_positive_int_env("TEST_POS_INT", "10", max_value=100)
    monkeypatch.setenv("TEST_POS_INT", "101")
    with pytest.raises(ConfigurationError):
        parse_positive_int_env("TEST_POS_INT", "10", max_value=100)
    monkeypatch.setenv("TEST_POS_INT", "42")
    assert parse_positive_int_env("TEST_POS_INT", "10", max_value=100) == 42
