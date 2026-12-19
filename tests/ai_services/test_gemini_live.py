"""
Focused contract tests for the Gemini Live adapter (`v1beta`, `gemini-4-live`, manual VAD).
"""

from __future__ import annotations

import asyncio
import runpy
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types

import src.ai_services.providers.gemini.config as gemini_config_mod
import src.config.config as config_module
from src.config.config import Config
from src.ai_services.providers.gemini.config import (
    GEMINI_DEFAULT_LIVE_CONNECT_CONFIG,
    GEMINI_LIVE_API_VERSION,
    GEMINI_MAX_AUDIO_CHUNK_BYTES,
    GEMINI_REALTIME_MODEL_NAME,
    GEMINI_SERVICE_CONFIG,
)
from src.ai_services.interface import TurnSendResult
from src.ai_services.providers.gemini.manager import GeminiRealtimeManager

_TURN_END = object()
_EOF = object()


class FakeGeminiSession:
    """Queue-backed fake for `google.genai.live.AsyncSession`."""

    def __init__(self) -> None:
        self.sent_inputs: list[dict[str, Any]] = []
        self._turns: asyncio.Queue[Any] = asyncio.Queue()
        self.closed = False

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.sent_inputs.append(kwargs)

    async def push_turn(self, messages: list[Any]) -> None:
        await self._turns.put(messages)

    async def close_stream(self) -> None:
        await self._turns.put(_EOF)

    async def receive(self):
        turn_msgs = await self._turns.get()
        if turn_msgs is _EOF:
            return
        for msg in turn_msgs:
            yield msg


class FakeGeminiConnectManager:
    def __init__(self, session: FakeGeminiSession, enter_delay: float = 0.0) -> None:
        self._session = session
        self._enter_delay = enter_delay

    async def __aenter__(self) -> FakeGeminiSession:
        if self._enter_delay > 0:
            await asyncio.sleep(self._enter_delay)
        return self._session

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._session.closed = True


class FakeGeminiClient:
    def __init__(
        self,
        sessions: list[FakeGeminiSession],
        *,
        enter_delay: float = 0.0,
    ) -> None:
        self._sessions = list(sessions)
        self._enter_delay = enter_delay
        self.connect_calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(live=SimpleNamespace(connect=self._connect))

    def _connect(self, *, model: str, config: Any) -> FakeGeminiConnectManager:
        self.connect_calls.append({"model": model, "config": config})
        if not self._sessions:
            raise RuntimeError("No more fake Gemini sessions")
        return FakeGeminiConnectManager(
            self._sessions.pop(0), enter_delay=self._enter_delay
        )


def make_audio_message(
    pcm: bytes | None = None,
    *,
    turn_complete: bool = False,
    interrupted: bool = False,
    go_away: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        server_content=SimpleNamespace(
            turn_complete=turn_complete,
            interrupted=interrupted,
        ),
        data=pcm,
        text=None,
        go_away=go_away,
        usage_metadata=None,
    )


def make_playback_mock() -> MagicMock:
    pm = MagicMock()
    pm.start_new_audio_stream = AsyncMock()
    pm.add_audio_chunk = AsyncMock()
    pm.end_audio_stream = AsyncMock()
    pm.clear_stream_playback = AsyncMock(return_value=0)
    return pm


def make_gemini_service_config(**overrides: Any) -> dict[str, Any]:
    cfg = dict(GEMINI_SERVICE_CONFIG)
    cfg.update(
        {
            "api_key": "test-gemini-key",
            "connection_timeout": 2.0,
            "session_setup_timeout": 0.5,
            "request_timeout": 0.5,
        }
    )
    cfg.update(overrides)
    return cfg


async def wait_until(predicate, limit_s: float = 1.5, interval: float = 0.01) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("Condition was not met before timeout")


class TestGeminiConfigContract:
    def test_default_model_v1beta_audio_only_manual_vad(self, monkeypatch):
        monkeypatch.delenv("GEMINI_REALTIME_MODEL_NAME", raising=False)
        monkeypatch.delenv("GEMINI_ENABLE_GOOGLE_SEARCH", raising=False)
        env_defaults = runpy.run_path(config_module.__file__)["Config"]
        assert env_defaults.GEMINI_REALTIME_MODEL_NAME == "gemini-live-1"
        assert env_defaults.GEMINI_ENABLE_GOOGLE_SEARCH is True
        monkeypatch.setattr(Config, "GEMINI_ENABLE_GOOGLE_SEARCH", True)
        defaults = runpy.run_path(gemini_config_mod.__file__)
        assert GEMINI_LIVE_API_VERSION == "v1beta"
        assert defaults["GEMINI_DEFAULT_LIVE_CONNECT_CONFIG"] == {
            "response_modalities": ["AUDIO"],
            "realtime_input_config": {
                "automatic_activity_detection": {"disabled": True},
            },
            "tools": [{"google_search": {}}],
        }
        monkeypatch.setenv("GEMINI_ENABLE_GOOGLE_SEARCH", "0")
        assert runpy.run_path(config_module.__file__)["Config"].GEMINI_ENABLE_GOOGLE_SEARCH is False
        monkeypatch.setattr(Config, "GEMINI_ENABLE_GOOGLE_SEARCH", False)
        no_search = runpy.run_path(gemini_config_mod.__file__)
        assert "tools" not in no_search["GEMINI_DEFAULT_LIVE_CONNECT_CONFIG"]
        # Unvalidated inherited options removed
        assert "media_resolution" not in GEMINI_DEFAULT_LIVE_CONNECT_CONFIG
        assert "speech_config" not in GEMINI_DEFAULT_LIVE_CONNECT_CONFIG
        assert "context_window_compression" not in GEMINI_DEFAULT_LIVE_CONNECT_CONFIG
        assert GEMINI_SERVICE_CONFIG["processing_audio_frame_rate"] == 16000
        assert GEMINI_SERVICE_CONFIG["processing_audio_channels"] == 1
        assert GEMINI_SERVICE_CONFIG["response_audio_frame_rate"] == 24000
        assert GEMINI_SERVICE_CONFIG["response_audio_channels"] == 1

    def test_model_env_override_preserved(self, monkeypatch):
        monkeypatch.setenv("GEMINI_REALTIME_MODEL_NAME", "gemini-4-live-custom")
        env_config = runpy.run_path(config_module.__file__)["Config"]
        assert env_config.GEMINI_REALTIME_MODEL_NAME == "gemini-4-live-custom"
        # The provider module takes its model from Config.
        monkeypatch.setattr(Config, "GEMINI_REALTIME_MODEL_NAME", "gemini-4-live-custom")
        reloaded = runpy.run_path(gemini_config_mod.__file__)
        assert reloaded["GEMINI_REALTIME_MODEL_NAME"] == "gemini-4-live-custom"
        assert reloaded["GEMINI_SERVICE_CONFIG"]["model_name"] == "gemini-4-live-custom"

    def test_client_initialized_with_explicit_v1beta(self):
        fake_client = FakeGeminiClient([])
        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ) as mock_client_cls:
            GeminiRealtimeManager(make_playback_mock(), make_gemini_service_config())

        mock_client_cls.assert_called_once()
        kwargs = mock_client_cls.call_args.kwargs
        assert kwargs["api_key"] == "test-gemini-key"
        assert isinstance(kwargs["http_options"], types.HttpOptions)
        assert kwargs["http_options"].api_version == "v1beta"


class TestGeminiLiveTurnContract:
    @pytest.mark.asyncio
    async def test_manual_vad_turn_order_bounded_16khz_audio_and_single_close(self):
        session = FakeGeminiSession()
        fake_client = FakeGeminiClient([session])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True
        assert fake_client.connect_calls[0]["model"] == GEMINI_REALTIME_MODEL_NAME
        cfg = fake_client.connect_calls[0]["config"]
        assert isinstance(cfg, types.LiveConnectConfig)
        assert cfg.realtime_input_config.automatic_activity_detection.disabled is True

        # Idle cancel before first turn (as triggered by PTT press) must NOT suppress Turn 1
        assert await manager.cancel_ongoing_response() is True

        # Send > 1 bounded chunk (16 kHz mono 16-bit PCM)
        input_pcm = b"\x11\x22" * (GEMINI_MAX_AUDIO_CHUNK_BYTES // 2 + 200)
        assert await manager.send_audio_turn(input_pcm) is TurnSendResult.SENT

        # Verify strict order: activity_start -> bounded audio=Blob -> activity_end
        assert len(session.sent_inputs) == 4
        assert isinstance(session.sent_inputs[0]["activity_start"], types.ActivityStart)
        for chunk_call in session.sent_inputs[1:3]:
            assert "audio" in chunk_call
            assert "media" not in chunk_call
            assert "audio_stream_end" not in chunk_call
            blob = chunk_call["audio"]
            assert isinstance(blob, types.Blob)
            assert blob.mime_type == "audio/pcm;rate=16000"
            assert len(blob.data) <= GEMINI_MAX_AUDIO_CHUNK_BYTES
        assert b"".join(c["audio"].data for c in session.sent_inputs[1:3]) == input_pcm
        assert isinstance(session.sent_inputs[3]["activity_end"], types.ActivityEnd)

        # Deliver 24 kHz reply turn with turn_complete; stream must close exactly ONCE
        reply_1 = b"\x01\x02" * 64
        reply_2 = b"\x03\x04" * 64
        await session.push_turn(
            [
                make_audio_message(reply_1),
                make_audio_message(reply_2, turn_complete=True),
            ]
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        pm.start_new_audio_stream.assert_awaited_once()
        assert pm.start_new_audio_stream.await_args.args[1] == (24000, 1)
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [
            reply_1,
            reply_2,
        ]
        # Closed exactly once despite both turn_complete and TurnEndEvent
        assert pm.end_audio_stream.await_count == 1

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_server_interrupted_clears_playback_without_blocking_next_turn(self):
        session = FakeGeminiSession()
        fake_client = FakeGeminiClient([session])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        chunk_a = b"\xaa\xbb" * 32
        chunk_after_interrupt = b"\xff\xee" * 32
        chunk_turn2 = b"\x33\x44" * 32

        await session.push_turn(
            [
                make_audio_message(chunk_a),
                make_audio_message(None, interrupted=True),
                make_audio_message(chunk_after_interrupt),
            ]
        )
        await session.push_turn(
            [
                make_audio_message(chunk_turn2, turn_complete=True),
            ]
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        assert pm.clear_stream_playback.await_count == 1
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [
            chunk_a,
            chunk_turn2,
        ]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_local_cancel_suppresses_remaining_turn_packets_and_allows_next_turn(
        self,
    ):
        session = FakeGeminiSession()
        fake_client = FakeGeminiClient([session])
        pm = make_playback_mock()

        # Controlled message queue within turn 1 so we can cancel mid-turn
        turn1_queue: asyncio.Queue[Any] = asyncio.Queue()
        turn2_queue: asyncio.Queue[Any] = asyncio.Queue()
        receive_calls = 0

        async def custom_receive():
            nonlocal receive_calls
            receive_calls += 1
            q = turn1_queue if receive_calls == 1 else turn2_queue
            while True:
                item = await q.get()
                if item is _TURN_END:
                    return
                yield item

        session.receive = custom_receive  # type: ignore[method-assign]

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        first_chunk = b"\x10\x20" * 32
        stale_chunk = b"\x90\x80" * 32
        next_chunk = b"\x50\x60" * 32

        await turn1_queue.put(make_audio_message(first_chunk))
        await wait_until(lambda: pm.add_audio_chunk.await_count == 1)

        # User interrupts locally
        assert await manager.cancel_ongoing_response() is True
        assert pm.clear_stream_playback.await_count == 1

        # Remaining packets from turn 1 arrive -> MUST be suppressed
        await turn1_queue.put(make_audio_message(stale_chunk))
        await turn1_queue.put(make_audio_message(None, turn_complete=True))
        await turn1_queue.put(_TURN_END)

        # Turn 2 arrives and plays cleanly
        await turn2_queue.put(make_audio_message(next_chunk, turn_complete=True))
        await turn2_queue.put(_TURN_END)

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [
            first_chunk,
            next_chunk,
        ]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_go_away_triggers_clean_reconnect_with_no_replay(self):
        session1 = FakeGeminiSession()
        session2 = FakeGeminiSession()
        fake_client = FakeGeminiClient([session1, session2])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        manager._connection_handler._max_retry_delay = 0.05
        on_connect = AsyncMock()
        on_disconnect = AsyncMock()

        assert await manager.connect(on_connect, on_disconnect) is True
        assert manager._connection_handler.get_active_session() is session1

        # Server sends go_away -> cleanly disconnects and reconnects on session2
        manager._connection_handler._retry_delay = 0.01
        await session1.push_turn(
            [make_audio_message(None, go_away=SimpleNamespace(time_left="5s"))]
        )

        await wait_until(
            lambda: manager.is_connected()
            and manager._connection_handler.get_active_session() is session2
        )
        on_disconnect.assert_not_awaited()
        assert on_connect.await_count == 2
        # No automatic replay sent on session2
        assert session2.sent_inputs == []
        assert session1.closed

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_completed_but_buffered_gemini_turn_cleared_on_cancel_and_switchover(
        self,
    ):
        session = FakeGeminiSession()
        fake_client = FakeGeminiClient([session])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Turn completes quickly on server (TurnEndEvent fires), audio is still buffered locally
        await session.push_turn(
            [make_audio_message(b"\x11\x22" * 64, turn_complete=True)]
        )
        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        started_turn_id = pm.start_new_audio_stream.await_args.args[0]

        # Cancel/switchover while completed turn is still playing locally clears that exact stream
        assert await manager.cancel_ongoing_response() is True
        pm.clear_stream_playback.assert_awaited_once_with(started_turn_id)

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_metadata_only_messages_do_not_consume_pending_interruption(self):
        session = FakeGeminiSession()
        fake_client = FakeGeminiClient([session])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Turn 1 submitted and immediately cancelled locally before any server_content arrives
        assert await manager.send_audio_turn(b"\x01\x02" * 100) is TurnSendResult.SENT
        assert await manager.cancel_ongoing_response() is True

        # Metadata-only message (usage_metadata with server_content=None) arrives first
        usage_only = SimpleNamespace(
            server_content=None,
            data=None,
            text=None,
            go_away=None,
            usage_metadata={"total_tokens": 42},
        )
        # Followed by actual stale server_content from the cancelled turn 1
        stale_reply = b"\x99\x88" * 32
        await session.push_turn(
            [
                usage_only,
                make_audio_message(stale_reply, turn_complete=True),
            ]
        )

        # Wait until turn 1 finishes; stale_reply MUST still be suppressed (usage_only didn't eat cancel!)
        await wait_until(lambda: session.closed)
        pm.add_audio_chunk.assert_not_awaited()
        pm.start_new_audio_stream.assert_not_awaited()

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancelled_silent_turn_never_eats_subsequent_committed_turn(self):
        session = FakeGeminiSession()
        replacement = FakeGeminiSession()
        fake_client = FakeGeminiClient([session, replacement])
        pm = make_playback_mock()

        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(pm, make_gemini_service_config())

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Turn 1 submitted and cancelled locally; server NEVER emits anything for Turn 1
        assert await manager.send_audio_turn(b"\x01\x02" * 100) is TurnSendResult.SENT
        assert await manager.cancel_ongoing_response() is True

        # Turn 2 committed -> advances pending state so Turn 2 reply plays cleanly
        assert await manager.send_audio_turn(b"\x03\x04" * 100) is TurnSendResult.SENT
        turn2_pcm = b"\x44\x55" * 32
        assert session.closed
        await replacement.push_turn([make_audio_message(turn2_pcm, turn_complete=True)])

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [turn2_pcm]

        await manager.disconnect()


class TestGeminiTurnAbort:
    def _manager(self, sessions):
        fake_client = FakeGeminiClient(sessions)
        with patch(
            "src.ai_services.providers.gemini.manager.genai.Client",
            return_value=fake_client,
        ):
            manager = GeminiRealtimeManager(make_playback_mock(), make_gemini_service_config())
        return manager, fake_client

    @pytest.mark.asyncio
    async def test_abort_before_any_write_keeps_session_healthy(self):
        session = FakeGeminiSession()
        manager, _ = self._manager([session])
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        result = await manager.send_audio_turn(b"\x01\x02" * 100, should_abort=lambda: True)

        assert result is TurnSendResult.ABORTED and not result
        assert session.sent_inputs == []
        assert manager.is_connected()
        assert await manager.send_audio_turn(b"\x01\x02" * 100) is TurnSendResult.SENT
        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_revoke_mid_upload_stops_chunks_and_quarantines_session(self):
        first, second = FakeGeminiSession(), FakeGeminiSession()
        manager, fake_client = self._manager([first, second])
        on_connect, on_disconnect = AsyncMock(), AsyncMock()
        assert await manager.connect(on_connect, on_disconnect) is True
        revoked = False
        original_send = first.send_realtime_input

        async def send(**kwargs):
            nonlocal revoked
            await original_send(**kwargs)
            if "audio" in kwargs:
                revoked = True  # consent revoked right after the first chunk

        first.send_realtime_input = send
        pcm = b"\x11\x22" * (GEMINI_MAX_AUDIO_CHUNK_BYTES + 10)

        result = await manager.send_audio_turn(pcm, should_abort=lambda: revoked)

        assert result is TurnSendResult.ABORTED
        assert [next(iter(c)) for c in first.sent_inputs] == ["activity_start", "audio"]
        assert not any("activity_end" in c for c in first.sent_inputs)
        await wait_until(lambda: len(fake_client.connect_calls) == 2 and manager.is_connected())
        assert first.closed
        on_disconnect.assert_not_awaited()
        assert on_connect.await_count == 2
        assert await manager.send_audio_turn(b"\x01\x02" * 10) is TurnSendResult.SENT
        assert [next(iter(c)) for c in second.sent_inputs] == [
            "activity_start",
            "audio",
            "activity_end",
        ]
        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_aclose_closes_async_client(self):
        manager, fake_client = self._manager([])
        fake_client.aio.aclose = AsyncMock()
        await manager.aclose()
        fake_client.aio.aclose.assert_awaited_once()
