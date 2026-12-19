"""
Focused contract tests for the OpenAI GA Realtime adapter.

Verifies:
- Default model (`gpt-realtime-2.1-mini`) and GA nested session/response schemas
- GA `client.realtime.connect(max_retries=0)` usage (no beta paths)
- Mandatory `session.update` -> validated `session.updated` handshake on every socket
  (initial connect and reconnects), with bounded waits and fast failure on rejection/mismatch
- Manual push-to-talk send order (`append` -> `commit` -> `response.create`)
- GA `response.output_audio.delta`, `response.output_audio.done`, and `response.done` handling
- Cancellation semantics (idle no-op, active response cancel, unassigned in-flight cancel)
  with strict stale-audio suppression and clean socket-drop resets
"""

from __future__ import annotations

import asyncio
import base64
import runpy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.realtime import (
    RealtimeAudioConfig,
    RealtimeAudioConfigInput,
    RealtimeAudioConfigOutput,
    RealtimeError,
    RealtimeErrorEvent,
    RealtimeResponse,
    RealtimeSessionCreateRequest,
    ResponseAudioDeltaEvent,
    ResponseAudioDoneEvent,
    ResponseCreatedEvent,
    ResponseDoneEvent,
    SessionCreatedEvent,
    SessionUpdatedEvent,
)
from openai.types.realtime.realtime_audio_formats import AudioPCM

import src.config.config as config_module
from src.config.config import Config
from src.ai_services.providers.openai.config import (
    OPENAI_MAX_AUDIO_CHUNK_BYTES,
    OPENAI_SERVICE_INITIAL_SESSION_DATA,
    OPENAI_SERVICE_RESPONSE_CREATION_DATA,
    OpenAIRealtimeSettings,
)
from src.ai_services.providers.openai.connection import validate_session_updated
from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
from src.ai_services.interface import TurnSendResult
from src.exceptions import AIConnectionError
from tests.support.providers import openai_realtime_settings

# --- Helpers & Fakes ---


def make_ga_session(
    *,
    session_type: str = "realtime",
    model: str = "gpt-realtime-2.1-mini",
    output_modalities: list[str] | None = None,
    turn_detection: Any = None,
    input_rate: int = 24000,
    output_rate: int = 24000,
    input_format_type: str = "audio/pcm",
    output_format_type: str = "audio/pcm",
) -> Any:
    """Builds a GA `RealtimeSessionCreateRequest` (or namespace if intentionally invalid)."""
    if (
        session_type == "realtime"
        and input_format_type == "audio/pcm"
        and output_format_type == "audio/pcm"
        and input_rate == 24000
        and output_rate == 24000
        and turn_detection is None
        and (output_modalities is None or set(output_modalities) <= {"audio", "text"})
    ):
        return RealtimeSessionCreateRequest(
            type="realtime",
            model=model,
            output_modalities=["audio"]
            if output_modalities is None
            else output_modalities,
            audio=RealtimeAudioConfig(
                input=RealtimeAudioConfigInput(
                    format=AudioPCM(type="audio/pcm", rate=24000),
                    turn_detection=None,
                ),
                output=RealtimeAudioConfigOutput(
                    format=AudioPCM(type="audio/pcm", rate=24000),
                ),
            ),
        )

    return SimpleNamespace(
        type=session_type,
        model=model,
        output_modalities=["audio"] if output_modalities is None else output_modalities,
        audio=SimpleNamespace(
            input=SimpleNamespace(
                format=SimpleNamespace(type=input_format_type, rate=input_rate),
                turn_detection=turn_detection,
            ),
            output=SimpleNamespace(
                format=SimpleNamespace(type=output_format_type, rate=output_rate),
            ),
        ),
    )


def make_session_created_event(session: Any = None) -> SessionCreatedEvent:
    return SessionCreatedEvent(
        event_id="evt_created",
        type="session.created",
        session=session or make_ga_session(),
    )


def make_session_updated_event(session: Any = None) -> Any:
    sess = session if session is not None else make_ga_session()
    if isinstance(sess, RealtimeSessionCreateRequest):
        return SessionUpdatedEvent(
            event_id="evt_updated",
            type="session.updated",
            session=sess,
        )
    return SimpleNamespace(
        event_id="evt_updated",
        type="session.updated",
        session=sess,
    )


def make_error_event(
    *,
    code: str = "invalid_request_error",
    message: str = "Invalid session config",
    event_id: str | None = None,
) -> RealtimeErrorEvent:
    return RealtimeErrorEvent(
        event_id="evt_err",
        type="error",
        error=RealtimeError(
            type="invalid_request_error",
            code=code,
            message=message,
            event_id=event_id,
        ),
    )


class FakeRealtimeSocket:
    """Queue-backed fake matching `openai.resources.realtime.realtime.AsyncRealtimeConnection`."""

    def __init__(
        self,
        *,
        auto_events_on_update: list[Any] | None = None,
        enter_delay: float = 0.0,
    ) -> None:
        self.events: asyncio.Queue[Any] = asyncio.Queue()
        self.auto_events_on_update = auto_events_on_update
        self.enter_delay = enter_delay
        self.call_log: list[tuple[str, Any]] = []
        self.closed = False

        self.session = SimpleNamespace(update=self._session_update)
        self.input_audio_buffer = SimpleNamespace(
            append=self._audio_append,
            commit=self._audio_commit,
            clear=self._audio_clear,
        )
        self.response = SimpleNamespace(
            create=self._response_create,
            cancel=self._response_cancel,
        )
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(truncate=self._item_truncate)
        )

    async def _session_update(self, *, session: Any, event_id: Any = None) -> None:
        self.call_log.append(
            ("session.update", {"session": session, "event_id": event_id})
        )
        if self.auto_events_on_update is not None:
            for item in self.auto_events_on_update:
                if callable(item):
                    await self.events.put(item(event_id))
                else:
                    await self.events.put(item)

    async def _audio_append(self, *, audio: str, event_id: Any = None) -> None:
        self.call_log.append(("input_audio_buffer.append", audio))

    async def _audio_commit(self, *, event_id: Any = None) -> None:
        self.call_log.append(("input_audio_buffer.commit", None))
        await self.push({"type": "input_audio_buffer.committed"})

    async def _audio_clear(self, *, event_id: Any = None) -> None:
        self.call_log.append(("input_audio_buffer.clear", None))

    async def _response_create(
        self, *, response: Any = None, event_id: Any = None
    ) -> None:
        self.call_log.append(("response.create", response))
        self.last_create_event_id = event_id

    async def _response_cancel(
        self, *, response_id: Any = None, event_id: Any = None
    ) -> None:
        self.call_log.append(("response.cancel", response_id))

    async def _item_truncate(
        self,
        *,
        item_id: str,
        content_index: int,
        audio_end_ms: int,
        event_id: Any = None,
    ) -> None:
        self.call_log.append(
            (
                "conversation.item.truncate",
                {
                    "item_id": item_id,
                    "content_index": content_index,
                    "audio_end_ms": audio_end_ms,
                },
            )
        )

    async def recv(self) -> Any:
        item = await self.events.get()
        if item is _EOF:
            raise EOFError("Fake socket closed during setup")
        return item

    async def push(self, event: Any) -> None:
        await self.events.put(event)

    async def close_stream(self) -> None:
        await self.events.put(_EOF)

    def __aiter__(self):
        return self

    async def __anext__(self) -> Any:
        item = await self.events.get()
        if item is _EOF:
            raise StopAsyncIteration
        return item


_EOF = object()


class FakeConnectManager:
    def __init__(self, socket: FakeRealtimeSocket) -> None:
        self._socket = socket

    async def __aenter__(self) -> FakeRealtimeSocket:
        if self._socket.enter_delay > 0:
            await asyncio.sleep(self._socket.enter_delay)
        return self._socket

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self._socket.closed = True


class FakeAsyncOpenAI:
    def __init__(self, sockets: list[FakeRealtimeSocket]) -> None:
        self._sockets = list(sockets)
        self.connect_calls: list[dict[str, Any]] = []
        self.realtime = SimpleNamespace(connect=self._connect)

    def _connect(self, **kwargs: Any) -> FakeConnectManager:
        self.connect_calls.append(kwargs)
        if not self._sockets:
            raise RuntimeError("No more fake sockets configured")
        return FakeConnectManager(self._sockets.pop(0))


def make_playback_manager_mock(played_ms: int | None = None) -> MagicMock:
    pm = MagicMock()
    pm.start_new_audio_stream = AsyncMock()
    pm.add_audio_chunk = AsyncMock()
    pm.end_audio_stream = AsyncMock()
    pm.clear_stream_playback = AsyncMock(return_value=played_ms)
    pm.get_stream_played_ms = MagicMock(return_value=played_ms)
    return pm


def make_service_config(**overrides: Any) -> OpenAIRealtimeSettings:
    settings: dict[str, Any] = {
        "api_key": "sk-test-key",
        "connection_timeout": 2.0,
        "session_setup_timeout": 0.5,
        "request_timeout": 0.5,
    }
    settings.update(overrides)
    return openai_realtime_settings(**settings)


def build_manager(
    fake_client: FakeAsyncOpenAI,
    playback_mock: MagicMock | None = None,
    **config_overrides: Any,
) -> tuple[OpenAIRealtimeManager, MagicMock]:
    pm = playback_mock or make_playback_manager_mock()
    with patch(
        "src.ai_services.providers.openai.manager.AsyncOpenAI",
        return_value=fake_client,
    ):
        manager = OpenAIRealtimeManager(pm, make_service_config(**config_overrides))
    return manager, pm


async def wait_until(predicate, limit_s: float = 1.5, interval: float = 0.01) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + limit_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("Condition was not met before timeout")


# --- Contract Test Suites ---


class TestOpenAIConfigContract:
    def test_default_model_and_ga_nested_config(self, monkeypatch):
        monkeypatch.delenv("OPENAI_REALTIME_MODEL_NAME", raising=False)
        defaults = runpy.run_path(config_module.__file__)["Config"]
        assert defaults.OPENAI_REALTIME_MODEL_NAME == "gpt-realtime-2.1-mini"
        assert OPENAI_SERVICE_INITIAL_SESSION_DATA == {
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "turn_detection": None,
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                },
            },
        }
        assert OPENAI_SERVICE_RESPONSE_CREATION_DATA == {"output_modalities": ["audio"]}
        settings = OpenAIRealtimeSettings.from_config()
        assert settings.processing_audio_format == (24000, 1)
        assert settings.response_audio_format == (24000, 1)
        assert settings.initial_session_data == OPENAI_SERVICE_INITIAL_SESSION_DATA
        assert settings.initial_session_data is not OPENAI_SERVICE_INITIAL_SESSION_DATA
        assert (
            OpenAIRealtimeSettings.from_config().initial_session_data
            is not settings.initial_session_data
        )

    def test_model_env_override_preserved(self, monkeypatch):
        monkeypatch.setenv("OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-custom")
        env_config = runpy.run_path(config_module.__file__)["Config"]
        assert env_config.OPENAI_REALTIME_MODEL_NAME == "gpt-realtime-custom"
        # Settings read the model from Config when built, not at import.
        monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-custom")
        assert OpenAIRealtimeSettings.from_config().model_name == "gpt-realtime-custom"

    def test_no_beta_realtime_imports_in_openai_provider(self):
        provider_dir = Path("src/ai_services/providers/openai")
        for py_file in provider_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "beta.realtime" not in content, (
                f"Beta realtime reference in {py_file}"
            )

    def test_validate_session_updated_checks_manual_vad_without_requiring_optional_echoes(
        self,
    ):
        validate_session_updated(make_ga_session(), OPENAI_SERVICE_INITIAL_SESSION_DATA)

        minimal_echo = SimpleNamespace(
            type="realtime",
            output_modalities=None,
            audio=SimpleNamespace(
                input=SimpleNamespace(turn_detection=None),
                output=None,
            ),
        )
        validate_session_updated(minimal_echo, OPENAI_SERVICE_INITIAL_SESSION_DATA)

        with pytest.raises(AIConnectionError, match="turn_detection"):
            validate_session_updated(
                make_ga_session(turn_detection={"type": "server_vad"}),
                OPENAI_SERVICE_INITIAL_SESSION_DATA,
            )

        with pytest.raises(AIConnectionError, match="output_modalities"):
            validate_session_updated(
                make_ga_session(output_modalities=["text"]),
                OPENAI_SERVICE_INITIAL_SESSION_DATA,
            )

        with pytest.raises(AIConnectionError, match="type mismatch"):
            validate_session_updated(
                make_ga_session(session_type="transcription"),
                OPENAI_SERVICE_INITIAL_SESSION_DATA,
            )


class TestOpenAIRealtimeConnectionContract:
    @pytest.mark.asyncio
    async def test_connect_uses_ga_realtime_and_waits_for_session_updated(self):
        socket = FakeRealtimeSocket()
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(client)

        on_connect = AsyncMock()
        on_disconnect = AsyncMock()

        connect_task = asyncio.create_task(manager.connect(on_connect, on_disconnect))

        # Wait until session.update has been sent
        await wait_until(
            lambda: any(name == "session.update" for name, _ in socket.call_log)
        )
        assert client.connect_calls == [
            {"model": Config.OPENAI_REALTIME_MODEL_NAME, "max_retries": 0}
        ]

        # session.created alone MUST NOT mark the adapter ready
        await socket.push(make_session_created_event())
        await wait_until(socket.events.empty)
        assert not manager.is_connected()
        assert not connect_task.done()
        on_connect.assert_not_awaited()

        # Valid session.updated unlocks readiness
        await socket.push(make_session_updated_event())
        assert await connect_task is True
        assert manager.is_connected()
        on_connect.assert_awaited_once()

        await manager.disconnect()
        assert not manager.is_connected()
        assert socket.closed

    @pytest.mark.asyncio
    async def test_rejected_session_setup_fails_fast_and_never_marks_ready(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[
                make_session_created_event(),
                lambda eid: make_error_event(
                    code="invalid_value",
                    message="Unsupported audio format",
                    event_id=eid,
                ),
            ]
        )
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(
            client, connection_timeout=5.0, session_setup_timeout=1.0
        )

        on_connect = AsyncMock()
        on_disconnect = AsyncMock()

        loop = asyncio.get_running_loop()
        started = loop.time()
        ok = await manager.connect(on_connect, on_disconnect)
        elapsed = loop.time() - started

        assert ok is False
        assert elapsed < 1.0
        assert not manager.is_connected()
        on_connect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_invalid_session_updated_fails_fast(self):
        bad_session = make_ga_session(turn_detection={"type": "server_vad"})
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event(bad_session)]
        )
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(
            client, connection_timeout=5.0, session_setup_timeout=1.0
        )

        on_connect = AsyncMock()
        ok = await manager.connect(on_connect, AsyncMock())

        assert ok is False
        assert not manager.is_connected()
        on_connect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_setup_timeout_is_bounded(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_created_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(
            client, connection_timeout=5.0, session_setup_timeout=0.15
        )

        loop = asyncio.get_running_loop()
        started = loop.time()
        ok = await manager.connect(AsyncMock(), AsyncMock())
        elapsed = loop.time() - started

        assert ok is False
        assert elapsed < 1.0
        assert not manager.is_connected()

    @pytest.mark.asyncio
    async def test_socket_open_timeout_is_bounded(self):
        socket = FakeRealtimeSocket(enter_delay=2.0)
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(
            client, connection_timeout=5.0, session_setup_timeout=0.15
        )

        loop = asyncio.get_running_loop()
        started = loop.time()
        ok = await manager.connect(AsyncMock(), AsyncMock())
        elapsed = loop.time() - started

        assert ok is False
        assert elapsed < 1.0
        assert not manager.is_connected()

    @pytest.mark.asyncio
    async def test_reconnect_revalidates_session_updated_before_readiness(self):
        socket1 = FakeRealtimeSocket(
            auto_events_on_update=[
                make_session_created_event(),
                make_session_updated_event(),
            ]
        )
        # Socket 2 initially does NOT auto-send session.updated so we can assert
        # readiness stays False until session.updated arrives.
        socket2 = FakeRealtimeSocket()
        client = FakeAsyncOpenAI([socket1, socket2])
        manager, _ = build_manager(
            client, connection_timeout=3.0, session_setup_timeout=1.5
        )
        # Speed up retry delay for deterministic test speed
        manager._connection_handler._max_retry_delay = 0.05

        on_connect = AsyncMock()
        assert await manager.connect(on_connect, AsyncMock()) is True
        assert on_connect.await_count == 1
        assert manager._connection_handler.get_active_connection() is socket1

        # Simulate socket 1 dropping while speeding up retry backoff
        manager._connection_handler._retry_delay = 0.01
        await socket1.close_stream()

        # Wait for socket 2 to open and send session.update
        await wait_until(
            lambda: any(name == "session.update" for name, _ in socket2.call_log)
        )
        assert not manager.is_connected()
        assert manager._connection_handler.get_active_connection() is None

        # Only after socket 2 returns valid session.updated does readiness resume
        await socket2.push(make_session_updated_event())
        await wait_until(
            lambda: (
                manager.is_connected()
                and manager._connection_handler.get_active_connection() is socket2
            )
        )
        # Exactly one session.update per socket
        assert [n for n, _ in socket1.call_log].count("session.update") == 1
        assert [n for n, _ in socket2.call_log].count("session.update") == 1
        assert on_connect.await_count == 2

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_reconnect_rejects_bad_setup_and_recovers_on_next_socket(self):
        socket1 = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        socket2 = FakeRealtimeSocket(
            auto_events_on_update=[
                lambda eid: make_error_event(
                    code="server_error",
                    message="Setup rejected on reconnect",
                    event_id=eid,
                )
            ]
        )
        socket3 = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket1, socket2, socket3])
        manager, _ = build_manager(
            client, connection_timeout=3.0, session_setup_timeout=1.0
        )
        manager._connection_handler._max_retry_delay = 0.05

        on_connect = AsyncMock()
        assert await manager.connect(on_connect, AsyncMock()) is True
        assert on_connect.await_count == 1

        manager._connection_handler._retry_delay = 0.01
        await socket1.close_stream()

        # Socket 2 fails setup -> must never become ready; Socket 3 validates and recovers
        await wait_until(
            lambda: (
                manager.is_connected()
                and manager._connection_handler.get_active_connection() is socket3
            )
        )
        assert any(name == "session.update" for name, _ in socket2.call_log)
        assert any(name == "session.update" for name, _ in socket3.call_log)
        assert on_connect.await_count == 2

        await manager.disconnect()


class TestOpenAIPushToTalkFlowContract:
    @pytest.mark.asyncio
    async def test_append_commit_create_order_and_audio_completion(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[
                make_session_created_event(),
                make_session_updated_event(),
            ]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        input_pcm = b"\x01\x02\x03\x04" * 200
        assert await manager.send_audio_turn(input_pcm) is TurnSendResult.SENT

        # Verify exact GA operation ordering after session.update
        ops = [name for name, _ in socket.call_log]
        assert ops == [
            "session.update",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "response.create",
        ]
        assert base64.b64decode(socket.call_log[1][1]) == input_pcm
        create_payload = socket.call_log[3][1]
        assert create_payload["output_modalities"] == ["audio"]
        assert "voicecord_turn_id" in create_payload["metadata"]

        # Simulate GA server audio response lifecycle for turn 1
        reply_pcm_1 = b"\x10\x20" * 64
        reply_pcm_2 = b"\x30\x40" * 64
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc1",
                type="response.created",
                response=RealtimeResponse(id="resp_1", status="in_progress"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d1",
                type="response.output_audio.delta",
                response_id="resp_1",
                item_id="item_1",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(reply_pcm_1).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d2",
                type="response.output_audio.delta",
                response_id="resp_1",
                item_id="item_1",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(reply_pcm_2).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad1",
                type="response.output_audio.done",
                response_id="resp_1",
                item_id="item_1",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd1",
                type="response.done",
                response=RealtimeResponse(id="resp_1", status="completed"),
            )
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        await wait_until(
            lambda: not manager._event_handler_adapter.has_in_flight_response()
        )

        pm.start_new_audio_stream.assert_awaited_once_with("resp_1-item_1", (24000, 1))
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [
            reply_pcm_1,
            reply_pcm_2,
        ]
        pm.end_audio_stream.assert_awaited_once_with(stream_id_override="resp_1-item_1")

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_large_recording_chunks_cleanly_and_empty_audio_rejected(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        assert await manager.send_audio_turn(b"") is TurnSendResult.FAILED

        large_pcm = b"\xaa\xbb" * (OPENAI_MAX_AUDIO_CHUNK_BYTES // 2 + 500)
        assert await manager.send_audio_turn(large_pcm) is TurnSendResult.SENT

        appends = [
            base64.b64decode(payload)
            for name, payload in socket.call_log
            if name == "input_audio_buffer.append"
        ]
        assert len(appends) == 2
        assert b"".join(appends) == large_pcm

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_response_done_closes_stream_if_output_audio_done_omitted(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        pcm = b"\x05\x06" * 32
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d1",
                type="response.output_audio.delta",
                response_id="resp_fail",
                item_id="item_fail",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(pcm).decode("ascii"),
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd_fail",
                type="response.done",
                response=RealtimeResponse(id="resp_fail", status="failed"),
            )
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        pm.end_audio_stream.assert_awaited_once_with(
            stream_id_override="resp_fail-item_fail"
        )
        assert not manager._event_handler_adapter.has_in_flight_response()

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_request_timeout_is_bounded_and_rolls_back_in_flight_flag(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )

        async def stalled_create(*, response=None, event_id=None):
            await asyncio.Event().wait()

        socket.response = SimpleNamespace(
            create=stalled_create,
            cancel=socket._response_cancel,
        )

        client = FakeAsyncOpenAI([socket])
        manager, _ = build_manager(client, request_timeout=0.1)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        loop = asyncio.get_running_loop()
        started = loop.time()
        ok = await manager.send_audio_turn(b"pcm")
        elapsed = loop.time() - started

        assert ok is TurnSendResult.FAILED
        assert elapsed < 0.8
        assert not manager._event_handler_adapter.has_in_flight_response()

        # Subsequent idle cancel must NOT emit a spurious response.cancel
        assert await manager.cancel_ongoing_response() is True
        assert not any(name == "response.cancel" for name, _ in socket.call_log)

        await manager.disconnect()


class TestOpenAICancellationContract:
    @pytest.mark.asyncio
    async def test_cancel_when_idle_does_not_send_spurious_response_cancel(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        assert await manager.cancel_ongoing_response() is True
        assert not any(name == "response.cancel" for name, _ in socket.call_log)
        pm.end_audio_stream.assert_not_awaited()

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancel_active_response_stops_playback_and_drops_stale_deltas(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        first_pcm = b"\x11\x22" * 32
        stale_pcm = b"\x99\x88" * 32
        next_pcm = b"\x55\x66" * 32

        # Hyphenated response ID verifies we never corrupt IDs by splitting on "-"
        resp1_id = "resp-hyphen-1"
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc1",
                type="response.created",
                response=RealtimeResponse(id=resp1_id, status="in_progress"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d1",
                type="response.output_audio.delta",
                response_id=resp1_id,
                item_id="item-1",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(first_pcm).decode("ascii"),
            )
        )
        await wait_until(lambda: pm.add_audio_chunk.await_count == 1)

        # User interrupts
        assert await manager.cancel_ongoing_response() is True

        # Exact response_id sent via GA conn.response.cancel and local stream cleared
        cancel_calls = [
            payload for name, payload in socket.call_log if name == "response.cancel"
        ]
        assert cancel_calls == [resp1_id]
        pm.clear_stream_playback.assert_awaited_once_with(f"{resp1_id}-item-1")

        # Late in-flight stale deltas + audio.done + response.done(cancelled) arrive
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_stale",
                type="response.output_audio.delta",
                response_id=resp1_id,
                item_id="item-1",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(stale_pcm).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad_stale",
                type="response.output_audio.done",
                response_id=resp1_id,
                item_id="item-1",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd_cancel",
                type="response.done",
                response=RealtimeResponse(id=resp1_id, status="cancelled"),
            )
        )

        # Start next turn and confirm ONLY next turn's audio plays
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc2",
                type="response.created",
                response=RealtimeResponse(id="resp_2", status="in_progress"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d2",
                type="response.output_audio.delta",
                response_id="resp_2",
                item_id="item_2",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(next_pcm).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad2",
                type="response.output_audio.done",
                response_id="resp_2",
                item_id="item_2",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd2",
                type="response.done",
                response=RealtimeResponse(id="resp_2", status="completed"),
            )
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [
            first_pcm,
            next_pcm,
        ]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancel_before_response_created_suppresses_orphaned_response(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Turn 1 requested, then cancelled BEFORE server emits response.created
        assert await manager.send_audio_turn(b"\x01\x02" * 100) is TurnSendResult.SENT
        assert await manager.cancel_ongoing_response() is True

        cancel_calls = [
            payload for name, payload in socket.call_log if name == "response.cancel"
        ]
        assert cancel_calls == [None]

        # Server emits the orphaned turn 1 events before processing cancel (echoing turn 1 metadata)
        turn1_id = next(
            payload["metadata"]["voicecord_turn_id"]
            for name, payload in socket.call_log
            if name == "response.create"
        )
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc_orphan",
                type="response.created",
                response=RealtimeResponse(
                    id="resp_orphan",
                    status="in_progress",
                    metadata={"voicecord_turn_id": turn1_id},
                ),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d_orphan",
                type="response.output_audio.delta",
                response_id="resp_orphan",
                item_id="item_orphan",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(b"\xff\xfe" * 32).decode("ascii"),
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd_orphan",
                type="response.done",
                response=RealtimeResponse(id="resp_orphan", status="cancelled"),
            )
        )

        # Turn 2 requested and plays cleanly (with distinct turn 2 metadata)
        assert await manager.send_audio_turn(b"\x03\x04" * 100) is TurnSendResult.SENT
        turn2_id = [
            payload["metadata"]["voicecord_turn_id"]
            for name, payload in socket.call_log
            if name == "response.create"
        ][1]
        fresh_pcm = b"\x44\x55" * 32
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc_fresh",
                type="response.created",
                response=RealtimeResponse(
                    id="resp_fresh",
                    status="in_progress",
                    metadata={"voicecord_turn_id": turn2_id},
                ),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d_fresh",
                type="response.output_audio.delta",
                response_id="resp_fresh",
                item_id="item_fresh",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(fresh_pcm).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad_fresh",
                type="response.output_audio.done",
                response_id="resp_fresh",
                item_id="item_fresh",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd_fresh",
                type="response.done",
                response=RealtimeResponse(id="resp_fresh", status="completed"),
            )
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        pm.start_new_audio_stream.assert_awaited_once_with(
            "resp_fresh-item_fresh", (24000, 1)
        )
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [fresh_pcm]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_socket_drop_mid_response_ends_orphaned_stream(self):
        socket1 = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        socket2 = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket1, socket2])
        manager, pm = build_manager(client)
        manager._connection_handler._max_retry_delay = 0.05

        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        await socket1.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d1",
                type="response.output_audio.delta",
                response_id="resp_drop",
                item_id="item_drop",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(b"\x12\x34" * 32).decode("ascii"),
            )
        )
        await wait_until(lambda: pm.add_audio_chunk.await_count == 1)

        manager._connection_handler._retry_delay = 0.01
        await socket1.close_stream()

        await wait_until(lambda: pm.clear_stream_playback.await_count == 1)
        pm.clear_stream_playback.assert_awaited_once_with("resp_drop-item_drop")
        await wait_until(
            lambda: (
                manager.is_connected()
                and manager._connection_handler.get_active_connection() is socket2
            )
        )

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancel_truncates_using_audiosource_played_ms_and_content_index(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        # Simulate Discord AudioSource.read() having consumed 6 frames = 120 ms
        pm = make_playback_manager_mock(played_ms=120)
        manager, pm = build_manager(client, playback_mock=pm)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Send 500 ms of 24 kHz mono 16-bit PCM (24000 bytes)
        pcm_500ms = b"\x11\x22" * 12000
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc",
                type="response.created",
                response=RealtimeResponse(id="resp_trunc", status="in_progress"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_dt",
                type="response.output_audio.delta",
                response_id="resp_trunc",
                item_id="item_trunc",
                output_index=0,
                content_index=1,
                delta=base64.b64encode(pcm_500ms).decode("ascii"),
            )
        )
        await wait_until(lambda: pm.add_audio_chunk.await_count == 1)

        assert await manager.cancel_ongoing_response() is True

        cancel_calls = [
            payload for name, payload in socket.call_log if name == "response.cancel"
        ]
        truncate_calls = [
            payload
            for name, payload in socket.call_log
            if name == "conversation.item.truncate"
        ]
        assert cancel_calls == ["resp_trunc"]
        assert truncate_calls == [
            {
                "item_id": "item_trunc",
                "content_index": 1,
                "audio_end_ms": 120,
            }
        ]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancel_after_response_done_truncates_unplayed_tail_without_spurious_cancel(
        self,
    ):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        # Server already finished streaming 500 ms, Discord has only read 80 ms so far
        pm = make_playback_manager_mock(played_ms=80)
        manager, pm = build_manager(client, playback_mock=pm)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        pcm_500ms = b"\x22\x33" * 12000
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc",
                type="response.created",
                response=RealtimeResponse(id="resp_done", status="in_progress"),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d",
                type="response.output_audio.delta",
                response_id="resp_done",
                item_id="item_done",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(pcm_500ms).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad",
                type="response.output_audio.done",
                response_id="resp_done",
                item_id="item_done",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd",
                type="response.done",
                response=RealtimeResponse(id="resp_done", status="completed"),
            )
        )
        await wait_until(
            lambda: (
                pm.end_audio_stream.await_count == 1
                and not manager._event_handler_adapter.has_in_flight_response()
            )
        )

        # User interrupts while local Discord playback is still playing buffered tail
        assert await manager.cancel_ongoing_response() is True

        assert not any(name == "response.cancel" for name, _ in socket.call_log)
        pm.clear_stream_playback.assert_awaited_once_with("resp_done-item_done")
        truncate_calls = [
            payload
            for name, payload in socket.call_log
            if name == "conversation.item.truncate"
        ]
        assert truncate_calls == [
            {
                "item_id": "item_done",
                "content_index": 0,
                "audio_end_ms": 80,
            }
        ]

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_cancelled_or_rejected_pending_create_never_suppresses_next_turn(
        self,
    ):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket])
        manager, pm = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Turn 1 submitted and cancelled before server EVER emits response.created
        assert await manager.send_audio_turn(b"\x01\x02" * 100) is TurnSendResult.SENT
        assert await manager.cancel_ongoing_response() is True

        # Turn 2 submitted; server NEVER emitted response.created for Turn 1, only for Turn 2
        assert await manager.send_audio_turn(b"\x03\x04" * 100) is TurnSendResult.SENT
        turn2_id = [
            payload["metadata"]["voicecord_turn_id"]
            for name, payload in socket.call_log
            if name == "response.create"
        ][1]
        reply_pcm = b"\x77\x88" * 32
        await socket.push(
            ResponseCreatedEvent(
                event_id="evt_rc2",
                type="response.created",
                response=RealtimeResponse(
                    id="resp_turn2",
                    status="in_progress",
                    metadata={"voicecord_turn_id": turn2_id},
                ),
            )
        )
        await socket.push(
            ResponseAudioDeltaEvent(
                event_id="evt_d2",
                type="response.output_audio.delta",
                response_id="resp_turn2",
                item_id="item_turn2",
                output_index=0,
                content_index=0,
                delta=base64.b64encode(reply_pcm).decode("ascii"),
            )
        )
        await socket.push(
            ResponseAudioDoneEvent(
                event_id="evt_ad2",
                type="response.output_audio.done",
                response_id="resp_turn2",
                item_id="item_turn2",
                output_index=0,
                content_index=0,
            )
        )
        await socket.push(
            ResponseDoneEvent(
                event_id="evt_rd2",
                type="response.done",
                response=RealtimeResponse(id="resp_turn2", status="completed"),
            )
        )

        await wait_until(lambda: pm.end_audio_stream.await_count == 1)
        assert [c.args[0] for c in pm.add_audio_chunk.await_args_list] == [reply_pcm]

        # Also verify server error rejecting a response.create clears in-flight state
        assert await manager.send_audio_turn(b"\x05\x06" * 100) is TurnSendResult.SENT
        assert manager._event_handler_adapter.has_in_flight_response()
        await socket.push(
            make_error_event(
                code="conversation_already_has_active_response",
                message="Rejected create",
                event_id=socket.last_create_event_id,
            )
        )
        await wait_until(
            lambda: (
                pm.end_audio_stream.await_count == 1
                and not manager._event_handler_adapter.has_in_flight_response()
            )
        )

        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_partial_append_failure_replaces_socket(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        append_count = 0

        async def flaky_append(*, audio: str, event_id: Any = None) -> None:
            nonlocal append_count
            append_count += 1
            if append_count == 2:
                raise RuntimeError("transient append error")
            socket.call_log.append(("input_audio_buffer.append", audio))

        socket.input_audio_buffer = SimpleNamespace(
            append=flaky_append,
            commit=socket._audio_commit,
            clear=socket._audio_clear,
        )

        replacement = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([socket, replacement])
        manager, _ = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        # Multi-chunk turn fails on chunk 2 -> must quarantine and NOT commit
        large_pcm = b"\xaa\xbb" * (OPENAI_MAX_AUDIO_CHUNK_BYTES // 2 + 500)
        assert await manager.send_audio_turn(large_pcm) is TurnSendResult.FAILED

        ops = [name for name, _ in socket.call_log]
        assert ops == [
            "session.update",
            "input_audio_buffer.append",
        ]

        # Next turn succeeds cleanly without residue
        small_pcm = b"\x11\x22" * 100
        assert await manager.send_audio_turn(small_pcm) is TurnSendResult.SENT
        assert socket.closed
        assert [name for name, _ in replacement.call_log][1:] == [
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "response.create",
        ]

        await manager.disconnect()


class TestOpenAITurnAbort:
    @pytest.mark.asyncio
    async def test_abort_before_any_write_keeps_socket_healthy(self):
        socket = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        manager, _ = build_manager(FakeAsyncOpenAI([socket]))
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        result = await manager.send_audio_turn(
            b"\x01\x02" * 100, should_abort=lambda: True
        )

        assert result is TurnSendResult.ABORTED and not result
        assert [name for name, _ in socket.call_log] == ["session.update"]
        assert manager.is_connected()
        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_revoke_mid_upload_stops_chunks_and_quarantines_socket(self):
        first = FakeRealtimeSocket(auto_events_on_update=[make_session_updated_event()])
        second = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([first, second])
        manager, _ = build_manager(client)
        on_connect, on_disconnect = AsyncMock(), AsyncMock()
        assert await manager.connect(on_connect, on_disconnect) is True
        appended = 0
        original_append = first.input_audio_buffer.append

        async def append(*, audio, event_id=None):
            nonlocal appended
            appended += 1
            await original_append(audio=audio)

        first.input_audio_buffer = SimpleNamespace(
            append=append,
            commit=first._audio_commit,
            clear=first._audio_clear,
        )
        pcm = b"\xaa\xbb" * (OPENAI_MAX_AUDIO_CHUNK_BYTES + 10)

        result = await manager.send_audio_turn(pcm, should_abort=lambda: appended >= 1)

        assert result is TurnSendResult.ABORTED
        ops = [name for name, _ in first.call_log]
        assert ops == ["session.update", "input_audio_buffer.append"]
        await wait_until(
            lambda: len(client.connect_calls) == 2 and manager.is_connected()
        )
        on_disconnect.assert_not_awaited()
        assert await manager.send_audio_turn(b"\x01\x02" * 10) is TurnSendResult.SENT
        assert [name for name, _ in second.call_log] == [
            "session.update",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "response.create",
        ]
        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_revoke_after_commit_never_requests_response(self):
        first = FakeRealtimeSocket(auto_events_on_update=[make_session_updated_event()])
        second = FakeRealtimeSocket(
            auto_events_on_update=[make_session_updated_event()]
        )
        client = FakeAsyncOpenAI([first, second])
        manager, _ = build_manager(client)
        assert await manager.connect(AsyncMock(), AsyncMock()) is True

        result = await manager.send_audio_turn(
            b"\x01\x02" * 100,
            should_abort=lambda: any(
                n == "input_audio_buffer.commit" for n, _ in first.call_log
            ),
        )

        assert result is TurnSendResult.ABORTED
        assert "response.create" not in [name for name, _ in first.call_log]
        await wait_until(
            lambda: len(client.connect_calls) == 2 and manager.is_connected()
        )
        await manager.disconnect()

    @pytest.mark.asyncio
    async def test_aclose_closes_openai_client(self):
        client = FakeAsyncOpenAI([])
        client.close = AsyncMock()
        manager, _ = build_manager(client)
        await manager.aclose()
        client.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_turn_error_listener_fires_for_failed_response_with_code_only(
        self, caplog
    ):
        from src.ai_services.providers.openai.event_mapper import (
            OpenAIEventHandlerAdapter,
        )

        adapter = OpenAIEventHandlerAdapter(MagicMock(), (24000, 1))
        seen: list[str] = []
        adapter.on_turn_error = seen.append
        marker = "SECRET_PROVIDER_MESSAGE_DO_NOT_LEAK"

        with caplog.at_level("DEBUG"):
            await adapter.dispatch_event(
                SimpleNamespace(
                    type="response.done",
                    response=SimpleNamespace(
                        id="resp_fail_1",
                        status="failed",
                        status_details=SimpleNamespace(
                            error=SimpleNamespace(
                                code="insufficient_quota",
                                message=marker,
                            ),
                            reason="error",
                        ),
                    ),
                )
            )
            adapter.register_pending_turn("turn-1", "evt-1")
            await adapter.dispatch_event(
                make_error_event(
                    code="rate_limit_exceeded",
                    message=marker,
                    event_id="evt-1",
                )
            )

        assert seen == ["insufficient_quota", "rate_limit_exceeded"]
        assert marker not in caplog.text
        assert all(marker not in code for code in seen)

    @pytest.mark.asyncio
    async def test_turn_error_listener_ignores_benign_and_cancelled(self):
        from src.ai_services.providers.openai.event_mapper import (
            OpenAIEventHandlerAdapter,
        )

        adapter = OpenAIEventHandlerAdapter(MagicMock(), (24000, 1))
        seen: list[str] = []
        adapter.on_turn_error = seen.append

        adapter.register_pending_turn("turn-2", "evt-2")
        await adapter.dispatch_event(
            make_error_event(code="response_cancel_not_active", message="benign")
        )
        await adapter.dispatch_event(
            SimpleNamespace(
                type="response.done",
                response=SimpleNamespace(id="resp_c1", status="cancelled"),
            )
        )
        adapter._suppress_response_id("resp_suppressed")
        await adapter.dispatch_event(
            SimpleNamespace(
                type="response.done",
                response=SimpleNamespace(
                    id="resp_suppressed",
                    status="failed",
                    status_details=SimpleNamespace(
                        error=SimpleNamespace(code="server_error", message="ignored")
                    ),
                ),
            )
        )
        assert seen == []
