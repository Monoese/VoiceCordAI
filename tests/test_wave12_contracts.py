"""Fault-injected contracts across the provider, coordinator and Discord session."""

import asyncio
import base64
import logging
import runpy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types
from openai.types.realtime import RealtimeAudioConfigInput

from src.ai_services.base_connection import BaseConnectionHandler
from src.ai_services.interface import TurnSendResult
from src.ai_services.providers.gemini import config as gemini
from src.ai_services.providers.gemini.event_handler import (
    TurnStartEvent,
    TurnMessageEvent,
    TurnEndEvent,
)
from src.ai_services.providers.gemini.manager import GeminiRealtimeManager
from src.ai_services.providers.openai import config as openai
from src.ai_services.providers.openai.connection import validate_session_updated
from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
from src.audio.playback import AudioPlaybackManager
from src.exceptions import AIConnectionError, ConfigurationError

PCM = bytes(9600)  # 200 ms, 24 kHz mono
MARKER = "PRIVATE_UTTERANCE"


class FaultTransport:
    """One pinned socket. Gates control writes independently of server events."""

    def __init__(self, fault=None):
        self.fault = fault
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.writes = []
        self.input_audio_buffer = SimpleNamespace(
            append=self.append, commit=self.commit
        )
        self.response = SimpleNamespace(create=self.create, cancel=self.cancel)
        self.conversation = SimpleNamespace(
            item=SimpleNamespace(truncate=self.truncate)
        )

    async def write(self, op):
        self.writes.append(op)
        if op == self.fault:
            self.entered.set()
            await self.release.wait()

    async def append(self, **kw):
        await self.write("append")

    async def commit(self, *, event_id):
        await self.write("commit")
        if self.fault == "no_ack":
            return
        if self.fault == "reject":
            await self.manager._event_callback(
                {"type": "error", "error": {"event_id": event_id, "message": MARKER}}
            )
        else:
            await self.manager._event_callback({"type": "input_audio_buffer.committed"})

    async def create(self, *, response, event_id):
        self.metadata = response["metadata"]
        await self.write("create")

    async def cancel(self, response_id=None):
        await self.write("cancel" if not response_id else f"cancel-{response_id}")

    async def truncate(self, **payload):
        self.truncated = payload
        await self.write("truncate")

    async def send_realtime_input(self, **kwargs):
        await self.write(next(iter(kwargs)))

    async def reply(self):
        await self.manager._event_callback(
            {
                "type": "response.created",
                "response": {"id": "r", "metadata": self.metadata},
            }
        )
        await self.manager._event_callback(
            {
                "type": "response.output_audio.delta",
                "response_id": "r",
                "item_id": "i",
                "delta": base64.b64encode(PCM).decode(),
            }
        )

    def attach(self, provider="openai", timeout=1):
        self.pm = MagicMock(spec=AudioPlaybackManager)
        self.pm.get_stream_played_ms.return_value = 40
        if provider == "openai":
            with patch("src.ai_services.providers.openai.manager.AsyncOpenAI"):
                self.manager = OpenAIRealtimeManager(
                    self.pm,
                    dict(
                        openai.OPENAI_SERVICE_CONFIG,
                        api_key="test",
                        request_timeout=timeout,
                    ),
                )
            self.manager._connection_handler._connection_object = self
        else:
            with patch("src.ai_services.providers.gemini.manager.genai.Client"):
                self.manager = GeminiRealtimeManager(
                    self.pm,
                    dict(
                        gemini.GEMINI_SERVICE_CONFIG,
                        api_key="test",
                        request_timeout=timeout,
                    ),
                )
            self.manager._connection_handler._session_object = self
        handler = self.manager._connection_handler
        handler._connected_event.set()
        handler.request_reconnect = MagicMock(
            side_effect=handler._connected_event.clear
        )
        return self.manager


@pytest.mark.parametrize("fault", ["append", "commit", "create", "no_ack", "reject"])
@pytest.mark.asyncio
async def test_ambiguous_write_or_missing_commit_ack_quarantines(fault, caplog):
    wire = FaultTransport(fault)
    manager = wire.attach(timeout=0.03)
    assert await manager.send_audio_turn(PCM) is TurnSendResult.FAILED
    manager._connection_handler.request_reconnect.assert_called_once()
    assert manager._commit is None
    if fault == "create":
        await wire.reply()
        wire.pm.add_audio_chunk.assert_not_awaited()
    else:
        assert "create" not in wire.writes
    assert MARKER not in caplog.text


@pytest.mark.asyncio
async def test_late_reply_suppressed_and_cancelled_during_create():
    wire = FaultTransport("create")
    manager = wire.attach()
    revoked = asyncio.Event()
    send = asyncio.create_task(
        manager.send_audio_turn(PCM, revoked.is_set, owner_key=1)
    )
    await asyncio.wait_for(wire.entered.wait(), 1)
    revoked.set()
    manager.suppress_owner(1)
    await wire.reply()
    await manager._drain_controls()
    assert "cancel-r" in wire.writes
    wire.pm.start_new_audio_stream.assert_not_awaited()
    wire.release.set()
    assert await send is TurnSendResult.ABORTED
    manager._connection_handler.request_reconnect.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["activity_start", "audio", "activity_end"])
async def test_gemini_ambiguous_activity_quarantines(fault):
    wire = FaultTransport(fault)
    manager = wire.attach("gemini", timeout=0.03)
    assert await manager.send_audio_turn(PCM) is TurnSendResult.FAILED
    manager._connection_handler.request_reconnect.assert_called_once()


@pytest.mark.asyncio
async def test_gemini_typed_interaction_and_pending_revoke(caplog):
    wire = FaultTransport()
    manager = wire.attach("gemini")
    event = manager._event_callback
    await event(TurnStartEvent("first"))
    caplog.set_level(logging.DEBUG)
    for part in [
        types.Part(text=MARKER),
        types.Part.from_bytes(data=PCM, mime_type="audio/pcm"),
        types.Part.from_bytes(data=PCM, mime_type="audio/pcm"),
    ]:
        await event(
            TurnMessageEvent(
                types.LiveServerMessage(
                    server_content=types.LiveServerContent(
                        model_turn=types.Content(parts=[part]),
                        turn_complete=True,
                        interaction_status="IN_PROGRESS",
                    )
                )
            )
        )
    assert MARKER not in caplog.text
    assert wire.pm.add_audio_chunk.await_count == 2
    wire.pm.end_audio_stream.assert_not_awaited()
    await event(TurnEndEvent("first"))
    wire.pm.end_audio_stream.assert_awaited_once()
    assert await manager.send_audio_turn(PCM, owner_key=2) is TurnSendResult.SENT
    await manager.cancel_ongoing_response()
    manager._connection_handler.request_reconnect.assert_called_once()


@pytest.mark.parametrize("field", ["SESSION_SETUP_TIMEOUT", "REQUEST_TIMEOUT"])
@pytest.mark.parametrize("module,provider", [(openai, "OPENAI"), (gemini, "GEMINI")])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "broken"])
def test_invalid_timeout(module, provider, field, value, monkeypatch):
    name = f"{provider}_{field}"
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name):
        runpy.run_path(module.__file__)


def test_session_echo_requires_explicit_null_and_consistent_formats():
    expected = openai.OPENAI_SERVICE_INITIAL_SESSION_DATA
    audio = {"input": RealtimeAudioConfigInput()}
    with pytest.raises(AIConnectionError, match="turn_detection"):
        validate_session_updated({"audio": audio}, expected)
    audio["input"] = RealtimeAudioConfigInput(turn_detection=None)
    validate_session_updated({"audio": audio}, expected)
    for fmt in [{"type": "audio/pcmu"}, {"rate": 16000}, {"codec": "opus"}]:
        with pytest.raises(AIConnectionError):
            validate_session_updated(
                {"audio": {**audio, "output": {"format": fmt}}}, expected
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_mode", ["normal", "error", "rotation"])
async def test_replacement_waits_for_new_socket_even_on_close_error(exit_mode):
    replacing, resume = asyncio.Event(), asyncio.Event()

    class Socket(BaseConnectionHandler):
        attempts = 0

        async def _connection_logic(self):
            self.attempts += 1
            if self.attempts == 1:
                await self._mark_ready()
                if exit_mode == "rotation":
                    self.request_planned_rotation()
                    return
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if exit_mode == "error":
                        raise OSError("close failed")
                    return
            replacing.set()
            await resume.wait()
            raise OSError("replacement failed")

    socket = Socket()
    lost = AsyncMock()
    await socket.connect(AsyncMock(), AsyncMock(), lost)
    await socket.wait_until_connected()
    if exit_mode != "rotation":
        socket.request_reconnect()
    await asyncio.wait_for(replacing.wait(), 1)
    assert socket.is_quarantine_reconnecting()
    assert not socket._quarantine_done_event.is_set()
    lost.assert_not_awaited()
    resume.set()
    assert not await asyncio.wait_for(socket.wait_for_quarantine_reconnect(), 1)
    lost.assert_awaited_once()
    await socket.disconnect()
