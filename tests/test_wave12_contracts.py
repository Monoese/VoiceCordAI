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
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotStateEnum, RecordingMethod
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


def provider():
    return SimpleNamespace(
        is_connected=lambda: True,
        processing_audio_format=(24000, 1),
        connect=AsyncMock(return_value=True),
        disconnect=AsyncMock(),
        cancel_ongoing_response=AsyncMock(return_value=True),
        suppress_callbacks=MagicMock(),
        suppress_owner=MagicMock(return_value=None),
        send_audio_turn=AsyncMock(return_value=TurnSendResult.SENT),
    )


async def live(manager=None):
    guild = SimpleNamespace(id=1, voice_client=None)
    session = GuildSession(guild, MagicMock(), {})
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(
        return_value=SimpleNamespace(id=7, voice_states={1: None})
    )
    session.voice_connection.stop_playback = MagicMock()
    session.ai_coordinator.active_ai_service_manager = manager or provider()
    session._audio_processor.convert = AsyncMock(return_value=PCM)
    session.send_notice = AsyncMock()
    session._audio_sink = MagicMock()
    session._audio_sink.stop_and_get_audio.return_value = PCM
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.set_active_ai_provider_name("openai")
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["remove", "clear", "delete"])
async def test_stalled_switch_and_revoke_fence_during_create(operation):
    wire = FaultTransport("create")
    session = await live(wire.attach())
    manager = provider()
    entered, resume = asyncio.Event(), asyncio.Event()

    async def connect(**kwargs):
        entered.set()
        await resume.wait()
        return True

    manager.connect = connect
    session.ai_coordinator.ai_service_factories["gemini"] = (lambda **kw: manager, {})
    token = await session.bot_state.grant_consent(1)
    session._active_grant_token = token
    await session.bot_state.start_recording(user_id=1, method=RecordingMethod.WakeWord)
    await session.on_vad_speech_end(1)
    await asyncio.wait_for(wire.entered.wait(), 1)
    switch = asyncio.create_task(session.set_provider(AsyncMock(), "gemini"))
    await asyncio.wait_for(entered.wait(), 1)
    assert not session._action_lock.locked()
    async with session._action_lock:
        if operation == "remove":
            action = session.handle_consent_reaction(1, False)
        elif operation == "clear":
            action = session.handle_reactions_cleared("consent")
        else:
            action = session.handle_status_message_deleted()
        revoke = asyncio.create_task(action)
        await asyncio.sleep(0)
        assert not session.bot_state.is_consent_token_valid(1, token)
        await wire.reply()
        wire.pm.add_audio_chunk.assert_not_awaited()
    wire.release.set()
    await revoke
    await asyncio.gather(*(t for _, t in session._turn_tasks.values()))
    resume.set()
    await switch
    assert session._last_sent_turn is None
    await session.cleanup()


@pytest.mark.asyncio
async def test_queued_grant_does_not_resurrect_after_remove():
    session = await live()
    session._audio_sink = None
    async with session._action_lock:
        first = asyncio.create_task(session.handle_consent_reaction(1, True))
        remove = asyncio.create_task(session.handle_consent_reaction(1, False))
        await asyncio.sleep(0)
    await asyncio.gather(first, remove)
    assert session.bot_state.get_consent_token(1) is None
    await session.handle_consent_reaction(1, True)
    assert session.bot_state.get_consent_token(1) is not None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        TurnSendResult.FAILED,
        TurnSendResult.SENT,
        TurnSendResult.ABORTED,
        RuntimeError(MARKER),
    ],
)
async def test_switch_mid_upload_frozen_owner(result):
    old, new = provider(), provider()
    session = await live(old)
    session.ai_coordinator.ai_service_factories["gemini"] = (lambda **kw: new, {})
    entered, resume = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        entered.set()
        await resume.wait()
        if isinstance(result, Exception):
            raise result
        return result

    old.send_audio_turn = delayed
    session._handle_finished_recording(PCM)
    await asyncio.wait_for(entered.wait(), 1)
    await session.set_provider(AsyncMock(), "gemini")
    resume.set()
    await asyncio.gather(*(t for _, t in session._turn_tasks.values()))
    assert session.ai_coordinator.active_ai_service_manager is new
    assert session._last_sent_turn is None
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    new.suppress_owner.assert_not_called()
    new.cancel_ongoing_response.assert_not_called()
    session.send_notice.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["convert", "send"])
async def test_bad_turn_does_not_wedge_next_ptt(stage, caplog):
    manager = provider()
    session = await live(manager)
    if stage == "convert":
        session._audio_processor.convert.side_effect = [ValueError(MARKER), PCM]
    else:
        manager.send_audio_turn.side_effect = [
            TurnSendResult.FAILED,
            TurnSendResult.SENT,
        ]
    for _ in range(2):
        await session.handle_pushtotalk_reaction(1, True)
        assert session.bot_state.current_state == BotStateEnum.RECORDING
        await session.handle_pushtotalk_reaction(1, False)
        await asyncio.gather(*(t for _, t in session._turn_tasks.values()))
        assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session._last_sent_turn.session_id == 2
    session.send_notice.assert_awaited_once()
    assert MARKER not in str(session.send_notice.await_args) + caplog.text
    await session.cleanup()


@pytest.mark.asyncio
async def test_offline_switch_and_same_provider_recovery(caplog):
    session = await live()
    ctx = AsyncMock()
    new = provider()
    factory = MagicMock(return_value=new)
    session.ai_coordinator.ai_service_factories["openai"] = (factory, {})
    await session.bot_state.enter_connection_error_state()
    session.voice_connection.is_connected.return_value = False
    await session.set_provider(ctx, "openai")
    factory.assert_not_called()
    session.voice_connection.is_connected.return_value = True
    factory.side_effect = ValueError(MARKER)
    await session.set_provider(ctx, "openai")
    assert MARKER not in caplog.text + str(ctx.send.await_args_list)
    assert "Reference" in str(ctx.send.await_args)
    factory.side_effect = None
    await session.set_provider(ctx, "openai")
    assert session.ai_coordinator.active_ai_service_manager is new
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await session.cleanup()
