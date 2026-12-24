"""Session safety contracts: fault-injected consent, teardown, and turn-lifecycle tests."""

import asyncio
from tests.support.ingress import write_turn
import base64
import logging
import runpy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import types
from openai.types.realtime import RealtimeAudioConfigInput

from tests.support import probe
from src.ai_services.base_connection import BaseConnectionHandler
from src.ai_services.interface import TurnSendResult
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
from src.bot.session.context import GLOBAL_DETECTORS
from src.bot.session import session_ui_manager
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotStateEnum, RecordingMethod
from src.config import config as config_module
from src.exceptions import AIConnectionError, ConfigurationError
from tests.support.providers import (
    gemini_realtime_settings,
    openai_realtime_settings,
    spec,
)
from tests.support.sessions import (
    PCM,
    drain_turns as drain,
    fake_turn_provider as provider,
    make_turn_session as live,
)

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
                    openai_realtime_settings(api_key="test", request_timeout=timeout),
                )
            self.manager._connection_handler._connection_object = self
        else:
            with patch("src.ai_services.providers.gemini.manager.genai.Client"):
                self.manager = GeminiRealtimeManager(
                    self.pm,
                    gemini_realtime_settings(api_key="test", request_timeout=timeout),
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
@pytest.mark.parametrize("provider", ["OPENAI", "GEMINI"])
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "broken"])
def test_invalid_timeout(provider, field, value, monkeypatch):
    name = f"{provider}_{field}"
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError, match=name):
        runpy.run_path(config_module.__file__)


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
                        raise OSError("close failed") from None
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
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **kw: manager
    )
    token = await session.bot_state.grant_consent(1)
    session.turns.active_grant_token = token
    await session.bot_state.start_recording(user_id=1, method=RecordingMethod.WakeWord)
    await session.on_vad_speech_end(1)
    await asyncio.wait_for(wire.entered.wait(), 1)
    switch = asyncio.create_task(session.set_provider(AsyncMock(), "gemini"))
    await asyncio.wait_for(entered.wait(), 1)
    assert not session.deps.lock.locked()
    async with session.deps.lock:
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
    await session.wait_quiescent()
    resume.set()
    await switch
    assert session.turns.last_sent_turn is None
    await session.cleanup()


@pytest.mark.asyncio
async def test_queued_grant_does_not_resurrect_after_remove():
    session = await live()
    session.turns.audio_sink = None
    async with session.deps.lock:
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
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **kw: new
    )
    entered, resume = asyncio.Event(), asyncio.Event()

    async def delayed(*args, **kwargs):
        entered.set()
        await resume.wait()
        if isinstance(result, Exception):
            raise result
        return result

    old.send_audio_turn = delayed
    session.turns.handle_finished_recording(PCM)
    await asyncio.wait_for(entered.wait(), 1)
    await session.set_provider(AsyncMock(), "gemini")
    resume.set()
    await session.wait_quiescent()
    assert session.ai_coordinator.active_ai_service_manager is new
    assert session.turns.last_sent_turn is None
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    new.suppress_owner.assert_not_called()
    new.cancel_ongoing_response.assert_not_called()
    session.notices.send_notice.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["convert", "send"])
async def test_bad_turn_does_not_wedge_next_ptt(stage, caplog):
    manager = provider()
    session = await live(manager)
    if stage == "convert":
        session.turns.audio_processor.convert.side_effect = [ValueError(MARKER), PCM]
    else:
        manager.send_audio_turn.side_effect = [
            TurnSendResult.FAILED,
            TurnSendResult.SENT,
        ]
    for _ in range(2):
        await session.handle_pushtotalk_reaction(1, True)
        assert session.bot_state.current_state == BotStateEnum.RECORDING
        await session.handle_pushtotalk_reaction(1, False)
        await session.wait_quiescent()
        assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session.turns.last_sent_turn.session_id == 2
    session.notices.send_notice.assert_awaited_once()
    assert MARKER not in str(session.notices.send_notice.await_args) + caplog.text
    await session.cleanup()


@pytest.mark.asyncio
async def test_offline_switch_and_same_provider_recovery(caplog):
    session = await live()
    ctx = AsyncMock()
    new = provider()
    factory = MagicMock(return_value=new)
    session.ai_coordinator.provider_specs["openai"] = spec("openai", factory=factory)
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


# --- Wave 2: session, cog, UI and process lifecycle ---------------------------

import os  # noqa: E402
import signal  # noqa: E402

import discord  # noqa: E402

import main as main_module  # noqa: E402
from src.bot.cogs.voice_cog import VoiceCog  # noqa: E402
from src.bot.session.session_ui_manager import SessionUIManager  # noqa: E402
from src.bot.session.notices import escape_inline  # noqa: E402
from src.bot.session.voice_connection_manager import (  # noqa: E402
    VoiceConnectionManager,
)
from src.bot.state import BotState  # noqa: E402
from src.config.config import Config  # noqa: E402


@pytest.mark.asyncio
async def test_interrupt_records_while_remote_cancel_is_gated():
    """C18: RECORDING is published under the lock; cancel/truncate run off-lock
    and are still ordered ahead of the next turn's first write on the socket."""
    wire = FaultTransport("cancel-r")
    manager = wire.attach()
    session = await live(manager)
    assert await manager.send_audio_turn(PCM, owner_key=0) is TurnSendResult.SENT
    await wire.reply()
    wire.writes.clear()

    await session.handle_pushtotalk_reaction(1, True)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    await asyncio.wait_for(wire.entered.wait(), 1)
    assert not session.deps.lock.locked()
    session.voice_connection.stop_playback.assert_called()

    await session.handle_pushtotalk_reaction(1, False)
    for _ in range(5):
        await asyncio.sleep(0)
    assert wire.writes == ["cancel-r"]
    wire.release.set()
    await drain(session)
    assert wire.writes[0] == "cancel-r"
    assert wire.writes.index("append") > wire.writes.index("cancel-r")
    assert wire.writes[-1] == "create"
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,ends",
    [
        ([(7, 8)], True),
        ([(7, None), (None, 8)], True),
        ([(7, None), (None, 7)], False),
    ],
    ids=["A-B", "A-disc-B", "A-disc-A"],
)
async def test_channel_isolation(path, ends):
    """X03: only a return to the origin channel keeps the session."""
    session = await live()
    session.origin_channel_id = 7
    token = await session.bot_state.grant_consent(1)
    session.turns.active_grant_token = token
    await session.bot_state.start_recording(user_id=1, method=RecordingMethod.WakeWord)
    results = [await session.handle_voice_connection_update(*hop) for hop in path]
    assert results[:-1] == [False] * (len(path) - 1)
    assert results[-1] is ends
    assert session.bot_state.current_state != BotStateEnum.RECORDING
    session.turns.audio_sink.stop_and_get_audio.assert_not_called()
    if ends:
        assert session.flags.control_lost
        assert not session.bot_state.is_consent_token_valid(1, token)
        session.voice_connection.stop_playback.assert_called()
        session.ai_coordinator.active_ai_service_manager.suppress_owner.assert_called()
    else:
        assert session.bot_state.current_state == BotStateEnum.STANDBY
        assert session.bot_state.is_consent_token_valid(1, token)
    await session.cleanup()


def cog_with(session, guild_id=1):
    bot = MagicMock()
    bot.user.id = 99
    cog = VoiceCog(bot, {})
    cog._sessions[guild_id] = session
    return cog


def mock_session(**kwargs):
    session = MagicMock(spec=GuildSession)
    session.cleanup = AsyncMock()
    session.send_notice = AsyncMock()
    session.is_closed = False
    session.ui_manager = SimpleNamespace(channel_id=5, parent_channel_id=4)
    session.notices = MagicMock()
    for key, value in kwargs.items():
        setattr(session, key, value)
    return session


@pytest.mark.asyncio
async def test_cog_ends_session_when_moved_to_another_channel():
    session = mock_session(handle_voice_connection_update=AsyncMock(return_value=True))
    cog = cog_with(session)
    member = SimpleNamespace(id=99, guild=SimpleNamespace(id=1))
    await cog.on_voice_state_update(
        member,
        SimpleNamespace(channel=SimpleNamespace(id=7)),
        SimpleNamespace(channel=SimpleNamespace(id=8)),
    )
    assert 1 not in cog._sessions
    session.cleanup.assert_awaited_once()
    assert "moved out" in session.send_notice.await_args.args[0]
    assert not probe.cog_disconnect_timers(cog)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["channel", "parent", "thread", "guild", "other"])
async def test_control_plane_loss_fails_closed(event):
    """X04: deleting the status channel/thread or losing the guild ends the session."""
    session = mock_session()
    cog = cog_with(session)
    guild = SimpleNamespace(id=1)
    if event in ("channel", "parent", "other"):
        cid = {"channel": 5, "parent": 4, "other": 6}[event]
        await cog.on_guild_channel_delete(SimpleNamespace(id=cid, guild=guild))
    elif event == "thread":
        await cog.on_raw_thread_delete(SimpleNamespace(guild_id=1, thread_id=5))
    else:
        await cog.on_guild_unavailable(guild)
    if event == "other":
        assert cog._sessions[1] is session
        session.fence_control_lost.assert_not_called()
    else:
        session.fence_control_lost.assert_called_once()
        session.cleanup.assert_awaited_once()
        assert 1 not in cog._sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [discord.NotFound, discord.Forbidden])
async def test_status_edit_loss_fails_closed(error):
    session = await live()
    cog = cog_with(session)
    ended = asyncio.get_running_loop().create_future()
    session.on_session_lost = lambda reason: ended.set_result(
        cog._request_end(1, session, reason)
    )
    response = SimpleNamespace(status=404, reason="x")
    message = MagicMock()
    message.edit = AsyncMock(side_effect=error(response, "gone"))
    message.delete = AsyncMock()
    session.ui_manager.standby_message = message
    session.ui_manager.start()
    session.ui_manager.schedule_update()
    await asyncio.wait_for(await asyncio.wait_for(ended, 1), 1)
    assert session.flags.control_lost
    assert 1 not in cog._sessions
    assert session.is_cleaned_up
    assert message.edit.await_count == (2 if error is discord.Forbidden else 1)


@pytest.mark.asyncio
async def test_failed_status_edit_is_retried_without_another_event(monkeypatch):
    monkeypatch.setattr(session_ui_manager, "EDIT_RETRY_S", 0.01)
    session = await live()
    message = MagicMock(delete=AsyncMock())
    message.edit = AsyncMock(side_effect=[TimeoutError, TimeoutError, None])
    session.ui_manager.standby_message = message
    session.ui_manager.start()
    session.ui_manager.schedule_update()
    await asyncio.sleep(0.1)
    assert message.edit.await_count == 3

    message.edit.side_effect = TimeoutError
    session.ui_manager.schedule_update()
    await asyncio.sleep(0.005)
    await session.cleanup()
    edits = message.edit.await_count
    await asyncio.sleep(0.05)
    assert message.edit.await_count == edits


@pytest.mark.asyncio
async def test_wake_word_without_speech_is_discarded():
    """G1/X23: VAD that never heard speech must not send the recording."""
    session = await live()
    token = await session.bot_state.grant_consent(1)
    await session.on_wake_word_detected(SimpleNamespace(id=1, name="a"), token)
    sid = session.bot_state.current_session_id
    await session.on_vad_speech_end(sid, speech_detected=False)
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    session.turns.audio_sink.abort_recording.assert_called_once_with(sid)
    session.turns.audio_sink.stop_and_get_audio.assert_not_called()
    assert not session.turns.tasks
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_name,size,sent",
    [
        ("openai", 1920, False),
        ("openai", 9600, True),
        ("gemini", 1920, False),
        ("gemini", 9600, True),
    ],
)
async def test_turn_short_turn_dropped_locally(provider_name, size, sent, caplog):
    """X12 + UX polish: sub-100 ms turns never reach OpenAI or Gemini commits; 200 ms turns do."""
    manager = provider()
    session = await live(manager)
    session.ai_coordinator.provider_specs[provider_name] = spec(provider_name)
    await session.bot_state.set_active_ai_provider_name(provider_name)
    session.turns.audio_processor.convert = AsyncMock(return_value=bytes(size))
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await drain(session)
    assert manager.send_audio_turn.await_count == int(sent)
    assert session.notices.send_notice.await_count == int(not sent)
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("ack", ["ack", "reject", "no_ack"])
async def test_openai_200ms_commit_acknowledgement(ack):
    wire = FaultTransport(None if ack == "ack" else ack)
    manager = wire.attach(timeout=0.05)
    result = await manager.send_audio_turn(PCM)
    if ack == "ack":
        assert result is TurnSendResult.SENT
        assert wire.writes[-2:] == ["commit", "create"]
    else:
        assert result is TurnSendResult.FAILED
        assert "create" not in wire.writes
        manager._connection_handler.request_reconnect.assert_called_once()


class FakeSink:
    def __init__(self, fail=()):
        self._detectors = {}
        self.fail = set(fail)
        self.loads = []

    def add_user(self, user_id, token=None, *, retired=None):
        self.loads.append(user_id)
        if user_id not in self.fail:
            self._detectors[user_id] = token

    def has_user(self, user_id, expected_token=None):
        return user_id in self._detectors and (
            expected_token is None or self._detectors[user_id] == expected_token
        )

    def remove_user(self, user_id, expected_token=None):
        if self._detectors.get(user_id) == expected_token:
            self._detectors.pop(user_id, None)

    def cleanup(self):
        pass

    def abort_recording(self, *_):
        pass


@pytest.mark.asyncio
async def test_out_of_channel_grants_load_no_detectors():
    """X10/C5: consent is cheap; detectors load only for in-channel users."""
    session = await live()
    sink = session.turns.audio_sink = FakeSink()
    for user_id in range(100, 150):
        await session.handle_consent_reaction(user_id, True)
    assert len(session.bot_state.get_consented_user_ids()) == 50
    assert sink.loads == []
    await session.handle_consent_reaction(1, True)
    assert sink.loads == [1] and 1 in sink._detectors
    channel = session.voice_connection.current_channel()
    member = SimpleNamespace(id=1)
    await session.handle_member_voice_update(
        member, SimpleNamespace(channel=channel), SimpleNamespace(channel=None)
    )
    assert 1 not in sink._detectors and not GLOBAL_DETECTORS
    await session.handle_member_voice_update(
        member, SimpleNamespace(channel=None), SimpleNamespace(channel=channel)
    )
    assert sink.loads == [1, 1] and 1 in sink._detectors
    await session.handle_consent_reaction(1, False)
    assert not sink._detectors and not session.budget.resident
    await session.cleanup()


@pytest.mark.asyncio
async def test_detector_budgets_and_load_failure(monkeypatch):
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 2, raising=False)
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_GLOBAL", 3, raising=False)
    users = {uid: None for uid in range(1, 6)}
    sessions = []
    for guild_id in (1, 2):
        session = await live()
        session.guild.id = guild_id
        session.voice_connection.current_channel.return_value = SimpleNamespace(
            id=7, voice_states=users
        )
        session.turns.audio_sink = FakeSink(fail={3} if guild_id == 1 else ())
        sessions.append(session)
    first, second = sessions
    for uid in (1, 2, 3):
        await first.handle_consent_reaction(uid, True)
    assert first.turns.audio_sink.loads == [1, 2]  # per-guild cap of 2
    for uid in (3, 4):
        await second.handle_consent_reaction(uid, True)
    assert second.turns.audio_sink.loads == [3]  # global cap of 3
    assert len(GLOBAL_DETECTORS) == 3
    await first.handle_consent_reaction(1, False)
    await first.handle_consent_reaction(3, True)
    assert first.turns.audio_sink.loads == [1, 2, 3]  # failed load releases its slot
    first.notices.send_notice.assert_awaited_once()
    assert first.budget.resident == {2}
    await first.cleanup()
    assert GLOBAL_DETECTORS == {(2, 3)}
    await second.cleanup()
    assert not GLOBAL_DETECTORS


@pytest.mark.asyncio
async def test_failing_reader_after_hook_aborts_and_recovers():
    """X11: an unexpected reader exit is noticed, aborts the recording and is
    restarted when the voice connection returns to the origin channel."""
    loop = asyncio.get_running_loop()
    client = MagicMock()
    client.is_connected.return_value = True
    guild = SimpleNamespace(id=1, voice_client=client)
    vcm = VoiceConnectionManager(guild, MagicMock())
    vcm._owned_client = client
    stopped = asyncio.Event()
    assert vcm.start_listening(sink := object(), stopped.set)
    after = client.listen.call_args.kwargs["after"]
    await loop.run_in_executor(None, after, RuntimeError("reader died"))
    await asyncio.wait_for(stopped.wait(), 1)

    # Our own disconnect never reports a failure.
    stopped.clear()
    assert vcm.start_listening(sink, stopped.set)
    after = client.listen.call_args.kwargs["after"]
    client.disconnect = AsyncMock()
    await vcm.disconnect()
    await loop.run_in_executor(None, after, None)
    await asyncio.sleep(0)
    assert not stopped.is_set()

    session = await live()
    session.origin_channel_id = 7
    session.voice_connection.start_listening = MagicMock(return_value=True)
    await session.handle_pushtotalk_reaction(1, True)
    sid = session.bot_state.current_session_id
    # A report that waited behind a restart is about the replaced reader.
    session.deps.on_reader_stopped()
    session.flags.reader_epoch += 1
    await session.wait_quiescent()
    assert session.reader_ok
    session.deps.on_reader_stopped()
    await session.wait_quiescent()
    assert not session.reader_ok
    assert session.bot_state.current_state == BotStateEnum.CONNECTION_ERROR
    session.turns.audio_sink.abort_recording.assert_called_once_with(sid)
    session.notices.send_notice.assert_awaited_once()
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)
    assert session.reader_ok
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raise", "cancel"])
async def test_connect_rollback_survives_send_failure_and_cancel(failure):
    """X06: a send error or cancellation during connect never leaves a zombie."""
    session = mock_session()
    gate = asyncio.Event()

    async def initialize(ctx):
        if failure == "raise":
            raise RuntimeError(MARKER)
        await gate.wait()

    session.initialize_session = initialize
    ctx = MagicMock()
    ctx.guild.id = 1
    ctx.send = AsyncMock(side_effect=discord.DiscordException("send failed"))
    cog = cog_with(session)
    cog._sessions.clear()
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        task = asyncio.create_task(cog._handle_connect_command(ctx))
        if failure == "cancel":
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    assert 1 not in cog._sessions
    session.cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_disconnect_joins_owned_cleanup():
    """X07: cancelling `disconnect` neither cancels nor orphans the teardown."""
    session = await live()
    gate = asyncio.Event()
    shutdown_started = asyncio.Event()

    async def shutdown():
        shutdown_started.set()
        await gate.wait()

    session.ai_coordinator.shutdown = shutdown
    session.voice_connection.disconnect = AsyncMock(return_value=True)
    cog = cog_with(session)
    ctx = MagicMock()
    ctx.guild.id = 1
    ctx.send = AsyncMock()
    command = asyncio.create_task(cog.disconnect_command.callback(cog, ctx))
    await asyncio.wait_for(shutdown_started.wait(), 1)
    cleanup = session.cleanup_task
    command.cancel()
    await asyncio.sleep(0)
    assert not command.done() and not cleanup.done()
    assert 1 not in cog._sessions and cog._cleanup_tasks
    joiner = asyncio.create_task(session.cleanup())
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await command
    await joiner
    assert session.cleanup_task is cleanup
    assert cleanup.done() and not cleanup.cancelled()
    session.voice_connection.disconnect.assert_awaited_once()
    await cog.cog_unload()


@pytest.mark.asyncio
async def test_status_message_bounded_and_escaped():
    """X16/C11/C12: 50 uncached users stay under Discord's limit; names are escaped."""
    state = BotState()
    members = {1: SimpleNamespace(display_name="**@everyone** _x_")}
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=members.get), state)
    for offset in range(50):
        await state.grant_consent(10**17 + offset)
    await state.grant_consent(1)
    content = ui.get_message_content()
    assert len(content) <= 2000
    assert "more" in content and "Use `" in content
    escaped = escape_inline("**@everyone** _x_")
    assert "@everyone" not in escaped and "\\*\\*" in escaped
    assert escaped in content


@pytest.mark.asyncio
async def test_status_updates_coalesce_while_an_edit_is_in_flight():
    state = BotState()
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=lambda _id: None), state)
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def edit(**_):
        entered.set()
        await gate.wait()

    ui.standby_message = SimpleNamespace(edit=AsyncMock(side_effect=edit))
    ui.start()
    ui.schedule_update()
    await asyncio.wait_for(entered.wait(), 1)
    for _ in range(50):
        ui.schedule_update()
    gate.set()
    for _ in range(10):
        await asyncio.sleep(0)
    assert ui.standby_message.edit.await_count == 2
    await ui.stop()


@pytest.fixture
def fake_bot(monkeypatch):
    bot = MagicMock()
    bot.__aenter__ = AsyncMock(return_value=bot)
    bot.__aexit__ = AsyncMock(return_value=False)
    bot.add_cog = AsyncMock()
    monkeypatch.setattr(main_module, "bot", bot)
    monkeypatch.setattr(main_module, "check_configured_models", AsyncMock())
    monkeypatch.setattr(main_module, "configure_logging", MagicMock())
    monkeypatch.setattr(main_module, "verify_opus_available", MagicMock())
    monkeypatch.setattr(main_module, "verify_dave_receive_environment", MagicMock())
    return bot


@pytest.mark.asyncio
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_signal_closes_the_bot_while_the_gateway_is_still_read(fake_bot, sig):
    """Discord confirms a voice leave there; without it discord.py waits 30 s."""
    started = asyncio.Event()
    gateway_stopped = asyncio.Event()

    async def start(_token):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            gateway_stopped.set()

    async def close():
        await asyncio.sleep(0.01)
        assert not gateway_stopped.is_set()

    fake_bot.start = start
    fake_bot.close = AsyncMock(side_effect=close)
    runner = asyncio.create_task(main_module.main())
    await asyncio.wait_for(started.wait(), 1)
    os.kill(os.getpid(), sig)
    await asyncio.wait_for(runner, 1)
    fake_bot.close.assert_awaited_once()
    fake_bot.__aexit__.assert_awaited_once()
    assert gateway_stopped.is_set()
    main_module.verify_opus_available.assert_called_once()


@pytest.mark.asyncio
async def test_login_failure_still_ends_the_process_with_its_error(fake_bot):
    fake_bot.start = AsyncMock(side_effect=discord.LoginFailure("bad token"))
    with pytest.raises(discord.LoginFailure):
        await asyncio.wait_for(main_module.main(), 1)
    fake_bot.__aexit__.assert_awaited_once()


def test_bot_never_pings_by_default():
    mentions = main_module.bot.allowed_mentions
    assert not (mentions.everyone or mentions.users or mentions.roles)


@pytest.mark.asyncio
async def test_cue_is_prewarmed_on_connect():
    session = await live()
    session.voice_connection.audio_playback_manager = MagicMock()
    session.audio_playback_manager.prewarm_cue = MagicMock()
    session.switcher.prewarm_cue()
    await session.wait_quiescent()
    session.audio_playback_manager.prewarm_cue.assert_called_once_with(
        "start_recording"
    )
    await session.cleanup()


# --- Cross-lane merged integration contracts ---


@pytest.mark.asyncio
async def test_merged_real_sink_no_speech_vad_discards_audio(monkeypatch):
    """Real ManualControlSink passes speech_detected=False to GuildSession and discards audio."""
    from src.audio.sinks import ManualControlSink

    session = await live()
    send = AsyncMock(return_value=TurnSendResult.SENT)
    session.ai_coordinator.send_audio_turn = send

    sink = ManualControlSink(
        bot_state=session.bot_state,
        initial_consented_users=set(),
        on_wake_word_detected=session.on_wake_word_detected,
        on_vad_speech_end=session.on_vad_speech_end,
    )
    session.turns.audio_sink = sink
    token = await session.bot_state.grant_consent(1)
    await session.on_wake_word_detected(SimpleNamespace(id=1, name="Alice"), token)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    sid = session.bot_state.current_session_id

    # Simulate captured audio without any speech ever detected by VAD.
    with sink._buffer_lock:
        sink._buffer_session_id = sid
        sink._authority_buffer.extend(b"\x01\x02" * 4000)

    # Trigger the real sink's VAD callback signature (sid, speech_detected=False).
    assert sink._vad_end_takes_flag is True
    await session.on_vad_speech_end(sid, False)
    await session.wait_quiescent()

    assert session.bot_state.current_state == BotStateEnum.STANDBY
    send.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_merged_real_sink_has_user_tracks_detector_residency(monkeypatch):
    """GuildSession._ensure_detector uses ManualControlSink.has_user() and frees slots on failure."""
    from src.audio.sinks import ManualControlSink

    session = await live()
    sink = ManualControlSink(
        bot_state=session.bot_state,
        initial_consented_users=set(),
        on_wake_word_detected=session.on_wake_word_detected,
        on_vad_speech_end=session.on_vad_speech_end,
    )
    session.turns.audio_sink = sink
    session.notices.send_notice = AsyncMock()

    token = await session.bot_state.grant_consent(1)
    monkeypatch.setattr("src.audio.sinks.Model", MagicMock(return_value=MagicMock()))
    await session._ensure_detector(1)
    assert sink.has_user(1) is True
    assert 1 in session.budget.resident

    # Failed model load for user 2 must not retain a slot.
    session.voice_connection.current_channel().voice_states[2] = object()
    await session.bot_state.grant_consent(2)
    monkeypatch.setattr(
        "src.audio.sinks.Model", MagicMock(side_effect=RuntimeError("bad model"))
    )
    await session._ensure_detector(2)
    assert sink.has_user(2) is False
    assert 2 not in session.budget.resident
    assert (session.guild.id, 2) not in GLOBAL_DETECTORS
    assert token is not None
    await session.cleanup()


@pytest.mark.asyncio
async def test_merged_provider_event_handlers_use_playback_handles():
    """OpenAI and Gemini event handlers carry PlaybackStreamHandle so stale clears cannot touch reused IDs."""
    import base64
    from src.ai_services.providers.gemini.event_handler import (
        GeminiEventHandlerAdapter,
        TurnMessageEvent,
        TurnStartEvent,
    )
    from src.ai_services.providers.openai.event_mapper import OpenAIEventHandlerAdapter
    from src.audio.playback import AudioPlaybackManager

    guild = SimpleNamespace(id=777, voice_client=None)
    pm = AudioPlaybackManager(guild)

    # OpenAI: stream 1 starts, gets suppressed -> snapshot holds handle 1.
    # A new stream reusing the exact same stream_id starts -> handle 2.
    # Clearing snapshot 1 must NOT discard stream 2's queued audio.
    oa = OpenAIEventHandlerAdapter(pm, (24000, 1))
    delta_b64 = base64.b64encode(b"\x10\x20" * 16).decode("ascii")
    await oa.dispatch_event(
        {
            "type": "response.output_audio.delta",
            "response_id": "resp-same",
            "item_id": "item-1",
            "content_index": 0,
            "delta": delta_b64,
        }
    )
    snap1 = oa.suppress_owner()
    assert snap1 is not None and snap1.stream_handle is not None

    handle2 = await pm.start_new_audio_stream("resp-same-item-1", (24000, 1))
    await pm.add_audio_chunk(b"fresh-stream", handle=handle2)
    await oa.clear_snapshot(snap1)
    assert pm._stream_queues["resp-same-item-1"].get_nowait() == b"fresh-stream"

    # Gemini: same handle protection on suppress + clear.
    ga = GeminiEventHandlerAdapter(pm, (24000, 1))
    await ga.dispatch_event(TurnStartEvent("turn-same"))
    await ga.dispatch_event(
        TurnMessageEvent(
            SimpleNamespace(
                server_content=SimpleNamespace(interrupted=False),
                data=b"gem-old",
                text=None,
            )
        )
    )
    cleared_id = ga.suppress_owner()
    assert cleared_id == "turn-same"

    gem_handle2 = await pm.start_new_audio_stream("turn-same", (24000, 1))
    await pm.add_audio_chunk(b"gem-new", handle=gem_handle2)
    await ga.clear_turn_playback(cleared_id)
    assert pm._stream_queues["turn-same"].get_nowait() == b"gem-new"


@pytest.mark.asyncio
async def test_merged_real_playback_prewarm_and_cue_protection(monkeypatch):
    """ProviderSwitcher.prewarm_cue warms real AudioPlaybackManager and is_playing_cue protects cues."""
    from src.audio.playback import AudioPlaybackManager
    from src.audio.processing import AudioFormat

    session = await live()
    pm = AudioPlaybackManager(session.guild)
    session.voice_connection.audio_playback_manager = pm
    session.voice_connection.stop_playback = MagicMock()

    monkeypatch.setattr(
        "src.audio.playback.load_audio_file",
        AsyncMock(return_value=(b"\x01\x02" * 64, AudioFormat(24000, 1, 2))),
    )
    session.switcher.prewarm_cue()
    pending = list(pm._cue_loads.values())
    assert pending
    await asyncio.gather(*pending)
    assert pm._cue_cache

    # Active/pending cue prevents _stop_response_playback from calling stop_playback.
    await pm.start_new_audio_stream("cue_start_recording_1", (24000, 1))
    assert pm.is_playing_cue() is True
    session.turns.stop_response_playback()
    session.voice_connection.stop_playback.assert_not_called()

    # Non-cue stream allows _stop_response_playback to stop playback.
    await pm.start_new_audio_stream("resp-1-item-1", (24000, 1))
    assert pm.is_playing_cue() is False
    session.turns.stop_response_playback()
    session.voice_connection.stop_playback.assert_called_once()
    await session.cleanup()


# --- Wave 1+2 diff-review regression tests (B1, B2, N1, N2, N3) ---


@pytest.mark.asyncio
async def test_reader_restart_replaces_closed_sink_and_reloads_detectors(monkeypatch):
    """B1: voice_recv calls sink.cleanup() when AudioReader stops; A->None->A must install a fresh open sink."""
    from src.audio.sinks import ManualControlSink

    session = await live()
    session.origin_channel_id = 7
    old_sink = ManualControlSink(
        bot_state=session.bot_state,
        initial_consented_users=set(),
        on_wake_word_detected=session.on_wake_word_detected,
        on_vad_speech_end=session.on_vad_speech_end,
    )
    session.turns.audio_sink = old_sink
    monkeypatch.setattr("src.audio.sinks.Model", MagicMock(return_value=MagicMock()))
    await session.bot_state.grant_consent(1)
    await session._ensure_detector(1)
    assert old_sink.has_user(1) is True

    attached: list[object] = []

    def fake_listen(sink, _cb):
        attached.append(sink)
        return True

    session.voice_connection.start_listening = fake_listen

    # Simulate voice_recv AudioReader._stop(): after() then sink.cleanup().
    session.deps.on_reader_stopped()
    old_sink.cleanup()
    await session.wait_quiescent()
    assert old_sink._closed is True
    assert session.reader_ok is False
    assert session.bot_state.current_state == BotStateEnum.CONNECTION_ERROR

    # discord.py voice reconnect emits A -> None -> A on the same client.
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)

    assert session.reader_ok is True
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session.turns.audio_sink is not old_sink
    assert session.turns.audio_sink._closed is False
    assert attached[-1] is session.turns.audio_sink
    assert session.turns.audio_sink.has_user(1) is True

    # PTT on the restarted sink actually captures audio.
    await session.handle_pushtotalk_reaction(1, True)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    sid = session.bot_state.current_session_id
    pkt = SimpleNamespace(pcm=b"\x01\x02" * 960)
    write_turn(session.turns.audio_sink, SimpleNamespace(id=1, name="Alice"), pkt)
    captured = session.turns.audio_sink.stop_and_get_audio(sid)
    assert len(captured) == len(pkt.pcm)
    await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_ready_reconciles_missed_consent_revoke_and_deleted_message(
    monkeypatch,
):
    """B2 (X04 part 2): on_ready / on_resumed reconciles missed consent revokes and deleted status messages."""
    from src.bot.cogs.voice_cog import VoiceCog

    bot = MagicMock()
    bot.user = SimpleNamespace(id=999)
    cog = VoiceCog(bot, {})

    session = await live()
    cog._sessions[session.guild.id] = session
    bot.get_guild.return_value = session.guild
    session.on_session_lost = lambda reason: cog._request_end(
        session.guild.id, session, reason
    )

    session.voice_connection.current_channel().voice_states[2] = object()
    await session.handle_consent_reaction(1, True)
    await session.handle_consent_reaction(2, True)
    assert session.budget.resident == {1, 2}

    async def _users(ids):
        for uid in ids:
            yield SimpleNamespace(id=uid)

    # User 2 removed 👂 while gateway was down; only user 1 and bot remain.
    channel = SimpleNamespace(fetch_message=None)
    fetched = SimpleNamespace(
        id=42,
        channel=channel,
        reactions=[
            SimpleNamespace(
                emoji=Config.REACTION_GRANT_CONSENT,
                users=lambda: _users([999, 1]),
            ),
            SimpleNamespace(
                emoji=Config.REACTION_TRIGGER_PTT,
                users=lambda: _users([999]),
            ),
        ],
    )
    channel.fetch_message = AsyncMock(return_value=fetched)
    session.ui_manager.standby_message = SimpleNamespace(id=42, channel=channel)

    await cog.on_ready()
    assert session.bot_state.get_consented_user_ids() == {1}
    assert 2 not in session.budget.resident
    assert session.guild.id in cog._sessions

    # Now status message was deleted during outage -> NotFound fails closed and ends session.
    channel.fetch_message = AsyncMock(
        side_effect=discord.NotFound(
            SimpleNamespace(status=404, reason="Not Found"), "gone"
        )
    )
    await cog.on_resumed()
    if cog._cleanup_tasks:
        await asyncio.gather(*tuple(cog._cleanup_tasks), return_exceptions=True)
    assert session.is_closed is True
    assert session.guild.id not in cog._sessions


@pytest.mark.asyncio
async def test_disconnect_does_not_wait_behind_slow_set_provider_staging():
    """N2: /disconnect must complete immediately even while /set is staging a candidate off-lock."""
    from src.bot.cogs.voice_cog import VoiceCog

    old = MagicMock()
    old.is_connected.return_value = True
    old.disconnect = AsyncMock()
    old.suppress_callbacks = MagicMock()
    old.aclose = AsyncMock()

    started, release = asyncio.Event(), asyncio.Event()
    new = MagicMock()
    new.is_connected.return_value = False
    new.disconnect = AsyncMock()
    new.suppress_callbacks = MagicMock()
    new.aclose = AsyncMock()

    async def slow_connect(**_kwargs):
        started.set()
        await release.wait()
        new.is_connected.return_value = True
        return True

    new.connect = slow_connect
    cog = VoiceCog(MagicMock(), {"gemini": spec("gemini", factory=lambda **_: new)})
    ctx = MagicMock()
    ctx.guild.id = 123
    ctx.guild.name = "G"
    ctx.guild.voice_client = None
    ctx.send = AsyncMock()

    session = cog._get_or_create_session(ctx.guild)
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.ai_coordinator.active_ai_service_manager = old
    await session.bot_state.set_active_ai_provider_name("openai")
    await session.bot_state.set_state(BotStateEnum.STANDBY)

    switch = asyncio.create_task(cog.set_provider_command.callback(cog, ctx, "gemini"))
    await asyncio.wait_for(started.wait(), 1)

    # Disconnect finishes BEFORE candidate staging even releases!
    await asyncio.wait_for(cog.disconnect_command.callback(cog, ctx), 1)
    assert session.is_closed is True
    assert 123 not in cog._sessions

    release.set()
    await asyncio.wait_for(switch, 1)
    new.disconnect.assert_awaited_once()


def test_quality_conversion_chunked_float32_preserves_length_and_bounds_memory():
    """N1: Long QUALITY conversions use bounded-memory float32 chunked resampling."""
    import tracemalloc
    import numpy as np
    from src.audio.processing import (
        DISCORD_FORMAT,
        OPENAI_FORMAT,
        QualityAudioProcessor,
    )

    # 15 seconds of 48kHz stereo (triggers the >10s chunked path).
    duration_s = 15
    n_samples = 48000 * duration_s
    t = np.arange(n_samples, dtype=np.float32) / 48000.0
    mono = (16000.0 * np.sin(2.0 * np.pi * 1000.0 * t)).astype("<i2")
    stereo = np.column_stack([mono, mono]).tobytes()

    proc = QualityAudioProcessor()
    tracemalloc.start()
    try:
        out = proc.convert_sync(stereo, DISCORD_FORMAT, OPENAI_FORMAT)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(out) == 24000 * duration_s * 2
    # Must stay well below the old ~8x float64 blowup (<20 MiB vs >45 MiB for 15s).
    assert peak < 25 * 1024 * 1024


@pytest.mark.asyncio
async def test_slow_card_deletion_does_not_hold_the_session_teardown(monkeypatch):
    monkeypatch.setattr(session_ui_manager, "DELETE_TIMEOUT_S", 0.02)
    session = await live()
    session.ui_manager.standby_message = MagicMock(
        delete=AsyncMock(side_effect=asyncio.Event().wait)
    )
    session.voice_connection.disconnect = AsyncMock()
    await asyncio.wait_for(session.cleanup(), 1)
    session.voice_connection.disconnect.assert_awaited_once()
    assert session.ui_manager.standby_message is None
