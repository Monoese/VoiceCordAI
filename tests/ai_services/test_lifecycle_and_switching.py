"""
Focused contract tests for shared connection lifecycle, provider switching,
AudioSource frame-level playback tracking, and offline wake-word model inference.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from unittest.mock import AsyncMock, MagicMock

import discord
import numpy as np
import pytest
from openwakeword.model import Model

from src.ai_services.base_connection import BaseConnectionHandler
from src.audio.playback import (
    DISCORD_FRAME_DURATION_MS,
    AudioPlaybackManager,
    _TrackedAudioSource,
)
from src.audio.sinks import _build_wake_word_model_kwargs
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from src.config.config import Config
from src.exceptions import AIConnectionError
from tests.support.providers import spec


class ScriptedConnection(BaseConnectionHandler):
    """Test double for BaseConnectionHandler with scripted socket attempts."""

    def __init__(self, attempts: list) -> None:
        super().__init__(initial_retry_delay=0.01, max_retry_delay=0.02)
        self._attempts = list(attempts)

    async def _connection_logic(self) -> None:
        if not self._attempts:
            await self._shutdown_signal.wait()
            return
        fn = self._attempts.pop(0)
        await fn(self)


class FakeProviderManager:
    """Controllable provider manager for coordinator switching tests."""

    def __init__(
        self,
        *,
        processing_format: tuple[int, int] = (24000, 1),
        connect_result: bool = True,
        initially_connected: bool = False,
    ) -> None:
        self.processing_audio_format = processing_format
        self.response_audio_format = (24000, 1)
        self._connect_result = connect_result
        self._connected = initially_connected
        self.callbacks_suppressed = False
        self.on_connect_cb = None
        self.on_disconnect_cb = None
        self.disconnect = AsyncMock(side_effect=self._do_disconnect)
        self.cancel_ongoing_response = AsyncMock(return_value=True)
        self.send_audio_turn = AsyncMock(return_value=True)

    async def _do_disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def suppress_callbacks(self) -> None:
        self.callbacks_suppressed = True

    async def connect(self, on_connect, on_disconnect) -> bool:
        self.on_connect_cb = on_connect
        self.on_disconnect_cb = on_disconnect
        if self._connect_result:
            self._connected = True
            return True
        return False


class TestBaseConnectionHandlerLifecycle:
    @pytest.mark.asyncio
    async def test_unexpected_ready_socket_loss_fires_ordered_disconnect_not_shutdown(
        self,
    ):
        events: list[str] = []
        drop_gate = asyncio.Event()
        second_ready = asyncio.Event()

        async def attempt_1(conn: ScriptedConnection):
            await conn._mark_ready()
            await drop_gate.wait()
            # Unexpected server EOF

        async def attempt_2(conn: ScriptedConnection):
            await conn._mark_ready()
            second_ready.set()
            await conn._shutdown_signal.wait()

        conn = ScriptedConnection([attempt_1, attempt_2])

        async def on_connect():
            events.append("connect")

        async def on_disconnect():
            events.append("disconnect")

        await conn.connect(AsyncMock(), on_connect, on_disconnect)
        await conn.wait_until_connected()
        assert events == ["connect"]

        # Trigger unexpected loss of attempt 1 -> disconnect MUST fire before attempt 2 connect
        drop_gate.set()
        await asyncio.wait_for(second_ready.wait(), timeout=1.0)
        assert events == ["connect", "disconnect", "connect"]

        # Intentional shutdown MUST NOT fire on_disconnect
        await conn.disconnect()
        assert events == ["connect", "disconnect", "connect"]

    @pytest.mark.asyncio
    async def test_wait_until_connected_blocks_during_active_reconnect(self):
        drop_gate = asyncio.Event()
        allow_second_ready = asyncio.Event()
        attempt2_started = asyncio.Event()

        async def attempt_1(conn: ScriptedConnection):
            await conn._mark_ready()
            await drop_gate.wait()

        async def attempt_2(conn: ScriptedConnection):
            attempt2_started.set()
            await allow_second_ready.wait()
            await conn._mark_ready()
            await conn._shutdown_signal.wait()

        conn = ScriptedConnection([attempt_1, attempt_2])
        await conn.connect(AsyncMock(), AsyncMock(), AsyncMock())
        await conn.wait_until_connected()
        assert conn.is_connected()

        # Drop socket 1 and wait until attempt 2 has begun (but is not yet ready)
        drop_gate.set()
        await asyncio.wait_for(attempt2_started.wait(), timeout=1.0)
        assert not conn.is_connected()

        # wait_until_connected() MUST block while reconnecting, NOT return on old Future
        wait_task = asyncio.create_task(conn.wait_until_connected())
        await asyncio.sleep(0)
        assert not wait_task.done()

        allow_second_ready.set()
        await asyncio.wait_for(wait_task, timeout=1.0)
        assert conn.is_connected()

        await conn.disconnect()

    @pytest.mark.asyncio
    async def test_failed_setup_never_fires_disconnect_and_surfaces_error(self):
        async def failing_attempt(conn: ScriptedConnection):
            raise AIConnectionError("Setup rejected")

        conn = ScriptedConnection([failing_attempt])
        on_connect = AsyncMock()
        on_disconnect = AsyncMock()

        await conn.connect(AsyncMock(), on_connect, on_disconnect)
        with pytest.raises(AIConnectionError, match="Setup rejected"):
            await conn.wait_until_connected()

        on_connect.assert_not_awaited()
        on_disconnect.assert_not_awaited()
        await conn.disconnect()


class TestProviderSwitchingAndMidConversionSafety:
    @pytest.mark.asyncio
    async def test_failed_candidate_switch_retains_old_provider_and_blocks_stale_callbacks(
        self,
    ):
        bot_state = BotState()
        await bot_state.set_active_ai_provider_name("openai")
        pm = MagicMock(spec=AudioPlaybackManager)

        old_manager = FakeProviderManager(
            processing_format=(24000, 1), initially_connected=True
        )
        candidate_manager = FakeProviderManager(
            processing_format=(16000, 1), connect_result=False
        )

        factories = {
            "openai": spec("openai", factory=lambda **_: old_manager),
            "gemini": spec("gemini", factory=lambda **_: candidate_manager),
        }
        coord = AIServiceCoordinator(bot_state, pm, factories, guild_id=1)
        coord.active_ai_service_manager = old_manager

        ctx = MagicMock()
        ctx.send = AsyncMock()
        on_connect = AsyncMock()
        on_disconnect = AsyncMock()

        candidate = await coord.prepare_candidate_provider(
            "gemini",
            ctx,
            is_voice_connected=True,
            on_connect=on_connect,
            on_disconnect=on_disconnect,
        )

        assert candidate is None
        assert coord.active_ai_service_manager is old_manager
        assert bot_state.active_ai_provider_name == "openai"
        candidate_manager.disconnect.assert_awaited_once()
        assert candidate_manager.callbacks_suppressed is True
        # Even if candidate somehow fired its saved callbacks later, coordinator ignores them
        if candidate_manager.on_disconnect_cb:
            await candidate_manager.on_disconnect_cb()
        on_disconnect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_switch_disconnects_old_retrying_manager_and_suppresses_stale_callbacks(
        self,
    ):
        bot_state = BotState()
        await bot_state.set_active_ai_provider_name("openai")
        pm = MagicMock(spec=AudioPlaybackManager)

        # Old manager is NOT connected (simulating background reconnect retry loop!)
        old_retrying = FakeProviderManager(
            processing_format=(24000, 1), initially_connected=False
        )
        new_manager = FakeProviderManager(
            processing_format=(16000, 1), connect_result=True
        )

        factories = {
            "openai": spec("openai", factory=lambda **_: old_retrying),
            "gemini": spec("gemini", factory=lambda **_: new_manager),
        }
        coord = AIServiceCoordinator(bot_state, pm, factories, guild_id=1)
        coord.active_ai_service_manager = old_retrying

        # Bind guarded callbacks for old manager as ensure_connected would
        on_connect = AsyncMock()
        on_disconnect = AsyncMock()
        _, old_guarded_disconnect = coord._guard_callbacks(
            old_retrying, on_connect, on_disconnect
        )

        ctx = MagicMock()
        ctx.send = AsyncMock()

        candidate = await coord.prepare_candidate_provider(
            "gemini",
            ctx,
            is_voice_connected=True,
            on_connect=on_connect,
            on_disconnect=on_disconnect,
        )
        assert candidate is new_manager
        old = await coord.promote_candidate_provider("gemini", candidate)
        await coord.dispose_manager(old)

        assert coord.active_ai_service_manager is new_manager
        assert bot_state.active_ai_provider_name == "gemini"
        # Old retrying manager WAS suppressed and disconnected even though is_connected() was False
        assert old_retrying.callbacks_suppressed is True
        old_retrying.disconnect.assert_awaited_once()
        # Stale disconnect callback from old manager MUST NOT fire
        await old_guarded_disconnect()
        on_disconnect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mid_conversion_provider_switch_discards_mismatched_sample_rate(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 42
        guild.voice_client = None
        bot = MagicMock()

        openai_mgr = FakeProviderManager(
            processing_format=(24000, 1), initially_connected=True
        )
        gemini_mgr = FakeProviderManager(
            processing_format=(16000, 1), initially_connected=True
        )
        factories = {
            "openai": spec("openai", factory=lambda **_: openai_mgr),
            "gemini": spec("gemini", factory=lambda **_: gemini_mgr),
        }

        session = GuildSession(guild=guild, bot=bot, provider_specs=factories)
        await session.bot_state.set_state(BotStateEnum.STANDBY)
        await session.bot_state.set_active_ai_provider_name("openai")
        session.ai_coordinator.active_ai_service_manager = openai_mgr

        # Simulate provider switch happening DURING async audio conversion
        async def convert_and_switch(**kwargs):
            await session.bot_state.set_active_ai_provider_name("gemini")
            session.ai_coordinator.active_ai_service_manager = gemini_mgr
            return b"\x01\x02" * 500

        session._audio_processor.convert = AsyncMock(side_effect=convert_and_switch)

        await session._process_manual_audio_task(b"\x00\x01" * 1000)

        # Neither provider receives mismatched audio and bot stays healthy in STANDBY
        openai_mgr.send_audio_turn.assert_not_awaited()
        gemini_mgr.send_audio_turn.assert_not_awaited()
        assert session.bot_state.current_state == BotStateEnum.STANDBY


class TestPlaybackFrameTrackingAndWakeWordSmoke:
    def test_tracked_audio_source_counts_only_consumed_20ms_frames(self):
        frames = [b"\x01" * 3840, b"\x02" * 3840, b"\x03" * 3840, b""]
        inner = MagicMock(spec=discord.AudioSource)
        inner.read.side_effect = frames
        inner.is_opus.return_value = False

        tracked = _TrackedAudioSource(inner)
        assert tracked.played_ms == 0
        assert tracked.read() == frames[0]
        assert tracked.played_ms == DISCORD_FRAME_DURATION_MS
        assert tracked.read() == frames[1]
        assert tracked.read() == frames[2]
        assert tracked.played_ms == 3 * DISCORD_FRAME_DURATION_MS
        # Empty EOF read must NOT increment played_ms
        assert tracked.read() == b""
        assert tracked.played_ms == 3 * DISCORD_FRAME_DURATION_MS

    @pytest.mark.asyncio
    async def test_clear_stream_playback_drops_only_target_stream_chunks(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 99
        guild.voice_client = None
        pm = AudioPlaybackManager(guild)

        await pm.start_new_audio_stream("stream-old", (24000, 1))
        await pm.add_audio_chunk(b"old")
        await pm.start_new_audio_stream("stream-new", (24000, 1))
        await pm.add_audio_chunk(b"new")
        await pm.clear_stream_playback("stream-old")
        assert pm._current_stream_id == "stream-new"
        assert pm._stream_queues["stream-new"].get_nowait() == b"new"
        await pm.clear_stream_playback("stream-new")
        assert pm._current_stream_id is None

    def test_local_ffmpeg_tracked_audio_source_reads_real_20ms_frames(self):
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available on PATH")

        guild = MagicMock(spec=discord.Guild)
        guild.id = 100
        guild.voice_client = None
        pm = AudioPlaybackManager(guild)
        pm._current_response_format = (24000, 1)

        stream = pm._prepare_new_playback_stream("ffmpeg-smoke")
        try:
            # Write 100 ms of 24 kHz mono 16-bit PCM (4800 bytes) then close writer
            with os.fdopen(stream.pipe_write_fd, "wb") as writer:
                writer.write(b"\x00\x00" * 2400)
                writer.flush()

            frames_read = 0
            while True:
                frame = stream.ffmpeg_audio_source.read()
                if not frame:
                    break
                frames_read += 1

            assert frames_read >= 4
            assert stream.ffmpeg_audio_source.played_ms == frames_read * 20
        finally:
            stream.ffmpeg_audio_source.cleanup()

    def test_openwakeword_offline_model_loads_and_isolates_per_user(self):
        assert Config.WAKE_WORD_MODEL_PATH.exists()
        kwargs = _build_wake_word_model_kwargs(str(Config.WAKE_WORD_MODEL_PATH))
        assert "wakeword_model_paths" in kwargs
        assert kwargs["vad_threshold"] == Config.WAKE_WORD_VAD_THRESHOLD

        m1 = Model(**kwargs)
        m2 = Model(**kwargs)
        assert m1 is not m2

        silence_frame = np.zeros(Config.WAKE_WORD_CHUNK_SIZE // 2, dtype=np.int16)
        pred1 = m1.predict(silence_frame)
        pred2 = m2.predict(silence_frame)
        assert Config.WAKE_WORD_MODEL_PATH.stem in pred1
        assert Config.WAKE_WORD_MODEL_PATH.stem in pred2


@pytest.mark.asyncio
async def test_switch_with_stale_callback_and_same_provider():
    old, new = FakeProviderManager(initially_connected=True), FakeProviderManager()
    factories = {"gemini": spec("gemini", factory=lambda **_: new)}
    session = GuildSession(MagicMock(id=1), MagicMock(), factories)
    session.voice_connection.is_connected = MagicMock(return_value=True)
    coord = session.ai_coordinator
    coord.active_ai_service_manager = old
    await session.bot_state.set_active_ai_provider_name("openai")
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.enter_connection_error_state()
    ctx = AsyncMock()
    _, stale = coord._guard_callbacks(old, session._on_ai_connect, session._on_ai_disconnect)
    async with session._action_lock:
        switch = asyncio.create_task(session.set_provider(ctx, "gemini"))
        await asyncio.sleep(0)
        callback = asyncio.create_task(stale())
        await asyncio.sleep(0)
    await asyncio.wait_for(asyncio.gather(switch, callback), 1)
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    ctx.send.reset_mock()
    await session.set_provider(ctx, "gemini")
    ctx.send.assert_awaited_once()
    await coord.shutdown()


@pytest.mark.asyncio
async def test_disconnect_during_candidate_connect():
    from src.bot.cogs.voice_cog import VoiceCog
    old, new = FakeProviderManager(initially_connected=True), FakeProviderManager()
    factories = {"gemini": spec("gemini", factory=lambda **_: new)}
    ctx = MagicMock()
    ctx.send = AsyncMock()
    ctx.guild.voice_client = None
    cog = VoiceCog(MagicMock(), factories)
    session = cog._get_or_create_session(ctx.guild)
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.ai_coordinator.active_ai_service_manager = old
    await session.bot_state.set_active_ai_provider_name("openai")
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    started, release = asyncio.Event(), asyncio.Event()
    async def connect(**kwargs):
        started.set()
        await release.wait()
        new._connected = True
        return True
    new.connect = connect
    switch = asyncio.create_task(cog.set_provider_command.callback(cog, ctx, "gemini"))
    await asyncio.wait_for(started.wait(), 1)
    disconnect = asyncio.create_task(cog.disconnect_command.callback(cog, ctx))
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(switch, disconnect), 1)
    assert session.ai_coordinator.active_ai_service_manager is None
    assert not cog._sessions
    old.disconnect.assert_awaited_once()
    new.disconnect.assert_awaited_once()


@pytest.mark.asyncio
async def test_teardown_closes_provider_client_after_disconnect():
    from src.ai_services.interface import IRealtimeAIServiceManager

    manager = MagicMock(spec=IRealtimeAIServiceManager)
    order = []
    manager.disconnect.side_effect = lambda: order.append("disconnect")
    manager.aclose.side_effect = lambda: order.append("aclose")
    coord = AIServiceCoordinator(BotState(), MagicMock(), {}, guild_id=1)
    coord.active_ai_service_manager = manager

    await coord.shutdown()

    manager.suppress_callbacks.assert_called_once()
    assert order == ["disconnect", "aclose"]


@pytest.mark.asyncio
async def test_set_rejected_while_recording():
    new = FakeProviderManager()
    session = GuildSession(MagicMock(id=1), MagicMock(), {"gemini": spec("gemini", factory=lambda **_: new)})
    session.ai_coordinator.active_ai_service_manager = FakeProviderManager(initially_connected=True)
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.start_recording(user_id=5, method=RecordingMethod.PushToTalk)
    ctx = AsyncMock()

    await session.set_provider(ctx, "gemini")

    assert "Finish the current recording" in ctx.send.await_args.args[0]
    assert new.on_connect_cb is None
    assert session.bot_state.current_state == BotStateEnum.RECORDING


class _FakeOpenAISocket:
    """Minimal fake AsyncRealtimeConnection for end-to-end quarantine tests."""

    def __init__(
        self,
        *,
        on_first_append: asyncio.Event | None = None,
        release_append: asyncio.Event | None = None,
        connect_gate: asyncio.Event | None = None,
    ) -> None:
        self._on_first_append = on_first_append
        self._release_append = release_append
        self._connect_gate = connect_gate
        self._closed = asyncio.Event()
        self.committed = asyncio.Event()
        self.appended: list[str] = []
        self.commits = 0
        self.creates = 0
        self.cancels = 0
        self._setup_sent = False

        self.session = MagicMock()
        self.session.update = AsyncMock(side_effect=self._do_session_update)
        self.input_audio_buffer = MagicMock()
        self.input_audio_buffer.append = AsyncMock(side_effect=self._do_append)
        self.input_audio_buffer.commit = AsyncMock(side_effect=self._do_commit)
        self.input_audio_buffer.clear = AsyncMock()
        self.response = MagicMock()
        self.response.create = AsyncMock(side_effect=self._do_create)
        self.response.cancel = AsyncMock(side_effect=self._do_cancel)
        self.conversation = MagicMock()
        self.conversation.item = MagicMock()
        self.conversation.item.truncate = AsyncMock()

    async def _do_session_update(self, **_kwargs):
        if self._connect_gate is not None:
            await self._connect_gate.wait()
        self._setup_sent = True

    async def recv(self):
        return {
            "type": "session.updated",
            "session": {
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {"input": {"turn_detection": None}},
            },
        }

    async def _do_append(self, *, audio: str):
        self.appended.append(audio)
        if len(self.appended) == 1 and self._on_first_append is not None:
            self._on_first_append.set()
            if self._release_append is not None:
                await self._release_append.wait()

    async def _do_commit(self, *, event_id):
        self.commits += 1
        self.committed.set()

    async def _do_create(self, **_kwargs):
        self.creates += 1

    async def _do_cancel(self, **_kwargs):
        self.cancels += 1

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.committed.wait()
        self.committed.clear()
        return {"type": "input_audio_buffer.committed"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        self._closed.set()
        return False


class TestQuarantineReconnectIntegration:
    @pytest.mark.asyncio
    async def test_quarantine_suppresses_disconnect_and_fires_if_replacement_fails(self):
        events: list[str] = []
        second_ready = asyncio.Event()

        async def ok_socket(conn: ScriptedConnection):
            await conn._mark_ready()
            if len(events) >= 2:
                second_ready.set()
            await conn._shutdown_signal.wait()

        async def failing_socket(_conn: ScriptedConnection):
            raise AIConnectionError("replacement failed")

        conn = ScriptedConnection([ok_socket, ok_socket, failing_socket])

        async def on_connect():
            events.append("connect")

        async def on_disconnect():
            events.append("disconnect")

        await conn.connect(AsyncMock(), on_connect, on_disconnect)
        await conn.wait_until_connected()
        assert events == ["connect"]

        # Healthy quarantine reconnect: no disconnect event, waiter sees True.
        assert conn.request_reconnect() is True
        async with asyncio.timeout(1.0):
            assert await conn.wait_for_quarantine_reconnect() is True
        await asyncio.wait_for(second_ready.wait(), timeout=1.0)
        assert events == ["connect", "connect"]

        # Failed replacement socket: waiter unblocks with False and on_disconnect fires.
        assert conn.request_reconnect() is True
        async with asyncio.timeout(1.0):
            assert await conn.wait_for_quarantine_reconnect() is False
        assert "disconnect" in events
        await conn.disconnect()

    @pytest.mark.asyncio
    async def test_real_openai_quarantine_preserves_superseding_ptt_and_delivers_it(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
        from src.ai_services.providers.openai.config import OPENAI_MAX_AUDIO_CHUNK_BYTES
        from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
        from src.audio.sinks import ManualControlSink

        first_append_started = asyncio.Event()
        release_first_append = asyncio.Event()
        allow_socket2_ready = asyncio.Event()
        sock1 = _FakeOpenAISocket(
            on_first_append=first_append_started,
            release_append=release_first_append,
        )
        sock2 = _FakeOpenAISocket(connect_gate=allow_socket2_ready)
        sockets = [sock1, sock2]

        guild = MagicMock(spec=discord.Guild)
        guild.id = 777
        guild.voice_client = None
        bot = MagicMock()
        voice_channel = MagicMock(id=99, voice_states={101: MagicMock(), 202: MagicMock()})

        config = {
            "api_key": "test-key",
            "model_name": "gpt-realtime-2.1-mini",
            "processing_audio_frame_rate": 24000,
            "processing_audio_channels": 1,
            "response_audio_frame_rate": 24000,
            "response_audio_channels": 1,
            "connection_timeout": 5.0,
            "session_setup_timeout": 5.0,
            "request_timeout": 5.0,
        }

        def make_manager(audio_playback_manager, service_config):
            mgr = OpenAIRealtimeManager(audio_playback_manager, service_config)
            mgr._openai_client.realtime = MagicMock()
            mgr._openai_client.realtime.connect = MagicMock(
                side_effect=lambda **_kw: sockets.pop(0)
            )
            mgr._openai_client.close = AsyncMock()
            return mgr

        session = GuildSession(guild, bot, {"openai": spec("openai", make_manager, config)})
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.stop_playback = MagicMock()
        session._audio_sink = ManualControlSink(
            bot_state=session.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=session.on_wake_word_detected,
            on_vad_speech_end=session.on_vad_speech_end,
        )
        # Return two OpenAI chunks for turn 1 so chunk 2 sees should_abort().
        session._audio_processor.convert = AsyncMock(
            side_effect=[b"\x11" * (OPENAI_MAX_AUDIO_CHUNK_BYTES + 100), b"\x22" * 4800]
        )

        seen_states: list[BotStateEnum] = []

        async def record_state(event):
            if hasattr(event, "new_state"):
                seen_states.append(event.new_state)

        session.bot_state.subscribe_to_state_changes(record_state)

        ctx = MagicMock()
        ctx.send = AsyncMock()
        assert await session.ai_coordinator.ensure_connected(
            ctx,
            on_connect=session._on_ai_connect,
            on_disconnect=session._on_ai_disconnect,
        )
        await session.bot_state.set_state(BotStateEnum.STANDBY)

        user1 = MagicMock(id=101, name="User1")
        user2 = MagicMock(id=202, name="User2")
        frame1 = MagicMock(pcm=b"\x01" * 3840)
        frame2 = MagicMock(pcm=b"\x02" * 3840)

        # User 1 records and releases PTT -> starts uploading chunk 1 on sock1.
        await session.handle_pushtotalk_reaction(101, added=True, member=user1)
        session._audio_sink.write(user1, frame1)
        await session.handle_pushtotalk_reaction(101, added=False, member=user1)
        await asyncio.wait_for(first_append_started.wait(), timeout=1.0)

        # User 2 starts PTT while User 1 is mid-upload; release User 1's append so sock1 quarantines.
        await session.handle_pushtotalk_reaction(202, added=True, member=user2)
        release_first_append.set()
        await asyncio.wait_for(sock1._closed.wait(), timeout=1.0)

        # User 2's recording MUST survive quarantine with zero CONNECTION_ERROR.
        assert session.bot_state.current_state == BotStateEnum.RECORDING
        assert session.bot_state.authority_user_id == 202
        assert BotStateEnum.CONNECTION_ERROR not in seen_states

        # User 2 writes audio and releases PTT BEFORE sock2 finishes reconnecting.
        session._audio_sink.write(user2, frame2)
        await session.handle_pushtotalk_reaction(202, added=False, member=user2)
        assert session.bot_state.current_state == BotStateEnum.STANDBY

        # Now let sock2 finish connecting; User 2's turn waits and delivers cleanly on sock2.
        allow_socket2_ready.set()
        turn_tasks = [task for _, task in session._turn_tasks.values()]
        if turn_tasks:
            await asyncio.wait_for(asyncio.gather(*turn_tasks), timeout=2.0)

        assert sock1.commits == 0
        assert sock1.creates == 0
        assert sock2.commits == 1
        assert sock2.creates == 1
        assert BotStateEnum.CONNECTION_ERROR not in seen_states
        assert session.bot_state.current_state == BotStateEnum.STANDBY
        await session.cleanup()

    @pytest.mark.asyncio
    async def test_real_openai_consent_revoke_mid_upload_never_enters_connection_error(
        self,
        monkeypatch,
    ):
        monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
        from src.ai_services.providers.openai.config import OPENAI_MAX_AUDIO_CHUNK_BYTES
        from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
        from src.audio.sinks import ManualControlSink

        first_append_started = asyncio.Event()
        release_first_append = asyncio.Event()
        sock1 = _FakeOpenAISocket(
            on_first_append=first_append_started,
            release_append=release_first_append,
        )
        sock2 = _FakeOpenAISocket()
        sockets = [sock1, sock2]

        guild = MagicMock(spec=discord.Guild)
        guild.id = 888
        guild.voice_client = None
        voice_channel = MagicMock(id=55, voice_states={101: MagicMock()})
        config = {
            "api_key": "test-key",
            "model_name": "gpt-realtime-2.1-mini",
            "processing_audio_frame_rate": 24000,
            "processing_audio_channels": 1,
            "response_audio_frame_rate": 24000,
            "response_audio_channels": 1,
            "connection_timeout": 5.0,
            "session_setup_timeout": 5.0,
            "request_timeout": 5.0,
        }

        def make_manager(audio_playback_manager, service_config):
            mgr = OpenAIRealtimeManager(audio_playback_manager, service_config)
            mgr._openai_client.realtime = MagicMock()
            mgr._openai_client.realtime.connect = MagicMock(
                side_effect=lambda **_kw: sockets.pop(0)
            )
            mgr._openai_client.close = AsyncMock()
            return mgr

        session = GuildSession(guild, MagicMock(), {"openai": spec("openai", make_manager, config)})
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.stop_playback = MagicMock()
        session.audio_playback_manager.play_cue = AsyncMock()
        session._audio_sink = ManualControlSink(
            bot_state=session.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=session.on_wake_word_detected,
            on_vad_speech_end=session.on_vad_speech_end,
        )
        session._audio_processor.convert = AsyncMock(
            side_effect=[b"\x33" * (OPENAI_MAX_AUDIO_CHUNK_BYTES + 100), b"\x44" * 4800]
        )

        seen_states: list[BotStateEnum] = []

        async def record_state(event):
            if hasattr(event, "new_state"):
                seen_states.append(event.new_state)

        session.bot_state.subscribe_to_state_changes(record_state)

        ctx = MagicMock()
        ctx.send = AsyncMock()
        assert await session.ai_coordinator.ensure_connected(
            ctx,
            on_connect=session._on_ai_connect,
            on_disconnect=session._on_ai_disconnect,
        )
        await session.bot_state.set_state(BotStateEnum.STANDBY)

        token = await session.bot_state.grant_consent(101)
        user1 = MagicMock(id=101, name="User1")
        await session.on_wake_word_detected(user1, token)
        sid = session.bot_state.current_session_id
        session._audio_sink.write(user1, MagicMock(pcm=b"\x01" * 3840))
        await session.on_vad_speech_end(sid)
        await asyncio.wait_for(first_append_started.wait(), timeout=1.0)

        # Revoke consent mid-upload -> sock1 quarantined, zero CONNECTION_ERROR.
        await session.handle_consent_reaction(101, added=False)
        release_first_append.set()
        turn_tasks = [task for _, task in session._turn_tasks.values()]
        if turn_tasks:
            await asyncio.wait_for(asyncio.gather(*turn_tasks), timeout=2.0)

        assert sock1.commits == 0
        assert sock1.creates == 0
        assert BotStateEnum.CONNECTION_ERROR not in seen_states
        assert session.bot_state.current_state == BotStateEnum.STANDBY

        # Follow-up PTT turn succeeds on replacement socket sock2.
        await session.handle_pushtotalk_reaction(101, added=True, member=user1)
        session._audio_sink.write(user1, MagicMock(pcm=b"\x02" * 3840))
        await session.handle_pushtotalk_reaction(101, added=False, member=user1)
        turn_tasks = [task for _, task in session._turn_tasks.values()]
        if turn_tasks:
            await asyncio.wait_for(asyncio.gather(*turn_tasks), timeout=2.0)

        assert sock2.commits == 1
        assert sock2.creates == 1
        assert BotStateEnum.CONNECTION_ERROR not in seen_states
        await session.cleanup()
