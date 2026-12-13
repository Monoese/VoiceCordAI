"""
Tests for Audio Sinks - Manual control implementation.

These tests verify the complex audio processing pipelines, VAD integration,
wake word detection, threading safety, and proper resource cleanup for
ManualControlSink.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import discord
from discord.ext import voice_recv

from src.audio.sinks import ManualControlSink, VADAnalyzer
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from types import SimpleNamespace
from threading import Barrier, Event, Thread
from unittest.mock import Mock


def _mock_loop():
    """Event-loop mock whose synchronous methods stay synchronous."""
    loop = MagicMock(spec=asyncio.AbstractEventLoop)
    loop.is_closed.return_value = False
    return loop


def _discard_coroutine(task):
    """create_task replacement that closes the coroutine instead of leaking it."""

    def _create_task(coro, *args, **kwargs):
        coro.close()
        return task

    return _create_task


class TestVADAnalyzer:
    """Test Voice Activity Detection analyzer."""

    @pytest.fixture
    def mock_callback(self):
        return Mock()

    @pytest.fixture
    def mock_loop(self):
        return AsyncMock(spec=asyncio.AbstractEventLoop)

    @pytest.fixture
    def vad_analyzer(self, mock_callback, mock_loop):
        with patch("webrtcvad.Vad"):
            return VADAnalyzer(
                on_speech_end=mock_callback,
                sample_rate=16000,
                frame_duration_ms=20,
                min_speech_duration_ms=100,
                silence_timeout_ms=1000,
                grace_period_ms=200,
            )

    def test_initialization(self, vad_analyzer, mock_callback, mock_loop):
        """Test VADAnalyzer initializes correctly."""
        assert vad_analyzer._on_speech_end == mock_callback
        assert vad_analyzer._sample_rate == 16000
        assert vad_analyzer._frame_duration_ms == 20
        assert not vad_analyzer._is_speech
        assert not vad_analyzer._triggered

    def test_process_speech_frame(self, vad_analyzer):
        """Test processing a speech frame."""
        # Create proper frame data
        frame_data = b"\x00" * vad_analyzer._frame_bytes

        # Mock webrtcvad to return True for speech
        vad_analyzer._vad.is_speech.return_value = True

        vad_analyzer.process(frame_data)

        assert vad_analyzer._speech_frame_count > 0

    def test_process_non_speech_frame(self, vad_analyzer):
        """Test processing a non-speech frame."""
        # Create proper frame data
        frame_data = b"\x00" * vad_analyzer._frame_bytes

        # Mock webrtcvad to return False for speech
        vad_analyzer._vad.is_speech.return_value = False

        vad_analyzer.process(frame_data)

        assert vad_analyzer._frames_processed > 0

    def test_process_invalid_frame_size(self, vad_analyzer):
        """Test processing frame with invalid size."""
        # Invalid frame size
        frame_data = b"too_short"

        vad_analyzer.process(frame_data)

        # Should not crash, just log debug message


class TestManualControlSink:
    """Test the ManualControlSink implementation."""

    @pytest.fixture
    def mock_bot_state(self):
        bot_state = MagicMock(spec=BotState)
        bot_state.current_state = BotStateEnum.STANDBY
        bot_state.current_session_id = 100
        return bot_state

    @pytest.fixture
    def mock_callbacks(self):
        return {
            "on_wake_word_detected": AsyncMock(),
            "on_vad_speech_end": AsyncMock(),
        }

    @pytest.fixture
    def manual_control_sink(self, mock_bot_state, mock_callbacks):
        """Create ManualControlSink with mocked dependencies."""
        mock_loop = _mock_loop()
        with (
            patch.multiple(
                "src.audio.sinks",
                UnifiedAudioProcessor=MagicMock(),
                Config=MagicMock(),
                Model=MagicMock(),
            ),
            patch("asyncio.get_running_loop", return_value=mock_loop),
        ):
            # Mock Config values
            from src.audio.sinks import Config as MockConfig

            MockConfig.WAKE_WORD_CHUNK_SIZE = 1280
            MockConfig.DISCORD_CHUNK_SIZE = 3840

            sink = ManualControlSink(
                bot_state=mock_bot_state,
                initial_consented_users={123, 456},
                on_wake_word_detected=mock_callbacks["on_wake_word_detected"],
                on_vad_speech_end=mock_callbacks["on_vad_speech_end"],
            )
            return sink

    def test_initialization(self, manual_control_sink, mock_bot_state, mock_callbacks):
        """Test ManualControlSink initialization."""
        assert manual_control_sink._bot_state == mock_bot_state
        assert (
            manual_control_sink._on_wake_word_detected
            == mock_callbacks["on_wake_word_detected"]
        )
        assert (
            manual_control_sink._on_vad_speech_end
            == mock_callbacks["on_vad_speech_end"]
        )
        assert 123 in manual_control_sink._detectors
        assert 456 in manual_control_sink._detectors
        assert manual_control_sink._buffer_session_id is None
        assert not manual_control_sink._is_vad_enabled
        assert manual_control_sink._vad_monitor_task is None

    def test_add_user_creates_detector(self, manual_control_sink):
        """Test adding a user creates wake word detector."""
        with patch("src.audio.sinks.Model") as mock_model:
            mock_detector = MagicMock()
            mock_model.return_value = mock_detector

            manual_control_sink.add_user(789)

            # User gets wake word detector created
            assert 789 in manual_control_sink._detectors
            assert 789 in manual_control_sink._user_audio_buffers
            assert 789 in manual_control_sink._ww_resampled_buffers

    def test_add_user_already_exists(self, manual_control_sink):
        """Test adding user that already exists."""
        # Add user first time
        with patch("src.audio.sinks.Model"):
            manual_control_sink.add_user(123)
            detector_count = len(manual_control_sink._detectors)

        # Add same user again
        manual_control_sink.add_user(123)

        # Should not create additional detector
        assert len(manual_control_sink._detectors) == detector_count

    def test_add_user_model_creation_failure(self, manual_control_sink):
        """Test handling wake word model creation failure."""
        with patch(
            "src.audio.sinks.Model", side_effect=Exception("Model creation failed")
        ):
            # Should not raise exception
            manual_control_sink.add_user(789)

            # Note: User doesn't get detector on model creation failure
            assert 789 not in manual_control_sink._detectors  # No detector created

    def test_remove_user_cleans_up_resources(self, manual_control_sink):
        """Test removing user cleans up all associated resources."""
        # First add a user
        with patch("src.audio.sinks.Model"):
            manual_control_sink.add_user(789)

        # Then remove the user
        manual_control_sink.remove_user(789)

        # Verify user was removed from all tracking
        assert 789 not in manual_control_sink._detectors
        assert 789 not in manual_control_sink._user_audio_buffers
        assert 789 not in manual_control_sink._ww_resampled_buffers

    def test_enable_vad_initializes_analyzer(self, manual_control_sink):
        """Test enabling VAD initializes the analyzer and starts the monitor task."""
        mock_task = MagicMock()
        mock_task.done.return_value = False
        with (
            patch("src.audio.sinks.VADAnalyzer") as mock_vad_analyzer,
            patch("asyncio.create_task", side_effect=_discard_coroutine(mock_task)),
        ):
            mock_analyzer = MagicMock()
            mock_vad_analyzer.return_value = mock_analyzer

            manual_control_sink.enable_vad(True)

            assert manual_control_sink._is_vad_enabled is True
            assert manual_control_sink._vad_analyzer is not None
            assert manual_control_sink._vad_monitor_task is mock_task
            mock_vad_analyzer.assert_called_once()

    def test_enable_vad_false_resets_state(self, manual_control_sink):
        """Test disabling VAD resets all VAD-related state and stops the monitor task."""
        mock_task = MagicMock()
        mock_task.done.return_value = False
        with (
            patch("src.audio.sinks.VADAnalyzer"),
            patch("asyncio.create_task", side_effect=_discard_coroutine(mock_task)),
        ):
            manual_control_sink.enable_vad(True)

            manual_control_sink._vad_raw_buffer.extend(b"test_data")
            manual_control_sink._vad_resampled_buffer.extend(b"resampled_data")

        manual_control_sink.enable_vad(False)

        assert manual_control_sink._is_vad_enabled is False
        assert manual_control_sink._vad_analyzer is None
        assert manual_control_sink._vad_monitor_task is None
        assert len(manual_control_sink._vad_raw_buffer) == 0
        assert len(manual_control_sink._vad_resampled_buffer) == 0
        manual_control_sink._loop.call_soon_threadsafe.assert_called_once_with(
            mock_task.cancel
        )

    def test_stop_and_get_audio_returns_authority_buffer(self, manual_control_sink):
        """Test stop_and_get_audio returns and clears authority buffer."""
        manual_control_sink._buffer_session_id = 100
        test_audio = b"test_audio_data"
        manual_control_sink._authority_buffer.extend(test_audio)

        result = manual_control_sink.stop_and_get_audio()

        assert result == test_audio
        assert len(manual_control_sink._authority_buffer) == 0

    def test_stale_drain_preserves_current_buffer(self, manual_control_sink):
        sink = manual_control_sink
        sink._buffer_session_id = 100
        sink._authority_buffer.extend(b"current")
        assert sink.stop_and_get_audio(99) == b""
        sink.abort_recording(101)
        assert sink.stop_and_get_audio(100) == b"current"
        assert sink.stop_and_get_audio(100) == b""

    def test_write_with_disallowed_user(self, manual_control_sink):
        """Test write method ignores disallowed users."""
        user = MagicMock(spec=discord.User)
        user.id = 999  # Not in allowed users
        voice_data = MagicMock(spec=voice_recv.VoiceData)
        voice_data.pcm = b"test_audio"

        # Should not raise exception and should not process
        manual_control_sink.write(user, voice_data)

    def test_write_with_allowed_user(self, manual_control_sink):
        """Test write method processes allowed users."""
        user = MagicMock(spec=discord.User)
        user.id = 123
        voice_data = MagicMock(spec=voice_recv.VoiceData)
        voice_data.pcm = b"test_audio_data"

        manual_control_sink._bot_state.snapshot = SimpleNamespace(
            state=BotStateEnum.RECORDING,
            session_id=100,
            authority_user_id=123,
            recording_method=RecordingMethod.PushToTalk,
        )
        # Should buffer the authorized user's audio synchronously
        manual_control_sink.write(user, voice_data)
        assert bytes(manual_control_sink._authority_buffer) == b"test_audio_data"

    @pytest.mark.asyncio
    async def test_cleanup_comprehensive(self, manual_control_sink):
        """Test comprehensive cleanup of all resources."""
        # Add some users and state
        with patch("src.audio.sinks.Model"):
            manual_control_sink.add_user(789)

        manual_control_sink._authority_buffer.extend(b"test_data")
        manual_control_sink._vad_raw_buffer.extend(b"vad_data")

        # Mock VAD monitor task
        mock_task = MagicMock()
        mock_task.done.return_value = False  # Task is running, so should be cancelled
        manual_control_sink._vad_monitor_task = mock_task

        manual_control_sink.cleanup()

        # Verify comprehensive cleanup
        assert len(manual_control_sink._detectors) == 0
        assert len(manual_control_sink._user_audio_buffers) == 0
        assert len(manual_control_sink._ww_resampled_buffers) == 0
        assert len(manual_control_sink._authority_buffer) == 0
        assert len(manual_control_sink._vad_raw_buffer) == 0
        assert len(manual_control_sink._vad_resampled_buffer) == 0
        assert manual_control_sink._is_vad_enabled is False
        assert manual_control_sink._vad_analyzer is None
        manual_control_sink._loop.call_soon_threadsafe.assert_called_once_with(
            mock_task.cancel
        )

    def test_wants_opus_returns_false(self, manual_control_sink):
        """Test that wants_opus returns False."""
        assert manual_control_sink.wants_opus() is False

    def test_wake_word_buffer_management(self, manual_control_sink):
        """Test wake word buffer management and processing."""
        user_id = 123

        # Set up mock detector
        mock_detector = MagicMock()
        mock_detector.predict.return_value = {"wake_word": 0.8}  # Above threshold
        manual_control_sink._detectors[user_id] = mock_detector

        # Test that user has buffers after being added
        assert user_id in manual_control_sink._ww_resampled_buffers

        # Test buffer exists and can be written to
        initial_length = len(manual_control_sink._ww_resampled_buffers[user_id])
        manual_control_sink._ww_resampled_buffers[user_id].extend(b"test_audio")
        assert len(manual_control_sink._ww_resampled_buffers[user_id]) > initial_length


@pytest.mark.asyncio
async def test_threaded_session_isolation():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    barrier = Barrier(2, timeout=5)
    users = [SimpleNamespace(id=i, name=str(i)) for i in (1, 2)]

    def write_frames():
        for _ in range(100):
            barrier.wait()
            for user in users * 5:
                sink.write(user, SimpleNamespace(pcm=bytes([user.id])))
            barrier.wait()

    writer = Thread(target=write_frames)
    writer.start()
    for i in range(100):
        user = users[i % 2]
        await state.start_recording(user, RecordingMethod.PushToTalk)
        await asyncio.to_thread(barrier.wait)
        audio = sink.stop_and_get_audio()
        await state.stop_recording()
        await asyncio.to_thread(barrier.wait)
        assert set(audio) <= {user.id}
        assert not sink._authority_buffer
    await asyncio.to_thread(writer.join)
    sink.cleanup()


@pytest.mark.asyncio
async def test_vad_single_drain_no_speech_and_trailing_frames():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    user = SimpleNamespace(id=1, name="user")
    callback = AsyncMock()
    sink = ManualControlSink(state, set(), AsyncMock(), callback)
    await state.start_recording(user, RecordingMethod.WakeWord)
    sink.enable_vad(True)
    sink.write(user, SimpleNamespace(pcm=b"first"))
    vad = sink._vad_analyzer
    for _ in range(9000 // vad._frame_duration_ms):
        vad.process(bytes(vad._frame_bytes))
    sink.write(user, SimpleNamespace(pcm=b"tail"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    callback.assert_awaited_once_with(1)
    assert sink.stop_and_get_audio(1) == b"first"
    assert sink._vad_monitor_task is None
    await state.stop_recording()
    await state.start_recording(user, RecordingMethod.PushToTalk)
    sink.write(user, SimpleNamespace(pcm=b"second"))
    assert sink.stop_and_get_audio() == b"second"
    sink.cleanup()


@pytest.mark.asyncio
async def test_prediction_failure_and_router_cleanup():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    user = SimpleNamespace(id=1, name="user")
    token = await state.grant_consent(1)
    with patch("src.audio.sinks.Model") as model:
        sink = ManualControlSink(state, {1}, AsyncMock(), AsyncMock())
    model.return_value.predict.side_effect = RuntimeError("bad model")
    sink._ww_resampled_buffers[1].extend(bytes(sink._ww_chunk_size))
    sink.write(user, SimpleNamespace(pcm=b""))
    model.return_value.predict.assert_called_once()
    assert sink._detector_tokens[1] == token
    await state.start_recording(user, RecordingMethod.WakeWord)
    sink.enable_vad(True)
    task = sink._vad_monitor_task
    await asyncio.to_thread(sink.cleanup)
    await asyncio.wait({task}, timeout=1)
    assert task.done()
    sink.write(user, SimpleNamespace(pcm=b"ignored"))
    assert not sink._authority_buffer


@pytest.mark.asyncio
async def test_free_running_writes_never_cross_speakers():
    """1000+ router-thread writes race 100 start/stop cycles with alternating speakers."""
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    users = [SimpleNamespace(id=i, name=str(i)) for i in (1, 2)]
    stop = Event()
    writes = 0
    start_barrier = Barrier(2, timeout=5)

    def write_frames():
        nonlocal writes
        start_barrier.wait()
        while not stop.is_set() or writes < 1000:
            user = users[writes % 2]
            sink.write(user, SimpleNamespace(pcm=bytes([user.id])))
            writes += 1

    writer = Thread(target=write_frames)
    writer.start()
    await asyncio.to_thread(start_barrier.wait)
    for i in range(100):
        user = users[i % 2]
        await state.start_recording(user, RecordingMethod.PushToTalk)
        await asyncio.sleep(0)
        session_id = state.current_session_id
        audio = sink.stop_and_get_audio(session_id)
        await state.stop_recording()
        assert set(audio) <= {user.id}, f"cycle {i} leaked another speaker"
    stop.set()
    await asyncio.to_thread(writer.join)
    assert writes >= 1000
    assert not sink._authority_buffer
    sink.cleanup()
