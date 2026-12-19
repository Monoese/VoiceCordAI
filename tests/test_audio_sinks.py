"""
Tests for Audio Sinks - Manual control implementation.

These tests verify the complex audio processing pipelines, VAD integration,
wake word detection, threading safety, and proper resource cleanup for
ManualControlSink.
"""

import asyncio
import time
from tests.support.ingress import rtp, write_turn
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

            MockConfig.WAKE_WORD_CHUNK_SIZE = 2560
            MockConfig.DISCORD_CHUNK_SIZE = 3840
            MockConfig.MAX_WAKE_WORD_DETECTORS_PER_GUILD = 10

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
        write_turn(manual_control_sink, user, voice_data)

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
        manual_control_sink.start_recording(100)
        # Should buffer the authorized user's audio synchronously
        write_turn(manual_control_sink, user, voice_data)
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
async def test_turn_recording_requires_attributed_packets_after_each_start():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    user = SimpleNamespace(id=1, name="Alice")
    for seq in (1, 10):
        queued = rtp(seq)
        sink.arrivals.record(queued, user.id, time.monotonic() - 1)
        await state.start_recording(user, RecordingMethod.PushToTalk)
        sink.start_recording(state.current_session_id)
        wrong_user = rtp(seq + 1)
        sink.arrivals.record(wrong_user, 2, time.monotonic())
        for packet in (queued, wrong_user, rtp(seq + 2), None):
            sink.write(user, SimpleNamespace(packet=packet, pcm=b"private"))
        write_turn(sink, user, SimpleNamespace(pcm=b"allowed"))
        assert sink.stop_and_get_audio() == b"allowed"
        await state.stop_recording()
    sink.cleanup()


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
                write_turn(sink, user, SimpleNamespace(pcm=bytes([user.id])))
            barrier.wait()

    writer = Thread(target=write_frames)
    writer.start()
    for i in range(100):
        user = users[i % 2]
        await state.start_recording(user, RecordingMethod.PushToTalk)
        sink.start_recording(state.current_session_id)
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
    sink.start_recording(state.current_session_id)
    sink.enable_vad(True)
    write_turn(sink, user, SimpleNamespace(pcm=b"first"))
    vad = sink._vad_analyzer
    for _ in range(9000 // vad._frame_duration_ms):
        vad.process(bytes(vad._frame_bytes))
    write_turn(sink, user, SimpleNamespace(pcm=b"tail"))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    callback.assert_awaited_once_with(1, False)
    assert sink.stop_and_get_audio(1) == b"first"
    assert sink._vad_monitor_task is None
    await state.stop_recording()
    await state.start_recording(user, RecordingMethod.PushToTalk)
    sink.start_recording(state.current_session_id)
    write_turn(sink, user, SimpleNamespace(pcm=b"second"))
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
    write_turn(sink, user, SimpleNamespace(pcm=b""))
    model.return_value.predict.assert_called_once()
    assert sink._detector_tokens[1] == token
    await state.start_recording(user, RecordingMethod.WakeWord)
    sink.start_recording(state.current_session_id)
    sink.enable_vad(True)
    task = sink._vad_monitor_task
    await asyncio.to_thread(sink.cleanup)
    await asyncio.wait({task}, timeout=1)
    assert task.done()
    write_turn(sink, user, SimpleNamespace(pcm=b"ignored"))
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
            write_turn(sink, user, SimpleNamespace(pcm=bytes([user.id])))
            writes += 1

    writer = Thread(target=write_frames)
    writer.start()
    await asyncio.to_thread(start_barrier.wait)
    for i in range(100):
        user = users[i % 2]
        await state.start_recording(user, RecordingMethod.PushToTalk)
        sink.start_recording(state.current_session_id)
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


# --- speech_detected flag (G1/X23) -------------------------------------------

import logging  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

from src.audio import sinks  # noqa: E402
from src.audio import wakeword_model  # noqa: E402
from src.config.config import Config  # noqa: E402


def _vad(callback, **overrides):
    params = dict(
        sample_rate=16000,
        frame_duration_ms=20,
        min_speech_duration_ms=100,
        silence_timeout_ms=200,
        grace_period_ms=0,
        no_speech_timeout_ms=1000,
    )
    params.update(overrides)
    return VADAnalyzer(on_speech_end=callback, **params)


def _feed(vad, pattern):
    for is_speech in pattern:
        vad._vad.is_speech = Mock(return_value=is_speech)
        vad.process(bytes(vad._frame_bytes))


def test_vad_no_speech_timeout_reports_speech_not_detected():
    callback = Mock()
    vad = _vad(callback)  # Real webrtcvad on digital silence.
    for _ in range(1000 // 20):
        vad.process(bytes(vad._frame_bytes))
    callback.assert_called_once_with(False)
    vad.process(bytes(vad._frame_bytes))
    callback.assert_called_once()


def test_vad_end_after_real_speech_reports_speech_detected():
    callback = Mock()
    vad = _vad(callback)
    _feed(vad, [True] * 5 + [False] * 10)  # 100 ms speech, 200 ms silence.
    callback.assert_called_once_with(True)


def test_vad_short_blips_still_time_out_as_no_speech():
    callback = Mock()
    vad = _vad(callback)
    _feed(vad, ([True] * 2 + [False] * 3) * 10)  # Never 100 ms of sustained speech.
    callback.assert_called_once_with(False)


def test_vad_supports_zero_argument_callbacks():
    calls = []
    vad = _vad(lambda: calls.append("ended"))
    _feed(vad, [False] * 50)
    assert calls == ["ended"]


@pytest.mark.parametrize(
    ("pattern", "expected"),
    [([False] * 300, False), ([True] * 10 + [False] * 40, True)],
)
@pytest.mark.asyncio
async def test_sink_passes_speech_detected_to_session(monkeypatch, pattern, expected):
    monkeypatch.setattr(Config, "VAD_GRACE_PERIOD_MS", 0)
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    user = SimpleNamespace(id=1, name="user")
    callback = AsyncMock()
    sink = ManualControlSink(state, set(), AsyncMock(), callback)
    await state.start_recording(user, RecordingMethod.WakeWord)
    sid = state.current_session_id
    sink.enable_vad(True)
    try:
        with sink._vad_lock:
            vad = sink._vad_analyzer
            vad._no_speech_frames = 200
            _feed(vad, pattern)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        callback.assert_awaited_once_with(sid, expected)
    finally:
        sink.cleanup()


@pytest.mark.asyncio
async def test_sink_keeps_one_argument_session_callbacks_working():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    user = SimpleNamespace(id=1, name="user")
    received = []

    async def on_vad_speech_end(session_id):
        received.append(session_id)

    sink = ManualControlSink(state, set(), AsyncMock(), on_vad_speech_end)
    await state.start_recording(user, RecordingMethod.WakeWord)
    sid = state.current_session_id
    with sink._vad_lock:
        sink._is_vad_enabled = True
        sink._vad_session_id = sid
        sink._handle_vad_speech_end(sid, False)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert received == [sid]
    sink.cleanup()


# --- Detector bookkeeping ----------------------------------------------------


@pytest.mark.asyncio
async def test_empty_initial_users_load_no_models():
    state = BotState()
    with patch("src.audio.sinks.Model") as model:
        sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    model.assert_not_called()
    assert sink.detector_count() == 0
    assert not sink.has_user(1)


@pytest.mark.asyncio
async def test_add_user_reports_outcome(monkeypatch):
    state = BotState()
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    with patch("src.audio.sinks.Model"):
        assert sink.add_user(1) is True
        assert sink.add_user(1) is True  # Already present.
    assert sink.has_user(1) and sink.detector_count() == 1

    with patch("src.audio.sinks.Model", side_effect=RuntimeError("onnx")):
        assert sink.add_user(2) is False
    assert not sink.has_user(2)

    token = await state.grant_consent(3)
    await state.revoke_consent(3)
    with patch("src.audio.sinks.Model"):
        assert sink.add_user(3, token) is False
    assert not sink.has_user(3)

    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 1)
    with patch("src.audio.sinks.Model") as model:
        assert sink.add_user(4) is False
    model.assert_not_called()
    assert sink.detector_count() == 1

    sink.cleanup()
    with patch("src.audio.sinks.Model"):
        assert sink.add_user(5) is False


@pytest.mark.asyncio
async def test_detector_cap_rechecked_after_concurrent_load(monkeypatch):
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 1)
    sink = ManualControlSink(BotState(), set(), AsyncMock(), AsyncMock())

    def load_other_user_meanwhile(**_):
        with sink._user_data_lock:
            sink._detectors[99] = MagicMock()
        return MagicMock()

    with patch("src.audio.sinks.Model", side_effect=load_other_user_meanwhile):
        assert sink.add_user(1) is False
    assert sink.detector_count() == 1 and not sink.has_user(1)


def test_import_does_not_log_openwakeword_version():
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import logging; logging.basicConfig(level=logging.DEBUG); "
            "import src.audio.sinks",
        ],
        cwd=Config.BASE_DIR,
        env={
            "PATH": "/usr/bin:/bin",
            "DISCORD_TOKEN": "t",
            "PYTHON_DOTENV_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "OpenWakeWord version" not in result.stderr


@pytest.mark.asyncio
async def test_openwakeword_version_logged_once_on_first_load(monkeypatch, caplog):
    monkeypatch.setattr(wakeword_model, "_oww_version_logged", False)
    sink = ManualControlSink(BotState(), set(), AsyncMock(), AsyncMock())
    with (
        caplog.at_level(logging.INFO, logger="src.audio.wakeword_model"),
        patch("src.audio.sinks.Model"),
    ):
        sink.add_user(1)
        sink.add_user(2)
    assert caplog.text.count("OpenWakeWord version") == 1


# --- Real openWakeWord model (G7/X17) ----------------------------------------


def _load_real_model():
    kwargs = wakeword_model.build_wake_word_model_kwargs(
        str(Config.WAKE_WORD_MODEL_PATH)
    )
    model = sinks.Model(**kwargs)
    wakeword_model.snapshot_wake_word_model(model)
    return model


class _CountingSession:
    def __init__(self, session):
        self._session = session
        self.calls = 0

    def run(self, *args, **kwargs):
        self.calls += 1
        return self._session.run(*args, **kwargs)


@pytest.mark.asyncio
async def test_80ms_of_discord_audio_advances_real_model_one_feature_step():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    await state.grant_consent(1)
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    assert sink.add_user(1) is True
    model = sink._detectors[1]
    embeddings = _CountingSession(model.preprocessor.embedding_model)
    model.preprocessor.embedding_model = embeddings
    user = SimpleNamespace(id=1, name="user")
    rng = np.random.default_rng(7)

    with patch.object(model, "predict", wraps=model.predict) as predict:
        for step in range(1, 4):
            for _ in range(4):  # Four 20 ms Discord frames = 80 ms.
                pcm = rng.integers(-3000, 3000, size=1920, dtype=np.int16).tobytes()
                write_turn(sink, user, SimpleNamespace(pcm=pcm))
            assert predict.call_count == step
            assert len(predict.call_args.args[0]) == 1280
            assert model.preprocessor.accumulated_samples == 0
            assert embeddings.calls == step  # Exactly one new feature per call.
    sink.cleanup()


def test_full_reset_matches_freshly_loaded_model():
    fresh = _load_real_model()
    used = _load_real_model()
    rng = np.random.default_rng(11)
    for _ in range(6):
        used.predict(rng.integers(-8000, 8000, size=1280, dtype=np.int16))
    used.predict(rng.integers(-8000, 8000, size=640, dtype=np.int16))
    pre = used.preprocessor
    assert pre.accumulated_samples == 640
    assert len(used.vad.prediction_buffer) == 7
    assert np.any(used.vad._h != 0)

    wakeword_model.reset_wake_word_model(used)

    assert pre.accumulated_samples == 0
    assert len(pre.raw_data_buffer) == 0
    assert not used.prediction_buffer
    assert len(used.vad.prediction_buffer) == 0
    assert not np.any(used.vad._h) and not np.any(used.vad._c)
    np.testing.assert_array_equal(
        pre.melspectrogram_buffer, fresh.preprocessor.melspectrogram_buffer
    )
    np.testing.assert_array_equal(pre.feature_buffer, fresh.preprocessor.feature_buffer)

    # The reset model now behaves exactly like a fresh one on the same audio.
    for _ in range(8):
        chunk = rng.integers(-8000, 8000, size=1280, dtype=np.int16)
        a, b = used.predict(chunk), fresh.predict(chunk)
        assert a.keys() == b.keys()
        for name in a:
            assert a[name] == pytest.approx(b[name], abs=1e-6)


def test_full_reset_without_snapshot_rebuilds_initial_state():
    fresh = _load_real_model()
    used = _load_real_model()
    delattr(used, wakeword_model.INITIAL_STATE_ATTR)
    used.predict(np.full(1280, 4000, dtype=np.int16))
    wakeword_model.reset_wake_word_model(used)
    np.testing.assert_allclose(
        used.preprocessor.feature_buffer, fresh.preprocessor.feature_buffer, atol=1e-5
    )
    assert used.preprocessor.accumulated_samples == 0
