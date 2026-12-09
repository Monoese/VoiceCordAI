"""
Audio Sink Implementations for voice audio processing.

This module provides the ManualControlSink class for processing audio from
Discord voice channels. The sink handles wake word detection and voice
activity detection for push-to-talk and wake-word triggered interactions.
"""

import asyncio
import importlib.metadata
import threading
from typing import Any, Awaitable, Callable, Dict, Optional, Set

import discord
import numpy as np
import webrtcvad
from discord.ext import voice_recv
from openwakeword.model import Model

from src.audio.processing import (
    UnifiedAudioProcessor,
    DISCORD_FORMAT,
    WAKE_WORD_FORMAT,
    VAD_FORMAT,
    ProcessingStrategy,
)
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from src.config.config import Config
from src.exceptions import SessionConsistencyError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Detect installed OpenWakeWord version from package metadata (0.4.x has no __version__).
try:
    OWW_VERSION = importlib.metadata.version("openwakeword")
except importlib.metadata.PackageNotFoundError:
    OWW_VERSION = "0.4.0"

if OWW_VERSION.startswith("0.4"):
    OWW_PARAM_NAME = "wakeword_model_paths"
else:
    OWW_PARAM_NAME = "wakeword_models"

logger.info(
    f"OpenWakeWord version {OWW_VERSION} detected, using parameter '{OWW_PARAM_NAME}'"
)


def _build_wake_word_model_kwargs(model_path: str) -> Dict[str, Any]:
    """Builds verified Model(**kwargs) for the installed openwakeword API."""
    model_kwargs: Dict[str, Any] = {
        OWW_PARAM_NAME: [model_path],
        "vad_threshold": Config.WAKE_WORD_VAD_THRESHOLD,
    }
    if OWW_PARAM_NAME == "wakeword_models":
        model_kwargs["inference_framework"] = "onnx"
    return model_kwargs


def _schedule_coro(
    loop: asyncio.AbstractEventLoop,
    coro_factory: Callable[[], Awaitable[None]],
) -> None:
    """Schedules a coroutine on `loop` without instantiating it until the loop runs."""

    def _start() -> None:
        asyncio.create_task(coro_factory())

    loop.call_soon_threadsafe(_start)


class VADAnalyzer:
    """
    A stateful Voice Activity Detection (VAD) analyzer for detecting speech boundaries.

    This class implements a robust VAD algorithm that tracks speech and silence periods
    to reliably detect when a user has finished speaking. It uses configurable thresholds
    to avoid false positives from short pauses or background noise.

    Threading Model:
    - VAD processing is called from audio sink write() methods (Discord's audio thread)
    - Callbacks are scheduled on the main event loop using call_soon_threadsafe()
    - This ensures thread-safe communication between audio processing and async logic

    State Machine:
    - SILENT: Initial state, waiting for sustained speech
    - SPEAKING: Speech detected, monitoring for end-of-speech silence
    - TRIGGERED: Speech end detected, callback scheduled (terminal state)
    """

    def __init__(
        self,
        on_speech_end: Callable[[], Awaitable[None]],
        sample_rate: int,
        frame_duration_ms: int,
        min_speech_duration_ms: int,
        silence_timeout_ms: int,
        grace_period_ms: int,
        loop: asyncio.AbstractEventLoop,
    ):
        self._on_speech_end = on_speech_end
        self._loop = loop
        self._sample_rate = sample_rate
        self._frame_duration_ms = frame_duration_ms
        self._min_speech_frames = min_speech_duration_ms // frame_duration_ms
        self._silence_frames_timeout = silence_timeout_ms // frame_duration_ms
        self._grace_period_frames = grace_period_ms // frame_duration_ms
        self._frame_size = (sample_rate * frame_duration_ms) // 1000
        self._frame_bytes = self._frame_size * Config.SAMPLE_WIDTH
        self._vad = webrtcvad.Vad(Config.VAD_AGGRESSIVENESS)
        self._speech_frame_count = 0
        self._silence_frame_count = 0
        self._frames_processed = 0
        self._is_speech = False
        self._triggered = False

    def process(self, frame: bytes):
        if len(frame) != self._frame_bytes:
            logger.debug(
                f"Invalid VAD frame size: expected {self._frame_bytes}, got {len(frame)}"
            )
            return
        self._frames_processed += 1
        is_speech = self._vad.is_speech(frame, self._sample_rate)
        if not self._is_speech:
            if is_speech:
                self._speech_frame_count += 1
                if self._speech_frame_count >= self._min_speech_frames:
                    self._is_speech = True
                    self._speech_frame_count = 0
                    self._silence_frame_count = 0
            else:
                self._speech_frame_count = 0
        else:
            if not is_speech:
                self._silence_frame_count += 1
                if self._silence_frame_count >= self._silence_frames_timeout:
                    if (
                        not self._triggered
                        and self._frames_processed > self._grace_period_frames
                    ):
                        self._triggered = True
                        _schedule_coro(self._loop, self._on_speech_end)
            else:
                self._silence_frame_count = 0


class ManualControlSink(voice_recv.AudioSink):
    """
    An audio sink for request/response voice interaction.

    OVERVIEW:
    This sink implements a sophisticated audio processor that alternates
    between listening for wake words from all users and recording commands from
    a single authority user. It coordinates wake word detection, voice activity
    detection, and audio buffering for command processing.

    OPERATIONAL STATES:

    1. STANDBY MODE (bot_state.current_state == BotStateEnum.STANDBY):
       - Continuous parallel wake word detection for all consented users
       - Each user gets dedicated openWakeWord model instance
       - Audio processing: 48kHz stereo -> 16kHz mono -> 80ms chunks for wake word models
       - When wake word detected: triggers callback to GuildSession, clears buffers

    2. RECORDING MODE (bot_state.current_state == BotStateEnum.RECORDING):
       - Single-user audio capture from authority_user
       - Optional VAD (Voice Activity Detection) for wake word triggered recordings
       - Audio buffering: Raw PCM accumulated in _authority_buffer
       - VAD processing: 48kHz stereo -> 16kHz mono -> configurable frame analysis
       - When speech ends: triggers callback with captured audio data

    AUDIO PROCESSING PIPELINE:

    Wake Word Path (STANDBY):
    1. Raw PCM (48kHz, 16-bit, stereo) -> _user_audio_buffers[user_id]
    2. Resample to 16kHz mono using audioop.ratecv (maintains state per user)
    3. Buffer resampled audio in _ww_resampled_buffers[user_id]
    4. Process in 1280-byte chunks (80ms of 16kHz mono) through openWakeWord models
    5. On detection: reset model state, clear buffers, schedule callback

    VAD Path (RECORDING with wake word trigger):
    1. Raw PCM -> _authority_buffer (for final output) + _vad_raw_buffer (for VAD)
    2. Resample VAD stream to 16kHz mono for webrtcvad compatibility
    3. Process in configurable frame sizes (10ms, 20ms, or 30ms)
    4. VADAnalyzer tracks speech/silence patterns with configurable thresholds
    5. On speech end: callback with buffered audio, reset all state

    THREADING MODEL:
    - write() method: Discord audio thread, must be non-blocking and thread-safe
    - Recording buffer updates, VAD processing, and wake word detection run
      synchronously in write() under dedicated threading.Lock instances
    - _vad_monitor_loop(): Async task running only while VAD is enabled,
      injecting silence during Discord DTX gaps under _vad_lock
    - Callbacks: Marshalled to the main event loop via call_soon_threadsafe()

    CONCURRENCY & SAFETY:
    - _buffer_lock: Protects _authority_buffer and drained-session gating
    - _vad_lock: Protects VAD state/buffers between write() and silence injection
    - _user_data_lock: Protects per-user wake word models and buffers
    - Graceful cleanup with proper task cancellation and resource deallocation

    BUFFER MANAGEMENT:
    - _user_audio_buffers: Raw 48kHz audio per user for wake word detection
    - _ww_resampled_buffers: 16kHz mono audio per user, ready for wake word models
    - _authority_buffer: Final output buffer containing command audio
    - _vad_raw_buffer + _vad_resampled_buffer: VAD processing pipeline buffers
    - Automatic buffer clearing prevents memory leaks and audio contamination

    ERROR HANDLING:
    - Wake word model initialization failures are logged but don't crash the sink
    - VAD processing errors are isolated and logged
    - Resource cleanup is comprehensive to prevent memory/task leaks
    """

    def __init__(
        self,
        bot_state: BotState,
        initial_consented_users: Set[int],
        on_wake_word_detected: Callable[[discord.User], Awaitable[None]],
        on_vad_speech_end: Callable[[bytes], Awaitable[None]],
    ):
        super().__init__()
        self._bot_state = bot_state
        self._on_wake_word_detected = on_wake_word_detected
        self._on_vad_speech_end = on_vad_speech_end
        self._loop = asyncio.get_running_loop()

        # Initialize unified audio processor for real-time processing
        self._audio_processor = UnifiedAudioProcessor()

        self._detectors: Dict[int, Model] = {}
        self._user_audio_buffers: Dict[int, bytearray] = {}
        self._authority_buffer = bytearray()
        self._vad_raw_buffer = bytearray()
        self._vad_resampled_buffer = bytearray()
        self._ww_resampled_buffers: Dict[int, bytearray] = {}

        # Dedicated thread locks (never nested) for the voice-recv thread and event loop
        self._buffer_lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._user_data_lock = threading.Lock()

        self._is_vad_enabled = False
        self._ww_chunk_size = (
            Config.WAKE_WORD_CHUNK_SIZE
        )  # 80ms of 16kHz, 16-bit, mono audio
        self._vad_analyzer: Optional[VADAnalyzer] = None

        # VAD silence injection system - coordinates between real audio and synthetic silence
        self._has_received_audio_for_vad: bool = False
        self._vad_monitor_task: Optional[asyncio.Task] = None
        self._silence_chunk_vad = (
            b"\x00" * Config.DISCORD_CHUNK_SIZE
        )  # 20ms of 48kHz stereo 16-bit PCM silence

        # Session ID tracking for cross-session contamination prevention
        self._active_session_id = self._bot_state.current_session_id
        self._drained_session_id: Optional[int] = None
        logger.debug(
            "ManualControlSink created for session %s", self._active_session_id
        )

        for user_id in initial_consented_users:
            self.add_user(user_id)

    def add_user(self, user_id: int) -> None:
        with self._user_data_lock:
            if user_id in self._detectors:
                return
        logger.info(f"Adding user {user_id} to ManualControlSink detectors.")
        try:
            # Validate and load the ONNX model outside _user_data_lock so
            # Discord's audio receive thread is never blocked on disk/model I/O.
            model_path = str(Config.WAKE_WORD_MODEL_PATH)
            if not Config.WAKE_WORD_MODEL_PATH.exists():
                raise FileNotFoundError(f"Wake word model file not found: {model_path}")

            model_kwargs = _build_wake_word_model_kwargs(model_path)
            model = Model(**model_kwargs)

            with self._user_data_lock:
                if user_id in self._detectors:
                    return
                self._detectors[user_id] = model
                self._user_audio_buffers[user_id] = bytearray()
                self._ww_resampled_buffers[user_id] = bytearray()
        except Exception as e:
            logger.error(
                f"Failed to initialize wake word model for user {user_id}: {e}",
                exc_info=True,
            )

    def remove_user(self, user_id: int) -> None:
        with self._user_data_lock:
            if user_id not in self._detectors:
                return
            logger.info(f"Removing user {user_id} from ManualControlSink detectors.")
            self._detectors.pop(user_id, None)
            self._user_audio_buffers.pop(user_id, None)
            self._ww_resampled_buffers.pop(user_id, None)
            self._audio_processor.reset_state(f"wake_word_user_{user_id}")

    def _stop_vad_monitor(self) -> None:
        task = self._vad_monitor_task
        self._vad_monitor_task = None
        if task and not task.done():
            task.cancel()

    def cleanup(self) -> None:
        logger.info("Cleaning up ManualControlSink.")
        self._stop_vad_monitor()
        with self._vad_lock:
            self._is_vad_enabled = False
            self._has_received_audio_for_vad = False
            self._vad_analyzer = None
            self._vad_raw_buffer.clear()
            self._vad_resampled_buffer.clear()
        with self._buffer_lock:
            self._authority_buffer.clear()
            self._drained_session_id = None
        with self._user_data_lock:
            self._detectors.clear()
            self._user_audio_buffers.clear()
            self._ww_resampled_buffers.clear()
            self._audio_processor.clear_all_states()

    def _clear_all_wake_word_buffers(self) -> None:
        """Clears wake word buffers, resampler states, and models for all users."""
        with self._user_data_lock:
            for user_id, model in self._detectors.items():
                try:
                    model.reset()
                except Exception as e:
                    logger.error(
                        f"Failed to reset wake word model for user {user_id}: {e}"
                    )

            for buffer in self._user_audio_buffers.values():
                buffer.clear()

            for user_id, buffer in self._ww_resampled_buffers.items():
                buffer.clear()
                self._audio_processor.reset_state(f"wake_word_user_{user_id}")

    def enable_vad(self, enabled: bool):
        """
        Controls VAD processing for the current recording session.

        VAD is only used for wake word triggered recordings to detect natural
        speech end. Push-to-talk recordings don't use VAD since the user
        explicitly controls the recording duration.

        Creates a fresh VAD analyzer for each recording session to ensure
        completely clean state and eliminate any timing or state corruption issues.
        """
        expected_session_id = self._bot_state.current_session_id
        with self._vad_lock:
            self._is_vad_enabled = enabled
            self._has_received_audio_for_vad = False

            if enabled:
                self._vad_analyzer = VADAnalyzer(
                    on_speech_end=lambda sid=expected_session_id: self._handle_vad_speech_end(
                        sid
                    ),
                    sample_rate=Config.VAD_SAMPLE_RATE,
                    frame_duration_ms=Config.VAD_FRAME_DURATION_MS,
                    min_speech_duration_ms=Config.VAD_MIN_SPEECH_DURATION_MS,
                    silence_timeout_ms=Config.VAD_SILENCE_TIMEOUT_MS,
                    grace_period_ms=Config.VAD_GRACE_PERIOD_MS,
                    loop=self._loop,
                )
            else:
                self._vad_analyzer = None

            self._vad_raw_buffer.clear()
            self._vad_resampled_buffer.clear()
            self._audio_processor.reset_state("vad")

        if enabled:
            if self._vad_monitor_task is None or self._vad_monitor_task.done():
                self._vad_monitor_task = asyncio.create_task(self._vad_monitor_loop())
        else:
            self._stop_vad_monitor()

    def update_session_id(self) -> None:
        """
        Updates the active session ID to match the current bot state session.

        This should be called when a new recording starts to ensure the sink
        is synchronized with the current session and prevent cross-session contamination.
        """
        new_session_id = self._bot_state.current_session_id
        with self._buffer_lock:
            if new_session_id != self._active_session_id:
                logger.info(
                    f"Updating ManualControlSink session ID: {self._active_session_id} -> {new_session_id}"
                )
                self._active_session_id = new_session_id

    def stop_and_get_audio(self) -> bytes:
        """
        Stop recording and return captured audio with race condition protection.

        Uses comprehensive cleanup to ensure complete clean state for next interaction.

        Returns:
            bytes: The captured audio data in Discord's native PCM format
        """
        current_session_id = self._bot_state.current_session_id
        with self._buffer_lock:
            if current_session_id != self._active_session_id:
                raise SessionConsistencyError(
                    f"Session ID mismatch in stop_and_get_audio: "
                    f"sink={self._active_session_id}, state={current_session_id}"
                )
            audio_data = bytes(self._authority_buffer)
            self._authority_buffer.clear()
            self._drained_session_id = current_session_id

        captured_authority_id = self._bot_state.authority_user_id
        self.enable_vad(False)
        self._clear_all_wake_word_buffers()

        logger.debug(
            "Recording stopped: user_id=%s, audio_size=%d",
            captured_authority_id,
            len(audio_data),
        )

        return audio_data

    def wants_opus(self) -> bool:
        """
        Discord audio format preference.

        Returns False to request raw PCM data instead of Opus-encoded audio.
        PCM is required for real-time audio processing like wake word detection
        and VAD analysis.
        """
        return False

    async def _vad_monitor_loop(self):
        """
        Background task that ensures VAD continues processing during audio gaps.

        Discord only sends audio when users are actively speaking (DTX), so while
        VAD is enabled this task injects 20ms silence frames whenever no real
        audio arrived in the previous interval.
        """
        try:
            while True:
                await asyncio.sleep(0.02)

                with self._vad_lock:
                    if not self._is_vad_enabled:
                        return
                    has_received_audio = self._has_received_audio_for_vad
                    self._has_received_audio_for_vad = False
                    if not has_received_audio:
                        self._process_vad_locked(self._silence_chunk_vad)
        except asyncio.CancelledError:
            logger.debug("ManualControlSink VAD monitor task cancelled.")
        except Exception as e:
            logger.error(
                f"Error in ManualControlSink VAD monitor loop: {e}", exc_info=True
            )

    def _resample_and_convert(self, raw_chunk: bytes, user_id: int) -> bytes:
        """Convert 48kHz stereo Discord PCM to 16kHz mono PCM for wake word detection."""
        return self._audio_processor.convert_sync(
            DISCORD_FORMAT,
            WAKE_WORD_FORMAT,
            raw_chunk,
            strategy=ProcessingStrategy.REALTIME,
            state_key=f"wake_word_user_{user_id}",
        )

    async def _handle_vad_speech_end(self, expected_session_id: Optional[int] = None):
        """Handle VAD-detected speech end while preventing stale-session contamination."""
        current_session_id = self._bot_state.current_session_id
        session_id_to_match = (
            self._active_session_id
            if expected_session_id is None
            else expected_session_id
        )
        if current_session_id != session_id_to_match:
            logger.warning(
                f"Ignoring stale VAD speech end: expected session {session_id_to_match}, "
                f"current session is {current_session_id}."
            )
            return

        authority_user_id_at_speech_end = self._bot_state.authority_user_id
        self.enable_vad(False)

        with self._buffer_lock:
            if current_session_id != self._bot_state.current_session_id:
                return
            audio_data = bytes(self._authority_buffer)
            self._authority_buffer.clear()
            self._drained_session_id = current_session_id

        self._clear_all_wake_word_buffers()

        if not audio_data:
            logger.debug(
                "VAD cleanup with no audio: user_id=%s",
                authority_user_id_at_speech_end,
            )
            return

        logger.debug(
            "VAD speech end cleanup completed: user_id=%s, audio_size=%d",
            authority_user_id_at_speech_end,
            len(audio_data),
        )
        asyncio.create_task(self._on_vad_speech_end(audio_data))

    def _process_vad_locked(self, pcm_data: bytes):
        """Core VAD processing logic. Caller must hold `_vad_lock`."""
        if not self._vad_analyzer:
            return

        self._vad_raw_buffer.extend(pcm_data)
        min_vad_raw_bytes = Config.DISCORD_CHUNK_SIZE

        while len(self._vad_raw_buffer) >= min_vad_raw_bytes:
            raw_chunk = self._vad_raw_buffer[:min_vad_raw_bytes]
            del self._vad_raw_buffer[:min_vad_raw_bytes]

            resampled_audio = self._audio_processor.convert_sync(
                DISCORD_FORMAT,
                VAD_FORMAT,
                raw_chunk,
                strategy=ProcessingStrategy.REALTIME,
                state_key="vad",
            )
            self._vad_resampled_buffer.extend(resampled_audio)

        frame_bytes = (
            (Config.VAD_SAMPLE_RATE * Config.VAD_FRAME_DURATION_MS) // 1000
        ) * Config.SAMPLE_WIDTH
        while len(self._vad_resampled_buffer) >= frame_bytes:
            frame = self._vad_resampled_buffer[:frame_bytes]
            del self._vad_resampled_buffer[:frame_bytes]
            self._vad_analyzer.process(frame)

    def write(self, user: discord.User, data: voice_recv.VoiceData):
        """
        Receives 20ms PCM frames on Discord's audio receive thread.

        Must stay fast, non-blocking, and thread-safe.
        """
        if not user:
            return

        current_session_id = self._bot_state.current_session_id
        current_state = self._bot_state.current_state
        recording_method = self._bot_state.recording_method
        is_authorized = self._bot_state.is_authorized(user)

        with self._buffer_lock:
            if current_session_id != self._active_session_id:
                old_session_id = self._active_session_id
                self._active_session_id = current_session_id
                logger.debug(
                    "Auto-updated ManualControlSink session ID: %s -> %s",
                    old_session_id,
                    current_session_id,
                )

            if current_state == BotStateEnum.RECORDING:
                if is_authorized and current_session_id != self._drained_session_id:
                    self._authority_buffer.extend(data.pcm)
                    buffer_size = len(self._authority_buffer)
                else:
                    return
            else:
                buffer_size = len(self._authority_buffer)

        logger.debug(
            "Audio write: user=%s, size=%d, state=%s, method=%s, buffer_size=%d",
            user.id,
            len(data.pcm),
            current_state.value,
            recording_method,
            buffer_size,
        )

        if current_state == BotStateEnum.RECORDING:
            if recording_method == RecordingMethod.WakeWord:
                with self._vad_lock:
                    if self._is_vad_enabled:
                        self._has_received_audio_for_vad = True
                        self._process_vad_locked(data.pcm)
        elif current_state == BotStateEnum.STANDBY:
            self._process_standby_audio(user, data)

    def _process_standby_audio(self, user: discord.User, data: voice_recv.VoiceData):
        """Runs per-user wake word detection while the bot is in STANDBY."""
        with self._user_data_lock:
            if user.id not in self._detectors:
                return
            self._user_audio_buffers[user.id].extend(data.pcm)
            buffer = self._user_audio_buffers[user.id]
            logger.debug("User %s buffer size: %d", user.id, len(buffer))

            # 7680 bytes of 48kHz stereo -> 1920 frames -> 640 frames @ 16kHz mono -> 1280 bytes
            min_raw_bytes = Config.VAD_PROCESSING_CHUNK
            processed_bytes = 0
            resampled_buffer = self._ww_resampled_buffers[user.id]
            while len(buffer) - processed_bytes >= min_raw_bytes:
                raw_chunk = buffer[processed_bytes : processed_bytes + min_raw_bytes]
                resampled = self._resample_and_convert(raw_chunk, user.id)
                resampled_buffer.extend(resampled)
                processed_bytes += min_raw_bytes

            del buffer[:processed_bytes]

            while len(resampled_buffer) >= self._ww_chunk_size:
                ww_chunk_bytes = resampled_buffer[: self._ww_chunk_size]
                del resampled_buffer[: self._ww_chunk_size]

                ww_chunk_np = np.frombuffer(ww_chunk_bytes, dtype=np.int16)

                model = self._detectors[user.id]
                prediction = model.predict(ww_chunk_np)
                logger.debug(
                    "Wake word prediction for user %s: %s", user.id, prediction
                )

                model_name = Config.WAKE_WORD_MODEL_PATH.stem

                if (
                    model_name in prediction
                    and prediction[model_name] > Config.WAKE_WORD_THRESHOLD
                ):
                    logger.info(f"Wake word detected for user {user.id}")
                    model.reset()
                    _schedule_coro(
                        self._loop,
                        lambda u=user: self._on_wake_word_detected(u),
                    )
                    self._user_audio_buffers[user.id].clear()
                    self._ww_resampled_buffers[user.id].clear()
                    return
