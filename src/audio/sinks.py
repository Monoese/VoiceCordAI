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
                        self._loop.call_soon_threadsafe(
                            asyncio.create_task, self._on_speech_end()
                        )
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
    - Wake word processing: Synchronous in write() method (fast, <1ms per chunk)
    - VAD processing: Scheduled on event loop via run_coroutine_threadsafe()
    - _vad_monitor_loop(): Async task that injects silence when no audio received
    - Callbacks: Scheduled on main event loop for integration with GuildSession

    CONCURRENCY & SAFETY:
    - _vad_lock: Protects VAD processing from race conditions between real audio and silence injection
    - Atomic state capture in write() method prevents race conditions during state transitions
    - Thread-safe callback scheduling using run_coroutine_threadsafe()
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
        action_lock: asyncio.Lock,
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

        # Thread-safe synchronization primitives for TOCTOU fix
        self._action_lock = action_lock
        self._vad_flag_lock = threading.Lock()  # Protects VAD flag updates
        self._user_data_lock = (
            threading.Lock()
        )  # CONCURRENCY FIX: Protects all user data dictionaries
        self._is_vad_enabled = False
        self._ww_chunk_size = (
            Config.WAKE_WORD_CHUNK_SIZE
        )  # 80ms of 16kHz, 16-bit, mono audio
        self._vad_analyzer: Optional[VADAnalyzer] = None

        # VAD silence injection system - coordinates between real audio and synthetic silence
        self._has_received_audio_for_vad: bool = (
            False  # Flag: real audio received this cycle
        )
        self._vad_monitor_task: Optional[asyncio.Task] = (
            None  # Background silence injection task
        )
        self._silence_chunk_vad = (
            b"\x00" * Config.DISCORD_CHUNK_SIZE
        )  # 20ms of 48kHz stereo 16-bit PCM silence
        self._vad_lock = (
            asyncio.Lock()
        )  # Prevents race conditions between real audio and silence

        # Session ID tracking for cross-session contamination prevention
        self._active_session_id = self._bot_state.current_session_id
        logger.debug(
            f"ManualControlSink created for session {self._active_session_id}"
        )

        for user_id in initial_consented_users:
            self.add_user(user_id)

        self.start()

    def add_user(self, user_id: int) -> None:
        if user_id in self._detectors:
            return
        logger.info(f"Adding user {user_id} to ManualControlSink detectors.")
        try:
            # CONCURRENCY FIX: Use dedicated lock for all user data operations
            with self._user_data_lock:
                # Validate wake word model file exists
                model_path = str(Config.WAKE_WORD_MODEL_PATH)
                if not Config.WAKE_WORD_MODEL_PATH.exists():
                    raise FileNotFoundError(
                        f"Wake word model file not found: {model_path}"
                    )

                # Use verified openwakeword constructor kwargs (isolated Model per user)
                model_kwargs = _build_wake_word_model_kwargs(model_path)

                self._detectors[user_id] = Model(**model_kwargs)
                self._user_audio_buffers[user_id] = bytearray()
                self._ww_resampled_buffers[user_id] = bytearray()
        except Exception as e:
            logger.error(
                f"Failed to initialize wake word model for user {user_id}: {e}",
                exc_info=True,
            )

    def remove_user(self, user_id: int) -> None:
        if user_id not in self._detectors:
            return
        logger.info(f"Removing user {user_id} from ManualControlSink detectors.")

        # CONCURRENCY FIX: Use dedicated lock for all user data operations
        with self._user_data_lock:
            # Clean up all user data atomically
            self._detectors.pop(user_id, None)
            self._user_audio_buffers.pop(user_id, None)
            self._ww_resampled_buffers.pop(user_id, None)

            # Reset unified processor state for this user
            wake_word_state_key = f"wake_word_user_{user_id}"
            self._audio_processor.reset_state(wake_word_state_key)

    def cleanup(self) -> None:
        logger.info("Cleaning up ManualControlSink.")
        if self._vad_monitor_task and not self._vad_monitor_task.done():
            self._vad_monitor_task.cancel()
        # Destroy VAD analyzer to ensure clean shutdown
        self._vad_analyzer = None
        self._detectors.clear()
        self._user_audio_buffers.clear()
        self._authority_buffer.clear()

    def start(self):
        """
        Initializes and starts the VAD monitor background task.

        The VAD monitor is essential for proper speech end detection as it
        ensures continuous VAD processing even during audio gaps from Discord.
        """
        if self._vad_monitor_task is None or self._vad_monitor_task.done():
            self._vad_monitor_task = asyncio.create_task(self._vad_monitor_loop())
            logger.info("ManualControlSink VAD monitor task started.")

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
        self._is_vad_enabled = enabled
        self._has_received_audio_for_vad = False  # Reset on state change

        if enabled:
            # CREATE fresh VAD analyzer for this recording session
            self._vad_analyzer = VADAnalyzer(
                on_speech_end=self._handle_vad_speech_end,
                sample_rate=Config.VAD_SAMPLE_RATE,
                frame_duration_ms=Config.VAD_FRAME_DURATION_MS,
                min_speech_duration_ms=Config.VAD_MIN_SPEECH_DURATION_MS,
                silence_timeout_ms=Config.VAD_SILENCE_TIMEOUT_MS,
                grace_period_ms=Config.VAD_GRACE_PERIOD_MS,
                loop=self._loop,
            )
        else:
            # DESTROY VAD analyzer when disabled
            self._vad_analyzer = None

        # Clear VAD buffers and resampler state for fresh start
        self._vad_raw_buffer.clear()
        self._vad_resampled_buffer.clear()
        self._audio_processor.reset_state("vad")

    def update_session_id(self) -> None:
        """
        Updates the active session ID to match the current bot state session.

        This should be called when a new recording starts to ensure the sink
        is synchronized with the current session and prevent cross-session contamination.
        """
        new_session_id = self._bot_state.current_session_id
        if new_session_id != self._active_session_id:
            logger.info(
                f"Updating ManualControlSink session ID: {self._active_session_id} -> {new_session_id}"
            )
            self._active_session_id = new_session_id

    def stop_and_get_audio(self) -> bytes:
        """
        Stop PTT recording and return captured audio with race condition protection.

        Uses comprehensive cleanup to ensure complete clean state for next interaction.

        Returns:
            bytes: The captured audio data in Discord's native PCM format
        """
        # SESSION ID VALIDATION: Fail-fast on cross-session contamination
        current_session_id = self._bot_state.current_session_id
        if current_session_id != self._active_session_id:
            raise SessionConsistencyError(
                f"Session ID mismatch in stop_and_get_audio: "
                f"sink={self._active_session_id}, state={current_session_id}"
            )

        captured_authority_id = self._bot_state.authority_user_id

        self.enable_vad(False)

        audio_data = bytes(self._authority_buffer)
        self._authority_buffer.clear()

        self._clear_all_wake_word_buffers()

        logger.debug(
            f"PTT recording stopped: user_id={captured_authority_id}, "
            f"audio_size={len(audio_data)}, buffers_cleared=all_users"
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

        PURPOSE:
        VAD requires continuous audio input to detect silence periods that indicate
        end-of-speech. Discord only sends audio when users are actively speaking,
        so we must inject synthetic silence during gaps to maintain VAD timing.

        OPERATION:
        - Runs every 20ms (synchronized with Discord's audio frame timing)
        - Only active when VAD is enabled (_is_vad_enabled = True)
        - Injects silence only when no real audio was received in the last interval
        - Uses _has_received_audio_for_vad flag to coordinate with write() method

        This approach ensures VAD can detect the transition from speech to silence
        that indicates the user has finished their command.
        """
        try:
            while True:
                # Check every 20ms, the duration of one Discord audio frame
                await asyncio.sleep(0.02)

                if not self._is_vad_enabled:
                    continue

                # VAD flag race fix: Thread-safe flag check and reset
                with self._vad_flag_lock:
                    has_received_audio = self._has_received_audio_for_vad
                    self._has_received_audio_for_vad = False  # Reset atomically

                if not has_received_audio:
                    # No audio received, inject silence into the VAD process.
                    await self._process_vad_async(self._silence_chunk_vad)
        except asyncio.CancelledError:
            logger.info("ManualControlSink VAD monitor task cancelled.")
        except Exception as e:
            logger.error(
                f"Error in ManualControlSink VAD monitor loop: {e}", exc_info=True
            )

    def _resample_and_convert(self, raw_chunk: bytes, user_id: int) -> bytes:
        """
        Convert Discord audio format to wake word model requirements.

        Now uses the unified audio processing framework for consistent wake word
        audio conversion across the codebase.

        Discord provides: 48kHz, 16-bit, stereo PCM
        Wake word models need: 16kHz, 16-bit, mono PCM

        Args:
            raw_chunk: Raw PCM audio data from Discord
            user_id: User ID for per-user state management

        Returns:
            bytes: Resampled mono PCM audio for wake word detection
        """
        # Create per-user state key for wake word processing
        state_key = f"wake_word_user_{user_id}"

        # Use unified processor for consistent wake word audio conversion
        return self._audio_processor.convert_sync(
            DISCORD_FORMAT,
            WAKE_WORD_FORMAT,
            raw_chunk,
            strategy=ProcessingStrategy.REALTIME,
            state_key=state_key,
        )

    async def _handle_vad_speech_end(self):
        """
        Handle VAD-detected speech end with race condition protection.

        RACE CONDITION FIX: Captures authority_user_id immediately to prevent
        race condition where concurrent state changes cause cleanup to fail.

        SIMPLIFIED CLEANUP: Uses comprehensive cleanup instead of individual
        user cleanup for better robustness and maintainability.
        """
        # SESSION ID VALIDATION: Fail-fast on cross-session contamination
        # Note: This runs as an asyncio task, so we catch the exception here
        # to prevent unhandled task exceptions while still logging the issue.
        current_session_id = self._bot_state.current_session_id
        if current_session_id != self._active_session_id:
            logger.warning(
                f"Session consistency error in VAD speech end: "
                f"sink={self._active_session_id}, state={current_session_id}. "
                f"Recording interrupted - audio will not be processed."
            )
            return  # Early return - don't process stale audio

        authority_user_id_at_speech_end = self._bot_state.authority_user_id

        self.enable_vad(False)

        if not self._authority_buffer:
            self._clear_all_wake_word_buffers()
            logger.debug(
                f"VAD cleanup with no audio: user_id={authority_user_id_at_speech_end}"
            )
            return

        audio_data = bytes(self._authority_buffer)
        self._authority_buffer.clear()

        self._clear_all_wake_word_buffers()

        logger.debug(
            f"VAD speech end cleanup completed: user_id={authority_user_id_at_speech_end}, "
            f"audio_size={len(audio_data)}, buffers_cleared=all_users"
        )

        # Schedule the callback with captured audio
        if audio_data:
            asyncio.create_task(self._on_vad_speech_end(audio_data))

    async def _process_vad_async(self, pcm_data: bytes):
        """
        Thread-safe async wrapper for VAD processing.

        This method is called via run_coroutine_threadsafe() from the write() method
        to move VAD processing from Discord's audio thread to the main event loop.
        The _vad_lock prevents race conditions between real audio and silence injection.
        """
        async with self._vad_lock:
            self._process_vad(pcm_data)

    def _process_vad(self, pcm_data: bytes):
        """
        Core VAD processing logic for detecting end-of-speech.

        PROCESSING PIPELINE:
        1. Buffer incoming PCM data in _vad_raw_buffer
        2. Process in 20ms chunks (3840 bytes of 48kHz stereo)
        3. Convert each chunk: stereo -> mono, 48kHz -> 16kHz (VAD sample rate)
        4. Buffer resampled audio for frame-based VAD analysis
        5. Feed VAD-compatible frames to VADAnalyzer

        The VADAnalyzer handles the state machine for detecting sustained
        speech and meaningful silence periods that indicate end-of-command.
        """
        # VAD analyzer is created by enable_vad() method for each recording session
        if not self._vad_analyzer:
            logger.warning(
                "VAD processing called but no analyzer exists - VAD not enabled"
            )
            return

        # Buffer raw audio before resampling, similar to the wake word path
        self._vad_raw_buffer.extend(pcm_data)
        min_vad_raw_bytes = (
            Config.DISCORD_CHUNK_SIZE
        )  # Process in 20ms chunks of raw 48kHz stereo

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

        # Process the resampled buffer in VAD-compatible frames
        frame_bytes = (
            (Config.VAD_SAMPLE_RATE * Config.VAD_FRAME_DURATION_MS) // 1000
        ) * Config.SAMPLE_WIDTH
        while len(self._vad_resampled_buffer) >= frame_bytes:
            frame = self._vad_resampled_buffer[:frame_bytes]
            del self._vad_resampled_buffer[:frame_bytes]
            self._vad_analyzer.process(frame)

    def write(self, user: discord.User, data: voice_recv.VoiceData):
        """
        Enhanced write method with comprehensive race condition diagnostics.

        This method is called from Discord's audio thread for every 20ms audio frame
        from each user in the voice channel. It must be fast, non-blocking, and
        thread-safe since it's not running on the main event loop.
        """
        if not user:
            return

        # SESSION ID VALIDATION: Early exit if session has changed
        current_session_id = self._bot_state.current_session_id
        if current_session_id != self._active_session_id:
            # Immediately update session ID to prevent race conditions
            # This eliminates the window where valid frames might be discarded
            old_session_id = self._active_session_id
            self._active_session_id = current_session_id

            # Log the session change (not every frame to avoid spam)
            if (
                hash(data.pcm) % Config.AUDIO_LOG_SAMPLING_RATE == 0
            ):  # Log ~1% of frames
                logger.info(
                    f"Auto-updated ManualControlSink session ID: {old_session_id} -> {current_session_id}"
                )

            # Continue processing with updated session ID instead of returning
            # This ensures valid frames aren't lost during session transitions

        # Capture state atomically for consistent logging
        current_state = self._bot_state.current_state
        authority_id = self._bot_state.authority_user_id
        recording_method = self._bot_state.recording_method
        is_authorized = self._bot_state.is_authorized(user)

        # Enhanced logging for race condition debugging
        logger.debug(
            f"Audio write: user={user.id}, size={len(data.pcm)}, "
            f"state={current_state.value}, method={recording_method}, "
            f"auth_user={authority_id}, is_authorized={is_authorized}, "
            f"buffer_size={len(self._authority_buffer)}"
        )

        # Use captured state for consistent behavior
        if current_state == BotStateEnum.RECORDING:
            if is_authorized:
                # TOCTOU Fix: Schedule atomic operation on event loop since write() is called from Discord thread
                asyncio.run_coroutine_threadsafe(
                    self._atomic_authority_buffer_update(
                        user, data.pcm, current_state, is_authorized
                    ),
                    self._loop,
                )
                # Don't wait to avoid blocking Discord's audio thread

                # Conditionally process VAD only for wake word recordings
                if (
                    recording_method == RecordingMethod.WakeWord
                    and self._is_vad_enabled
                ):
                    # VAD flag race fix: Thread-safe flag update
                    with self._vad_flag_lock:
                        self._has_received_audio_for_vad = True
                    # Schedule VAD processing on the event loop
                    asyncio.run_coroutine_threadsafe(
                        self._process_vad_async(data.pcm), self._loop
                    )
        elif current_state == BotStateEnum.STANDBY and user.id in self._detectors:
            self._process_standby_audio(user, data)

    async def _atomic_authority_buffer_update(
        self,
        user: discord.User,
        pcm_data: bytes,
        captured_state: BotStateEnum,
        captured_authorized: bool,
    ) -> None:
        """Atomically check state and update buffer under shared lock."""
        async with self._action_lock:
            # Re-validate state under lock
            if (
                self._bot_state.current_state
                == captured_state
                == BotStateEnum.RECORDING
                and self._bot_state.is_authorized(user)
                and captured_authorized
            ):
                self._authority_buffer.extend(pcm_data)
                logger.debug(
                    f"Authority buffer updated: size={len(self._authority_buffer)}"
                )

    def _process_standby_audio(self, user: discord.User, data: voice_recv.VoiceData):
        """
        Processes audio data when the bot is in STANDBY state for wake word detection.

        This method handles the complex wake word detection pipeline including:
        - Audio buffering and resampling from Discord format to wake word model format
        - Processing audio through openWakeWord models for detection
        - Handling wake word detection events and state cleanup
        """
        # CONCURRENCY FIX: Use dedicated lock for all user data access
        with self._user_data_lock:
            # Check if user was removed during processing
            if user.id not in self._detectors:
                return  # User was removed, skip processing
            self._user_audio_buffers[user.id].extend(data.pcm)
            buffer = self._user_audio_buffers[user.id]
            logger.debug(f"User {user.id} buffer size: {len(buffer)}")

            # Process in chunks large enough for at least one resample operation
            # 7680 bytes of 48kHz stereo -> 1920 frames -> 640 frames @ 16kHz mono -> 1280 bytes
            min_raw_bytes = Config.VAD_PROCESSING_CHUNK
            processed_bytes = 0
            resampled_buffer = self._ww_resampled_buffers[user.id]
            while len(buffer) - processed_bytes >= min_raw_bytes:
                raw_chunk = buffer[processed_bytes : processed_bytes + min_raw_bytes]
                resampled = self._resample_and_convert(raw_chunk, user.id)
                resampled_buffer.extend(resampled)
                processed_bytes += min_raw_bytes

            # Remove the processed raw data from the beginning of the buffer
            del buffer[:processed_bytes]

            # Process the resampled buffer for wake words
            while len(resampled_buffer) >= self._ww_chunk_size:
                ww_chunk_bytes = resampled_buffer[: self._ww_chunk_size]
                del resampled_buffer[: self._ww_chunk_size]

                # Convert bytes to numpy array for the model
                ww_chunk_np = np.frombuffer(ww_chunk_bytes, dtype=np.int16)

                model = self._detectors[user.id]
                prediction = model.predict(ww_chunk_np)
                logger.debug(f"Wake word prediction for user {user.id}: {prediction}")

                model_name = Config.WAKE_WORD_MODEL_PATH.stem

                if (
                    model_name in prediction
                    and prediction[model_name] > Config.WAKE_WORD_THRESHOLD
                ):
                    logger.info(f"Wake word detected for user {user.id}")
                    model.reset()
                    self._loop.call_soon_threadsafe(
                        asyncio.create_task, self._on_wake_word_detected(user)
                    )
                    self._user_audio_buffers[user.id].clear()
                    self._ww_resampled_buffers[user.id].clear()
                    return
