"""
Legacy Turn-mode audio stack: MAINTENANCE-ONLY (bug fixes only). New audio work
belongs in ingress.py / owner_pump.py / wakeword.py / output.py.

Audio Sink Implementations for voice audio processing.

This module provides the ManualControlSink class for processing audio from
Discord voice channels. The sink handles wake word detection and voice
activity detection for push-to-talk and wake-word triggered interactions.
"""

import asyncio
import inspect
import logging
import threading
import time
from typing import Any
from collections.abc import Awaitable, Callable

import discord
import numpy as np
import webrtcvad
from discord.ext import voice_recv
from openwakeword.model import Model

from src.audio.dave_adapter import PacketArrivals
from src.audio.processing import (
    UnifiedAudioProcessor,
    DISCORD_FORMAT,
    WAKE_WORD_FORMAT,
    VAD_FORMAT,
    ProcessingStrategy,
)
from src.audio.wakeword_model import (
    build_wake_word_model_kwargs,
    log_oww_version_once,
    reset_wake_word_model,
    snapshot_wake_word_model,
)
from src.config.config import Config
from src.core.recording import BotStateEnum, RecordingMethod, RecordingStateView
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


def _accepts_extra_positional(callback: Callable[..., Any], given: int) -> bool:
    """True if `callback` can take one more positional argument than `given`.

    Lets callbacks opt in to the trailing `speech_detected` flag while older
    one-argument callbacks keep working. Unknown signatures get the flag.
    """
    try:
        parameters = inspect.signature(callback).parameters.values()
    except (TypeError, ValueError):
        return True
    positional = 0
    for parameter in parameters:
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional > given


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
        on_speech_end: Callable[[bool], None],
        sample_rate: int,
        frame_duration_ms: int,
        min_speech_duration_ms: int,
        silence_timeout_ms: int,
        grace_period_ms: int,
        no_speech_timeout_ms: int = Config.VAD_NO_SPEECH_TIMEOUT_MS,
    ):
        # Called once with speech_detected: False after no_speech_timeout_ms
        # without sustained speech, True after speech followed by silence.
        # Zero-argument callbacks are still supported.
        self._on_speech_end = on_speech_end
        self._end_takes_flag = _accepts_extra_positional(on_speech_end, 0)
        self._no_speech_frames = max(1, no_speech_timeout_ms // frame_duration_ms)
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
        if self._triggered:
            return
        if len(frame) != self._frame_bytes:
            logger.debug(
                "Invalid VAD frame size: expected %s, got %s",
                self._frame_bytes,
                len(frame),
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
            if not self._is_speech and self._frames_processed >= self._no_speech_frames:
                self._trigger(speech_detected=False)
        else:
            if not is_speech:
                self._silence_frame_count += 1
                if self._silence_frame_count >= self._silence_frames_timeout:
                    if (
                        not self._triggered
                        and self._frames_processed > self._grace_period_frames
                    ):
                        self._trigger(speech_detected=self._is_speech)
            else:
                self._silence_frame_count = 0

    def _trigger(self, *, speech_detected: bool) -> None:
        self._triggered = True
        if self._end_takes_flag:
            self._on_speech_end(speech_detected)
        else:
            self._on_speech_end()


class ManualControlSink(voice_recv.AudioSink):
    """
    Receives Discord PCM on a router thread and dispatches events to the loop.
    Only GuildSession drains audio. The VAD callback freezes the matching buffer
    synchronously, even when the event loop is busy. Lock ordering is VAD then
    buffer. Detector state is protected independently by _user_data_lock.
    """

    def __init__(
        self,
        bot_state: RecordingStateView,
        initial_consented_users: set[int],
        on_wake_word_detected: Callable[[discord.User, int | None], Awaitable[None]],
        on_vad_speech_end: Callable[..., Awaitable[None]],
        *,
        reader_epoch: int = 0,
    ):
        """
        `on_vad_speech_end(session_id, speech_detected)` receives False when the
        recording ended on the no-speech timeout. One-argument callbacks
        (`on_vad_speech_end(session_id)`) are still supported.
        """
        super().__init__()
        self._bot_state = bot_state
        self.reader_epoch = reader_epoch
        self.arrivals = PacketArrivals(
            reader_epoch, authorized_since=self._authorized_since
        )
        self._recording_started_at = float("inf")
        self._on_wake_word_detected = on_wake_word_detected
        self._on_vad_speech_end = on_vad_speech_end
        self._vad_end_takes_flag = _accepts_extra_positional(on_vad_speech_end, 1)
        self._loop = asyncio.get_running_loop()

        # Initialize unified audio processor for real-time processing
        self._audio_processor = UnifiedAudioProcessor()

        self._detectors: dict[int, Model] = {}
        self._user_audio_buffers: dict[int, bytearray] = {}
        self._authority_buffer = bytearray()
        self._vad_raw_buffer = bytearray()
        self._vad_resampled_buffer = bytearray()
        self._ww_resampled_buffers: dict[int, bytearray] = {}

        self._buffer_lock = threading.Lock()
        self._vad_lock = threading.Lock()
        self._user_data_lock = threading.Lock()

        self._is_vad_enabled = False
        # 2560 bytes = 1280 samples = 80 ms of 16 kHz mono: exactly one
        # openWakeWord feature step per predict() call.
        self._ww_chunk_size = Config.WAKE_WORD_CHUNK_SIZE
        self._vad_analyzer: VADAnalyzer | None = None

        # VAD silence injection system - coordinates between real audio and synthetic silence
        self._has_received_audio_for_vad: bool = False
        self._vad_monitor_task: asyncio.Task | None = None
        self._silence_chunk_vad = (
            b"\x00" * Config.DISCORD_CHUNK_SIZE
        )  # 20ms of 48kHz stereo 16-bit PCM silence

        self._buffer_session_id: int | None = None
        self._closed_through = 0
        self._vad_session_id: int | None = None
        self._vad_triggered_session: int | None = None
        self._closed = False
        self._pending_tasks: set[asyncio.Task] = set()
        self._detector_tokens: dict[int, int | None] = {}
        self._wake_since = 0.0

        for user_id in initial_consented_users:
            self.add_user(user_id, self._bot_state.get_consent_token(user_id))

    def _schedule_coro(self, factory: Callable[[], Awaitable[None]]) -> None:
        def done(task: asyncio.Task) -> None:
            self._pending_tasks.discard(task)
            if not task.cancelled() and (error := task.exception()):
                log_unexpected(
                    logger, "Audio callback failed", exc=error, level=logging.ERROR
                )

        def start() -> None:
            if not self._closed:
                task = asyncio.create_task(factory())
                self._pending_tasks.add(task)
                task.add_done_callback(done)

        if not self._loop.is_closed():
            self._loop.call_soon_threadsafe(start)

    def has_user(self, user_id: int, expected_token: int | None = None) -> bool:
        """Check detector residency, optionally for one specific grant."""
        with self._user_data_lock:
            return user_id in self._detectors and (
                expected_token is None
                or self._detector_tokens[user_id] == expected_token
            )

    def detector_count(self) -> int:
        """Number of loaded wake-word detectors in this sink."""
        with self._user_data_lock:
            return len(self._detectors)

    def _at_detector_cap_locked(self) -> bool:
        return len(self._detectors) >= Config.MAX_WAKE_WORD_DETECTORS_PER_GUILD

    def add_user(
        self,
        user_id: int,
        grant_token: int | None = None,
        *,
        retired: threading.Event | None = None,
    ) -> bool:
        """Load a wake-word detector for `user_id`.

        Blocking (loads ONNX models); call it off the event loop.

        Returns:
            True if the user has a detector afterwards (newly loaded or already
            present). False if the sink is closed, the consent grant is stale,
            the per-guild detector cap is reached, or the model failed to load.
        """
        with self._user_data_lock:
            if self._closed or (retired is not None and retired.is_set()):
                return False
            if user_id in self._detectors:
                return (
                    grant_token is None or self._detector_tokens[user_id] == grant_token
                )
            if self._at_detector_cap_locked():
                logger.warning(
                    "Not adding wake word detector for user %s: per-guild limit "
                    "of %s reached.",
                    user_id,
                    Config.MAX_WAKE_WORD_DETECTORS_PER_GUILD,
                )
                return False
        logger.info("Adding user %s to ManualControlSink detectors.", user_id)
        try:
            # Validate and load the ONNX model outside _user_data_lock so
            # Discord's audio receive thread is never blocked on disk/model I/O.
            model_path = str(Config.WAKE_WORD_MODEL_PATH)
            if not Config.WAKE_WORD_MODEL_PATH.exists():
                raise FileNotFoundError(f"Wake word model file not found: {model_path}")

            log_oww_version_once()
            model_kwargs = build_wake_word_model_kwargs(model_path)
            model = Model(**model_kwargs)
            snapshot_wake_word_model(model)

            with self._user_data_lock:
                # Cancelling to_thread doesn't stop ONNX loading. Check retirement
                # under the same lock as removal and publication.
                if self._closed or (retired is not None and retired.is_set()):
                    return False
                if user_id in self._detectors:
                    return (
                        grant_token is None
                        or self._detector_tokens[user_id] == grant_token
                    )
                if (
                    grant_token is not None
                    and not self._bot_state.is_consent_token_valid(user_id, grant_token)
                ):
                    return False
                if self._at_detector_cap_locked():
                    return False
                self._detector_tokens[user_id] = grant_token
                self._detectors[user_id] = model
                self._user_audio_buffers[user_id] = bytearray()
                self._ww_resampled_buffers[user_id] = bytearray()
                return True
        except Exception as e:
            log_unexpected(
                logger,
                "Failed to initialize wake word model for user %s",
                user_id,
                exc=e,
                level=logging.ERROR,
            )
            return False

    def remove_user(self, user_id: int, expected_token: int | None = None) -> None:
        with self._user_data_lock:
            if (
                expected_token is not None
                and self._detector_tokens.get(user_id) != expected_token
            ):
                return
            if user_id in self._detectors:
                self._remove_user_locked(user_id)

    def clear_all_users(self) -> None:
        """Drop all actual detectors and DSP state on a reused reader."""
        with self._user_data_lock:
            for user_id in tuple(self._detectors):
                self._remove_user_locked(user_id)

    def _remove_user_locked(self, user_id: int) -> None:
        self._detector_tokens.pop(user_id, None)
        self._detectors.pop(user_id, None)
        self._user_audio_buffers.pop(user_id, None)
        self._ww_resampled_buffers.pop(user_id, None)
        self._audio_processor.reset_state(f"wake_word_user_{user_id}")

    def _stop_vad_monitor(self) -> None:
        task = self._vad_monitor_task
        self._vad_monitor_task = None
        if task and not task.done():
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is self._loop:
                task.cancel()
            elif not self._loop.is_closed():
                self._loop.call_soon_threadsafe(task.cancel)

    def cleanup(self) -> None:
        self._closed = True
        self.arrivals.close()
        self._stop_vad_monitor()
        with self._vad_lock:
            self._is_vad_enabled = False
            self._has_received_audio_for_vad = False
            self._vad_analyzer = None
            self._vad_raw_buffer.clear()
            self._vad_resampled_buffer.clear()
        with self._buffer_lock:
            self._authority_buffer.clear()
            self._buffer_session_id = None
        with self._user_data_lock:
            self._detectors.clear()
            self._detector_tokens.clear()
            self._user_audio_buffers.clear()
            self._ww_resampled_buffers.clear()
            self._audio_processor.clear_all_states()

    def resume_wake(self) -> None:
        """Drop wake audio that arrived before now, even if it is decoded later."""
        self._wake_since = time.monotonic()
        self._clear_all_wake_word_buffers()

    def _clear_all_wake_word_buffers(self) -> None:
        """Clears wake word buffers, resampler states, and models for all users."""
        with self._user_data_lock:
            for user_id, model in self._detectors.items():
                try:
                    reset_wake_word_model(model)
                except Exception as e:
                    log_unexpected(
                        logger,
                        "Failed to reset wake word model for user %s",
                        user_id,
                        exc=e,
                        level=logging.ERROR,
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
            if self._closed and enabled:
                return
            self._vad_session_id = expected_session_id if enabled else None
            self._is_vad_enabled = enabled
            self._has_received_audio_for_vad = False

            if enabled:
                self._vad_analyzer = VADAnalyzer(
                    on_speech_end=lambda speech_detected, sid=expected_session_id: (
                        self._handle_vad_speech_end(sid, speech_detected)
                    ),
                    sample_rate=Config.VAD_SAMPLE_RATE,
                    frame_duration_ms=Config.VAD_FRAME_DURATION_MS,
                    min_speech_duration_ms=Config.VAD_MIN_SPEECH_DURATION_MS,
                    silence_timeout_ms=Config.VAD_SILENCE_TIMEOUT_MS,
                    grace_period_ms=Config.VAD_GRACE_PERIOD_MS,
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

    def start_recording(self, session_id: int) -> None:
        """Open only this recording to packets received after its start."""
        with self._buffer_lock:
            self._authority_buffer.clear()
            self._buffer_session_id = session_id
            self._recording_started_at = time.monotonic()

    def stop_and_get_audio(self, session_id: int | None = None) -> bytes:
        return self._close_recording(session_id, discard=False)

    def abort_recording(self, session_id: int | None = None) -> None:
        self._close_recording(session_id, discard=True)

    def _close_recording(self, session_id: int | None, *, discard: bool) -> bytes:
        current = self._bot_state.current_session_id
        target = current if session_id is None else session_id
        with self._buffer_lock:
            if target != current or target <= self._closed_through:
                return b""
            self._closed_through = target
            audio = b""
            if not discard and self._buffer_session_id == target:
                audio = bytes(self._authority_buffer)
            self._authority_buffer.clear()
            self._buffer_session_id = None
        self.enable_vad(False)
        self._clear_all_wake_word_buffers()
        return audio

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
            log_unexpected(
                logger,
                "Error in ManualControlSink VAD monitor loop",
                exc=e,
                level=logging.ERROR,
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

    def _handle_vad_speech_end(self, sid: int, speech_detected: bool = True) -> None:
        """Called synchronously under _vad_lock on either thread.

        `speech_detected` is False when VAD ended the recording on its
        no-speech timeout, so the session can discard instead of sending.
        """
        with self._buffer_lock:
            if (
                self._closed
                or sid != self._vad_session_id
                or sid <= self._closed_through
                or sid == self._vad_triggered_session
            ):
                return
            self._vad_triggered_session = sid
        if self._vad_end_takes_flag:
            self._schedule_coro(lambda: self._on_vad_speech_end(sid, speech_detected))
        else:
            self._schedule_coro(lambda: self._on_vad_speech_end(sid))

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

    def _authorized_since(self, _user_id: int) -> float | None:
        """Only a recording leaves the process; `write` checks whose it is."""
        started = self._recording_started_at
        return None if started == float("inf") else started

    def write(self, user: discord.User, data: voice_recv.VoiceData):
        """
        Receives 20ms PCM frames on Discord's audio receive thread.

        Must stay fast, non-blocking, and thread-safe.
        """
        if self._closed or (packet := getattr(data, "packet", None)) is None:
            return
        arrival = self.arrivals.take(packet)
        if (
            arrival is None
            or arrival.reader_epoch != self.reader_epoch
            or not user
            or arrival.user_id != user.id
        ):
            return
        snap = self._bot_state.snapshot
        if snap.state == BotStateEnum.STANDBY:
            if arrival.arrival_at >= self._wake_since:
                self._process_standby_audio(user, data)
            return
        if snap.state != BotStateEnum.RECORDING:
            return

        sid = snap.session_id
        with self._buffer_lock:
            if (
                self._closed
                or not isinstance(snap.authority_user_id, int)
                or snap.authority_user_id != user.id
                or sid != self._buffer_session_id
                or arrival.arrival_at < self._recording_started_at
                or sid <= self._closed_through
                or sid == self._vad_triggered_session
            ):
                return
            self._authority_buffer.extend(data.pcm)

        if snap.recording_method == RecordingMethod.WakeWord:
            with self._vad_lock:
                if (
                    self._is_vad_enabled
                    and sid == self._vad_session_id
                    and sid > self._closed_through
                    and sid != self._vad_triggered_session
                ):
                    self._has_received_audio_for_vad = True
                    self._process_vad_locked(data.pcm)

    def _process_standby_audio(self, user: discord.User, data: voice_recv.VoiceData):
        """Runs per-user wake word detection while the bot is in STANDBY."""
        with self._user_data_lock:
            if user.id not in self._detectors:
                return
            token = self._detector_tokens[user.id]
            if token is not None and not self._bot_state.is_consent_token_valid(
                user.id, token
            ):
                return
            self._user_audio_buffers[user.id].extend(data.pcm)
            buffer = self._user_audio_buffers[user.id]
            logger.debug("User %s buffer size: %d", user.id, len(buffer))

            # 7680 bytes (40 ms) of 48kHz stereo -> 640 samples @ 16kHz mono;
            # two steps fill one 1280-sample wake word window.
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
                try:
                    prediction = model.predict(ww_chunk_np)
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Wake word prediction failed for user %s",
                        user.id,
                        exc=exc,
                        level=logging.ERROR,
                    )
                    return
                logger.debug(
                    "Wake word prediction for user %s: %s", user.id, prediction
                )

                model_name = Config.WAKE_WORD_MODEL_PATH.stem

                if (
                    model_name in prediction
                    and prediction[model_name] > Config.WAKE_WORD_THRESHOLD
                ):
                    logger.info("Wake word detected for user %s", user.id)
                    self._schedule_coro(
                        lambda user=user, token=token: self._on_wake_word_detected(
                            user, token
                        )
                    )
                    try:
                        reset_wake_word_model(model)
                    except Exception as exc:
                        log_unexpected(
                            logger,
                            "Wake word reset failed for user %s",
                            user.id,
                            exc=exc,
                            level=logging.ERROR,
                        )
                    self._user_audio_buffers[user.id].clear()
                    self._ww_resampled_buffers[user.id].clear()
                    self._audio_processor.reset_state(f"wake_word_user_{user.id}")
                    return
