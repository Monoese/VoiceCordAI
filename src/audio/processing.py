"""
Legacy Turn-mode audio stack: MAINTENANCE-ONLY (bug fixes only). New audio work
belongs in ingress.py / owner_pump.py / wakeword.py / output.py.

Unified Audio Processing Framework

This module provides a comprehensive audio processing interface that consolidates
all audio format conversion logic throughout the VoiceCordAI codebase. It supports
both real-time stateful processing (a streaming polyphase FIR) for streaming use
cases and high-quality batch processing (scipy.signal.resample_poly) for one-shot
conversions. Both paths are band-limited, so decimation does not alias.

The framework automatically selects the optimal processing strategy based on
the use case, while also allowing manual strategy selection when needed.
"""

import asyncio
import base64
import math
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

from src.config.config import Config
from src.exceptions import AudioProcessingError
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class AudioFormat:
    """
    Immutable audio format specification.

    Defines the key parameters needed for audio processing:
    sample rate, channel count, and sample width.
    """

    sample_rate: int  # Samples per second (Hz)
    channels: int  # Number of audio channels (1=mono, 2=stereo)
    sample_width: int = 2  # Sample width in bytes (2 = 16-bit)

    def __str__(self) -> str:
        return f"{self.sample_rate}Hz, {self.channels}ch, {self.sample_width * 8}bit"

    @property
    def is_mono(self) -> bool:
        return self.channels == 1

    @property
    def is_stereo(self) -> bool:
        return self.channels == 2


# Standard audio format definitions used throughout the application
DISCORD_FORMAT = AudioFormat(
    sample_rate=Config.DISCORD_AUDIO_FRAME_RATE,
    channels=Config.DISCORD_AUDIO_CHANNELS,
    sample_width=Config.SAMPLE_WIDTH,
)

WAKE_WORD_FORMAT = AudioFormat(
    sample_rate=Config.WAKE_WORD_SAMPLE_RATE,
    channels=1,
    sample_width=Config.SAMPLE_WIDTH,
)

VAD_FORMAT = AudioFormat(
    sample_rate=Config.VAD_SAMPLE_RATE, channels=1, sample_width=Config.SAMPLE_WIDTH
)

OPENAI_FORMAT = AudioFormat(
    sample_rate=24000,  # OpenAI Realtime API requirement
    channels=1,
    sample_width=Config.SAMPLE_WIDTH,
)

GEMINI_INPUT_FORMAT = AudioFormat(
    sample_rate=16000,  # Gemini input requirement
    channels=1,
    sample_width=Config.SAMPLE_WIDTH,
)

GEMINI_OUTPUT_FORMAT = AudioFormat(
    sample_rate=24000,  # Gemini output format
    channels=1,
    sample_width=Config.SAMPLE_WIDTH,
)


class ProcessingStrategy(Enum):
    """
    Audio processing strategy selection.

    REALTIME: Fast, stateful processing for streaming audio (causal FIR)
    QUALITY: High-quality, stateless processing for batch operations (zero-phase)
    AUTO: Automatically select optimal strategy based on context
    """

    REALTIME = "realtime"
    QUALITY = "quality"
    AUTO = "auto"


class BaseAudioProcessor(ABC):
    """
    Abstract base class for audio processing implementations.

    Defines the interface that all audio processors must implement,
    supporting both synchronous and asynchronous operations.
    """

    @abstractmethod
    async def convert_async(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        **kwargs,
    ) -> bytes:
        """
        Asynchronously convert audio from source format to target format.

        Args:
            audio_data: Raw PCM audio data to convert
            source_format: Current audio format
            target_format: Desired audio format
            **kwargs: Implementation-specific parameters

        Returns:
            bytes: Converted PCM audio data

        Raises:
            AudioProcessingError: If conversion fails
        """
        pass

    @abstractmethod
    def convert_sync(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        **kwargs,
    ) -> bytes:
        """
        Synchronously convert audio from source format to target format.

        Same as convert_async but for synchronous contexts.
        """
        pass

    @abstractmethod
    def reset_state(self, state_key: str) -> None:
        """
        Reset any internal state for the given context.

        Args:
            state_key: Identifier for the processing context to reset
        """
        pass


def _pcm_to_frames(audio_data: bytes, audio_format: AudioFormat) -> np.ndarray:
    """Decode interleaved s16le PCM into a float32 (frames, channels) array."""
    if audio_format.sample_width != 2:
        raise AudioProcessingError(
            f"Unsupported sample width: {audio_format.sample_width} bytes "
            "(only 16-bit PCM is supported)."
        )
    frame_bytes = audio_format.channels * audio_format.sample_width
    if len(audio_data) % frame_bytes:
        raise AudioProcessingError(
            f"PCM length {len(audio_data)} is not a whole number of "
            f"{frame_bytes}-byte frames for {audio_format}."
        )
    samples = np.frombuffer(audio_data, dtype="<i2")
    return samples.reshape(-1, audio_format.channels).astype(np.float32)


def _mix_channels(
    frames: np.ndarray, source_format: AudioFormat, target_format: AudioFormat
) -> np.ndarray:
    """Average stereo to mono (0.5 L + 0.5 R) or duplicate mono to stereo."""
    source, target = source_format.channels, target_format.channels
    if source == target:
        return frames
    if source == 2 and target == 1:
        return np.float32(0.5) * frames[:, :1] + np.float32(0.5) * frames[:, 1:2]
    if source == 1 and target == 2:
        return np.repeat(frames, 2, axis=1)
    raise AudioProcessingError(f"Unsupported channel conversion: {source} -> {target}")


def _resample_poly_chunked(
    audio_data: bytes,
    source_format: AudioFormat,
    target_format: AudioFormat,
) -> bytes:
    """Bounded-memory overlap-save polyphase resampling in float32.

    For short recordings (<= 10 s), processes in one float32 pass. For longer
    recordings (up to 600 s), processes in 10 s blocks with filter overlap so
    peak memory stays ~15 MiB instead of scaling linearly to hundreds of MiB.
    """
    frame_bytes = source_format.channels * source_format.sample_width
    if len(audio_data) % frame_bytes:
        raise AudioProcessingError(
            f"PCM length {len(audio_data)} is not a whole number of "
            f"{frame_bytes}-byte frames for {source_format}."
        )
    total_frames = len(audio_data) // frame_bytes
    if source_format.sample_rate == target_format.sample_rate:
        frames = _mix_channels(
            _pcm_to_frames(audio_data, source_format), source_format, target_format
        )
        return _frames_to_pcm(frames)

    up, down = _resample_ratio(source_format.sample_rate, target_format.sample_rate)
    # Chunk size is a multiple of `down` so output sample boundaries are exact.
    chunk_frames = max(down, (10 * source_format.sample_rate // down) * down)
    if total_frames <= chunk_frames:
        frames = _mix_channels(
            _pcm_to_frames(audio_data, source_format), source_format, target_format
        )
        resampled = signal.resample_poly(frames, up, down, axis=0)
        return _frames_to_pcm(resampled)

    # Half-length of scipy's default Kaiser FIR filter is 10 * max(up, down) in
    # upsampled coordinates; padding >= 32 * down input frames eliminates edge
    # transients completely.
    pad_in = max(down, (max(256, 32 * max(up, down)) // down) * down)
    samples_view = np.frombuffer(audio_data, dtype="<i2").reshape(
        total_frames, source_format.channels
    )
    out_parts: list[bytes] = []
    pos = 0
    while pos < total_frames:
        end = min(pos + chunk_frames, total_frames)
        win_start = max(0, pos - pad_in)
        win_end = min(total_frames, end + pad_in)
        window = samples_view[win_start:win_end].astype(np.float32)
        window = _mix_channels(window, source_format, target_format)
        resampled = signal.resample_poly(window, up, down, axis=0)

        trim_left = ((pos - win_start) * up) // down
        expected_out = (
            ((end - pos) * up + down - 1) // down
            if end == total_frames
            else ((end - pos) * up) // down
        )
        out_parts.append(
            _frames_to_pcm(resampled[trim_left : trim_left + expected_out])
        )
        pos = end
    return b"".join(out_parts)


def _frames_to_pcm(frames: np.ndarray) -> bytes:
    """Round and clip float frames back to interleaved s16le PCM."""
    return np.clip(np.rint(frames), -32768, 32767).astype("<i2").tobytes()


def _check_widths(source_format: AudioFormat, target_format: AudioFormat) -> None:
    if source_format.sample_width != target_format.sample_width:
        raise AudioProcessingError(
            f"Unsupported sample width conversion: {source_format.sample_width} -> "
            f"{target_format.sample_width} bytes."
        )


def _resample_ratio(source_rate: int, target_rate: int) -> tuple[int, int]:
    """Reduced (up, down) factors for rational resampling."""
    if source_rate <= 0 or target_rate <= 0:
        raise AudioProcessingError(
            f"Invalid sample rates: {source_rate} -> {target_rate}"
        )
    divisor = math.gcd(source_rate, target_rate)
    return target_rate // divisor, source_rate // divisor


@lru_cache(maxsize=16)
def _polyphase_taps(up: int, down: int) -> np.ndarray:
    """Low-pass FIR matching scipy.signal.resample_poly's default design.

    Cutoff sits at the narrower of the two Nyquist frequencies, so content above
    the target Nyquist is removed before decimation instead of aliasing.
    """
    max_rate = max(up, down)
    half_len = 10 * max_rate
    taps = signal.firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0))
    taps *= up  # Compensate for the energy lost to zero-stuffing.
    taps.setflags(write=False)
    return taps


class _StreamingResampleState:
    """Filter memory carried between chunks of one stream.

    A fresh instance is stored after every chunk, so callers can tell state
    advanced by identity.
    """

    __slots__ = ("up", "down", "channels", "zi", "phase")

    def __init__(
        self, up: int, down: int, channels: int, zi: np.ndarray, phase: int
    ) -> None:
        self.up = up
        self.down = down
        self.channels = channels
        self.zi = zi
        self.phase = phase

    def matches(self, up: int, down: int, channels: int) -> bool:
        return (self.up, self.down, self.channels) == (up, down, channels)


class RealtimeAudioProcessor(BaseAudioProcessor):
    """
    Real-time audio processor for stateful, streaming conversion.

    Down-mixes to the target channel count, then resamples with a causal
    polyphase FIR whose filter memory and decimation phase are kept per
    `state_key`. Chunked output therefore matches one-shot output sample for
    sample, and frequencies above the target Nyquist are attenuated before
    decimation (no aliasing of e.g. a 12 kHz tone into 4 kHz at 16 kHz).
    The filter adds (taps - 1) / 2 input-rate samples of latency (0.625 ms for
    48 kHz -> 16 kHz).

    Best for: Wake word detection, VAD processing, real-time streaming
    """

    def __init__(self):
        """Initialize the real-time processor with empty state tracking."""
        self._resample_states: dict[str, Any | None] = {}
        self._stats = {"chunks_processed": 0, "total_bytes": 0}

    async def convert_async(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        state_key: str | None = None,
        **kwargs,
    ) -> bytes:
        """
        Asynchronously convert audio with state preservation.

        Args:
            audio_data: Raw PCM audio data from source format
            source_format: Current audio format specification
            target_format: Desired audio format specification
            state_key: Unique key for maintaining conversion state across chunks

        Returns:
            bytes: Converted PCM audio data in target format
        """
        # For real-time processing, run in executor to avoid blocking
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self.convert_sync, audio_data, source_format, target_format, state_key
        )

    def convert_sync(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        state_key: str | None = None,
        **kwargs,
    ) -> bytes:
        """
        Synchronously convert audio with state preservation.

        1. Channel mixing (stereo -> mono averages L and R in float, then clips)
        2. Band-limited sample rate conversion
        3. State preservation for seamless chunk-to-chunk transitions
        """
        if not audio_data:
            return b""

        try:
            if source_format == target_format:
                logger.debug("No conversion needed: %s", source_format)
                return audio_data

            _check_widths(source_format, target_format)
            frames = _mix_channels(
                _pcm_to_frames(audio_data, source_format), source_format, target_format
            )

            if source_format.sample_rate != target_format.sample_rate:
                frames = self._resample_stream(
                    frames,
                    source_format.sample_rate,
                    target_format.sample_rate,
                    state_key,
                )
                logger.debug(
                    "Resampled %dHz -> %dHz: %d -> %d frames [state_key: %s]",
                    source_format.sample_rate,
                    target_format.sample_rate,
                    len(audio_data) // (source_format.channels * 2),
                    len(frames),
                    state_key,
                )

            self._stats["chunks_processed"] += 1
            self._stats["total_bytes"] += len(audio_data)
            return _frames_to_pcm(frames)

        except AudioProcessingError:
            raise
        except Exception as e:
            logger.error("Unexpected error in real-time audio processing: %s", e)
            raise AudioProcessingError(f"Real-time audio processing error: {e}") from e

    def _resample_stream(
        self,
        frames: np.ndarray,
        source_rate: int,
        target_rate: int,
        state_key: str | None,
    ) -> np.ndarray:
        up, down = _resample_ratio(source_rate, target_rate)
        taps = _polyphase_taps(up, down)
        channels = frames.shape[1]

        state = self._resample_states.get(state_key) if state_key else None
        if not isinstance(state, _StreamingResampleState) or not state.matches(
            up, down, channels
        ):
            state = _StreamingResampleState(
                up, down, channels, np.zeros((len(taps) - 1, channels)), 0
            )

        if up > 1:
            upsampled = np.zeros((len(frames) * up, channels))
            upsampled[::up] = frames
        else:
            upsampled = frames
        filtered, zi = signal.lfilter(taps, 1.0, upsampled, axis=0, zi=state.zi)
        output = filtered[state.phase :: down]
        phase = (state.phase - len(upsampled)) % down

        if state_key:
            self._resample_states[state_key] = _StreamingResampleState(
                up, down, channels, zi, phase
            )
        return output

    def reset_state(self, state_key: str) -> None:
        """
        Reset resampling state for a specific context.

        Args:
            state_key: The state key to reset
        """
        if state_key in self._resample_states:
            del self._resample_states[state_key]
            logger.debug("Reset real-time processing state for: %s", state_key)

    def clear_all_states(self) -> None:
        """Clear all resampling states."""
        state_count = len(self._resample_states)
        self._resample_states.clear()
        logger.debug(
            "Cleared all real-time processing states (%s contexts)", state_count
        )


class QualityAudioProcessor(BaseAudioProcessor):
    """
    High-quality, stateless processor for complete audio buffers.

    Uses zero-phase band-limited polyphase resampling
    (`scipy.signal.resample_poly`) and float channel averaging, so decimating
    48 kHz to 16 kHz or 24 kHz does not alias.

    Best for: AI service preparation, audio cue loading, post-processing
    """

    def __init__(self):
        """Initialize the quality processor."""
        self._stats = {"conversions_processed": 0, "total_bytes": 0}

    async def convert_async(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        **kwargs,
    ) -> bytes:
        """
        Asynchronously convert audio in an executor.

        Args:
            audio_data: Raw PCM audio data from source format
            source_format: Current audio format specification
            target_format: Desired audio format specification

        Returns:
            bytes: High-quality converted PCM audio data
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self.convert_sync, audio_data, source_format, target_format
        )

    def convert_sync(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        **kwargs,
    ) -> bytes:
        """Synchronously mix channels and resample a complete buffer."""
        if not audio_data:
            return b""

        try:
            if source_format == target_format:
                logger.debug("No conversion needed: %s", source_format)
                return audio_data

            _check_widths(source_format, target_format)
            if source_format.sample_width != 2:
                raise AudioProcessingError(
                    f"Unsupported sample width: {source_format.sample_width} bytes "
                    "(only 16-bit PCM is supported)."
                )
            result = _resample_poly_chunked(audio_data, source_format, target_format)

            self._stats["conversions_processed"] += 1
            self._stats["total_bytes"] += len(audio_data)
            logger.debug(
                "Quality audio conversion: %s -> %s bytes (%s -> %s)",
                len(audio_data),
                len(result),
                source_format,
                target_format,
            )
            return result

        except AudioProcessingError:
            raise
        except Exception as e:
            logger.error("Quality audio conversion failed: %s", e)
            raise AudioProcessingError(f"Quality audio conversion failed: {e}") from e

    def reset_state(self, state_key: str) -> None:
        """
        Quality processor is stateless, so this is a no-op.

        Args:
            state_key: Ignored for stateless processor
        """
        pass  # Stateless processor - nothing to reset


class UnifiedAudioProcessor:
    """
    Unified facade for all audio processing operations.

    This class provides a single interface for audio processing that automatically
    selects the optimal processing strategy based on the context. It also allows
    manual strategy selection when specific behavior is required.

    Strategy Selection Logic:
    - REALTIME: For streaming with state_key provided
    - QUALITY: For batch processing of large buffers
    - AUTO: Automatically choose based on context and data size
    """

    def __init__(self):
        """Initialize the unified processor with both processing backends."""
        self._realtime_processor = RealtimeAudioProcessor()
        self._quality_processor = QualityAudioProcessor()
        self._stats = {"auto_selections": {"realtime": 0, "quality": 0}}

    async def convert(
        self,
        source_format: AudioFormat,
        target_format: AudioFormat,
        audio_data: bytes,
        strategy: ProcessingStrategy = ProcessingStrategy.AUTO,
        state_key: str | None = None,
        **kwargs,
    ) -> bytes:
        """
        Convert audio using the unified processing interface.

        Args:
            source_format: Current audio format
            target_format: Desired audio format
            audio_data: Raw PCM audio data to convert
            strategy: Processing strategy (AUTO, REALTIME, or QUALITY)
            state_key: Optional state key for stateful processing

        Returns:
            bytes: Converted PCM audio data
        """
        if not audio_data:
            return b""

        # Select processing strategy
        selected_strategy = self._select_strategy(strategy, audio_data, state_key)

        # Route to appropriate processor
        if selected_strategy == ProcessingStrategy.REALTIME:
            return await self._realtime_processor.convert_async(
                audio_data, source_format, target_format, state_key=state_key, **kwargs
            )
        else:  # QUALITY
            return await self._quality_processor.convert_async(
                audio_data, source_format, target_format, **kwargs
            )

    def convert_sync(
        self,
        source_format: AudioFormat,
        target_format: AudioFormat,
        audio_data: bytes,
        strategy: ProcessingStrategy = ProcessingStrategy.AUTO,
        state_key: str | None = None,
        **kwargs,
    ) -> bytes:
        """
        Synchronously convert audio using the unified processing interface.

        This method is specifically designed for use in synchronous contexts like
        Discord's audio thread where async/await is not available. It provides
        the same strategy selection and routing as the async method.

        Args:
            source_format: Current audio format
            target_format: Desired audio format
            audio_data: Raw PCM audio data to convert
            strategy: Processing strategy (AUTO, REALTIME, or QUALITY)
            state_key: Optional state key for stateful processing

        Returns:
            bytes: Converted PCM audio data
        """
        if not audio_data:
            return b""

        # Select processing strategy
        selected_strategy = self._select_strategy(strategy, audio_data, state_key)

        # Route to appropriate processor using synchronous methods
        if selected_strategy == ProcessingStrategy.REALTIME:
            return self._realtime_processor.convert_sync(
                audio_data, source_format, target_format, state_key=state_key, **kwargs
            )
        else:  # QUALITY
            return self._quality_processor.convert_sync(
                audio_data, source_format, target_format, **kwargs
            )

    def _select_strategy(
        self,
        requested_strategy: ProcessingStrategy,
        audio_data: bytes,
        state_key: str | None,
    ) -> ProcessingStrategy:
        """
        Select the optimal processing strategy based on context.

        Args:
            requested_strategy: User-requested strategy
            audio_data: Audio data being processed (for size analysis)
            state_key: State key presence indicates streaming context

        Returns:
            ProcessingStrategy: Selected strategy (REALTIME or QUALITY)
        """
        if requested_strategy in (
            ProcessingStrategy.REALTIME,
            ProcessingStrategy.QUALITY,
        ):
            return requested_strategy

        # AUTO selection logic
        data_size = len(audio_data)

        # Use REALTIME if:
        # 1. State key provided (indicates streaming context)
        # 2. Small chunk size (likely streaming)
        if state_key is not None or data_size < 100_000:  # 100KB threshold
            self._stats["auto_selections"]["realtime"] += 1
            return ProcessingStrategy.REALTIME

        # Use QUALITY for large buffers (likely batch processing)
        self._stats["auto_selections"]["quality"] += 1
        return ProcessingStrategy.QUALITY

    def reset_state(self, state_key: str) -> None:
        """Reset state in the real-time processor."""
        self._realtime_processor.reset_state(state_key)

    def clear_all_states(self) -> None:
        """Clear all states in the real-time processor."""
        self._realtime_processor.clear_all_states()


# Utility functions for common operations
def _read_wav(path: Path) -> tuple[bytes, AudioFormat]:
    """Read PCM WAV with the stdlib; closes the file before returning."""
    with wave.open(str(path), "rb") as wav_file:
        audio_format = AudioFormat(
            sample_rate=wav_file.getframerate(),
            channels=wav_file.getnchannels(),
            sample_width=wav_file.getsampwidth(),
        )
        pcm_data = wav_file.readframes(wav_file.getnframes())
    return pcm_data, audio_format


def _read_with_pydub(path: Path) -> tuple[bytes, AudioFormat]:
    """Decode compressed formats (MP3 etc.) through pydub/FFmpeg."""
    # Imported lazily: pydub warns at import time when FFmpeg is not on PATH.
    from pydub import AudioSegment

    with open(path, "rb") as audio_file:
        segment = AudioSegment.from_file(audio_file, format=path.suffix[1:] or None)
    audio_format = AudioFormat(
        sample_rate=segment.frame_rate,
        channels=segment.channels,
        sample_width=segment.sample_width,
    )
    return segment.raw_data, audio_format


def _load_audio_file_sync(file_path: Path | str) -> tuple[bytes, AudioFormat]:
    path = Path(file_path)
    if path.suffix.lower() == ".wav":
        try:
            return _read_wav(path)
        except wave.Error:
            # e.g. float or WAVE_FORMAT_EXTENSIBLE files the stdlib rejects.
            logger.debug("stdlib wave could not read %s; using pydub", path)
    return _read_with_pydub(path)


async def load_audio_file(file_path: Path | str) -> tuple[bytes, AudioFormat]:
    """
    Load an audio file and return raw PCM data with format information.

    WAV files are read with the stdlib `wave` module; other formats (MP3, ...)
    are decoded through pydub/FFmpeg. File handles are always closed.

    Args:
        file_path: Path to the audio file (supports MP3, WAV, etc.)

    Returns:
        Tuple[bytes, AudioFormat]: Raw PCM data and detected format

    Raises:
        AudioProcessingError: If file loading fails
    """
    try:
        pcm_data, format_info = await asyncio.to_thread(
            _load_audio_file_sync, file_path
        )
        logger.debug(
            "Loaded audio file %s: %s, %s bytes", file_path, format_info, len(pcm_data)
        )
        return pcm_data, format_info

    except Exception as e:
        logger.error("Failed to load audio file %s: %s", file_path, e)
        raise AudioProcessingError(f"Audio file loading failed: {e}") from e


def encode_pcm_to_base64(pcm_data: bytes | bytearray | memoryview) -> str:
    """
    Encode PCM audio data to base64 string for transmission.

    This is commonly used for WebSocket transmission to AI services
    where binary data needs to be represented as text.

    Args:
        pcm_data: Raw PCM audio data to encode

    Returns:
        str: Base64-encoded string representation
    """
    return base64.b64encode(pcm_data).decode("utf-8")


def decode_base64_to_pcm(base64_data: str) -> bytes:
    """
    Decode base64 string back to PCM audio data.

    Args:
        base64_data: Base64-encoded audio data

    Returns:
        bytes: Raw PCM audio data
    """
    return base64.b64decode(base64_data)


# Async Base64 utilities for AI services
async def encode_pcm_to_base64_async(pcm_data: bytes) -> str:
    """
    Asynchronously encode PCM audio data to base64 string.

    Args:
        pcm_data: Raw PCM audio data to encode

    Returns:
        str: Base64 encoded audio data
    """
    loop = asyncio.get_running_loop()
    b64_bytes = await loop.run_in_executor(None, base64.b64encode, pcm_data)
    return b64_bytes.decode("utf-8")


async def decode_base64_to_pcm_async(base64_data: str) -> bytes:
    """
    Asynchronously decode base64 string to PCM audio data.

    Args:
        base64_data: Base64 encoded audio data

    Returns:
        bytes: Raw PCM audio data
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, base64.b64decode, base64_data)
