"""PCM format conversion without aliasing.

`RealtimeAudioProcessor` converts a stream chunk by chunk with a causal FIR.
`QualityAudioProcessor` converts one complete buffer.
"""

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from scipy import signal

from src.config.config import Config
from src.exceptions import AudioProcessingError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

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
    window: Any = ("kaiser", 5.0)  # The stubs only know window names.
    taps = np.asarray(signal.firwin(2 * half_len + 1, 1.0 / max_rate, window=window))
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


class RealtimeAudioProcessor:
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

    def convert_sync(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
        state_key: str | None = None,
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

            return _frames_to_pcm(frames)

        except AudioProcessingError:
            raise
        except Exception as e:
            log_unexpected(
                logger, "Real-time audio processing failed", exc=e, level=logging.ERROR
            )
            raise AudioProcessingError("Real-time audio processing failed") from e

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

    def clear_all_states(self) -> None:
        """Clear all resampling states."""
        self._resample_states.clear()


class QualityAudioProcessor:
    """
    High-quality, stateless processor for complete audio buffers.

    Uses zero-phase band-limited polyphase resampling
    (`scipy.signal.resample_poly`) and float channel averaging, so decimating
    48 kHz to 16 kHz or 24 kHz does not alias.

    Best for: audio cues
    """

    def convert_sync(
        self,
        audio_data: bytes,
        source_format: AudioFormat,
        target_format: AudioFormat,
    ) -> bytes:
        """Synchronously mix channels and resample a complete buffer."""
        if not audio_data:
            return b""

        try:
            if source_format == target_format:
                return audio_data

            _check_widths(source_format, target_format)
            if source_format.sample_width != 2:
                raise AudioProcessingError(
                    f"Unsupported sample width: {source_format.sample_width} bytes "
                    "(only 16-bit PCM is supported)."
                )
            result = _resample_poly_chunked(audio_data, source_format, target_format)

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
            log_unexpected(
                logger, "Quality audio conversion failed", exc=e, level=logging.ERROR
            )
            raise AudioProcessingError("Quality audio conversion failed") from e
