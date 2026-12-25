"""Streaming PCM format conversion without aliasing."""

import logging
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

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


def _frames_to_pcm(frames: np.ndarray) -> bytes:
    """Round and clip float frames back to interleaved s16le PCM."""
    return np.clip(np.rint(frames), -32768, 32767).astype("<i2").tobytes()


def _check_widths(source_format: AudioFormat, target_format: AudioFormat) -> None:
    if source_format.sample_width != target_format.sample_width:
        raise AudioProcessingError(
            f"Unsupported sample width conversion: {source_format.sample_width} -> "
            f"{target_format.sample_width} bytes."
        )


def resample_ratio(source_rate: int, target_rate: int) -> tuple[int, int]:
    """Reduced (up, down) factors for rational resampling."""
    if source_rate <= 0 or target_rate <= 0:
        raise AudioProcessingError(
            f"Invalid sample rates: {source_rate} -> {target_rate}"
        )
    divisor = math.gcd(source_rate, target_rate)
    return target_rate // divisor, source_rate // divisor


@lru_cache(maxsize=16)
def _filters(up: int, down: int) -> np.ndarray:
    """One FIR per position between two input samples: a windowed sinc, reversed.

    Cutoff sits at the narrower of the two Nyquist frequencies, so content above
    the target Nyquist is removed before decimation instead of aliasing.
    """
    max_rate = max(up, down)
    half_len = 10 * max_rate
    taps = np.sinc(np.arange(-half_len, half_len + 1) / max_rate)
    taps *= np.kaiser(len(taps), 5.0)
    taps *= up / taps.sum()
    padded = np.concatenate((taps, np.zeros(-len(taps) % up)))
    filters = padded.reshape(-1, up)[::-1].T.copy()
    filters.setflags(write=False)
    return filters


@dataclass(slots=True)
class _ResampleState:
    """What one stream carries from chunk to chunk."""

    ratio: tuple[int, int]
    tail: np.ndarray  # The last input samples the filter still needs.
    phase: int = 0  # Of the next output sample, in steps of 1/up input samples.


class RealtimeAudioProcessor:
    """
    Real-time audio processor for stateful, streaming conversion.

    Resamples with a causal FIR whose filter memory and decimation phase are
    kept per `state_key`. Chunked output therefore matches one-shot output sample for
    sample, and frequencies above the target Nyquist are attenuated before
    decimation (no aliasing of e.g. a 12 kHz tone into 4 kHz at 16 kHz).
    The filter adds (taps - 1) / 2 input-rate samples of latency (0.625 ms for
    48 kHz -> 16 kHz).

    Best for: Wake word detection, VAD processing, real-time streaming
    """

    def __init__(self):
        """Initialize the real-time processor with empty state tracking."""
        self._resample_states: dict[str, _ResampleState] = {}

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
            frames = _pcm_to_frames(audio_data, source_format)
            # Filter the fewer channels: down-mix before, duplicate after.
            if source_format.channels > target_format.channels:
                frames = _mix_channels(frames, source_format, target_format)
            if source_format.sample_rate != target_format.sample_rate:
                frames = self._resample_stream(
                    frames,
                    source_format.sample_rate,
                    target_format.sample_rate,
                    state_key,
                )
            if source_format.channels < target_format.channels:
                frames = _mix_channels(frames, source_format, target_format)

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
        ratio = up, down = resample_ratio(source_rate, target_rate)
        filters = _filters(up, down)
        kept, channels = filters.shape[1] - 1, frames.shape[1]
        state = self._resample_states.get(state_key) if state_key else None
        if state is None or state.ratio != ratio or state.tail.shape[1] != channels:
            state = _ResampleState(ratio, np.zeros((kept, channels)))
            if state_key:
                self._resample_states[state_key] = state

        samples = np.concatenate((state.tail, frames))
        steps = len(frames) * up
        at, position = np.divmod(np.arange(state.phase, steps, down), up)
        spans = np.lib.stride_tricks.sliding_window_view(samples, kept + 1, axis=0)
        output = np.einsum("nct,nt->nc", spans[at], filters[position])
        state.tail = samples[len(samples) - kept :].copy()
        state.phase += len(at) * down - steps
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
