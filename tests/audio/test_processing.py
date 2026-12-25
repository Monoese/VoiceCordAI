"""Tests for sample-rate and channel conversion."""

import struct
import tracemalloc

import numpy as np
import pytest

from src.audio.processing import (
    DISCORD_FORMAT,
    OPENAI_FORMAT,
    WAKE_WORD_FORMAT,
    AudioFormat,
    QualityAudioProcessor,
    RealtimeAudioProcessor,
)
from src.exceptions import AudioProcessingError


class TestRealtimeAudioProcessor:
    """Test RealtimeAudioProcessor with audioop backend."""

    @pytest.fixture
    def processor(self):
        """Create a RealtimeAudioProcessor for testing."""
        return RealtimeAudioProcessor()

    def test_stereo_downmix_averages_without_clipping(self, processor):
        stereo = struct.pack("6h", 20000, 20000, -20000, -20000, 10000, 0)
        mono = processor.convert_sync(stereo, DISCORD_FORMAT, AudioFormat(48000, 1))
        assert struct.unpack("3h", mono) == (20000, -20000, 5000)

    @pytest.fixture
    def sample_audio_stereo(self):
        """Create sample stereo PCM data for testing."""
        # Simple sine wave in stereo (16-bit, 48kHz)
        import math

        sample_rate = 48000
        duration = 0.1  # 100ms
        samples = int(sample_rate * duration)

        audio_data = bytearray()
        for i in range(samples):
            # Generate sine wave
            value = int(
                16384 * math.sin(2 * math.pi * 440 * i / sample_rate)
            )  # 440Hz tone
            # Add as 16-bit little-endian stereo (left and right channels same)
            audio_data.extend(value.to_bytes(2, "little", signed=True))  # Left
            audio_data.extend(value.to_bytes(2, "little", signed=True))  # Right

        return bytes(audio_data)

    @pytest.fixture
    def sample_audio_mono(self):
        """Create sample mono PCM data for testing."""
        import math

        sample_rate = 16000
        duration = 0.1  # 100ms
        samples = int(sample_rate * duration)

        audio_data = bytearray()
        for i in range(samples):
            value = int(16384 * math.sin(2 * math.pi * 440 * i / sample_rate))
            audio_data.extend(value.to_bytes(2, "little", signed=True))

        return bytes(audio_data)

    def test_processor_initialization(self, processor):
        """Test processor initializes with empty state."""
        assert len(processor._resample_states) == 0

    def test_same_format_conversion(self, processor, sample_audio_mono):
        """Test conversion when source and target formats are identical."""
        format_obj = AudioFormat(16000, 1, 2)

        result = processor.convert_sync(sample_audio_mono, format_obj, format_obj)

        # Should return original data unchanged
        assert result == sample_audio_mono

    def test_empty_data_handling(self, processor):
        """Test handling of empty audio data."""
        source_format = DISCORD_FORMAT
        target_format = WAKE_WORD_FORMAT

        result = processor.convert_sync(b"", source_format, target_format)
        assert result == b""

    def test_stateful_processing(self, processor, sample_audio_stereo):
        """Test that stateful processing maintains state between chunks."""
        state_key = "test_state"

        # Process first chunk
        result1 = processor.convert_sync(
            sample_audio_stereo[:1000],
            DISCORD_FORMAT,
            WAKE_WORD_FORMAT,
            state_key=state_key,
        )

        # Check that state was created
        assert state_key in processor._resample_states
        first_state = processor._resample_states[state_key]

        # Process second chunk
        result2 = processor.convert_sync(
            sample_audio_stereo[1000:2000],
            DISCORD_FORMAT,
            WAKE_WORD_FORMAT,
            state_key=state_key,
        )

        # State should have been updated
        second_state = processor._resample_states[state_key]
        assert second_state != first_state  # State should change

        assert len(result1) > 0
        assert len(result2) > 0

    def test_state_management(self, processor):
        """Test state reset and clearing functionality."""
        # Create some state
        processor._resample_states["test1"] = "dummy_state"
        processor._resample_states["test2"] = "dummy_state"

        # Reset specific state
        processor.reset_state("test1")
        assert "test1" not in processor._resample_states
        assert "test2" in processor._resample_states

        # Clear all states
        processor.clear_all_states()
        assert len(processor._resample_states) == 0

    def test_invalid_audio_data_handling(self, processor):
        """Test handling of invalid audio data."""
        with pytest.raises(AudioProcessingError):
            processor.convert_sync(
                b"invalid_audio_data", DISCORD_FORMAT, WAKE_WORD_FORMAT
            )


def test_same_format_and_empty_input_pass_through():
    pcm = _stereo_tone(440, 0.02)
    quality = QualityAudioProcessor()
    assert quality.convert_sync(pcm, DISCORD_FORMAT, DISCORD_FORMAT) == pcm
    assert quality.convert_sync(b"", DISCORD_FORMAT, WAKE_WORD_FORMAT) == b""


# --- Band-limited resampling (Tier 1 signal tests) ---------------------------


PEAK = 20000


def _stereo_tone(freq_hz, seconds=1.0, rate=48000, peak=PEAK):
    t = np.arange(int(rate * seconds)) / rate
    mono = np.rint(peak * np.sin(2 * np.pi * freq_hz * t))
    return np.repeat(mono[:, None], 2, axis=1).astype("<i2").tobytes()


def _steady_state(pcm, rate, edge_ms=50):
    """Drop filter start-up/tail so only the steady-state response is measured."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    edge = rate * edge_ms // 1000
    return samples[edge:-edge]


def _realtime_chunked(pcm, target, chunk_bytes=7680, state_key="signal"):
    processor = RealtimeAudioProcessor()
    return b"".join(
        processor.convert_sync(
            pcm[i : i + chunk_bytes], DISCORD_FORMAT, target, state_key=state_key
        )
        for i in range(0, len(pcm), chunk_bytes)
    )


def _quality(pcm, target):
    return QualityAudioProcessor().convert_sync(pcm, DISCORD_FORMAT, target)


CONVERTERS = {"quality": _quality, "realtime": _realtime_chunked}


@pytest.mark.parametrize("path", CONVERTERS)
def test_12khz_tone_is_attenuated_not_aliased_to_4khz(path):
    out = _steady_state(CONVERTERS[path](_stereo_tone(12000), WAKE_WORD_FORMAT), 16000)
    # Naive decimation would fold 12 kHz onto a 4 kHz tone of peak 20,000.
    rms = np.sqrt(np.mean(out**2))
    attenuation_db = 20 * np.log10((PEAK / np.sqrt(2)) / max(rms, 1e-9))
    assert attenuation_db >= 40, attenuation_db
    assert np.abs(out).max() < PEAK / 100
    spectrum = np.abs(np.fft.rfft(out)) / (len(out) / 2)
    bin_4k = round(4000 * len(out) / 16000)
    assert spectrum[bin_4k - 2 : bin_4k + 3].max() < PEAK / 100


@pytest.mark.parametrize("path", CONVERTERS)
def test_1khz_passband_amplitude_preserved(path):
    out = _steady_state(CONVERTERS[path](_stereo_tone(1000), WAKE_WORD_FORMAT), 16000)
    assert len(out) > 0
    peak = np.abs(out).max()
    rms = np.sqrt(np.mean(out**2))
    assert abs(peak - PEAK) <= 0.05 * PEAK
    assert abs(rms - PEAK / np.sqrt(2)) <= 0.05 * PEAK / np.sqrt(2)


@pytest.mark.parametrize("path", CONVERTERS)
def test_48k_to_24k_removes_content_above_12khz(path):
    out = _steady_state(CONVERTERS[path](_stereo_tone(18000), OPENAI_FORMAT), 24000)
    rms = np.sqrt(np.mean(out**2))
    assert 20 * np.log10((PEAK / np.sqrt(2)) / max(rms, 1e-9)) >= 40


@pytest.mark.parametrize("path", CONVERTERS)
def test_output_length_matches_rate_ratio(path):
    pcm = _stereo_tone(440, seconds=0.12)  # 5760 frames
    out = CONVERTERS[path](pcm, WAKE_WORD_FORMAT)
    assert len(out) == 5760 // 3 * 2


@pytest.mark.parametrize("chunk_frames", [1, 7, 480, 1919, 1920])
def test_realtime_chunked_output_matches_one_shot(chunk_frames):
    rng = np.random.default_rng(1234)
    pcm = rng.integers(-12000, 12000, size=(9600, 2), dtype=np.int16).tobytes()
    one_shot = RealtimeAudioProcessor().convert_sync(
        pcm, DISCORD_FORMAT, WAKE_WORD_FORMAT, state_key="whole"
    )
    chunked = _realtime_chunked(pcm, WAKE_WORD_FORMAT, chunk_bytes=chunk_frames * 4)
    a = np.frombuffer(one_shot, dtype="<i2").astype(int)
    b = np.frombuffer(chunked, dtype="<i2").astype(int)
    assert len(a) == len(b) == 3200
    assert np.abs(a - b).max() <= 1


def test_realtime_without_state_key_does_not_retain_state():
    processor = RealtimeAudioProcessor()
    processor.convert_sync(_stereo_tone(440, 0.04), DISCORD_FORMAT, WAKE_WORD_FORMAT)
    assert processor._resample_states == {}


def test_realtime_state_resets_when_format_changes():
    processor = RealtimeAudioProcessor()
    pcm = _stereo_tone(440, 0.04)
    processor.convert_sync(pcm, DISCORD_FORMAT, WAKE_WORD_FORMAT, state_key="k")
    first = processor._resample_states["k"]
    out = processor.convert_sync(pcm, DISCORD_FORMAT, OPENAI_FORMAT, state_key="k")
    assert len(out) == 960 * 2
    assert processor._resample_states["k"].down == 2 != first.down


@pytest.mark.parametrize("path", CONVERTERS)
def test_downmix_clips_instead_of_wrapping(path):
    loud = np.full((4800, 2), 32767, dtype=np.int16).tobytes()
    out = np.frombuffer(CONVERTERS[path](loud, WAKE_WORD_FORMAT), dtype="<i2")
    # Away from the filter's start-up transient, any overshoot above full
    # scale clips at 32767 rather than wrapping negative.
    steady = out[100:-100]
    assert steady.min() >= 32700 and steady.max() == 32767


def test_quality_mono_to_stereo_duplicates_channels():
    mono = struct.pack("3h", 1, -2, 3)
    out = QualityAudioProcessor().convert_sync(
        mono, AudioFormat(48000, 1), AudioFormat(48000, 2)
    )
    assert struct.unpack("6h", out) == (1, 1, -2, -2, 3, 3)


@pytest.mark.parametrize(
    "processor_cls", [RealtimeAudioProcessor, QualityAudioProcessor]
)
def test_unsupported_formats_raise_audio_processing_error(processor_cls):
    processor = processor_cls()
    with pytest.raises(AudioProcessingError):
        processor.convert_sync(
            b"\x00" * 6, AudioFormat(48000, 2, 3), AudioFormat(16000, 1, 3)
        )
    with pytest.raises(AudioProcessingError):
        processor.convert_sync(
            b"\x00" * 12, AudioFormat(48000, 3), AudioFormat(16000, 1)
        )
    with pytest.raises(AudioProcessingError):
        processor.convert_sync(
            b"\x00" * 4, AudioFormat(48000, 2, 2), AudioFormat(16000, 1, 4)
        )


def test_quality_conversion_chunked_float32_preserves_length_and_bounds_memory():
    """N1: Long QUALITY conversions use bounded-memory float32 chunked resampling."""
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
