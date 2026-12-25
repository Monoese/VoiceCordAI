"""Tests for sample-rate and channel conversion."""

import struct

import numpy as np
import pytest
from scipy import signal

from src.audio.processing import (
    DISCORD_FORMAT,
    OPENAI_FORMAT,
    WAKE_WORD_FORMAT,
    AudioFormat,
    RealtimeAudioProcessor,
    resample_ratio,
)
from src.exceptions import AudioProcessingError


def test_stereo_downmix_averages_without_clipping():
    stereo = struct.pack("6h", 20000, 20000, -20000, -20000, 10000, 0)
    mono = RealtimeAudioProcessor().convert_sync(
        stereo, DISCORD_FORMAT, AudioFormat(48000, 1)
    )
    assert struct.unpack("3h", mono) == (20000, -20000, 5000)


def test_a_cleared_stream_starts_like_a_new_one():
    tone, processor = _stereo_tone(440, 0.04), RealtimeAudioProcessor()

    def convert(key):
        return processor.convert_sync(tone, DISCORD_FORMAT, WAKE_WORD_FORMAT, key)

    new = {key: convert(key) for key in ("a", "b")}
    processor.reset_state("a")
    assert convert("a") == new["a"]
    assert convert("b") != new["b"]  # It continued.
    processor.clear_all_states()
    assert convert("b") == new["b"]


def test_a_broken_frame_is_refused():
    with pytest.raises(AudioProcessingError):
        RealtimeAudioProcessor().convert_sync(
            b"invalid_audio_data", DISCORD_FORMAT, WAKE_WORD_FORMAT
        )


def test_same_format_passes_through():
    pcm = _stereo_tone(440, 0.02)
    processor = RealtimeAudioProcessor()
    assert processor.convert_sync(pcm, DISCORD_FORMAT, DISCORD_FORMAT) == pcm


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


def test_12khz_tone_is_attenuated_not_aliased_to_4khz():
    out = _steady_state(_realtime_chunked(_stereo_tone(12000), WAKE_WORD_FORMAT), 16000)
    # Naive decimation would fold 12 kHz onto a 4 kHz tone of peak 20,000.
    rms = np.sqrt(np.mean(out**2))
    attenuation_db = 20 * np.log10((PEAK / np.sqrt(2)) / max(rms, 1e-9))
    assert attenuation_db >= 40, attenuation_db
    assert np.abs(out).max() < PEAK / 100
    spectrum = np.abs(np.fft.rfft(out)) / (len(out) / 2)
    bin_4k = round(4000 * len(out) / 16000)
    assert spectrum[bin_4k - 2 : bin_4k + 3].max() < PEAK / 100


def test_1khz_passband_amplitude_preserved():
    out = _steady_state(_realtime_chunked(_stereo_tone(1000), WAKE_WORD_FORMAT), 16000)
    assert len(out) > 0
    peak = np.abs(out).max()
    rms = np.sqrt(np.mean(out**2))
    assert abs(peak - PEAK) <= 0.05 * PEAK
    assert abs(rms - PEAK / np.sqrt(2)) <= 0.05 * PEAK / np.sqrt(2)


def test_48k_to_24k_removes_content_above_12khz():
    out = _steady_state(_realtime_chunked(_stereo_tone(18000), OPENAI_FORMAT), 24000)
    rms = np.sqrt(np.mean(out**2))
    assert 20 * np.log10((PEAK / np.sqrt(2)) / max(rms, 1e-9)) >= 40


def test_output_length_matches_rate_ratio():
    pcm = _stereo_tone(440, seconds=0.12)  # 5760 frames
    out = _realtime_chunked(pcm, WAKE_WORD_FORMAT)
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
    assert processor._resample_states["k"].ratio == (1, 2) != first.ratio


def test_downmix_clips_instead_of_wrapping():
    loud = np.full((4800, 2), 32767, dtype=np.int16).tobytes()
    out = np.frombuffer(_realtime_chunked(loud, WAKE_WORD_FORMAT), dtype="<i2")
    # Away from the filter's start-up transient, any overshoot above full
    # scale clips at 32767 rather than wrapping negative.
    steady = out[100:-100]
    assert steady.min() >= 32700 and steady.max() == 32767


def test_mono_to_stereo_duplicates_channels():
    mono = struct.pack("3h", 1, -2, 3)
    out = RealtimeAudioProcessor().convert_sync(
        mono, AudioFormat(48000, 1), AudioFormat(48000, 2)
    )
    assert struct.unpack("6h", out) == (1, 1, -2, -2, 3, 3)


def test_unsupported_formats_raise_audio_processing_error():
    processor = RealtimeAudioProcessor()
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


@pytest.mark.parametrize("rates", [(48000, 16000), (24000, 48000), (44100, 48000)])
def test_resampling_matches_the_reference_filter(rates):
    source, target = rates
    up, down = resample_ratio(source, target)
    rng = np.random.default_rng(5)
    mono = rng.integers(-9000, 9000, size=source // 10, dtype=np.int16)
    out = RealtimeAudioProcessor().convert_sync(
        mono.tobytes(), AudioFormat(source, 1), AudioFormat(target, 1)
    )
    stuffed = np.zeros(len(mono) * up)
    stuffed[::up] = mono
    rate = max(up, down)
    taps = up * signal.firwin(20 * rate + 1, 1 / rate, window=("kaiser", 5.0))
    expected = signal.lfilter(taps, 1.0, stuffed)[::down]
    np.testing.assert_allclose(np.frombuffer(out, "<i2"), expected, atol=0.51)
