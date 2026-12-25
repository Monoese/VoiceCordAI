"""Wake-word scoring with the real ONNX networks, checked against openWakeWord."""

import numpy as np
import pytest
from openwakeword.model import Model

from src.audio import wakeword_model
from src.audio.wakeword_model import WINDOW, WakeWordModel
from src.config.config import Config
from src.exceptions import ConfigurationError

NAME = Config.WAKE_WORD_MODEL_PATH.stem


def windows(count, seed=7, level=8000):
    rng = np.random.default_rng(seed)
    return [rng.integers(-level, level, WINDOW, dtype=np.int16) for _ in range(count)]


@pytest.fixture
def raw_scores(monkeypatch):
    """Noise never passes the voice check, which would hide every score."""
    monkeypatch.setattr(Config, "WAKE_WORD_VAD_THRESHOLD", 0.0)


def fresh():
    return WakeWordModel(Config.WAKE_WORD_MODEL_PATH)


@pytest.mark.parametrize("level", [30, 8000])
def test_scores_equal_the_reference_implementation(raw_scores, level):
    reference = Model(
        wakeword_model_paths=[str(Config.WAKE_WORD_MODEL_PATH)], vad_threshold=0.5
    )
    reference.vad_threshold = 1e-9  # Still computed, but never decides.
    model = fresh()
    seen = []
    for samples in windows(24, level=level):
        seen.append(model.score(samples))
        assert seen[-1] == pytest.approx(reference.predict(samples)[NAME], abs=1e-6)
        voice = reference.vad.prediction_buffer[-1]
        assert model._voice[-1] == pytest.approx(voice, abs=1e-6)
    assert seen[:5] == [0.0] * 5  # Not trusted yet.
    assert all(seen[5:])


def test_silence_before_the_first_word_counts_as_no_voice(monkeypatch):
    samples = windows(12)
    monkeypatch.setattr(Config, "WAKE_WORD_VAD_THRESHOLD", 0.0)
    model = fresh()
    assert any(model.score(s) for s in samples)
    monkeypatch.setattr(Config, "WAKE_WORD_VAD_THRESHOLD", 1.0)
    model.reset()
    assert not any(model.score(s) for s in samples)


def test_the_voice_check_looks_at_the_time_before_the_score_peaks(
    raw_scores, monkeypatch
):
    model = fresh()
    for samples in windows(10):
        model.score(samples)
    monkeypatch.setattr(Config, "WAKE_WORD_VAD_THRESHOLD", 0.5)
    for at, heard in ((0, False), (1, True), (3, True), (4, False)):
        voice = [0.0] * 7  # The last seven windows. Scoring one more drops the first.
        voice[at] = 0.9
        model._voice.extend(voice)
        assert bool(model.score(np.zeros(WINDOW, np.int16))) is heard


def test_a_reset_forgets_everything(raw_scores):
    used, new = fresh(), fresh()
    for samples in windows(9, seed=11):
        used.score(samples)
    used.reset()
    for samples in windows(9, seed=12):
        assert used.score(samples) == new.score(samples)


def test_speakers_share_the_networks_but_no_audio(raw_scores):
    alone = fresh()
    expected = [alone.score(samples) for samples in windows(9, seed=1)]
    first, second = fresh(), fresh()
    assert first._nets is second._nets  # Loading them again costs about 75 MB.
    mixed = []
    for mine, other in zip(windows(9, seed=1), windows(9, seed=2), strict=True):
        mixed.append(first.score(mine))
        second.score(other)
    assert mixed == expected


def test_only_whole_windows_of_16_bit_samples_are_scored():
    model = fresh()
    for samples in (np.zeros(WINDOW - 1, np.int16), np.zeros(WINDOW, np.float32)):
        with pytest.raises(ValueError):
            model.score(samples)


def test_a_model_for_several_words_is_refused():
    folder = wakeword_model.find_spec("openwakeword").submodule_search_locations[0]
    path = Config.BASE_DIR / folder / "resources/models/timer_v0.1.onnx"
    with pytest.raises(ConfigurationError, match="exactly one word"):
        WakeWordModel(path)
