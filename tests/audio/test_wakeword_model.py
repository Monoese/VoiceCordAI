"""The real openWakeWord model: offline loading, streaming steps and full resets."""

import numpy as np
import pytest
from openwakeword.model import Model

from src.audio import wakeword_model
from src.config.config import Config


def _load_real_model():
    kwargs = wakeword_model.build_wake_word_model_kwargs(
        str(Config.WAKE_WORD_MODEL_PATH)
    )
    assert kwargs["vad_threshold"] == Config.WAKE_WORD_VAD_THRESHOLD
    model = Model(**kwargs)
    wakeword_model.snapshot_wake_word_model(model)
    return model


class _CountingSession:
    def __init__(self, session):
        self._session = session
        self.calls = 0

    def run(self, *args, **kwargs):
        self.calls += 1
        return self._session.run(*args, **kwargs)


def test_one_scan_window_advances_the_model_one_feature_step():
    model = _load_real_model()
    embeddings = _CountingSession(model.preprocessor.embedding_model)
    model.preprocessor.embedding_model = embeddings
    rng = np.random.default_rng(7)
    samples = Config.WAKE_WORD_CHUNK_SIZE // 2
    assert samples == 1280  # 80 ms at 16 kHz.
    for step in range(1, 4):
        scores = model.predict(rng.integers(-3000, 3000, samples, dtype=np.int16))
        assert Config.WAKE_WORD_MODEL_PATH.stem in scores
        assert model.preprocessor.accumulated_samples == 0
        assert embeddings.calls == step  # Exactly one new feature per call.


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
