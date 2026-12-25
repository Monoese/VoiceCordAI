"""Streaming wake-word scores from openWakeWord's ONNX networks.

Only the package's model files are used. Its own `Model` loads every network once
per speaker (about 75 MB each) and imports SciPy and scikit-learn for training.
The networks keep no state, so all speakers share them; each `WakeWordModel` holds
only its own few buffers. The scores equal those of `Model.predict`.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import onnxruntime as ort

from src.config.config import Config
from src.exceptions import ConfigurationError

WINDOW = 1280  # One score per 80 ms at 16 kHz.
_OVERLAP = 480  # Samples of the previous window that the mel frames reach into.
_MEL_FRAMES = 76  # Mel frames behind one feature vector.
_VAD_CHUNK = 640
_WARM_UP = 5  # Scores after a reset that are not trusted yet.
# The voice check looks at 0.4 to 0.56 s ago: the word ends before its score peaks.
_VAD_HISTORY, _VAD_SKIP = 7, 4


def _session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


class _Networks(NamedTuple):
    mel: ort.InferenceSession
    embedding: ort.InferenceSession
    vad: ort.InferenceSession
    word: ort.InferenceSession
    word_input: str
    silence: np.ndarray  # The feature history of a speaker who said nothing yet.

    def mel_frames(self, samples: np.ndarray) -> np.ndarray:
        audio = samples[None].astype(np.float32)
        return _run(self.mel, input=audio)[0].reshape(-1, 32) / 10 + 2

    def feature(self, mel: np.ndarray) -> np.ndarray:
        return _run(self.embedding, input_1=mel[None, ..., None])[0].reshape(1, -1)


def _run(session: ort.InferenceSession, **inputs: np.ndarray) -> Any:
    return session.run(None, inputs)


@lru_cache(maxsize=1)
def _load(word_path: Path) -> _Networks:
    spec = find_spec("openwakeword")  # Locates the package without importing it.
    if spec is None or spec.origin is None:
        raise ConfigurationError("The openwakeword package is not installed.")
    resources = Path(spec.origin).parent / "resources" / "models"
    word = _session(word_path)
    source, scores = word.get_inputs()[0], word.get_outputs()[0]
    if scores.shape[1] != 1:
        raise ConfigurationError("The wake-word model must detect exactly one word.")
    networks = _Networks(
        _session(resources / "melspectrogram.onnx"),
        _session(resources / "embedding_model.onnx"),
        _session(resources / "silero_vad.onnx"),
        word,
        source.name,
        np.empty(0),
    )
    quiet = networks.mel_frames(np.zeros(_MEL_FRAMES * 160 + _OVERLAP, np.int16))
    history = np.repeat(networks.feature(quiet[:_MEL_FRAMES]), source.shape[1], axis=0)
    return networks._replace(silence=history)


class WakeWordModel:
    """One speaker's scan state. Not thread-safe; loading blocks."""

    def __init__(self, word_path: Path) -> None:
        self._nets = _load(word_path)
        self.reset()

    def reset(self) -> None:
        """Forget all audio, so nothing leaks into the next utterance."""
        self._tail = np.empty(0, np.int16)
        self._mel = np.ones((_MEL_FRAMES, 32), np.float32)
        self._features = self._nets.silence
        self._vad_state = np.zeros((2, 2, 1, 64), np.float32)
        self._voice: deque[float] = deque(maxlen=_VAD_HISTORY)
        self._scored = 0

    def score(self, samples: np.ndarray) -> float:
        """How likely the word just ended, from 0 to 1, after `WINDOW` new samples."""
        if samples.shape != (WINDOW,) or samples.dtype != np.int16:
            raise ValueError("Expected one window of 16-bit samples.")
        nets = self._nets
        audio = np.concatenate((self._tail, samples))
        self._tail = audio[-_OVERLAP:]
        self._mel = np.vstack((self._mel, nets.mel_frames(audio)))[-_MEL_FRAMES:]
        self._features = np.vstack((self._features[1:], nets.feature(self._mel)))
        result = _run(nets.word, **{nets.word_input: self._features[None]})[0][0][0]
        heard_voice = self._voice_before(samples) >= Config.WAKE_WORD_VAD_THRESHOLD
        self._scored += 1
        return float(result) if heard_voice and self._scored > _WARM_UP else 0.0

    def _voice_before(self, samples: np.ndarray) -> float:
        scores = []
        for start in range(0, WINDOW, _VAD_CHUNK):
            chunk = (samples[start : start + _VAD_CHUNK] / 32767).astype(np.float32)
            h, c = self._vad_state
            voice, h, c = _run(
                self._nets.vad, input=chunk[None], h=h, c=c, sr=np.array(16000)
            )
            self._vad_state = np.stack((h, c))
            scores.append(float(voice[0][0]))
        self._voice.append(sum(scores) / len(scores))
        return max(list(self._voice)[:-_VAD_SKIP], default=0.0)
