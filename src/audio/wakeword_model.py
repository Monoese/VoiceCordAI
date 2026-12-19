"""openWakeWord model helpers shared by the Live wake pool and the legacy Turn sink.

Modules that construct `Model` import it themselves, so test patches such as
`patch("src.audio.sinks.Model")` keep their target.
"""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config.config import Config
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from openwakeword.model import Model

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

_oww_version_logged = False

INITIAL_STATE_ATTR = "_voicecord_initial_state"


def log_oww_version_once() -> None:
    """Log the detected openWakeWord API once, on first model load (not at import)."""
    global _oww_version_logged
    if not _oww_version_logged:
        _oww_version_logged = True
        logger.info(
            "OpenWakeWord version %s detected, using parameter '%s'",
            OWW_VERSION,
            OWW_PARAM_NAME,
        )


def snapshot_wake_word_model(model: Model) -> None:
    """Remember a freshly loaded model's preprocessor buffers for full resets."""
    preprocessor = getattr(model, "preprocessor", None)
    if preprocessor is None:
        return
    setattr(
        model,
        INITIAL_STATE_ATTR,
        (
            np.array(preprocessor.melspectrogram_buffer, copy=True),
            np.array(preprocessor.feature_buffer, copy=True),
        ),
    )


def reset_wake_word_model(model: Model) -> None:
    """Return an openWakeWord model to its freshly loaded streaming state.

    openwakeword 0.4's `Model.reset()` clears only the prediction buffer. The
    audio preprocessor keeps raw samples, mel frames, embeddings and its
    `accumulated_samples` counter, and Silero VAD keeps its LSTM state and score
    history, so a detection would otherwise leak into the next utterance.
    """
    model.reset()
    preprocessor = getattr(model, "preprocessor", None)
    if preprocessor is not None:
        preprocessor.raw_data_buffer.clear()
        preprocessor.accumulated_samples = 0
        initial = getattr(model, INITIAL_STATE_ATTR, None)
        if initial is None:
            melspectrogram = np.ones((76, 32))
            features = preprocessor._get_embeddings(np.zeros(160000, dtype=np.int16))  # noqa: SLF001  openwakeword==0.4.0 pinned internals
        else:
            melspectrogram, features = initial
        preprocessor.melspectrogram_buffer = np.array(melspectrogram, copy=True)
        preprocessor.feature_buffer = np.array(features, copy=True)
    vad = getattr(model, "vad", None)
    if vad is not None:
        vad.prediction_buffer.clear()
        vad.reset_states()


def build_wake_word_model_kwargs(model_path: str) -> dict[str, Any]:
    """Builds verified Model(**kwargs) for the installed openwakeword API."""
    model_kwargs: dict[str, Any] = {
        OWW_PARAM_NAME: [model_path],
        "vad_threshold": Config.WAKE_WORD_VAD_THRESHOLD,
    }
    if OWW_PARAM_NAME == "wakeword_models":
        model_kwargs["inference_framework"] = "onnx"
    return model_kwargs
