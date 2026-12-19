"""
Configuration for the Gemini Live service adapter.

`GeminiRealtimeSettings.from_config()` reads `Config` at call time; nothing
here snapshots environment-backed values at import.
"""

from dataclasses import dataclass, field
from typing import Any, Self

from src.config.config import Config

# Gemini Live Developer API requires explicit v1beta on google-genai >= 3.0.
GEMINI_LIVE_API_VERSION: str = "v1beta"

# Audio format parameters (16 kHz mono input, 24 kHz mono output, 16-bit PCM).
GEMINI_INPUT_SAMPLE_RATE: int = 16000
GEMINI_INPUT_CHANNELS: int = 1
GEMINI_OUTPUT_SAMPLE_RATE: int = 24000
GEMINI_OUTPUT_CHANNELS: int = 1

# 100 ms of 16 kHz mono 16-bit PCM per realtime audio chunk (3200 bytes).
GEMINI_MAX_AUDIO_CHUNK_BYTES: int = GEMINI_INPUT_SAMPLE_RATE * Config.SAMPLE_WIDTH // 10


def build_live_connect_config(enable_google_search: bool = True) -> dict[str, Any]:
    """A fresh audio-only LiveConnectConfig with manual VAD (push-to-talk boundaries)."""
    return {
        "response_modalities": ["AUDIO"],
        "realtime_input_config": {
            "automatic_activity_detection": {"disabled": True},
        },
        **({"tools": [{"google_search": {}}]} if enable_google_search else {}),
    }


@dataclass(frozen=True, slots=True)
class GeminiRealtimeSettings:
    """Settings for one Gemini Live (Turn) manager, built per manager."""

    api_key: str | None
    model_name: str
    connection_timeout: float
    session_setup_timeout: float
    request_timeout: float
    api_version: str = GEMINI_LIVE_API_VERSION
    live_connect_config: dict[str, Any] = field(
        default_factory=build_live_connect_config
    )
    processing_audio_format: tuple[int, int] = (
        GEMINI_INPUT_SAMPLE_RATE,
        GEMINI_INPUT_CHANNELS,
    )
    response_audio_format: tuple[int, int] = (
        GEMINI_OUTPUT_SAMPLE_RATE,
        GEMINI_OUTPUT_CHANNELS,
    )

    @classmethod
    def from_config(cls) -> Self:
        return cls(
            api_key=Config.GEMINI_API_KEY,
            model_name=Config.GEMINI_REALTIME_MODEL_NAME,
            connection_timeout=Config.AI_SERVICE_CONNECTION_TIMEOUT,
            session_setup_timeout=Config.GEMINI_SESSION_SETUP_TIMEOUT,
            request_timeout=Config.GEMINI_REQUEST_TIMEOUT,
            live_connect_config=build_live_connect_config(
                Config.GEMINI_ENABLE_GOOGLE_SEARCH
            ),
        )
