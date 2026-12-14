"""
Configuration for the Gemini Live service adapter.
"""

import os
from typing import Any

from src.config.config import Config, _parse_positive_float_env

# Default Gemini Live model, overridable via environment variable.
GEMINI_REALTIME_MODEL_NAME: str = os.getenv(
    "GEMINI_REALTIME_MODEL_NAME", "gemini-4-live"
)

# Gemini Live Developer API requires explicit v1beta on google-genai >= 3.0.
GEMINI_LIVE_API_VERSION: str = "v1beta"

# Audio format parameters (16 kHz mono input, 24 kHz mono output, 16-bit PCM).
GEMINI_INPUT_SAMPLE_RATE: int = 16000
GEMINI_INPUT_CHANNELS: int = 1
GEMINI_OUTPUT_SAMPLE_RATE: int = 24000
GEMINI_OUTPUT_CHANNELS: int = 1

# 100 ms of 16 kHz mono 16-bit PCM per realtime audio chunk (3200 bytes).
GEMINI_MAX_AUDIO_CHUNK_BYTES: int = GEMINI_INPUT_SAMPLE_RATE * Config.SAMPLE_WIDTH // 10

# Bounded timeouts for socket open and outbound send operations.
GEMINI_SESSION_SETUP_TIMEOUT: float = _parse_positive_float_env(
    "GEMINI_SESSION_SETUP_TIMEOUT", "10.0"
)
GEMINI_REQUEST_TIMEOUT: float = _parse_positive_float_env(
    "GEMINI_REQUEST_TIMEOUT", "10.0"
)

# Audio-only LiveConnectConfig with manual VAD (push-to-talk activity boundaries).
GEMINI_DEFAULT_LIVE_CONNECT_CONFIG: dict[str, Any] = {
    "response_modalities": ["AUDIO"],
    "realtime_input_config": {
        "automatic_activity_detection": {"disabled": True},
    },
}

# Complete service configuration dictionary for Gemini.
GEMINI_SERVICE_CONFIG: dict[str, Any] = {
    "api_key": Config.GEMINI_API_KEY,
    "model_name": GEMINI_REALTIME_MODEL_NAME,
    "api_version": GEMINI_LIVE_API_VERSION,
    "live_connect_config": GEMINI_DEFAULT_LIVE_CONNECT_CONFIG,
    "connection_timeout": Config.AI_SERVICE_CONNECTION_TIMEOUT,
    "session_setup_timeout": GEMINI_SESSION_SETUP_TIMEOUT,
    "request_timeout": GEMINI_REQUEST_TIMEOUT,
    "processing_audio_frame_rate": GEMINI_INPUT_SAMPLE_RATE,
    "processing_audio_channels": GEMINI_INPUT_CHANNELS,
    "response_audio_frame_rate": GEMINI_OUTPUT_SAMPLE_RATE,
    "response_audio_channels": GEMINI_OUTPUT_CHANNELS,
}
