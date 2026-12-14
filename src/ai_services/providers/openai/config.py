"""
Configuration for the OpenAI Realtime GA service adapter.
"""

import os
from typing import Any

from src.config.config import Config, _parse_positive_float_env

# Default OpenAI Realtime GA model, overridable via environment variable.
OPENAI_REALTIME_MODEL_NAME: str = os.getenv(
    "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-2.1-mini"
)

# Audio format parameters for OpenAI Realtime PCM streams (24 kHz mono, 16-bit PCM).
OPENAI_AUDIO_SAMPLE_RATE: int = 24000
OPENAI_AUDIO_CHANNELS: int = 1
# 1 second of 24 kHz mono 16-bit PCM keeps each append frame well below WebSocket limits.
OPENAI_MAX_AUDIO_CHUNK_BYTES: int = OPENAI_AUDIO_SAMPLE_RATE * Config.SAMPLE_WIDTH

# Bounded wait for initial socket handshake and session.updated validation.
OPENAI_SESSION_SETUP_TIMEOUT: float = _parse_positive_float_env(
    "OPENAI_SESSION_SETUP_TIMEOUT", "10.0"
)

# Bounded wait for individual outbound Realtime client operations (append/commit/create/cancel).
OPENAI_REQUEST_TIMEOUT: float = _parse_positive_float_env(
    "OPENAI_REQUEST_TIMEOUT", "10.0"
)

# Default GA Realtime session.update payload for manual push-to-talk turn control.
OPENAI_SERVICE_INITIAL_SESSION_DATA: dict[str, Any] = {
    "type": "realtime",
    "output_modalities": ["audio"],
    "audio": {
        "input": {
            "format": {
                "type": "audio/pcm",
                "rate": OPENAI_AUDIO_SAMPLE_RATE,
            },
            "turn_detection": None,
        },
        "output": {
            "format": {
                "type": "audio/pcm",
                "rate": OPENAI_AUDIO_SAMPLE_RATE,
            },
        },
    },
}

# Default GA response.create payload requesting spoken audio output.
OPENAI_SERVICE_RESPONSE_CREATION_DATA: dict[str, Any] = {
    "output_modalities": ["audio"],
}

# Assembles the complete service configuration dictionary for OpenAI.
# This dictionary is imported by the bot's main entry point to be used in the factory.
OPENAI_SERVICE_CONFIG: dict[str, Any] = {
    "api_key": Config.OPENAI_API_KEY,
    "model_name": OPENAI_REALTIME_MODEL_NAME,
    "initial_session_data": OPENAI_SERVICE_INITIAL_SESSION_DATA,
    "connection_timeout": Config.AI_SERVICE_CONNECTION_TIMEOUT,
    "session_setup_timeout": OPENAI_SESSION_SETUP_TIMEOUT,
    "request_timeout": OPENAI_REQUEST_TIMEOUT,
    "response_creation_data": OPENAI_SERVICE_RESPONSE_CREATION_DATA,
    "processing_audio_frame_rate": OPENAI_AUDIO_SAMPLE_RATE,
    "processing_audio_channels": OPENAI_AUDIO_CHANNELS,
    "response_audio_frame_rate": OPENAI_AUDIO_SAMPLE_RATE,
    "response_audio_channels": OPENAI_AUDIO_CHANNELS,
}
