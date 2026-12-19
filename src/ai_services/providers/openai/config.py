"""
Configuration for the OpenAI Realtime GA service adapter.

`OpenAIRealtimeSettings.from_config()` reads `Config` at call time; nothing
here snapshots environment-backed values at import.
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Final, Self

from openai.types.realtime import RealtimeSessionCreateRequestParam

from src.config.config import Config

# Audio format parameters for OpenAI Realtime PCM streams (24 kHz mono, 16-bit PCM).
OPENAI_AUDIO_SAMPLE_RATE: Final = 24000
OPENAI_AUDIO_CHANNELS: int = 1
# 1 second of 24 kHz mono 16-bit PCM keeps each append frame well below WebSocket limits.
OPENAI_MAX_AUDIO_CHUNK_BYTES: int = OPENAI_AUDIO_SAMPLE_RATE * Config.SAMPLE_WIDTH

# Default GA Realtime session.update payload for manual push-to-talk turn control.
# A template: settings take a deep copy, so never mutate it.
OPENAI_SERVICE_INITIAL_SESSION_DATA: RealtimeSessionCreateRequestParam = {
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

# Default GA response.create payload requesting spoken audio output (template).
OPENAI_SERVICE_RESPONSE_CREATION_DATA: dict[str, Any] = {
    "output_modalities": ["audio"],
}


def _default_session_data() -> RealtimeSessionCreateRequestParam:
    return copy.deepcopy(OPENAI_SERVICE_INITIAL_SESSION_DATA)


def _default_response_data() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_SERVICE_RESPONSE_CREATION_DATA)


@dataclass(frozen=True, slots=True)
class OpenAIRealtimeSettings:
    """Settings for one OpenAI Realtime (Turn) manager, built per manager."""

    api_key: str | None
    model_name: str
    connection_timeout: float
    session_setup_timeout: float
    request_timeout: float
    initial_session_data: RealtimeSessionCreateRequestParam = field(
        default_factory=_default_session_data
    )
    response_creation_data: dict[str, Any] = field(
        default_factory=_default_response_data
    )
    processing_audio_format: tuple[int, int] = (
        OPENAI_AUDIO_SAMPLE_RATE,
        OPENAI_AUDIO_CHANNELS,
    )
    response_audio_format: tuple[int, int] = (
        OPENAI_AUDIO_SAMPLE_RATE,
        OPENAI_AUDIO_CHANNELS,
    )

    @classmethod
    def from_config(cls) -> Self:
        return cls(
            api_key=Config.OPENAI_API_KEY,
            model_name=Config.OPENAI_REALTIME_MODEL_NAME,
            connection_timeout=Config.AI_SERVICE_CONNECTION_TIMEOUT,
            session_setup_timeout=Config.OPENAI_SESSION_SETUP_TIMEOUT,
            request_timeout=Config.OPENAI_REQUEST_TIMEOUT,
        )
