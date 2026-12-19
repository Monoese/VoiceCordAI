"""Gemini Live Interactions settings and continuity identity."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from src.ai_services.events import ContinuityPlan, ProviderCapabilities
from src.config.config import Config
from src.exceptions import ConfigurationError


GEMINI_LIVE_CAPABILITIES = ProviderCapabilities(
    modes=frozenset({"live_window"}),
    input_format=(16000, 1),
    output_format=(24000, 1),
    billing="per_session_second",
    turn_boundaries=False,
    interruption_signal="server_event",
    output_pacing="server_paced",
    continuity="resumption",
    continuity_locks_config=False,
    abort_semantics="close",
)
API_VERSION = "v1beta"


@dataclass(frozen=True, slots=True)
class GeminiLiveSettings:
    """Settings for one Gemini Live provider, read from `Config` at build time.

    `base_url` and `tools` have no `Config` source; tests set them with
    `dataclasses.replace`.
    """

    api_key: str | None
    model: str
    voice: str = "Kore"
    enable_google_search: bool = True
    store_sessions: bool = False
    fork_timeout_ms: int = 1500
    preroll_max_ms: int = 10000
    start_timeout_s: float = 5.0
    close_timeout_s: float = 3.0
    instructions: str = ""
    log_provider_content: bool = False
    api_version: str = API_VERSION
    base_url: str | None = None
    tools: tuple[Mapping[str, Any], ...] = ()

    @classmethod
    def from_config(cls) -> Self:
        return cls(
            api_key=Config.GEMINI_API_KEY,
            model=Config.GEMINI_LIVE_MODEL,
            voice=Config.GEMINI_LIVE_VOICE,
            enable_google_search=Config.GEMINI_LIVE_ENABLE_GOOGLE_SEARCH,
            store_sessions=Config.LIVE_STORE_SESSIONS,
            fork_timeout_ms=Config.LIVE_FORK_TIMEOUT_MS,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            start_timeout_s=Config.LIVE_START_TIMEOUT_S,
            instructions=Config.SYSTEM_INSTRUCTION,
            log_provider_content=Config.LOG_PROVIDER_CONTENT,
        )

    def validate(self) -> None:
        """Offline checks run at startup when gemini-live is the selected provider."""
        if not self.api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is required for gemini-live. See .env.example."
            )
        if not self.model:
            raise ConfigurationError(
                "GEMINI_LIVE_MODEL must not be empty. See .env.example."
            )


def build_gemini_live_tools(settings: GeminiLiveSettings) -> list[dict[str, Any]]:
    tools = [{"type": "google_search"}] if settings.enable_google_search else []
    return [*tools, *(dict(tool) for tool in settings.tools)]


def compute_config_fingerprint(settings: GeminiLiveSettings) -> str:
    """Identity of a resumption-compatible config. Pinned by golden values in tests."""
    identity = {
        "model": settings.model,
        "instructions": settings.instructions,
        "voice": settings.voice,
        "tools": build_gemini_live_tools(settings),
        "input_format": GEMINI_LIVE_CAPABILITIES.input_format,
        "output_format": GEMINI_LIVE_CAPABILITIES.output_format,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_create_params(
    settings: GeminiLiveSettings, plan: ContinuityPlan, previous_id: str | None
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": settings.model,
        "store": plan.store,
        "generation_config": {
            "audio_config": {
                "input_stream": "audio/pcm;rate=16000",
                "vad_mode": "auto",
            },
            "speech_config": [{"voice": settings.voice}],
        },
        "response_format": {
            "type": "audio",
            "mime_type": "audio/l16",
            "sample_rate": 24000,
            "delivery": "inline",
        },
    }
    if instructions := settings.instructions:
        params["system_instruction"] = instructions
    if tools := build_gemini_live_tools(settings):
        params["tools"] = tools
    if previous_id:
        params["previous_interaction_id"] = previous_id
    elif plan.initial_input:
        roles = {
            "user": "user_input",
            "assistant": "model_output",
            "developer": "system_input",
        }
        params["input"] = [
            {"type": roles[msg.role], "content": [{"type": "text", "text": msg.text}]}
            for msg in plan.initial_input
        ]
    return params
