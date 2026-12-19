"""Gemini Live Interactions settings and continuity identity."""

import hashlib
import json
from typing import Any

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


def get_gemini_live_service_config() -> dict[str, Any]:
    return {
        "api_key": Config.GEMINI_API_KEY,
        "model": Config.GEMINI_LIVE_MODEL,
        "voice": Config.GEMINI_LIVE_VOICE,
        "enable_google_search": Config.GEMINI_LIVE_ENABLE_GOOGLE_SEARCH,
        "store_sessions": Config.LIVE_STORE_SESSIONS,
        "fork_timeout_ms": Config.LIVE_FORK_TIMEOUT_MS,
        "preroll_max_ms": Config.LIVE_PREROLL_MAX_MS,
        "start_timeout_s": Config.LIVE_START_TIMEOUT_S,
        "instructions": Config.SYSTEM_INSTRUCTION,
        "log_provider_content": Config.LOG_PROVIDER_CONTENT,
        "api_version": API_VERSION,
        "base_url": getattr(Config, "GEMINI_LIVE_BASE_URL", None),
    }


def validate_gemini_live_service_config() -> None:
    """Offline checks for gemini-live, run when it is the selected provider."""
    if not Config.GEMINI_API_KEY:
        raise ConfigurationError(
            "GEMINI_API_KEY is required for gemini-live. See .env.example."
        )
    if not Config.GEMINI_LIVE_MODEL:
        raise ConfigurationError(
            "GEMINI_LIVE_MODEL must not be empty. See .env.example."
        )


def build_gemini_live_tools(service_config: dict[str, Any]) -> list[dict[str, Any]]:
    tools = [{"type": "google_search"}] if service_config.get("enable_google_search", True) else []
    return [*tools, *service_config.get("tools", ())]


def compute_config_fingerprint(service_config: dict[str, Any]) -> str:
    settings = {
        "model": service_config["model"],
        "instructions": service_config.get("instructions", ""),
        "voice": service_config.get("voice", "Kore"),
        "tools": build_gemini_live_tools(service_config),
        "input_format": GEMINI_LIVE_CAPABILITIES.input_format,
        "output_format": GEMINI_LIVE_CAPABILITIES.output_format,
    }
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_create_params(
    config: dict[str, Any], plan: ContinuityPlan, previous_id: str | None
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "model": config["model"],
        "store": plan.store,
        "generation_config": {
            "audio_config": {"input_stream": "audio/pcm;rate=16000", "vad_mode": "auto"},
            "speech_config": [{"voice": config.get("voice", "Kore")}],
        },
        "response_format": {
            "type": "audio",
            "mime_type": "audio/l16",
            "sample_rate": 24000,
            "delivery": "inline",
        },
    }
    if instructions := config.get("instructions"):
        params["system_instruction"] = instructions
    if tools := build_gemini_live_tools(config):
        params["tools"] = tools
    if previous_id:
        params["previous_interaction_id"] = previous_id
    elif plan.initial_input:
        roles = {"user": "user_input", "assistant": "model_output", "developer": "system_input"}
        params["input"] = [
            {"type": roles[msg.role], "content": [{"type": "text", "text": msg.text}]}
            for msg in plan.initial_input
        ]
    return params
