"""OpenAI Live startup settings and the identity of a fork-compatible config."""

import hashlib
import hmac
import json
from typing import Any

from src.ai_services.events import ProviderCapabilities
from src.config.config import Config
from src.exceptions import ConfigurationError


OPENAI_LIVE_CAPABILITIES = ProviderCapabilities(
    modes=frozenset({"live_window"}),
    input_format=(24000, 1),
    output_format=(24000, 1),
    billing="per_session_second",
    turn_boundaries=False,
    interruption_signal="none",
    output_pacing="server_paced",
    continuity="fork",
    continuity_locks_config=True,
    abort_semantics="close",
)

# The OpenAI Live SDK models pcm_24khz as AudioPCM with an explicit rate.
PCM_24KHZ = {"type": "audio/pcm", "rate": 24000}


def get_openai_live_service_config() -> dict[str, Any]:
    return {
        "api_key": Config.OPENAI_API_KEY,
        "model": Config.LIVE_MODEL,
        "speech_eagerness": Config.LIVE_SPEECH_EAGERNESS,
        "voice": Config.LIVE_VOICE,
        "backend_model": Config.LIVE_BACKEND_MODEL,
        "backend_reasoning_effort": Config.LIVE_BACKEND_REASONING_EFFORT,
        "enable_web_search": Config.LIVE_ENABLE_WEB_SEARCH,
        "store_sessions": Config.LIVE_STORE_SESSIONS,
        "fork_timeout_ms": Config.LIVE_FORK_TIMEOUT_MS,
        "preroll_max_ms": Config.LIVE_PREROLL_MAX_MS,
        "start_timeout_s": Config.LIVE_START_TIMEOUT_S,
        "instructions": Config.SYSTEM_INSTRUCTION,
        "log_provider_content": Config.LOG_PROVIDER_CONTENT,
        "websocket_base_url": getattr(Config, "LIVE_WEBSOCKET_BASE_URL", None),
        "websocket_connection_options": getattr(Config, "LIVE_WEBSOCKET_CONNECTION_OPTIONS", {}),
        "safety_hmac_key": getattr(Config, "LIVE_SAFETY_HMAC_KEY", None),
        "safety_key_version": getattr(Config, "LIVE_SAFETY_KEY_VERSION", 1),
        "acknowledgement_delay_ms": getattr(Config, "LIVE_ACKNOWLEDGEMENT_DELAY_MS", 0),
    }


def validate_openai_live_service_config() -> None:
    """Offline checks for openai-live, run when it is the selected provider."""
    if not Config.OPENAI_API_KEY:
        raise ConfigurationError(
            "OPENAI_API_KEY is required for openai-live. See .env.example."
        )
    if Config.LIVE_ENABLE_WEB_SEARCH and not Config.LIVE_BACKEND_MODEL:
        raise ConfigurationError(
            "LIVE_BACKEND_MODEL is required when LIVE_ENABLE_WEB_SEARCH=1. "
            "Set LIVE_BACKEND_MODEL (e.g. gpt-6-luna) or set LIVE_ENABLE_WEB_SEARCH=0. "
            "See .env.example."
        )


def build_delegation_param(service_config: dict[str, Any]) -> dict[str, Any] | None:
    tools = list(service_config.get("tools", ()))
    if service_config.get("enable_web_search"):
        tools.append({"type": "web_search"})
    if not tools:
        return None
    return {
        "type": "responses",
        "responses": {
            "model": service_config.get("backend_model"),
            "tools": tools,
            "reasoning": {"effort": service_config.get("backend_reasoning_effort", "low")},
        },
        "acknowledgement_delay_ms": service_config.get("acknowledgement_delay_ms", 0),
    }


def compute_config_fingerprint(service_config: dict[str, Any]) -> str:
    locked = {
        "model": service_config["model"],
        "speech_eagerness": service_config.get("speech_eagerness", ""),
        "instructions": service_config.get("instructions", ""),
        "voice": service_config["voice"],
        "delegation": build_delegation_param(service_config),
        "audio": {"format": PCM_24KHZ},
        "safety_key_version": service_config.get("safety_key_version", 1),
    }
    encoded = json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def compute_safety_identifier(guild_id: int, user_id: int, secret: bytes) -> str:
    payload = f"{guild_id}:{user_id}".encode()
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()[:32]
