"""OpenAI Live startup settings and the identity of a fork-compatible config."""

import hashlib
import hmac
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Self

from src.ai_services.events import ProviderCapabilities
from src.ai_services.local_tools import POST_CARD
from src.config.config import Config
from src.core.tasks import DelegationMode
from src.core.preferences import SessionPreferences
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
    delegation_modes=frozenset({"cloud", "local"}),
    local_task_ingress="client_delegation",
    tool_output_batching="step",
)

# The OpenAI Live SDK models pcm_24khz as AudioPCM with an explicit rate.
PCM_24KHZ = {"type": "audio/pcm", "rate": 24000}


@dataclass(frozen=True, slots=True)
class OpenAILiveSettings:
    """Settings for one OpenAI Live provider, read from `Config` at build time.

    Fields after `log_provider_content` have no `Config` source; tests set them
    with `dataclasses.replace`.
    """

    api_key: str | None
    model: str
    voice: str
    speech_eagerness: str = ""
    backend_model: str = ""
    backend_reasoning_effort: str = "low"
    enable_web_search: bool = False
    store_sessions: bool = False
    fork_timeout_ms: int = 1500
    preroll_max_ms: int = 10000
    start_timeout_s: float = 5.0
    close_timeout_s: float = 3.0
    instructions: str = ""
    log_provider_content: bool = False
    websocket_base_url: str | None = None
    websocket_connection_options: Mapping[str, Any] = MappingProxyType({})
    safety_hmac_key: bytes | str | None = None
    safety_key_version: int = 1
    acknowledgement_delay_ms: int = 0
    tools: tuple[Mapping[str, Any], ...] = ()
    delegation_mode: DelegationMode = "cloud"

    @classmethod
    def from_config(cls, preferences: SessionPreferences | None = None) -> Self:
        mode = preferences.delegation_mode if preferences else "cloud"
        return cls(
            tools=(POST_CARD,)
            if mode == "cloud" and Config.LIVE_BACKEND_MODEL.strip() and preferences
            else (),
            delegation_mode=preferences.delegation_mode if preferences else "cloud",
            api_key=Config.OPENAI_API_KEY,
            model=Config.LIVE_MODEL,
            speech_eagerness=Config.LIVE_SPEECH_EAGERNESS,
            voice=Config.LIVE_VOICE,
            backend_model=Config.LIVE_BACKEND_MODEL,
            backend_reasoning_effort=Config.LIVE_BACKEND_REASONING_EFFORT,
            enable_web_search=Config.LIVE_ENABLE_WEB_SEARCH,
            store_sessions=Config.LIVE_STORE_SESSIONS,
            fork_timeout_ms=Config.LIVE_FORK_TIMEOUT_MS,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            start_timeout_s=Config.LIVE_START_TIMEOUT_S,
            instructions=Config.SYSTEM_INSTRUCTION,
            log_provider_content=Config.LOG_PROVIDER_CONTENT,
        )

    def validate(self) -> None:
        """Offline checks run at startup when openai-live is the selected provider."""
        if (
            self.delegation_mode == "cloud"
            and self.enable_web_search
            and not self.backend_model.strip()
        ):
            raise ConfigurationError(
                "LIVE_BACKEND_MODEL is required when LIVE_ENABLE_WEB_SEARCH=1. "
                "Set LIVE_BACKEND_MODEL (e.g. gpt-6-luna) or set LIVE_ENABLE_WEB_SEARCH=0. "
                "See .env.example."
            )


LOCAL_MODE_INSTRUCTIONS = (
    "Delegate external or lengthy tasks to the client, including corrections and additions. "
    "Keep chatting while it works. Do not invent results. Speak verified commentary briefly "
    "in the user's language (English or Chinese)."
)


def effective_instructions(settings: OpenAILiveSettings) -> str:
    if settings.delegation_mode == "local":
        return settings.instructions + "\n" + LOCAL_MODE_INSTRUCTIONS
    return settings.instructions


def build_delegation_param(settings: OpenAILiveSettings) -> dict[str, Any] | None:
    if settings.delegation_mode == "local":
        return {
            "type": "client",
            "acknowledgement_delay_ms": settings.acknowledgement_delay_ms,
        }
    tools = [dict(tool) for tool in settings.tools]
    if settings.enable_web_search:
        tools.append({"type": "web_search"})
    if not tools:
        return None
    return {
        "type": "responses",
        "responses": {
            "model": settings.backend_model,
            "tools": tools,
            "parallel_tool_calls": True,
            "reasoning": {"effort": settings.backend_reasoning_effort},
        },
        "acknowledgement_delay_ms": settings.acknowledgement_delay_ms,
    }


def compute_config_fingerprint(settings: OpenAILiveSettings) -> str:
    """Identity of a fork-compatible config. Pinned by golden values in tests."""
    locked = {
        "model": settings.model,
        "speech_eagerness": settings.speech_eagerness,
        "instructions": effective_instructions(settings),
        "delegation_mode": settings.delegation_mode,
        "voice": settings.voice,
        "delegation": build_delegation_param(settings),
        "audio": {"format": PCM_24KHZ},
        "safety_key_version": settings.safety_key_version,
    }
    encoded = json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def compute_safety_identifier(guild_id: int, user_id: int, secret: bytes) -> str:
    payload = f"{guild_id}:{user_id}".encode()
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()[:32]
