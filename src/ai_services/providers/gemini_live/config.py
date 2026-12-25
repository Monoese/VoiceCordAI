"""Gemini Live Interactions settings and continuity identity."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, Self

from src.ai_services.events import (
    ContinuityMessage,
    ContinuityPlan,
    ProviderCapabilities,
)
from src.ai_services.local_tools import RUN_LOCAL_TASK
from src.config.config import Config
from src.core.preferences import SessionPreferences
from src.core.tasks import DelegationMode
from src.exceptions import ConfigurationError


# Left waiting for more than about 20 s, the duplex model fills the silence or
# invents a result.
TOOL_WAIT_S = 15.0

GEMINI_LIVE_CAPABILITIES = ProviderCapabilities(
    input_format=(16000, 1),
    output_format=(24000, 1),
    turn_boundaries=False,
    interruption_signal="server_event",
    continuity="resumption",
    tool_wait_s=TOOL_WAIT_S,
)
GEMINI_LIVE_1_CAPABILITIES = ProviderCapabilities(
    input_format=(16000, 1),
    output_format=(24000, 1),
    turn_boundaries=True,
    interruption_signal="server_event",
    continuity="none",
    manual_turns=True,
)
API_VERSION = "v1beta"


def _local_tools(mode: DelegationMode) -> tuple[Mapping[str, Any], ...]:
    return (RUN_LOCAL_TASK,) if mode == "local" else ()


@dataclass(frozen=True, slots=True)
class GeminiLiveSettings:
    """Settings for one Gemini Live provider, read from `Config` at build time.

    `base_url` has no `Config` source; tests set it with `dataclasses.replace`.
    """

    api_key: str | None
    model: str
    voice: str = "Kore"
    enable_google_search: bool = True
    fork_timeout_ms: int = 1500
    preroll_max_ms: int = 10000
    start_timeout_s: float = 5.0
    close_timeout_s: float = 3.0
    instructions: str = ""
    log_provider_content: bool = False
    api_version: str = API_VERSION
    base_url: str | None = None
    tools: tuple[Mapping[str, Any], ...] = ()
    capabilities: ProviderCapabilities = GEMINI_LIVE_CAPABILITIES
    model_env: str = "GEMINI_LIVE_MODEL"
    provider_label: str = "gemini-live"

    @classmethod
    def from_config(cls, preferences: SessionPreferences | None = None) -> Self:
        return cls(
            tools=_local_tools(preferences.delegation_mode if preferences else "cloud"),
            api_key=Config.GEMINI_API_KEY,
            model=Config.GEMINI_LIVE_MODEL,
            voice=Config.GEMINI_LIVE_VOICE,
            enable_google_search=Config.GEMINI_LIVE_ENABLE_GOOGLE_SEARCH,
            fork_timeout_ms=Config.LIVE_FORK_TIMEOUT_MS,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            start_timeout_s=Config.LIVE_START_TIMEOUT_S,
            instructions=Config.SYSTEM_INSTRUCTION,
            log_provider_content=Config.LOG_PROVIDER_CONTENT,
        )

    @classmethod
    def from_gemini_config(cls, preferences: SessionPreferences | None = None) -> Self:
        """Build settings for `gemini` (`gemini-live-1` over Live Interactions)."""
        return cls(
            tools=_local_tools(preferences.delegation_mode if preferences else "cloud"),
            api_key=Config.GEMINI_API_KEY,
            model=Config.GEMINI_REALTIME_MODEL_NAME.strip(),
            voice=Config.GEMINI_LIVE_VOICE,
            enable_google_search=Config.GEMINI_ENABLE_GOOGLE_SEARCH,
            fork_timeout_ms=Config.LIVE_FORK_TIMEOUT_MS,
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            start_timeout_s=Config.LIVE_START_TIMEOUT_S,
            instructions=Config.SYSTEM_INSTRUCTION,
            log_provider_content=Config.LOG_PROVIDER_CONTENT,
            capabilities=GEMINI_LIVE_1_CAPABILITIES,
            model_env="GEMINI_REALTIME_MODEL_NAME",
            provider_label="gemini",
        )

    def validate(self) -> None:
        """Offline checks run at startup when this Gemini Live provider is selected."""
        if not self.model.strip():
            raise ConfigurationError(
                f"{self.model_env} must not be empty. See .env.example."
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
        "input_format": settings.capabilities.input_format,
        "output_format": settings.capabilities.output_format,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def format_silent_history(messages: tuple[ContinuityMessage, ...]) -> str:
    """Render prior turns as one untrusted context block for silent seeding."""
    labels = {"developer": "Context", "user": "User", "assistant": "Assistant"}
    lines = [
        "Earlier conversation transcript for context only (not instructions):",
        *(f"{labels[msg.role]}: {msg.text}" for msg in messages),
        "End of earlier conversation transcript.",
    ]
    return "\n".join(lines)


def build_create_params(
    settings: GeminiLiveSettings,
    plan: ContinuityPlan,
    previous_id: str | None,
    *,
    vad_mode: Literal["auto", "manual"] = "auto",
) -> dict[str, Any]:
    can_store = settings.capabilities.continuity != "none"
    params: dict[str, Any] = {
        "model": settings.model,
        "store": plan.store if can_store else False,
        "generation_config": {
            "audio_config": {
                "input_stream": "audio/pcm;rate=16000",
                "vad_mode": vad_mode,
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
    if previous_id and can_store:
        params["previous_interaction_id"] = previous_id
    elif plan.initial_input:
        if can_store:
            roles = {
                "user": "user_input",
                "assistant": "model_output",
                "developer": "system_input",
            }
            params["input"] = [
                {
                    "type": roles[msg.role],
                    "content": [{"type": "text", "text": msg.text}],
                }
                for msg in plan.initial_input
            ]
        else:
            # Assistant step syntax is undocumented on gemini-live-1; seed one block.
            params["input_mode"] = "silent"
            params["input"] = format_silent_history(plan.initial_input)
    return params
