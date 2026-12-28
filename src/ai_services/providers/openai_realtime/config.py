"""OpenAI Realtime conversation settings, frozen per provider."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self, cast

from src.ai_services.events import ContinuityMessage, ProviderCapabilities
from src.ai_services.group_prompt import with_voice_rules
from src.ai_services.local_tools import LOCAL_TOOLS, SHOW_TEXT
from src.config.config import Config
from src.core.preferences import SessionPreferences
from src.core.tasks import DelegationMode
from src.exceptions import AIConnectionError, ConfigurationError

if TYPE_CHECKING:
    from openai.types.realtime import (
        ConversationItemCreateEventParam,
        RealtimeAudioFormatsParam,
        RealtimeFunctionToolParam,
        RealtimeSessionCreateRequestParam,
    )

OPENAI_REALTIME_CAPABILITIES = ProviderCapabilities(
    input_format=(24000, 1),
    output_format=(24000, 1),
    turn_boundaries=True,
    interruption_signal="server_event",
    manual_turns=True,
)


@dataclass(frozen=True, slots=True)
class OpenAIRealtimeSettings:
    api_key: str | None = field(repr=False)
    model: str
    voice: str
    instructions: str = field(repr=False)
    preroll_max_ms: int
    start_timeout_s: float
    request_timeout_s: float
    websocket_base_url: str | None = None
    delegation_mode: DelegationMode = "cloud"

    @classmethod
    def from_config(cls, preferences: SessionPreferences | None = None) -> Self:
        return cls(
            api_key=Config.OPENAI_API_KEY,
            model=Config.OPENAI_REALTIME_MODEL_NAME,
            voice=Config.LIVE_VOICE,
            instructions=with_voice_rules(Config.SYSTEM_INSTRUCTION),
            preroll_max_ms=Config.LIVE_PREROLL_MAX_MS,
            start_timeout_s=Config.LIVE_START_TIMEOUT_S,
            request_timeout_s=Config.OPENAI_REQUEST_TIMEOUT,
            delegation_mode=preferences.delegation_mode if preferences else "cloud",
        )

    def validate(self) -> None:
        if not self.model.strip():
            raise ConfigurationError("OPENAI_REALTIME_MODEL_NAME must not be empty.")
        if not self.voice.strip():
            raise ConfigurationError("LIVE_VOICE must not be empty.")

    def session_params(self, manual: bool) -> RealtimeSessionCreateRequestParam:
        pcm: RealtimeAudioFormatsParam = {"type": "audio/pcm", "rate": 24000}
        params: RealtimeSessionCreateRequestParam = {
            "type": "realtime",
            "instructions": self.instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": pcm,
                    "transcription": {"model": "gpt-transcribe"},
                    "turn_detection": None
                    if manual
                    else {
                        "type": "server_vad",
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {"format": pcm, "voice": self.voice},
            },
        }
        params["tools"] = [cast("RealtimeFunctionToolParam", SHOW_TEXT)]
        if self.delegation_mode == "local":
            params["tools"].extend(
                cast("RealtimeFunctionToolParam", tool) for tool in LOCAL_TOOLS
            )
        return params


def validate_session_updated(session: dict[str, Any], manual: bool) -> None:
    audio = session.get("audio") or {}
    source = audio.get("input") or {}
    vad = source.get("turn_detection")
    if (
        session.get("type", "realtime") != "realtime"
        or session.get("output_modalities", ["audio"]) != ["audio"]
        or (source.get("transcription") or {}).get("model") != "gpt-transcribe"
        or "turn_detection" not in source
        or (manual and vad is not None)
        or (
            not manual
            and (
                not isinstance(vad, dict)
                or vad.get("type") != "server_vad"
                or vad.get("create_response", True) is not True
                or vad.get("interrupt_response", True) is not True
            )
        )
    ):
        raise AIConnectionError("Realtime session settings rejected.")
    for side in ("input", "output"):
        fmt = (audio.get(side) or {}).get("format")
        if fmt is None:
            continue
        if fmt.get("type") != "audio/pcm" or fmt.get("rate", 24000) != 24000:
            raise AIConnectionError("Realtime PCM format mismatch.")


def create_message(message: ContinuityMessage) -> ConversationItemCreateEventParam:
    if message.role == "assistant":
        return {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": message.text}],
            },
        }
    # Realtime has a system role for trusted instructions, no developer role.
    if message.role == "developer":
        return {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "system",
                "content": [{"type": "input_text", "text": message.text}],
            },
        }
    return {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": message.text}],
        },
    }
