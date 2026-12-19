"""Typed, frozen provider settings built from Config at call time.

The golden fingerprints were captured from the dict-based
`compute_config_fingerprint` at 6155d28, before the settings refactor. They
pin the fork/resumption continuity identity: if one changes, stored sessions
can no longer be continued after an upgrade.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType
from unittest.mock import MagicMock, patch

import pytest

from src.ai_services.providers.gemini.config import GeminiRealtimeSettings
from src.ai_services.providers.gemini.manager import GeminiRealtimeManager
from src.ai_services.providers.gemini_live.config import (
    GeminiLiveSettings,
    build_create_params,
)
from src.ai_services.providers.gemini_live.config import (
    compute_config_fingerprint as gemini_fingerprint,
)
from src.ai_services.providers.openai.config import (
    OPENAI_SERVICE_INITIAL_SESSION_DATA,
    OpenAIRealtimeSettings,
)
from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
from src.ai_services.providers.openai_live.config import (
    OpenAILiveSettings,
    build_delegation_param,
)
from src.ai_services.providers.openai_live.config import (
    compute_config_fingerprint as openai_fingerprint,
)
from src.ai_services.events import ContinuityPlan
from src.config.config import Config
from src.exceptions import AIAuthenticationError, AIModelError, ConfigurationError

LOOKUP_TOOL = {"type": "function", "name": "lookup"}

OPENAI_LIVE_BASE = OpenAILiveSettings(
    api_key="k",
    model="gpt-live-1.2",
    speech_eagerness="medium",
    instructions="Be brief.",
    voice="marin",
    backend_model="gpt-6-luna",
    backend_reasoning_effort="low",
    enable_web_search=True,
    acknowledgement_delay_ms=0,
    safety_key_version=1,
)
GEMINI_LIVE_BASE = GeminiLiveSettings(
    api_key="k",
    model="gemini-live-duplex-1",
    instructions="Be brief.",
    voice="Kore",
    enable_google_search=True,
)


@pytest.mark.parametrize(
    "overrides, golden",
    [
        ({}, "0b6b46ccf6ca3483d0439efe8dc75a8a6aeca9aead492935ff8c019e181328c6"),
        (
            {
                "enable_web_search": False,
                "speech_eagerness": "",
                "safety_key_version": 2,
            },
            "ef007c4e997c3780624890f2bb56be434006571c32c48bb80c72e014a2add501",
        ),
        (
            {"tools": (LOOKUP_TOOL,), "acknowledgement_delay_ms": 250},
            "724398ca76e5b21ff54b85ce6063a2560a157cbde651bc027f6a411b2ddedd47",
        ),
    ],
)
def test_openai_live_fingerprint_golden(overrides, golden):
    settings = dataclasses.replace(OPENAI_LIVE_BASE, **overrides)
    assert openai_fingerprint(settings) == golden


@pytest.mark.parametrize(
    "overrides, golden",
    [
        ({}, "0008afdd17df0216ba71fb2ba950ff4293fc37041ca019556836557292ca0493"),
        (
            {"enable_google_search": False, "voice": "Puck"},
            "8955c92a12775dc762cc038fe0d3054a31d3057430b51b798f9d4d553b9bbeb3",
        ),
        (
            {"tools": (LOOKUP_TOOL,)},
            "652fc70d6e2f76c7e732daa7033fa95bb09449a50a18c6fed606f7f3a3fa5dd8",
        ),
    ],
)
def test_gemini_live_fingerprint_golden(overrides, golden):
    settings = dataclasses.replace(GEMINI_LIVE_BASE, **overrides)
    assert gemini_fingerprint(settings) == golden


def test_fingerprints_ignore_secrets_and_transport():
    rotated = dataclasses.replace(
        OPENAI_LIVE_BASE,
        api_key="rotated",
        safety_hmac_key=b"rotated",
        websocket_base_url="ws://127.0.0.1:1",
        websocket_connection_options=MappingProxyType({"proxy": None}),
        start_timeout_s=1.0,
    )
    assert openai_fingerprint(rotated) == openai_fingerprint(OPENAI_LIVE_BASE)
    moved = dataclasses.replace(
        GEMINI_LIVE_BASE, api_key="other", base_url="http://127.0.0.1:1"
    )
    assert gemini_fingerprint(moved) == gemini_fingerprint(GEMINI_LIVE_BASE)


@pytest.mark.parametrize(
    "settings_cls",
    [
        OpenAIRealtimeSettings,
        GeminiRealtimeSettings,
        OpenAILiveSettings,
        GeminiLiveSettings,
    ],
)
def test_settings_are_frozen_and_fresh_per_call(settings_cls):
    first, second = settings_cls.from_config(), settings_cls.from_config()
    assert first == second and first is not second
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.api_key = "mutated"


def test_turn_settings_nested_payloads_are_not_shared():
    first, second = (
        OpenAIRealtimeSettings.from_config(),
        OpenAIRealtimeSettings.from_config(),
    )
    first.initial_session_data["audio"]["input"]["turn_detection"] = {
        "type": "server_vad"
    }
    assert second.initial_session_data == OPENAI_SERVICE_INITIAL_SESSION_DATA
    assert (
        OPENAI_SERVICE_INITIAL_SESSION_DATA["audio"]["input"]["turn_detection"] is None
    )
    g1, g2 = GeminiRealtimeSettings.from_config(), GeminiRealtimeSettings.from_config()
    assert g1.live_connect_config is not g2.live_connect_config


def test_from_config_reads_config_at_call_time(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "o-new")
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-new")
    monkeypatch.setattr(Config, "OPENAI_REQUEST_TIMEOUT", 3.5)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "g-new")
    monkeypatch.setattr(Config, "GEMINI_ENABLE_GOOGLE_SEARCH", False)
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-new")
    monkeypatch.setattr(Config, "GEMINI_LIVE_VOICE", "Puck")
    openai = OpenAIRealtimeSettings.from_config()
    assert (openai.api_key, openai.model_name, openai.request_timeout) == (
        "o-new",
        "gpt-realtime-new",
        3.5,
    )
    gemini = GeminiRealtimeSettings.from_config()
    assert gemini.api_key == "g-new" and "tools" not in gemini.live_connect_config
    assert OpenAILiveSettings.from_config().model == "gpt-live-new"
    assert GeminiLiveSettings.from_config().voice == "Puck"


def test_openai_live_validate_rules():
    valid = dataclasses.replace(OPENAI_LIVE_BASE, api_key="sk-test")
    valid.validate()
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL is required"):
        dataclasses.replace(valid, backend_model="").validate()
    dataclasses.replace(valid, backend_model="", enable_web_search=False).validate()
    with pytest.raises(ConfigurationError) as info:
        dataclasses.replace(valid, api_key="").validate()
    assert (
        info.value.message
        == "OPENAI_API_KEY is required for openai-live. See .env.example."
    )


def test_gemini_live_validate_rules():
    GEMINI_LIVE_BASE.validate()
    with pytest.raises(ConfigurationError) as info:
        dataclasses.replace(GEMINI_LIVE_BASE, api_key=None).validate()
    assert (
        info.value.message
        == "GEMINI_API_KEY is required for gemini-live. See .env.example."
    )
    with pytest.raises(ConfigurationError, match="GEMINI_LIVE_MODEL must not be empty"):
        dataclasses.replace(GEMINI_LIVE_BASE, model="").validate()


def test_delegation_and_create_params_take_settings():
    delegation = build_delegation_param(
        dataclasses.replace(OPENAI_LIVE_BASE, tools=(LOOKUP_TOOL,))
    )
    assert delegation is not None
    assert delegation["responses"]["tools"] == [LOOKUP_TOOL, {"type": "web_search"}]
    assert (
        build_delegation_param(
            dataclasses.replace(OPENAI_LIVE_BASE, enable_web_search=False)
        )
        is None
    )
    params = build_create_params(GEMINI_LIVE_BASE, ContinuityPlan("fresh"), None)
    assert params["model"] == "gemini-live-duplex-1"
    assert params["system_instruction"] == "Be brief."
    assert params["tools"] == [{"type": "google_search"}]


@pytest.mark.parametrize(
    "manager_cls, settings_cls, patch_target, fmt",
    [
        (
            OpenAIRealtimeManager,
            OpenAIRealtimeSettings,
            "src.ai_services.providers.openai.manager.AsyncOpenAI",
            ((24000, 1), (24000, 1)),
        ),
        (
            GeminiRealtimeManager,
            GeminiRealtimeSettings,
            "src.ai_services.providers.gemini.manager.genai.Client",
            ((16000, 1), (24000, 1)),
        ),
    ],
)
def test_turn_managers_read_typed_settings(
    manager_cls, settings_cls, patch_target, fmt
):
    settings = dataclasses.replace(settings_cls.from_config(), api_key="local-only")
    with patch(patch_target):
        manager = manager_cls(MagicMock(), settings)
    assert (manager.processing_audio_format, manager.response_audio_format) == fmt
    with patch(patch_target), pytest.raises(AIAuthenticationError):
        manager_cls(MagicMock(), dataclasses.replace(settings, api_key=""))
    with patch(patch_target), pytest.raises(AIModelError):
        manager_cls(MagicMock(), dataclasses.replace(settings, model_name=""))
