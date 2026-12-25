"""Typed, frozen provider settings built from Config at call time.

The golden fingerprints include the OpenAI delegation mode. They
pin the fork/resumption continuity identity: if one changes, stored sessions
can no longer be continued after an upgrade.
"""

from __future__ import annotations

import dataclasses
from types import MappingProxyType

import pytest

from src.ai_services.providers.gemini_live.config import (
    GeminiLiveSettings,
    build_create_params,
)
from src.ai_services.providers.gemini_live.config import (
    compute_config_fingerprint as gemini_fingerprint,
)
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.ai_services.providers.openai_live.config import (
    OpenAILiveSettings,
    build_delegation_param,
)
from src.ai_services.providers.openai_live.config import (
    compute_config_fingerprint as openai_fingerprint,
)
from src.ai_services.events import ContinuityPlan
from src.config.config import Config
from src.exceptions import ConfigurationError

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
    "base, fingerprint, overrides",
    [
        pytest.param(base, fingerprint, overrides, id=f"{name}-{next(iter(overrides))}")
        for name, base, fingerprint, changes in (
            (
                "openai-live",
                OPENAI_LIVE_BASE,
                openai_fingerprint,
                (
                    {"enable_web_search": False},
                    {"speech_eagerness": ""},
                    {"safety_key_version": 2},
                    {"acknowledgement_delay_ms": 250},
                    {"delegation_mode": "local"},
                    {"tools": (LOOKUP_TOOL,)},
                    {"model": "another"},
                    {"instructions": "Talk a lot."},
                ),
            ),
            (
                "gemini-live",
                GEMINI_LIVE_BASE,
                gemini_fingerprint,
                (
                    {"enable_google_search": False},
                    {"voice": "Puck"},
                    {"tools": (LOOKUP_TOOL,)},
                    {"model": "another"},
                    {"instructions": "Talk a lot."},
                ),
            ),
        )
        for overrides in changes
    ],
)
def test_fingerprint_changes_with_everything_the_model_was_told(
    base, fingerprint, overrides
):
    assert fingerprint(dataclasses.replace(base, **overrides)) != fingerprint(base)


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
        OpenAILiveSettings,
        GeminiLiveSettings,
    ],
)
def test_settings_are_frozen_and_fresh_per_call(settings_cls):
    first, second = settings_cls.from_config(), settings_cls.from_config()
    assert first == second and first is not second
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.api_key = "mutated"


def test_from_config_reads_config_at_call_time(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "o-new")
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-new")
    monkeypatch.setattr(Config, "OPENAI_REQUEST_TIMEOUT", 3.5)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "g-new")
    monkeypatch.setattr(Config, "GEMINI_LIVE_ENABLE_GOOGLE_SEARCH", False)
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-new")
    monkeypatch.setattr(Config, "GEMINI_LIVE_VOICE", "Puck")
    openai = OpenAIRealtimeSettings.from_config()
    assert (openai.api_key, openai.model, openai.request_timeout_s) == (
        "o-new",
        "gpt-realtime-new",
        3.5,
    )
    assert OpenAILiveSettings.from_config().model == "gpt-live-new"
    gemini = GeminiLiveSettings.from_config()
    assert (gemini.api_key, gemini.voice) == ("g-new", "Puck")
    assert not gemini.enable_google_search


def test_openai_live_validate_rules():
    valid = dataclasses.replace(OPENAI_LIVE_BASE, api_key="sk-test")
    valid.validate()
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL is required"):
        dataclasses.replace(valid, backend_model="").validate()
    dataclasses.replace(valid, backend_model="", enable_web_search=False).validate()
    dataclasses.replace(valid, api_key="").validate()


def test_gemini_live_validate_rules():
    GEMINI_LIVE_BASE.validate()
    dataclasses.replace(GEMINI_LIVE_BASE, api_key=None).validate()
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
