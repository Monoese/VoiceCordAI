"""Typed, frozen provider settings built from Config at call time."""

from __future__ import annotations

import dataclasses

import pytest

from src.ai_services.providers.gemini_live.config import (
    GeminiLiveSettings,
    build_create_params,
)
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.ai_services.providers.openai_live.config import (
    OpenAILiveSettings,
    build_delegation_param,
    effective_instructions,
)
from src.ai_services.local_tools import LOCAL_TOOLS, SHOW_TEXT
from src.core.preferences import SessionPreferences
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
)
GEMINI_LIVE_BASE = GeminiLiveSettings(
    api_key="k",
    model="gemini-live-duplex-1",
    instructions="Be brief.",
    voice="Kore",
    enable_google_search=True,
)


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
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL is required"):
        dataclasses.replace(valid, backend_model="", enable_web_search=False).validate()
    dataclasses.replace(valid, api_key="").validate()


def test_gemini_live_validate_rules():
    GEMINI_LIVE_BASE.validate()
    dataclasses.replace(GEMINI_LIVE_BASE, api_key=None).validate()
    with pytest.raises(ConfigurationError, match="GEMINI_LIVE_MODEL must not be empty"):
        dataclasses.replace(GEMINI_LIVE_BASE, model="").validate()


@pytest.mark.parametrize("mode", ["cloud", "local"])
@pytest.mark.parametrize("search", [False, True])
def test_the_live_model_is_told_exactly_what_its_backend_can_do(mode, search):
    settings = dataclasses.replace(
        OPENAI_LIVE_BASE, delegation_mode=mode, enable_web_search=search
    )
    told = effective_instructions(settings)
    backend = build_delegation_param(settings)["responses"]
    tools = backend["tools"]
    assert "Behind you works a backend" in told
    interruption = told.split("Interruption policy:\n")[1].split("\n\n")[0]
    assert "Task commentary is never urgent, and" in interruption
    assert "only once they have clearly finished" in interruption
    assert ("only get a short note" in told) is (mode == "local")
    instructions = backend["instructions"]
    assert (
        "You are the backend" in instructions
        and "Speak the short version" not in instructions
    )
    assert "A fact that fits in a sentence or two needs no post." in instructions
    assert ("source as a Markdown link with the full address" in instructions) is search
    assert ("Never use citation markers there." in instructions) is search
    assert ("Don't post or repeat them" in instructions) is (mode == "local")
    assert "relay the tool's reply and any result" not in instructions
    assert ("even if the answer is one word" in told) is (mode == "local")
    assert ("put the question to the people" in told) is (mode == "local")
    assert ("People also give Pi tasks in text" in told) is (mode == "local")
    assert ("call read_task without a number first" in backend["instructions"]) is (
        mode == "local"
    )
    assert ("send it with tell_task at once" in backend["instructions"]) is (
        mode == "local"
    )
    assert told.startswith("Be brief.\n\n")
    assert [line.split(":")[0] for line in told.splitlines() if line[:2] == "- "] == [
        "- show_text",
        *(["- Web search"] if search else []),
        *(["- run_task", "- tell_task", "- read_task"] if mode == "local" else []),
    ]
    assert len(tools) == 1 + search + 3 * (mode == "local")
    assert "never conclude from them" in told  # A call in another mode came before.


def test_only_manual_gemini_offers_local_tools():
    local = SessionPreferences("gemini", "local")
    assert GeminiLiveSettings.from_gemini_config(local).tools == LOCAL_TOOLS
    assert not GeminiLiveSettings.from_gemini_config().tools
    assert not GeminiLiveSettings.from_config(local).tools


def test_delegation_and_create_params_take_settings():
    delegation = build_delegation_param(
        dataclasses.replace(OPENAI_LIVE_BASE, tools=(LOOKUP_TOOL,))
    )
    assert delegation["responses"]["tools"] == [
        SHOW_TEXT,
        LOOKUP_TOOL,
        {"type": "web_search"},
    ]
    no_search = build_delegation_param(
        dataclasses.replace(OPENAI_LIVE_BASE, enable_web_search=False)
    )
    assert no_search["responses"]["tools"] == [SHOW_TEXT]
    params = build_create_params(GEMINI_LIVE_BASE, ())
    assert params["model"] == "gemini-live-duplex-1"
    assert params["system_instruction"] == "Be brief."
    assert params["tools"] == [{"type": "google_search"}, SHOW_TEXT]
