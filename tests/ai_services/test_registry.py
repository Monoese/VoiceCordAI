"""ProviderSpec registry: identity declared once, settings read at call time."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from src.ai_services import registry
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.ai_services.registry import (
    GEMINI_LIVE,
    OPENAI_LIVE,
    PROVIDERS,
    load_usable_providers,
    usable_provider_names,
    validate_selected_provider,
)
from src.config.config import Config
from src.exceptions import ConfigurationError
from tests.support.providers import spec, specs


@pytest.mark.parametrize(
    "provider, name, vendor, key_env, model_env, factory",
    [
        (
            OPENAI_LIVE,
            "openai-live",
            "OpenAI",
            "OPENAI_API_KEY",
            "LIVE_MODEL",
            OpenAILiveProvider,
        ),
        (
            GEMINI_LIVE,
            "gemini-live",
            "Google Gemini",
            "GEMINI_API_KEY",
            "GEMINI_LIVE_MODEL",
            GeminiLiveProvider,
        ),
    ],
)
def test_spec_metadata(
    monkeypatch,
    provider,
    name,
    vendor,
    key_env,
    model_env,
    factory,
):
    assert provider.name == name and PROVIDERS[name] is provider
    assert provider.vendor_label == vendor
    assert provider.key_env == key_env
    assert provider.model_env == model_env
    assert provider.load() is factory
    monkeypatch.setattr(Config, key_env, "a-key")
    assert isinstance(provider.create(), factory)


def test_only_providers_with_a_key_are_loaded_at_startup():
    loaded = []

    def item(name, key):
        return spec(name, api_key=lambda: key, load=lambda: loaded.append(name))

    load_usable_providers(specs(item("openai-live", "k"), item("gemini-live", " ")))
    assert loaded == ["openai-live"]


def test_registry_order_and_immutability():
    assert list(PROVIDERS) == ["openai-live", "gemini-live"]
    with pytest.raises(TypeError):
        PROVIDERS["bogus"] = OPENAI_LIVE  # type: ignore[index]


@pytest.mark.parametrize(
    "openai_key, gemini_key, expected",
    [
        ("o", "g", ["openai-live", "gemini-live"]),
        (None, "g", ["gemini-live"]),
        ("o", "  ", ["openai-live"]),
        (None, None, []),
    ],
)
def test_usable_provider_names_follow_registry_order(
    monkeypatch, openai_key, gemini_key, expected
):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", openai_key)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", gemini_key)
    assert usable_provider_names() == expected


def test_validate_selected_provider_rejects_unknown_name():
    with pytest.raises(ConfigurationError) as info:
        validate_selected_provider("bogus")
    assert info.value.message == (
        "Unsupported AI_SERVICE_PROVIDER: 'bogus'. "
        "Must be one of: gemini-live, openai-live"
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_missing_key_warns_at_startup_and_blocks_live_readiness(monkeypatch, provider):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", provider)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    validate_selected_provider(provider)
    selected = PROVIDERS[provider]
    assert selected.key_env in registry.startup_warnings()[0]
    with pytest.raises(ConfigurationError, match="API key is missing"):
        selected.create()


def test_invalid_live_model_fails_at_startup_even_without_key(monkeypatch):
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(Config, "GEMINI_LIVE_MODEL", "")
    with pytest.raises(ConfigurationError, match="GEMINI_LIVE_MODEL must not be empty"):
        validate_selected_provider("gemini-live")


def test_startup_warnings_never_contain_key_values(monkeypatch):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "gemini-live")
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "sk-SECRET-openai")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(Config, "LIVE_PREROLL_MAX_MS", 1)
    warnings = registry.startup_warnings()
    assert warnings[0].startswith(
        "AI_SERVICE_PROVIDER=gemini-live needs GEMINI_API_KEY"
    )
    assert "Usable providers: openai-live." in warnings[0]
    assert "LIVE_PREROLL_MAX_MS" in warnings[1]
    assert not any("SECRET" in warning for warning in warnings)

    monkeypatch.setattr(Config, "GEMINI_API_KEY", "g-SECRET")
    monkeypatch.setattr(Config, "LIVE_PREROLL_MAX_MS", 10_000)
    assert registry.startup_warnings() == []


def test_create_builds_config_per_call():
    built = []

    def build(preferences):
        built.append({"n": len(built)})
        return built[-1]

    factory = Mock(side_effect=lambda **kw: kw)
    custom = spec("openai-live", factory=factory, build_config=build)
    first, second = custom.create(), custom.create()
    assert first["service_config"] is built[0]
    assert second["service_config"] is built[1]
    assert first["service_config"] is not second["service_config"]


@pytest.mark.parametrize("provider", list(PROVIDERS.values()), ids=list(PROVIDERS))
def test_real_specs_build_distinct_settings_per_call(provider):
    assert provider.build_config() is not provider.build_config()


@pytest.mark.parametrize("provider", list(PROVIDERS.values()), ids=list(PROVIDERS))
def test_card_and_provider_agree(monkeypatch, provider):
    """The card speaks before a provider exists, so the spec repeats the mode."""
    monkeypatch.setattr(Config, provider.key_env, "a-key")
    capabilities = provider.create().capabilities
    assert capabilities.announces_results == provider.local_tasks


def test_live_settings_follow_config_changes(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "new-key")
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-9")
    captured = {}
    custom = spec("openai-live", factory=lambda **kw: captured.update(kw))
    custom.create()
    assert captured["service_config"].api_key == "new-key"
    assert captured["service_config"].model == "gpt-live-9"


@pytest.mark.parametrize("name", ["openai", "gemini"])
def test_removed_model_needs_an_explicit_choice(name):
    with pytest.raises(ConfigurationError) as error:
        validate_selected_provider(name)
    assert (
        error.value.message
        == f"AI_SERVICE_PROVIDER={name} was removed. Use {name}-live."
    )
    assert name not in PROVIDERS
