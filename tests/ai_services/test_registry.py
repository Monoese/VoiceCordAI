"""ProviderSpec registry: identity declared once, settings read at call time."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from src.ai_services import registry
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.ai_services.providers.openai_realtime.provider import OpenAIRealtimeProvider
from src.ai_services.registry import (
    GEMINI,
    GEMINI_LIVE,
    OPENAI,
    OPENAI_LIVE,
    PROVIDERS,
    catalog_groups,
    get_spec,
    load_usable_providers,
    usable_provider_names,
    validate_selected_provider,
)
from src.config.config import Config
from src.exceptions import ConfigurationError
from tests.support.providers import spec, specs


@pytest.mark.parametrize(
    "provider, name, vendor, key_env, model_env, factory, catalog_vendor",
    [
        (
            OPENAI,
            "openai",
            "OpenAI",
            "OPENAI_API_KEY",
            "OPENAI_REALTIME_MODEL_NAME",
            OpenAIRealtimeProvider,
            "OpenAI",
        ),
        (
            OPENAI_LIVE,
            "openai-live",
            "OpenAI",
            "OPENAI_API_KEY",
            "LIVE_MODEL",
            OpenAILiveProvider,
            "OpenAI",
        ),
        (
            GEMINI,
            "gemini",
            "Google Gemini",
            "GEMINI_API_KEY",
            "GEMINI_REALTIME_MODEL_NAME",
            GeminiLiveProvider,
            "Gemini",
        ),
        (
            GEMINI_LIVE,
            "gemini-live",
            "Google Gemini",
            "GEMINI_API_KEY",
            "GEMINI_LIVE_MODEL",
            GeminiLiveProvider,
            "Gemini",
        ),
    ],
)
def test_spec_metadata(
    provider,
    name,
    vendor,
    key_env,
    model_env,
    factory,
    catalog_vendor,
):
    assert (
        provider.name == name
        and PROVIDERS[name] is provider
        and get_spec(name) is provider
    )
    assert provider.vendor_label == vendor
    assert provider.key_env == key_env
    assert provider.model_env == model_env
    assert provider.load() is factory
    assert isinstance(provider.create(Mock()), factory)
    assert (
        provider.catalog is not None and provider.catalog.vendor_label == catalog_vendor
    )
    if not provider.manual_turns:
        assert (
            provider.stored_retention_notice
            and vendor in provider.stored_retention_notice
        )
    else:
        assert provider.stored_retention_notice is None


def test_only_providers_with_a_key_are_loaded_at_startup():
    loaded = []

    def item(name, key):
        return spec(name, api_key=lambda: key, load=lambda: loaded.append(name))

    load_usable_providers(
        specs(item("openai", "k"), item("gemini", " "), item("gemini-live", None))
    )
    assert loaded == ["openai"]


def test_registry_order_and_immutability():
    assert list(PROVIDERS) == ["openai", "openai-live", "gemini", "gemini-live"]
    assert get_spec("bogus") is None
    with pytest.raises(TypeError):
        PROVIDERS["bogus"] = OPENAI  # type: ignore[index]


@pytest.mark.parametrize(
    "openai_key, gemini_key, expected",
    [
        ("o", "g", ["openai", "openai-live", "gemini", "gemini-live"]),
        (None, "g", ["gemini", "gemini-live"]),
        ("o", "  ", ["openai", "openai-live"]),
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
        "Must be one of: gemini, gemini-live, openai, openai-live"
    )


@pytest.mark.parametrize("provider", PROVIDERS)
def test_missing_key_warns_at_startup_and_blocks_live_readiness(monkeypatch, provider):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", provider)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    validate_selected_provider(provider)
    selected = PROVIDERS[provider]
    assert selected.key_env in registry.startup_warnings()[0]
    with pytest.raises(ConfigurationError, match=selected.key_env):
        selected.create(Mock()).validate_ready()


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
    assert "Usable providers: openai, openai-live." in warnings[0]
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
    custom = spec("openai", factory=factory, build_config=build)
    output = Mock()
    first, second = custom.create(output), custom.create(output)
    assert first["audio_playback_manager"] is output
    assert first["service_config"] is built[0]
    assert second["service_config"] is built[1]
    assert first["service_config"] is not second["service_config"]


@pytest.mark.parametrize("provider", list(PROVIDERS.values()), ids=list(PROVIDERS))
def test_real_specs_build_distinct_settings_per_call(provider):
    assert provider.build_config() is not provider.build_config()


@pytest.mark.parametrize("provider", list(PROVIDERS.values()), ids=list(PROVIDERS))
def test_card_and_provider_agree(provider):
    """The card speaks before a provider exists, so the spec repeats two facts."""
    capabilities = provider.create(Mock()).capabilities
    assert capabilities.manual_turns == provider.manual_turns
    assert (capabilities.continuity != "none") == bool(provider.stored_retention_notice)


def test_live_settings_follow_config_changes(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "new-key")
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-9")
    captured = {}
    custom = spec("openai-live", factory=lambda **kw: captured.update(kw))
    custom.create(Mock())
    assert captured["service_config"].api_key == "new-key"
    assert captured["service_config"].model == "gpt-live-9"


def test_catalog_groups_one_call_per_vendor_with_usable_keys(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "o-key")
    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(Config, "OPENAI_REALTIME_MODEL_NAME", "gpt-realtime-x")
    monkeypatch.setattr(Config, "LIVE_MODEL", "gpt-live-x")
    monkeypatch.setattr(Config, "LIVE_BACKEND_MODEL", "gpt-realtime-x")
    (group,) = catalog_groups()
    endpoint, key, models = group
    assert endpoint.vendor_label == "OpenAI" and key == "o-key"
    assert models == ("gpt-realtime-x", "gpt-live-x")  # de-duplicated, order kept
    assert endpoint.auth_headers(key) == {"Authorization": "Bearer o-key"}

    monkeypatch.setattr(Config, "GEMINI_API_KEY", "g-key")
    groups = {endpoint.vendor_label: (k, m) for endpoint, k, m in catalog_groups()}
    assert set(groups) == {"OpenAI", "Gemini"}
    assert groups["Gemini"][0] == "g-key"
    assert registry.GEMINI_CATALOG.auth_headers("g-key") == {"x-goog-api-key": "g-key"}

    only_live = specs(spec("gemini-live"))
    ((endpoint, _key, models),) = catalog_groups(only_live)
    assert endpoint.vendor_label == "Gemini" and models == (Config.GEMINI_LIVE_MODEL,)
