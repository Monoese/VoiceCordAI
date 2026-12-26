"""Provider identity, declared once.

Each `ProviderSpec` carries everything the bot needs to know about a provider:
its user-facing labels, the environment variables that configure it, how to
build its settings and manager, and which model catalog it belongs to. Session,
coordinator and UI code read these fields instead of branching on provider
names.

Layering: this module imports the provider packages, which import
`src.config`. `src.config` must never import this module.

A vendor SDK takes up to 50 MB and a quarter of a second to import, so a
provider's code is loaded only at startup, and only when its key is set.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Any

from src.ai_services.interface import LiveProvider
from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.core.preferences import SessionPreferences
from src.core.tasks import parse_delegation_mode


@dataclass(frozen=True, slots=True)
class CatalogEndpoint:
    """One vendor model catalog; the startup catalog check groups specs by it."""

    vendor_label: str
    base_url: str
    key_env: str
    auth_headers: Callable[[str], dict[str, str]]


OPENAI_CATALOG = CatalogEndpoint(
    vendor_label="OpenAI",
    base_url="https://api.openai.com/v1",
    key_env="OPENAI_API_KEY",
    auth_headers=lambda key: {"Authorization": f"Bearer {key}"},
)
GEMINI_CATALOG = CatalogEndpoint(
    vendor_label="Gemini",
    base_url="https://generativelanguage.googleapis.com/v1beta",
    key_env="GEMINI_API_KEY",
    auth_headers=lambda key: {"x-goog-api-key": key},
)


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    """Everything the bot knows about one provider, read at call time."""

    name: str
    vendor_label: str  # user-facing copy, e.g. "Google Gemini"
    key_env: str
    model_env: str
    api_key: Callable[[], str | None]
    factory: Callable[..., LiveProvider]  # factory(service_config=...)
    load: Callable[[], object]  # Imports the vendor SDK. Blocks.
    build_config: Callable[
        [SessionPreferences | None], Any
    ]  # typed frozen settings, built fresh on every call
    validate: Callable[
        [SessionPreferences | None], None
    ]  # raises ConfigurationError; offline
    catalog_models: Callable[[], tuple[str, ...]]
    catalog: CatalogEndpoint | None
    stored_retention_notice: str | None  # stored Live card copy
    # Push-to-talk asks one question. Without it the model holds one call that
    # everybody shares, and a mixed voice cannot prove who asks for a local task.
    manual_turns: bool = False

    def create(self, preferences: SessionPreferences | None = None) -> LiveProvider:
        """Build a new manager with settings read from `Config` now."""
        if preferences and preferences.provider_name != self.name:
            raise ConfigurationError("Preferences belong to another provider.")
        return self.factory(service_config=self.build_config(preferences))

    def is_usable(self) -> bool:
        return bool((self.api_key() or "").strip())


def _build(
    load: Callable[[], Callable[..., LiveProvider]], *, service_config: Any
) -> LiveProvider:
    if not (service_config.api_key or "").strip():
        # Not left to the provider: loading its SDK takes 200 ms and 60 MB.
        raise ConfigurationError("The API key is missing.")
    return load()(service_config=service_config)


def _openai_realtime() -> type[LiveProvider]:
    from src.ai_services.providers.openai_realtime.provider import (
        OpenAIRealtimeProvider,
    )

    return OpenAIRealtimeProvider


def _openai_live() -> type[LiveProvider]:
    from src.ai_services.providers.openai_live.provider import OpenAILiveProvider

    return OpenAILiveProvider


def _gemini_live() -> type[LiveProvider]:
    from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider

    return GeminiLiveProvider


OPENAI = ProviderSpec(
    name="openai",
    vendor_label="OpenAI",
    key_env="OPENAI_API_KEY",
    model_env="OPENAI_REALTIME_MODEL_NAME",
    api_key=lambda: Config.OPENAI_API_KEY,
    factory=partial(_build, _openai_realtime),
    load=_openai_realtime,
    build_config=OpenAIRealtimeSettings.from_config,
    validate=lambda preferences=None: OpenAIRealtimeSettings.from_config(
        preferences
    ).validate(),
    manual_turns=True,
    catalog_models=lambda: (Config.OPENAI_REALTIME_MODEL_NAME,),
    catalog=OPENAI_CATALOG,
    stored_retention_notice=None,
)

OPENAI_LIVE = ProviderSpec(
    name="openai-live",
    vendor_label="OpenAI",
    key_env="OPENAI_API_KEY",
    model_env="LIVE_MODEL",
    api_key=lambda: Config.OPENAI_API_KEY,
    factory=partial(_build, _openai_live),
    load=_openai_live,
    build_config=OpenAILiveSettings.from_config,
    validate=lambda preferences=None: OpenAILiveSettings.from_config(
        preferences
    ).validate(),
    catalog_models=lambda: (Config.LIVE_MODEL, Config.LIVE_BACKEND_MODEL),
    catalog=OPENAI_CATALOG,
    stored_retention_notice=(
        "**OpenAI keeps the audio & transcripts for about 30 days** "
        "(they can't be deleted through the API)"
    ),
)

GEMINI = ProviderSpec(
    name="gemini",
    vendor_label="Google Gemini",
    key_env="GEMINI_API_KEY",
    model_env="GEMINI_REALTIME_MODEL_NAME",
    api_key=lambda: Config.GEMINI_API_KEY,
    factory=partial(_build, _gemini_live),
    load=_gemini_live,
    build_config=GeminiLiveSettings.from_gemini_config,
    validate=lambda preferences=None: GeminiLiveSettings.from_gemini_config(
        preferences
    ).validate(),
    manual_turns=True,
    catalog_models=lambda: (Config.GEMINI_REALTIME_MODEL_NAME,),
    catalog=GEMINI_CATALOG,
    stored_retention_notice=None,
)

GEMINI_LIVE = ProviderSpec(
    name="gemini-live",
    vendor_label="Google Gemini",
    key_env="GEMINI_API_KEY",
    model_env="GEMINI_LIVE_MODEL",
    api_key=lambda: Config.GEMINI_API_KEY,
    factory=partial(_build, _gemini_live),
    load=_gemini_live,
    build_config=GeminiLiveSettings.from_config,
    validate=lambda preferences=None: GeminiLiveSettings.from_config(
        preferences
    ).validate(),
    catalog_models=lambda: (Config.GEMINI_LIVE_MODEL,),
    catalog=GEMINI_CATALOG,
    stored_retention_notice=None,
)

# Insertion order is user-visible (warnings, `/set` hints); keep it stable.
PROVIDERS: Mapping[str, ProviderSpec] = MappingProxyType(
    {spec.name: spec for spec in (OPENAI, OPENAI_LIVE, GEMINI, GEMINI_LIVE)}
)


NO_LOCAL_TASKS = "Local tasks don't work in a call that everybody shares."


def usable_provider_names(specs: Mapping[str, ProviderSpec] = PROVIDERS) -> list[str]:
    """Providers whose API key is set, in registry order."""
    return [name for name, spec in specs.items() if spec.is_usable()]


def load_usable_providers(specs: Mapping[str, ProviderSpec] = PROVIDERS) -> None:
    """Import now what `/set` may need later, not in the middle of a call."""
    for spec in specs.values():
        if spec.is_usable():
            spec.load()


def validate_selected_provider(
    name: str, specs: Mapping[str, ProviderSpec] = PROVIDERS
) -> None:
    """Validate provider selection and structural settings independently of credentials."""
    spec = specs.get(name)
    if spec is None:
        raise ConfigurationError(
            f"Unsupported AI_SERVICE_PROVIDER: '{name}'. "
            f"Must be one of: {', '.join(sorted(specs))}"
        )
    spec.validate(default_preferences(spec))


def default_preferences(spec: ProviderSpec) -> SessionPreferences:
    configured = SessionPreferences(
        spec.name, parse_delegation_mode(Config.DELEGATION_MODE)
    )
    return resolve_preferences(spec, configured, None)


def resolve_preferences(
    spec: ProviderSpec, current: SessionPreferences, requested_mode: str | None
) -> SessionPreferences:
    """`requested_mode` is an explicit wish. What was set before is only kept if it can be."""
    mode = (
        parse_delegation_mode(requested_mode)
        if requested_mode is not None
        else current.delegation_mode
    )
    if mode == "local" and not spec.manual_turns:
        if requested_mode is not None:
            raise ConfigurationError(NO_LOCAL_TASKS)
        mode = "cloud"
    if mode == "local":
        Config.validate_local_tasks()
    return SessionPreferences(spec.name, mode)


def startup_warnings(specs: Mapping[str, ProviderSpec] = PROVIDERS) -> list[str]:
    """Missing-key warning for the default provider first, then `Config` warnings."""
    warnings = []
    provider = Config.AI_SERVICE_PROVIDER
    spec = specs.get(provider)
    usable = usable_provider_names(specs)
    if spec is not None and provider not in usable:
        warnings.append(
            f"AI_SERVICE_PROVIDER={provider} needs {spec.key_env}, "
            f"which is not set. {Config.COMMAND_PREFIX}connect will fail. "
            f"Usable providers: {', '.join(usable) or 'none'}."
        )
    if (
        spec is not None
        and not spec.manual_turns
        and parse_delegation_mode(Config.DELEGATION_MODE) == "local"
    ):
        warnings.append(
            f"DELEGATION_MODE=local has no effect on {provider}: {NO_LOCAL_TASKS}"
        )
    warnings.extend(Config.startup_warnings())
    return warnings


def catalog_groups(
    specs: Mapping[str, ProviderSpec] = PROVIDERS,
) -> list[tuple[CatalogEndpoint, str, tuple[str, ...]]]:
    """(endpoint, api_key, models) for each catalog with at least one usable spec."""
    keys: dict[CatalogEndpoint, str] = {}
    models: defaultdict[CatalogEndpoint, list[str]] = defaultdict(list)
    for spec in specs.values():
        if spec.catalog is None or not spec.is_usable():
            continue
        keys.setdefault(spec.catalog, spec.api_key() or "")
        models[spec.catalog].extend(spec.catalog_models())
    return [
        (endpoint, key, tuple(dict.fromkeys(models[endpoint])))
        for endpoint, key in keys.items()
    ]
