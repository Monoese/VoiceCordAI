"""Provider identity, declared once.

Each `ProviderSpec` carries everything the bot needs to know about a provider:
its user-facing labels, the environment variables that configure it, how to
build its settings and manager, and which model catalog it belongs to. Session,
coordinator and UI code read these fields instead of branching on provider
names.

Layering: this module imports the provider packages, which import
`src.config`. `src.config` must never import this module.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

from src.ai_services.providers.gemini.config import GeminiRealtimeSettings
from src.ai_services.providers.gemini.manager import GeminiRealtimeManager
from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai.config import OpenAIRealtimeSettings
from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.audio.contracts import OutputPort
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.core.preferences import SessionPreferences
from src.core.tasks import DelegationMode, parse_delegation_mode

ProviderMode = Literal["turn", "live"]

# Minimum turn length for Turn providers; shorter activities are rejected or
# mis-handled upstream, so they are dropped locally.
TURN_MIN_MS = 100


def _no_validation(preferences: SessionPreferences | None = None) -> None:
    return None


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
    mode: ProviderMode
    vendor_label: str  # user-facing copy, e.g. "Google Gemini"
    key_env: str
    model_env: str
    api_key: Callable[[], str | None]
    factory: Callable[
        ..., Any
    ]  # factory(audio_playback_manager=..., service_config=...)
    build_config: Callable[
        [SessionPreferences | None], Any
    ]  # typed frozen settings, built fresh on every call
    validate: Callable[
        [SessionPreferences | None], None
    ]  # raises ConfigurationError; offline
    min_turn_ms: int | None
    catalog_models: Callable[[], tuple[str, ...]]
    catalog: CatalogEndpoint | None
    stored_retention_notice: str | None  # stored Live card copy
    supported_delegation_modes: frozenset[DelegationMode] = frozenset({"cloud"})
    # Card copy: removing the push-to-talk reaction sends, it does not hang up.
    manual_turns: bool = False

    def supports(self, mode: DelegationMode) -> bool:
        return mode in self.supported_delegation_modes

    def create(
        self, output: OutputPort, preferences: SessionPreferences | None = None
    ) -> Any:
        """Build a new manager with settings read from `Config` now."""
        if preferences and (
            preferences.provider_name != self.name
            or not self.supports(preferences.delegation_mode)
        ):
            raise ConfigurationError("Provider does not support requested preferences.")
        return self.factory(
            audio_playback_manager=output, service_config=self.build_config(preferences)
        )

    def is_usable(self) -> bool:
        return bool((self.api_key() or "").strip())


OPENAI = ProviderSpec(
    name="openai",
    mode="turn",
    vendor_label="OpenAI",
    key_env="OPENAI_API_KEY",
    model_env="OPENAI_REALTIME_MODEL_NAME",
    api_key=lambda: Config.OPENAI_API_KEY,
    factory=OpenAIRealtimeManager,
    build_config=lambda preferences=None: OpenAIRealtimeSettings.from_config(),
    validate=_no_validation,
    min_turn_ms=TURN_MIN_MS,
    catalog_models=lambda: (Config.OPENAI_REALTIME_MODEL_NAME,),
    catalog=OPENAI_CATALOG,
    stored_retention_notice=None,
)

OPENAI_LIVE = ProviderSpec(
    name="openai-live",
    mode="live",
    vendor_label="OpenAI",
    key_env="OPENAI_API_KEY",
    model_env="LIVE_MODEL",
    api_key=lambda: Config.OPENAI_API_KEY,
    factory=OpenAILiveProvider,
    build_config=OpenAILiveSettings.from_config,
    validate=lambda preferences=None: OpenAILiveSettings.from_config(
        preferences
    ).validate(),
    supported_delegation_modes=frozenset({"cloud", "local"}),
    min_turn_ms=None,
    catalog_models=lambda: (Config.LIVE_MODEL, Config.LIVE_BACKEND_MODEL),
    catalog=OPENAI_CATALOG,
    stored_retention_notice=(
        "**OpenAI retains session audio & transcripts (~30 days, non-deletable via API)** "
        "for server-side fork continuity"
    ),
)

GEMINI = ProviderSpec(
    name="gemini",
    mode="turn",
    vendor_label="Google Gemini",
    key_env="GEMINI_API_KEY",
    model_env="GEMINI_REALTIME_MODEL_NAME",
    api_key=lambda: Config.GEMINI_API_KEY,
    factory=GeminiRealtimeManager,
    build_config=lambda preferences=None: GeminiRealtimeSettings.from_config(),
    validate=_no_validation,
    min_turn_ms=TURN_MIN_MS,
    catalog_models=lambda: (Config.GEMINI_REALTIME_MODEL_NAME,),
    catalog=GEMINI_CATALOG,
    stored_retention_notice=None,
)

GEMINI_LIVE = ProviderSpec(
    name="gemini-live",
    mode="live",
    vendor_label="Google Gemini",
    key_env="GEMINI_API_KEY",
    model_env="GEMINI_LIVE_MODEL",
    api_key=lambda: Config.GEMINI_API_KEY,
    factory=GeminiLiveProvider,
    build_config=lambda preferences=None: GeminiLiveSettings.from_config(),
    validate=lambda preferences=None: GeminiLiveSettings.from_config().validate(),
    min_turn_ms=None,
    catalog_models=lambda: (Config.GEMINI_LIVE_MODEL,),
    catalog=GEMINI_CATALOG,
    stored_retention_notice=(
        "**Google Gemini retains session audio & transcripts** "
        "for server-side resumption continuity"
    ),
)

# Insertion order is user-visible (warnings, `/set` hints); keep it stable.
PROVIDERS: Mapping[str, ProviderSpec] = MappingProxyType(
    {spec.name: spec for spec in (OPENAI, OPENAI_LIVE, GEMINI, GEMINI_LIVE)}
)


def get_spec(
    name: str, specs: Mapping[str, ProviderSpec] = PROVIDERS
) -> ProviderSpec | None:
    return specs.get(name)


def usable_provider_names(specs: Mapping[str, ProviderSpec] = PROVIDERS) -> list[str]:
    """Providers whose API key is set, in registry order."""
    return [name for name, spec in specs.items() if spec.is_usable()]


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
    return resolve_preferences(
        spec, SessionPreferences(spec.name), Config.DELEGATION_MODE
    )[0]


def resolve_preferences(
    spec: ProviderSpec, current: SessionPreferences, requested_mode: str | None
) -> tuple[SessionPreferences, bool]:
    mode = (
        parse_delegation_mode(requested_mode)
        if requested_mode is not None
        else current.delegation_mode
    )
    fallback = (
        not spec.supports(mode) and requested_mode is None and spec.supports("cloud")
    )
    if fallback:
        mode = "cloud"
    if not spec.supports(mode):
        raise ConfigurationError(
            f"Unsupported DELEGATION_MODE for {spec.name}. Available: {', '.join(sorted(spec.supported_delegation_modes))}."
        )
    if mode == "local":
        Config.validate_local_tasks()
    return SessionPreferences(spec.name, mode), fallback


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
