"""Provider specs and typed settings for tests (real metadata, local-only keys)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_realtime.config import OpenAIRealtimeSettings
from src.ai_services.registry import PROVIDERS, ProviderSpec


def spec(
    provider: str,
    /,
    factory: Callable[..., Any] | None = None,
    settings: Any = None,
    **overrides: Any,
) -> ProviderSpec:
    """A real spec's metadata (labels, envs) with a test factory/settings."""
    base = PROVIDERS[provider]
    if factory is not None:
        overrides["factory"] = factory
    if settings is not None:
        overrides["build_config"] = lambda preferences=None: settings
    return dataclasses.replace(base, **overrides)


def specs(*items: ProviderSpec, **by_name: ProviderSpec) -> dict[str, ProviderSpec]:
    """A mutable name -> spec mapping.

    Positional specs are keyed by their own name; keyword names map underscores
    to dashes: `specs(spec("gemini"), openai_live=spec("openai-live", ...))`.
    """
    mapping = {item.name: item for item in items}
    mapping.update({name.replace("_", "-"): value for name, value in by_name.items()})
    return mapping


def _local(settings_cls: Any, overrides: dict[str, Any]) -> Any:
    """`settings_cls.from_config()` with a local-only key, then `overrides`."""
    return dataclasses.replace(
        settings_cls.from_config(), **{"api_key": "local-only", **overrides}
    )


def openai_realtime_settings(**overrides: Any) -> OpenAIRealtimeSettings:
    return _local(OpenAIRealtimeSettings, overrides)


def openai_live_settings(**overrides: Any) -> OpenAILiveSettings:
    return _local(OpenAILiveSettings, overrides)


def gemini_live_settings(**overrides: Any) -> GeminiLiveSettings:
    return _local(GeminiLiveSettings, overrides)


def gemini_settings(**overrides: Any) -> GeminiLiveSettings:
    """The manual `gemini` model."""
    values = {"api_key": "local-only", **overrides}
    return dataclasses.replace(GeminiLiveSettings.from_gemini_config(), **values)
