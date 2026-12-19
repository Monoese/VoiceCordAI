"""Provider specs for tests: real registry metadata with test factories and settings."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

from src.ai_services.registry import PROVIDERS, ProviderSpec


def spec(
    provider: str,
    /,
    factory: Callable[..., Any] | None = None,
    settings: Any = None,
    **overrides: Any,
) -> ProviderSpec:
    """A real spec's metadata (labels, envs, min_turn_ms) with a test factory/settings."""
    base = PROVIDERS[provider]
    if factory is not None:
        overrides["factory"] = factory
    if settings is not None:
        overrides["build_config"] = lambda: settings
    return dataclasses.replace(base, **overrides)


def specs(*items: ProviderSpec, **by_name: ProviderSpec) -> dict[str, ProviderSpec]:
    """A mutable name -> spec mapping.

    Positional specs are keyed by their own name; keyword names map underscores
    to dashes: `specs(spec("gemini"), openai_live=spec("openai-live", ...))`.
    """
    mapping = {item.name: item for item in items}
    mapping.update({name.replace("_", "-"): value for name, value in by_name.items()})
    return mapping
