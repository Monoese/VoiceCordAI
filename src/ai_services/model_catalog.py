"""Best-effort startup advice about configured models. Never changes selections."""

import asyncio
import re
from collections.abc import Iterable, Mapping

import httpx2 as httpx

from src.ai_services.registry import PROVIDERS, ProviderSpec, catalog_groups
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_VERSION = re.compile(r"(?<=-)\d+(?:\.\d+)*(?=-|$)")
_KEY_REFUSED = (400, 401, 403)  # Gemini answers 400 to an invalid key.


def _model_parts(name: str) -> tuple[str, tuple[int, ...], str, str]:
    date = _SNAPSHOT.search(name)
    snapshot = date.group() if date else ""
    base = name.removesuffix(snapshot)
    version = _VERSION.search(base)
    if not version:
        return base, (), "", snapshot
    numbers = tuple(map(int, version.group().split(".")))
    return base[: version.start()], numbers, base[version.end() :], snapshot


def find_newer_model(configured: str, available: Iterable[str]) -> str | None:
    """Compare numeric versions, keeping tier suffixes and snapshot pins intact."""
    prefix, version, suffix, snapshot = _model_parts(configured)
    best = (version, snapshot)
    newer = None
    for name in available:
        family, numbers, tier, date = _model_parts(name)
        if family != prefix or tier != suffix or bool(date) != bool(snapshot):
            continue
        if (numbers, date) > best:
            best = (numbers, date)
            newer = name
    return newer


async def _check_provider(
    provider: str,
    base_url: str,
    headers: dict[str, str],
    configured: tuple[str, ...],
    key_env: str,
    timeout_s: float,
) -> None:
    try:
        url = f"{base_url.rstrip('/')}/models"
        available = set()
        # Keep pagination within one startup budget. Never warn from a partial catalog.
        async with (
            httpx.AsyncClient(timeout=timeout_s) as client,
            asyncio.timeout(timeout_s),
        ):
            params = {}
            while True:
                response = await client.get(url, headers=headers, params=params)
                if response.status_code in _KEY_REFUSED:
                    logger.warning(
                        "%s refused the startup model check (HTTP %d). "
                        "Calls may fail; check %s.",
                        provider,
                        response.status_code,
                        key_env,
                    )
                    return
                response.raise_for_status()
                catalog = response.json()
                if provider == "OpenAI":
                    available.update(entry["id"] for entry in catalog["data"])
                    break
                available.update(
                    entry["name"].removeprefix("models/") for entry in catalog["models"]
                )
                if not (token := catalog.get("nextPageToken")):
                    break
                if token == params.get("pageToken"):
                    return
                params = {"pageToken": token}
        if not available or not all(
            isinstance(name, str) and name for name in available
        ):
            return
        for model in dict.fromkeys(configured):
            if not model:
                continue
            if model not in available:
                logger.warning(
                    "Configured %s model %s was not listed in the model catalog.",
                    provider,
                    model,
                )
            if newer := find_newer_model(model, available):
                logger.info(
                    "Newer %s model available: %s (currently configured: %s).",
                    provider,
                    newer,
                    model,
                )
    except Exception as exc:
        logger.debug("Model catalog check skipped (%s).", type(exc).__name__)


async def check_configured_models(
    *,
    timeout_s: float = 5.0,
    base_urls: Mapping[str, str] | None = None,
    specs: Mapping[str, ProviderSpec] = PROVIDERS,
) -> None:
    """Check each configured vendor catalog once, using credentials only in headers.

    `base_urls` overrides a catalog's base URL, keyed by its vendor label
    (``"OpenAI"``, ``"Gemini"``).
    """
    overrides = base_urls or {}
    await asyncio.gather(
        *(
            _check_provider(
                endpoint.vendor_label,
                overrides.get(endpoint.vendor_label) or endpoint.base_url,
                endpoint.auth_headers(api_key),
                models,
                endpoint.key_env,
                timeout_s,
            )
            for endpoint, api_key, models in catalog_groups(specs)
        )
    )
