"""Best-effort startup advice about configured models. Never changes selections."""

import asyncio
import re
from collections.abc import Iterable

import httpx2 as httpx

from src.ai_services.providers.gemini.config import GEMINI_REALTIME_MODEL_NAME
from src.ai_services.providers.openai.config import OPENAI_REALTIME_MODEL_NAME
from src.config.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)

_SNAPSHOT = re.compile(r"-\d{4}-\d{2}-\d{2}$")
_VERSION = re.compile(r"(?<=-)\d+(?:\.\d+)*(?=-|$)")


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
    openai_base_url: str | None = None,
    gemini_base_url: str | None = None,
) -> None:
    """Check each configured vendor independently, using credentials only in headers."""
    checks = []
    if Config.OPENAI_API_KEY:
        checks.append(
            _check_provider(
                "OpenAI",
                openai_base_url or "https://api.openai.com/v1",
                {"Authorization": f"Bearer {Config.OPENAI_API_KEY}"},
                (
                    Config.LIVE_MODEL,
                    OPENAI_REALTIME_MODEL_NAME,
                    Config.LIVE_BACKEND_MODEL,
                ),
                timeout_s,
            )
        )
    if Config.GEMINI_API_KEY:
        checks.append(
            _check_provider(
                "Gemini",
                gemini_base_url or "https://generativelanguage.googleapis.com/v1beta",
                {"x-goog-api-key": Config.GEMINI_API_KEY},
                (Config.GEMINI_LIVE_MODEL, GEMINI_REALTIME_MODEL_NAME),
                timeout_s,
            )
        )
    await asyncio.gather(*checks)
