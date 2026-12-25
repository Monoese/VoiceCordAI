"""Find libopus where discord.py does not look for it."""

from __future__ import annotations

import discord

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Homebrew and MacPorts, and Linux without `ldconfig` or a compiler, which
# `ctypes.util.find_library` needs there.
_FALLBACKS = (
    "/opt/homebrew/lib/libopus.dylib",
    "/usr/local/lib/libopus.dylib",
    "/opt/local/lib/libopus.dylib",
    "libopus.so.0",
)


def _load_fallback() -> None:
    for candidate in _FALLBACKS:
        try:
            discord.opus.load_opus(candidate)
        except OSError:
            continue
        logger.info("Loaded libopus from %s.", candidate)
        return


def verify_opus_available() -> None:
    """Exercise both codec paths before accepting a Discord connection."""
    try:
        try:
            discord.opus.Encoder()
        except discord.opus.OpusNotLoaded:
            _load_fallback()
            discord.opus.Encoder()
        discord.opus.Decoder()
    except Exception as exc:
        raise RuntimeError(
            "Install libopus and make it visible to discord.py."
        ) from exc
