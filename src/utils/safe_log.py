"""The one sanctioned way to log an unexpected exception in bot/ai_services code."""

import logging
import secrets

from src.config.config import Config


def log_unexpected(
    logger: logging.Logger,
    msg: str,
    *args: object,
    exc: BaseException,
    level: int = logging.WARNING,
) -> str:
    """Log `msg % args` plus the exception *type* and a reference id; never its text.

    The traceback (which can contain provider payloads or credentials) is attached
    only when the operator opted in with LOG_PROVIDER_CONTENT=1. Returns the ref id
    so callers can show it to users.
    """
    ref = secrets.token_hex(4)
    logger.log(
        level,
        msg + " (%s, ref=%s)",
        *args,
        type(exc).__name__,
        ref,
        exc_info=exc if Config.LOG_PROVIDER_CONTENT else None,
        stacklevel=2,
    )
    return ref
