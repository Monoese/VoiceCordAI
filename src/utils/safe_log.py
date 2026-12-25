"""The one sanctioned way to log an unexpected exception."""

import logging
import secrets
import traceback
from collections.abc import Callable
from pathlib import Path

from src.config.config import Config


def describe_error(exc: BaseException) -> str:
    """The exception type and where it was raised: file, line and function only."""
    ours = str(Config.BASE_DIR / "src")
    raised = own = ""
    for frame, line in traceback.walk_tb(exc.__traceback__):
        code = frame.f_code
        raised = f"{Path(code.co_filename).name}:{line} {code.co_name}"
        if code.co_filename.startswith(ours):
            own = raised
    places = dict.fromkeys(place for place in (own, raised) if place)
    name = type(exc).__name__
    return f"{name} at {' > '.join(places)}" if places else name


def log_unexpected(
    logger: logging.Logger,
    msg: str,
    *args: object,
    exc: BaseException,
    level: int = logging.WARNING,
) -> str:
    """Log `msg % args` plus the exception *type*, place and a reference id; never its text.

    The traceback (which can contain provider payloads or credentials) is attached
    only when the operator opted in with LOG_PROVIDER_CONTENT=1. Returns the ref id
    so callers can show it to users.
    """
    ref = secrets.token_hex(4)
    logger.log(
        level,
        msg + " (%s, ref=%s)",
        *args,
        describe_error(exc),
        ref,
        exc_info=exc if Config.LOG_PROVIDER_CONTENT else None,
        stacklevel=2,
    )
    return ref


def attempt_all(
    logger: logging.Logger,
    msg: str,
    *args: object,
    steps: tuple[Callable[[], object], ...],
) -> bool:
    """Run every cleanup step, even if one raises. False if any did."""
    complete = True
    for step in steps:
        try:
            step()
        except Exception as exc:
            complete = False
            log_unexpected(logger, msg, *args, exc=exc, level=logging.ERROR)
    return complete
