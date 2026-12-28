"""The one sanctioned way to log an unexpected exception."""

import logging
import re
import secrets
import traceback
from collections.abc import Callable
from pathlib import Path

import discord

from src.config.config import Config


SAFE_CODE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")


def safe_code(value: object, default: str) -> str:
    """A vendor's error code, unless it is anything but a code: that may be content."""
    is_code = isinstance(value, str) and SAFE_CODE.fullmatch(value)
    return str(value) if is_code else default


def describe_error(exc: BaseException) -> str:
    """The exception type and where it was raised: file, line and function only.

    Discord's own numbers say why it refused, for example 403 and 50013.
    """
    ours = str(Config.BASE_DIR / "src")
    raised = own = ""
    for frame, line in traceback.walk_tb(exc.__traceback__):
        code = frame.f_code
        raised = f"{Path(code.co_filename).name}:{line} {code.co_name}"
        if code.co_filename.startswith(ours):
            own = raised
    places = dict.fromkeys(place for place in (own, raised) if place)
    name = type(exc).__name__
    if isinstance(exc, discord.HTTPException):
        name += f" {exc.status}/{exc.code}"
    return f"{name} at {' > '.join(places)}" if places else name


def log_unexpected(
    logger: logging.Logger,
    msg: str,
    *args: object,
    exc: BaseException,
    level: int = logging.WARNING,
) -> str:
    """Log `msg % args` plus the exception *type*, place and a reference id; never its text.

    The text can contain provider payloads or credentials, so no setting shows it.
    Returns the ref id so callers can show it to users.
    """
    ref = secrets.token_hex(4)
    logger.log(
        level,
        msg + " (%s, ref=%s)",
        *args,
        describe_error(exc),
        ref,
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
