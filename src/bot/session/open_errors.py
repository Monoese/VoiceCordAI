"""Why a connection did not open, in words that are safe to show and log."""

import errno
from typing import Literal

from websockets.exceptions import ConnectionClosed

from src.exceptions import AIConnectionError, ConfigurationError

type OpenErrorCategory = Literal[
    "config", "timeout", "auth", "not_found", "rate_limited", "connection"
]

_AUTH_NAMES = ("Authentication", "PermissionDenied", "Unauthorized", "Forbidden")
_NOT_FOUND_NAMES = ("NotFound",)
_RATE_LIMIT_NAMES = ("RateLimit",)
# Name tokens are matched only on vendor classes: stdlib types such as
# `FileNotFoundError` or `PermissionError` say nothing about the provider.
_STDLIB_ROOTS = frozenset(
    {
        "builtins",
        "asyncio",
        "concurrent",
        "socket",
        "ssl",
        "http",
        "urllib",
        "json",
        "os",
    }
)


def _vendor_class_names(exc: BaseException) -> tuple[str, ...]:
    return tuple(
        cls.__name__
        for cls in type(exc).__mro__
        if cls.__module__.partition(".")[0] not in _STDLIB_ROOTS
    )


def _status_codes(exc: BaseException) -> set[int]:
    codes: set[int] = set()
    candidates = (
        getattr(exc, "status_code", None),
        getattr(exc, "http_status", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    )
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool):
            codes.add(value)
    return codes


def transient_open_error(exc: BaseException) -> bool:
    """Allowlist only; in particular, TLS and malformed handshakes aren't drops."""
    if classify_open_error(exc) in {"config", "auth", "not_found", "rate_limited"}:
        return False
    if isinstance(exc, ConnectionClosed):
        return exc.rcvd is None and exc.sent is None
    codes = _status_codes(exc)
    if any(400 <= code < 500 for code in codes):
        return False
    if isinstance(exc, AIConnectionError):
        if exc.code:
            return False
        if exc.transient:
            return True
    if codes:
        return all(500 <= code < 600 for code in codes)

    if isinstance(exc, OSError):
        return isinstance(
            exc,
            (
                TimeoutError,
                ConnectionResetError,
                ConnectionRefusedError,
                ConnectionAbortedError,
                BrokenPipeError,
            ),
        ) or exc.errno in {
            errno.ENETUNREACH,
            errno.ENETDOWN,
            errno.EHOSTUNREACH,
            errno.ETIMEDOUT,
        }
    return False


def classify_open_error(exc: BaseException) -> OpenErrorCategory:
    """Map an `open_window` failure to a coarse, user-safe category.

    Pure. Looks only at the exception type, its non-stdlib class names and
    integer status attributes. It never reads ``str(exc)``: provider auth
    errors can echo part of the API key.
    """
    if isinstance(exc, ConfigurationError):
        return "config"
    if isinstance(exc, TimeoutError):
        return "timeout"
    codes = _status_codes(exc)
    names = _vendor_class_names(exc)

    def has(tokens: tuple[str, ...]) -> bool:
        return any(token in name for name in names for token in tokens)

    if codes & {401, 403} or has(_AUTH_NAMES):
        return "auth"
    if 404 in codes or has(_NOT_FOUND_NAMES):
        return "not_found"
    if 429 in codes or has(_RATE_LIMIT_NAMES):
        return "rate_limited"
    if codes & {400, 422}:
        return "config"
    return "connection"
