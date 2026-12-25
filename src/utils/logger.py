"""Root logging for VoiceCordAI, configured explicitly at startup."""

import copy
import logging
from logging.handlers import RotatingFileHandler

from src.config.config import Config, parse_log_level
from src.utils.safe_log import describe_error


# Libraries whose DEBUG output is noisy or can carry credentials/payloads.
THIRD_PARTY_LOGGERS: tuple[str, ...] = (
    "websockets",
    "httpx",
    "httpx2",
    "httpcore",
    "openai",
    "google_genai",
    "discord.gateway",
    "discord.ext.voice_recv",
)

# discord-ext-voice-recv emits harmless per-second RTCP and gateway seq INFO spam.
NOISY_VOICE_RECV_LOGGERS: tuple[str, ...] = (
    "discord.ext.voice_recv.reader",
    "discord.ext.voice_recv.gateway",
)

# Handlers this module installs are named "voicecord.console" / "voicecord.file",
# so repeated configure_logging() calls reuse them instead of stacking duplicates.
_HANDLER_PREFIX = "voicecord."


def get_logger(name: str) -> logging.Logger:
    """Return a module logger that inherits the root configuration."""
    return logging.getLogger(name)


def _plain(arg: object) -> object:
    if isinstance(arg, BaseException):
        return describe_error(arg)
    return arg if isinstance(arg, int | float) else str(arg).partition("(")[0]


class _SafeFormatter(logging.Formatter):
    """Replace tracebacks, whose exception text may be private, with type and place.

    Libraries such as discord.py log exceptions from our own callbacks this way.
    In debug mode asyncio also names slow callbacks together with their arguments.
    """

    def format(self, record: logging.LogRecord) -> str:
        if Config.LOG_PROVIDER_CONTENT:
            return super().format(record)
        if record.name == "asyncio" and isinstance(record.args, tuple):
            record = copy.copy(record)
            record.args = tuple(_plain(a) for a in record.args or ())
        if record.exc_info:
            exc = record.exc_info[1]
            record = copy.copy(record)
            record.exc_info = None
            record.exc_text = describe_error(exc) if exc is not None else None
        return super().format(record)


class _DebugFilter(logging.Filter):
    """Keep library DEBUG records containing credentials out of both outputs."""

    def filter(self, record: logging.LogRecord) -> bool:
        return (
            record.levelno > logging.DEBUG
            or Config.LOG_THIRD_PARTY_DEBUG
            or record.name in {"src", "main", "__main__"}
            or record.name.startswith("src.")
        )


class _VoiceRecvNoiseFilter(logging.Filter):
    """Suppress repetitive UDP/DTX opus flush warnings unless third-party debug is opted in."""

    def filter(self, record: logging.LogRecord) -> bool:
        if Config.LOG_THIRD_PARTY_DEBUG:
            return True
        if (
            record.name == "discord.ext.voice_recv.opus"
            and record.levelno == logging.WARNING
        ):
            return "packets were lost being flushed" not in record.getMessage()
        return True


def _clamp_third_party_loggers(root_level: int) -> None:
    """Keep library loggers at INFO or above unless third-party DEBUG is opted in.

    Records below the threshold are dropped before a LogRecord is even built;
    `_DebugFilter` on each handler remains as defense in depth.
    """
    level = (
        logging.NOTSET
        if Config.LOG_THIRD_PARTY_DEBUG
        else max(logging.INFO, root_level)
    )
    for name in THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(level)
    noisy_level = (
        logging.NOTSET
        if Config.LOG_THIRD_PARTY_DEBUG
        else max(logging.WARNING, root_level)
    )
    for name in NOISY_VOICE_RECV_LOGGERS:
        logging.getLogger(name).setLevel(noisy_level)


def configure_logging() -> None:
    """Set up console and optional rotating file output without replacing host handlers."""
    root = logging.getLogger()
    try:
        _configure_handlers(root)
    finally:
        _clamp_third_party_loggers(root.level)


def _configure_handlers(root: logging.Logger) -> None:
    console_level = parse_log_level("LOG_CONSOLE_LEVEL", Config.LOG_CONSOLE_LEVEL)
    file_level = parse_log_level("LOG_LEVEL", Config.LOG_LEVEL)
    formatter = _SafeFormatter(
        "[{asctime}.{msecs:03.0f}] [{levelname:<8}] {name}: {message}",
        "%Y-%m-%d %H:%M:%S",
        style="{",
    )
    owned = {
        name.removeprefix(_HANDLER_PREFIX): handler
        for handler in root.handlers
        if (name := handler.get_name() or "").startswith(_HANDLER_PREFIX)
    }

    console = owned.get("console")
    if console is None:
        console = logging.StreamHandler()
        console.set_name(f"{_HANDLER_PREFIX}console")
        console.setFormatter(formatter)
        console.addFilter(_DebugFilter())
        console.addFilter(_VoiceRecvNoiseFilter())
        root.addHandler(console)
    console.setLevel(console_level)
    root.setLevel(console_level)

    path = Config.BASE_DIR / Config.LOG_FILE if Config.LOG_FILE else None
    file_handler = owned.get("file")
    if file_handler is not None and (
        not isinstance(file_handler, logging.FileHandler)
        or file_handler.baseFilename != str(path)
    ):
        root.removeHandler(file_handler)
        file_handler.close()
        file_handler = None
    if path is None:
        return

    if file_handler is None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                path,
                encoding="utf-8",
                maxBytes=Config.LOG_MAX_SIZE,
                backupCount=Config.LOG_BACKUP_COUNT,
            )
        except OSError as exc:
            # Report setup failures even when the console threshold is ERROR.
            console.handle(
                logging.LogRecord(
                    __name__,
                    logging.WARNING,
                    __file__,
                    0,
                    "Cannot write log file %s (%s). Using console only.",
                    (path, exc),
                    None,
                )
            )
            return
        file_handler.set_name(f"{_HANDLER_PREFIX}file")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_DebugFilter())
        file_handler.addFilter(_VoiceRecvNoiseFilter())
        root.addHandler(file_handler)
    file_handler.setLevel(file_level)
    root.setLevel(min(file_level, console_level))
