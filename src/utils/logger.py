"""Root logging for VoiceCordAI, configured explicitly at startup."""

import logging
from logging.handlers import RotatingFileHandler

from src.config.config import Config, parse_log_level


def get_logger(name: str) -> logging.Logger:
    """Return a module logger that inherits the root configuration."""
    return logging.getLogger(name)


class _DebugFilter(logging.Filter):
    """Keep library DEBUG records containing credentials out of both outputs."""

    def filter(self, record: logging.LogRecord) -> bool:
        return (
            record.levelno != logging.DEBUG
            or Config.LOG_THIRD_PARTY_DEBUG
            or record.name in {"src", "main", "__main__"}
            or record.name.startswith("src.")
        )


def configure_logging() -> None:
    """Set up console and optional rotating file output without replacing host handlers."""
    root = logging.getLogger()
    console_level = parse_log_level("LOG_CONSOLE_LEVEL", Config.LOG_CONSOLE_LEVEL)
    file_level = parse_log_level("LOG_LEVEL", Config.LOG_LEVEL)
    formatter = logging.Formatter(
        "[{asctime}] [{levelname:<8}] {name}: {message}", "%Y-%m-%d %H:%M:%S", style="{"
    )
    owned = {
        handler._voicecord_handler: handler
        for handler in root.handlers
        if hasattr(handler, "_voicecord_handler")
    }

    console = owned.get("console")
    if console is None:
        console = logging.StreamHandler()
        console._voicecord_handler = "console"
        console.setFormatter(formatter)
        console.addFilter(_DebugFilter())
        root.addHandler(console)
    console.setLevel(console_level)
    root.setLevel(console_level)

    path = Config.BASE_DIR / Config.LOG_FILE if Config.LOG_FILE else None
    file_handler = owned.get("file")
    if file_handler is not None and file_handler.baseFilename != str(path):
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
        file_handler._voicecord_handler = "file"
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_DebugFilter())
        root.addHandler(file_handler)
    file_handler.setLevel(file_level)
    root.setLevel(min(file_level, console_level))
