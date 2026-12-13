"""Offline checks for explicit logging setup and environment validation."""

import logging
import os
import shutil
import subprocess
import sys
from logging.handlers import RotatingFileHandler
from textwrap import dedent
from unittest.mock import AsyncMock, Mock, patch

import pytest

import main
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.utils import logger


def run_python(code, cwd, **env):
    result = subprocess.run(
        [sys.executable, "-B", "-c", dedent(code)],
        cwd=cwd,
        env={
            "PATH": os.environ["PATH"],
            "DISCORD_TOKEN": "test_token",
            "PYTHON_DOTENV_DISABLED": "1",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result


def test_imports_do_not_configure_logging(tmp_path):
    # Isolate the actual BASE_DIR, even if the checkout already has logs.
    shutil.copytree(Config.BASE_DIR / "src", tmp_path / "src")
    shutil.copy(Config.BASE_DIR / "main.py", tmp_path)
    run_python(
        """
        import logging
        from pathlib import Path
        import src.utils.logger
        import src.audio.sinks
        import main

        assert not logging.getLogger().handlers
        # discord.py itself installs a NullHandler.
        assert all(isinstance(h, logging.NullHandler)
                   for h in logging.getLogger("discord").handlers)
        assert Path(main.Config.LOG_FILE) == Path.cwd() / "logs" / "discord_bot.log"
        """,
        tmp_path,
    )
    assert not (tmp_path / "logs").exists()


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    root = logging.getLogger()
    initial_level = root.level
    initial_handlers = root.handlers.copy()
    path = tmp_path / "nested" / "test.log"
    monkeypatch.setattr(Config, "BASE_DIR", tmp_path)
    monkeypatch.setattr(Config, "LOG_FILE", "nested/test.log")
    monkeypatch.setattr(Config, "LOG_LEVEL", "info")
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", "info")
    monkeypatch.setattr(Config, "LOG_THIRD_PARTY_DEBUG", False)
    yield path
    for handler in root.handlers.copy():
        if handler not in initial_handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(initial_level)


def test_configure_twice_preserves_other_handlers(log_file, monkeypatch, capsys):
    root = logging.getLogger()
    unrelated = logging.NullHandler()
    root.addHandler(unrelated)
    discord = logging.getLogger("discord")
    monkeypatch.setattr(discord, "handlers", [])
    logger.configure_logging()
    logger.configure_logging()

    assert unrelated in root.handlers
    assert not discord.handlers
    owned = [h for h in root.handlers if hasattr(h, "_voicecord_handler")]
    assert len(owned) == 2
    assert sum(type(h) is logging.StreamHandler for h in owned) == 1
    assert sum(isinstance(h, RotatingFileHandler) for h in owned) == 1

    logger.get_logger("src.test").info("app-marker")
    logger.get_logger("discord.test").info("discord-marker")
    for output in (capsys.readouterr().err, log_file.read_text()):
        assert output.count("app-marker") == 1
        assert output.count("discord-marker") == 1


@pytest.mark.parametrize(
    ("file_level", "console_level", "debug_in_file"),
    [("debug", "WARNING", True), ("WARNING", "debug", False), (10, 30, True)],
)
def test_independent_levels(
    log_file, monkeypatch, capsys, file_level, console_level, debug_in_file
):
    monkeypatch.setattr(Config, "LOG_LEVEL", file_level)
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", console_level)
    Config.validate()
    logger.configure_logging()
    assert logging.getLogger().level == logging.DEBUG
    app = logger.get_logger("src.test")
    app.debug("debug-marker")
    app.warning("warning-marker")
    console = capsys.readouterr().err
    saved = log_file.read_text()
    assert ("debug-marker" in saved) is debug_in_file
    assert ("debug-marker" in console) is not debug_in_file
    assert "warning-marker" in saved and "warning-marker" in console


@pytest.mark.parametrize("opt_in", [False, True])
def test_third_party_debug_requires_opt_in(tmp_path, opt_in):
    path = tmp_path / "app.log"
    result = run_python(
        """
        from src.utils.logger import configure_logging, get_logger
        configure_logging()
        for name in ("src", "src.test", "main", "__main__"):
            get_logger(name).debug("application-debug")
        for name in ("websockets.client", "httpx", "httpcore", "openai",
                     "google_genai", "discord.gateway", "discord.ext.voice_recv",
                     "src_other"):
            get_logger(name).debug("third-party-debug")
        get_logger("websockets.client").info("third-party-info")
        """,
        Config.BASE_DIR,
        LOG_FILE=str(path),
        LOG_LEVEL="DEBUG",
        LOG_CONSOLE_LEVEL="debug",
        **({"LOG_THIRD_PARTY_DEBUG": "1"} if opt_in else {}),
    )
    for output in (result.stderr, path.read_text()):
        assert output.count("application-debug") == 4
        assert output.count("third-party-debug") == (8 if opt_in else 0)
        assert output.count("third-party-info") == 1


@pytest.mark.parametrize(
    ("target", "level"),
    [
        ("pathlib.Path.mkdir", logging.INFO),
        ("src.utils.logger.RotatingFileHandler", logging.ERROR),
    ],
)
def test_console_survives_file_permission_error(
    log_file, monkeypatch, capsys, target, level
):
    monkeypatch.setattr(Config, "LOG_LEVEL", "debug")
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", level)
    with patch(target, side_effect=PermissionError("access denied")):
        logger.configure_logging()
    assert logging.getLogger().level == level
    logger.get_logger("src.test").log(level, "still running")
    console = capsys.readouterr().err
    assert console.count("WARNING") == 1
    assert "access denied" in console
    assert "still running" in console
    assert not log_file.exists()


def test_reconfiguring_to_console_only_closes_file(log_file, monkeypatch, capsys):
    logger.configure_logging()
    root = logging.getLogger()
    handler = next(h for h in root.handlers if isinstance(h, RotatingFileHandler))
    monkeypatch.setattr(Config, "LOG_FILE", "")
    logger.configure_logging()
    assert handler not in root.handlers
    assert handler.stream is None
    logger.get_logger("src.test").info("after-close")
    assert "after-close" not in log_file.read_text()
    assert capsys.readouterr().err.count("after-close") == 1


def test_empty_log_file_disables_file_logging():
    result = run_python(
        """
        import logging
        from unittest.mock import patch
        from src.utils.logger import configure_logging, get_logger
        with patch("pathlib.Path.mkdir") as mkdir:
            configure_logging()
            mkdir.assert_not_called()
        root = logging.getLogger()
        assert root.level == logging.INFO
        assert len(root.handlers) == 1
        get_logger("src.test").info("console-only")
        """,
        Config.BASE_DIR,
        LOG_FILE="",
        LOG_LEVEL="DEBUG",
    )
    assert result.stderr.count("console-only") == 1
    assert "WARNING" not in result.stderr


@pytest.mark.parametrize("name", ["LOG_LEVEL", "LOG_CONSOLE_LEVEL"])
@pytest.mark.parametrize("value", ["LOUD", -1, None])
def test_invalid_log_level(monkeypatch, name, value):
    monkeypatch.setattr(Config, name, value)
    with pytest.raises(ConfigurationError, match=name):
        Config.validate()


@pytest.mark.parametrize(
    "name", ["MAX_RECORDING_SECONDS", "EMPTY_CHANNEL_TIMEOUT_SECONDS"]
)
@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "abc"])
def test_invalid_duration(name, value):
    run_python(
        f"""
        from src.exceptions import ConfigurationError
        try:
            from src.config.config import Config
        except ConfigurationError as exc:
            assert "{name}" in str(exc)
        else:
            raise AssertionError("Expected ConfigurationError")
        """,
        Config.BASE_DIR,
        **{name: value},
    )


@pytest.mark.asyncio
async def test_main_configures_logging_before_startup(monkeypatch, caplog):
    configure = Mock()
    bot = AsyncMock()
    bot.__aenter__.side_effect = configure.assert_called_once_with
    monkeypatch.setattr(main, "configure_logging", configure)
    monkeypatch.setattr(main, "bot", bot)
    with caplog.at_level(logging.INFO):
        await main.main()
    configure.assert_called_once_with()
    bot.add_cog.assert_awaited_once()
    bot.start.assert_awaited_once_with(Config.DISCORD_TOKEN)
    assert "AI service factories registered" in caplog.text


def test_sub_debug_third_party_records_are_filtered(log_file, monkeypatch, capsys):
    monkeypatch.setattr(Config, "LOG_LEVEL", "NOTSET")
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", "NOTSET")
    monkeypatch.setattr(Config, "LOG_THIRD_PARTY_DEBUG", False)
    logger.configure_logging()
    logging.getLogger("websockets.client").log(5, "trace-secret")
    logging.getLogger("src.test").log(5, "app-trace")
    err = capsys.readouterr().err
    file_text = log_file.read_text()
    assert "trace-secret" not in err
    assert "trace-secret" not in file_text
    assert "app-trace" in err
    assert "app-trace" in file_text
