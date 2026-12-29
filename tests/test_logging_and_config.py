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
from discord.ext import commands

from tests.support.settings import Scenario
import main
from src.ai_services import registry
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from tests.support.sessions import bare_board
from src.bot.state import BotState
from src.config.config import (
    Config,
    bytes_for_ms,
    parse_bool_env,
    parse_positive_float_env,
    parse_positive_int_env,
    samples_for_ms,
)
from src.exceptions import ConfigurationError
from src.utils import logger
from tests.support.providers import spec, specs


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
        import src.audio.wakeword
        import main

        assert main.registry.default_provider() == "openai-live"
        assert main.Config.OPENAI_API_KEY is None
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
    third_party_levels = {
        name: logging.getLogger(name).level
        for name in (*logger.THIRD_PARTY_LOGGERS, *logger.NOISY_VOICE_RECV_LOGGERS)
    }
    yield path
    for name, level in third_party_levels.items():
        logging.getLogger(name).setLevel(level)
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
    owned = [h for h in root.handlers if (h.get_name() or "").startswith("voicecord.")]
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
        for name in ("websockets.client", "httpx", "httpx2", "httpcore", "openai",
                     "google_genai", "discord.gateway", "discord.ext.voice_recv",
                     "src_other"):
            get_logger(name).debug("third-party-debug")
        get_logger("discord.gateway").debug("For Shard ID %s: WebSocket Event: %s",0,"private-form-data")
        get_logger("discord.http").debug("%s %s has received %s","GET","member-url","private-form-data")
        get_logger("websockets.client").info("third-party-info")
        """,
        Config.BASE_DIR,
        LOG_FILE=str(path),
        LOG_LEVEL="DEBUG",
        LOG_CONSOLE_LEVEL="debug",
        **({"LOG_THIRD_PARTY_DEBUG": "1"} if opt_in else {}),
    )
    for output in (result.stderr, path.read_text()):
        assert "private-form-data" not in output
        assert output.count("application-debug") == 4
        assert output.count("third-party-debug") == (9 if opt_in else 0)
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
    "name", ["LIVE_START_TIMEOUT_S", "EMPTY_CHANNEL_TIMEOUT_SECONDS"]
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


@pytest.mark.parametrize(
    "setting",
    [
        {"LIVE_START_TIMEOUT_S": "abc"},
        {"MEMBERS_INTENT": "nope"},
        {"DISCORD_TOKEN": ""},
    ],
    ids=lambda s: next(iter(s)),
)
def test_a_wrong_setting_stops_the_bot_with_one_clear_line(setting):
    result = subprocess.run(
        [sys.executable, "-B", "main.py"],
        cwd=Config.BASE_DIR,
        env=os.environ | {"PYTHON_DOTENV_DISABLED": "1", "LOG_FILE": ""} | setting,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 78
    # On Linux, ONNX Runtime may first complain about missing GPUs.
    line = result.stderr.splitlines()[-1]
    assert "Configuration error: " in line and next(iter(setting)) in line
    assert "Traceback" not in result.stderr


@pytest.mark.asyncio
async def test_main_configures_logging_before_startup(monkeypatch, caplog, tmp_path):
    configure = Mock()
    bot = AsyncMock()
    bot.__aenter__.side_effect = configure.assert_called_once_with
    monkeypatch.setattr(main, "configure_logging", configure)
    monkeypatch.setattr(main, "bot", bot)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
    monkeypatch.setattr(main, "verify_dave_receive_environment", Mock())
    monkeypatch.setattr(main, "verify_opus_available", Mock())
    monkeypatch.setattr(Config, "WAKE_WORD_MODEL_PATH", tmp_path / "missing.onnx")
    # With Discord stubbed out, startup should not contact anyone.
    with (
        patch("socket.getaddrinfo", side_effect=OSError) as resolve,
        caplog.at_level(logging.INFO),
    ):
        await main.main()
    resolve.assert_not_called()
    configure.assert_called_once_with()
    bot.add_cog.assert_awaited_once()
    bot.start.assert_awaited_once_with(Config.DISCORD_TOKEN)
    assert "AI providers registered" in caplog.text
    assert caplog.text.count("WAKE_WORD_MODEL_PATH") == 1
    assert "Join" in caplog.text and "missing.onnx" not in caplog.text
    assert not bot.add_cog.await_args.args[0].voice_preflight_error


@pytest.mark.asyncio
async def test_main_voice_preflight(monkeypatch):
    bot = AsyncMock()
    monkeypatch.setattr(main, "bot", bot)
    monkeypatch.setattr(main, "configure_logging", Mock())
    monkeypatch.setattr(
        main, "verify_dave_receive_environment", Mock(side_effect=RuntimeError())
    )
    monkeypatch.setattr(main, "verify_opus_available", Mock(side_effect=RuntimeError()))
    await main.main()
    main.verify_opus_available.assert_called_once()
    assert bot.add_cog.await_args.args[0].voice_preflight_error == "DAVE"


def test_wake_model_path_read_from_env():
    run_python(
        """
        from src.config.config import Config
        assert Config.WAKE_WORD_MODEL_PATH.is_absolute()
        assert Config.WAKE_WORD_MODEL_PATH == Config.BASE_DIR / "assets/wakeword_models/alexa_v0.1.onnx"
        """,
        Config.BASE_DIR,
        WAKE_WORD_MODEL_PATH="assets/wakeword_models/alexa_v0.1.onnx",
    )
    run_python(
        """
        from src.config.config import Config
        assert Config.WAKE_WORD_MODEL_PATH == Config.BASE_DIR / "custom.onnx"
        """,
        Config.BASE_DIR,
        WAKE_WORD_MODEL_PATH="custom.onnx",
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("LIVE_SPEECH_EAGERNESS", "fast"),
        ("LIVE_START_TIMEOUT_S", "15.1"),
    ],
)
def test_invalid_live_settings(name, value):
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


@pytest.mark.parametrize(
    "roles,flag,expected", [("", "0", False), ("", "1", True), ("17", "0", True)]
)
def test_members_intent_at_import(roles, flag, expected):
    run_python(
        f"""
        from src.config.config import Config
        assert Config.MEMBERS_INTENT is {expected}
        assert "ALLOWED_ROLE_IDS" not in vars(Config)
    """,
        Config.BASE_DIR,
        ALLOWED_ROLE_IDS=roles,
        MEMBERS_INTENT=flag,
    )


def test_system_instruction_default_and_override():
    check_services = """
        from src.config.config import Config
        from src.ai_services.providers.openai_live.config import OpenAILiveSettings
        from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
        for config in (OpenAILiveSettings.from_config(), GeminiLiveSettings.from_config()):
            assert config.instructions.startswith(Config.SYSTEM_INSTRUCTION)
            assert "Otherwise, keep listening." in config.instructions
            assert config.start_timeout_s == Config.LIVE_START_TIMEOUT_S
        assert OpenAILiveSettings.from_config().speech_eagerness == Config.LIVE_SPEECH_EAGERNESS
    """
    run_python(
        check_services
        + """
        assert "Discord voice" in Config.SYSTEM_INSTRUCTION
        assert "one to three sentences unless asked for more" in Config.SYSTEM_INSTRUCTION
        assert "briefly say you're checking" in Config.SYSTEM_INSTRUCTION
        assert "no markdown or lists" in Config.SYSTEM_INSTRUCTION
        assert "LIVE_READY_CUE" not in vars(Config)
        assert Config.LIVE_START_TIMEOUT_S == 5
        assert Config.LIVE_SPEECH_EAGERNESS == ""
        """,
        Config.BASE_DIR,
    )
    run_python(
        check_services
        + """
        assert Config.SYSTEM_INSTRUCTION == ""
        assert "LIVE_READY_CUE" not in vars(Config)
        assert Config.LIVE_START_TIMEOUT_S == 7.5
        assert Config.LIVE_SPEECH_EAGERNESS == "high"
        """,
        Config.BASE_DIR,
        SYSTEM_INSTRUCTION="",
        LIVE_START_TIMEOUT_S="7.5",
        LIVE_SPEECH_EAGERNESS=" HIGH ",
        LIVE_READY_CUE="0",
    )


@pytest.mark.parametrize("blank", ["", "  \t"])
def test_blank_models_voices_and_reactions_use_defaults(blank):
    names = (
        "LIVE_MODEL",
        "LIVE_BACKEND_MODEL",
        "GEMINI_LIVE_MODEL",
        "PI_MODEL",
        "REACTION_GRANT_CONSENT",
    )
    defaults = {name: vars(Config)[name] for name in names}
    run_python(
        f"""
        from src.config.config import Config
        for name, value in {defaults!r}.items():
            assert vars(Config)[name] == value, name
        assert Config.LOG_FILE == Config.SYSTEM_INSTRUCTION == ""
        """,
        Config.BASE_DIR,
        LOG_FILE="",
        SYSTEM_INSTRUCTION="",
        **dict.fromkeys(defaults, blank),
    )


def test_default_startup_has_no_budget_warning():
    run_python(
        """
        from src.config.config import Config
        assert Config.LIVE_PREROLL_MAX_MS == 10000
        assert Config.startup_warnings() == []
        """,
        Config.BASE_DIR,
    )


@pytest.mark.parametrize("prefix", ["", " \t"])
def test_blank_command_prefix_rejected(monkeypatch, prefix):
    monkeypatch.setattr(Config, "COMMAND_PREFIX", prefix)
    with pytest.raises(ConfigurationError, match="COMMAND_PREFIX"):
        Config.validate()


def test_startup_warnings_for_missing_default_key(monkeypatch):
    monkeypatch.setattr(Scenario, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "x")
    monkeypatch.setattr(Config, "LIVE_START_TIMEOUT_S", 5)
    monkeypatch.setattr(Config, "LIVE_PREROLL_MAX_MS", 5000)
    assert registry.default_provider() == "gemini-live"
    assert registry.startup_warnings() == []
    assert Config.startup_warnings() == []
    monkeypatch.setattr(Config, "LIVE_PREROLL_MAX_MS", 4999)
    assert "LIVE_PREROLL_MAX_MS" in registry.startup_warnings()[0]
    assert "ask again" in registry.startup_warnings()[0]


@pytest.mark.parametrize("timeout", ["1500", "unused"])
def test_old_session_storage_settings_only_get_a_removal_hint(timeout):
    result = run_python(
        """
        from src.config.config import Config
        print(*Config.startup_warnings())
        """,
        Config.BASE_DIR,
        LIVE_STORE_SESSIONS="1",
        LIVE_FORK_TIMEOUT_MS=timeout,
    )
    assert result.stdout.strip() == (
        "No longer used, please remove: LIVE_FORK_TIMEOUT_MS, LIVE_STORE_SESSIONS."
    )


def test_removed_settings_are_named_at_startup(monkeypatch):
    monkeypatch.setattr(Config, "LIVE_PREROLL_MAX_MS", 60_000)
    names = [
        "AUDIO_OUTPUT_BACKEND",
        "CHECK_LATEST_MODELS",
        "LIVE_CONTEXT_SCOPE",
        "LIVE_CONTEXT_TTL_S",
        "LIVE_HANDOFF_IDLE_S",
        "LIVE_WINDOW_MAX_SECONDS",
        "MAX_RECORDING_SECONDS",
        "MAX_WAKE_WORD_DETECTORS_GLOBAL",
        "MAX_WAKE_WORD_DETECTORS_PER_GUILD",
    ]
    for name in names:
        monkeypatch.setenv(name, "unused")
    (warning,) = Config.startup_warnings()
    assert ", ".join(names) in warning
    assert "unused" not in warning  # Names only, never values.


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", [True, False])
async def test_coordinator_config_error_names_env_var_without_secret(
    monkeypatch, caplog, initial
):
    monkeypatch.setattr(Scenario, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "secret-gem")
    factory = Mock(side_effect=ConfigurationError("API key is missing."))
    coordinator = AIServiceCoordinator(
        BotState(),
        specs(spec("openai-live", factory), spec("gemini-live")),
        bare_board(1),
    )
    ctx = AsyncMock()
    if initial:
        assert not await coordinator.ensure_ready(ctx)
    else:
        assert (
            await coordinator.prepare_candidate_provider("openai-live", ctx, True)
            is None
        )
    text = ctx.send.await_args.args[0]
    assert "OPENAI_API_KEY" in text and "ref" in text
    assert "set gemini-live" in text
    assert "secret-gem" not in text + caplog.text
    assert "ConfigurationError" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("initial", [True, False])
@pytest.mark.parametrize(
    ("provider", "alternative"),
    [("openai-live", "gemini-live"), ("gemini-live", "openai-live")],
)
async def test_live_missing_key_offers_usable_provider(
    monkeypatch, initial, provider, alternative
):
    providers = registry.PROVIDERS
    key = providers[provider].key_env
    monkeypatch.setattr(Scenario, "AI_SERVICE_PROVIDER", provider)
    monkeypatch.setattr(Config, key, None)
    monkeypatch.setattr(Config, providers[alternative].key_env, "dummy")
    coordinator = AIServiceCoordinator(BotState(), providers, bare_board(1))
    ctx = AsyncMock()
    if initial:
        assert not await coordinator.ensure_ready(ctx)
        suggestion = f"{Config.COMMAND_PREFIX}set {alternative}"
    else:
        assert await coordinator.prepare_candidate_provider(provider, ctx, True) is None
        suggestion = f"{Config.COMMAND_PREFIX}set {alternative}"
    text = ctx.send.await_args.args[0]
    assert key in text and suggestion in text


@pytest.mark.asyncio
async def test_main_on_command_error_ignores_command_not_found(caplog):
    ctx = Mock(command=None)
    ctx.cog.has_error_handler.return_value = True
    with caplog.at_level(logging.DEBUG, logger=main.__name__):
        await main.on_command_error(ctx, commands.CommandNotFound("x"))
        assert all(record.levelno < logging.ERROR for record in caplog.records)
        caplog.clear()
        await main.on_command_error(ctx, commands.CommandError("handled"))
        assert not caplog.records
        ctx.cog = None
        await main.on_command_error(ctx, commands.CommandError("unhandled"))
        assert [record.levelno for record in caplog.records] == [logging.ERROR]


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


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True),
        (" TrUe ", True),
        ("YES", True),
        ("on", True),
        ("0", False),
        ("false", False),
        (" No ", False),
        ("OFF", False),
    ],
)
def test_parse_bool_env_spellings(monkeypatch, value, expected):
    monkeypatch.setenv("VOICECORD_TEST_BOOL", value)
    assert parse_bool_env("VOICECORD_TEST_BOOL", not expected) is expected


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("value", [None, "", "  "])
def test_parse_bool_env_default(monkeypatch, default, value):
    if value is None:
        monkeypatch.delenv("VOICECORD_TEST_BOOL", raising=False)
    else:
        monkeypatch.setenv("VOICECORD_TEST_BOOL", value)
    assert parse_bool_env("VOICECORD_TEST_BOOL", default) is default


@pytest.mark.parametrize("value", ["ture", "2"])
def test_parse_bool_env_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("VOICECORD_TEST_BOOL", value)
    with pytest.raises(
        ConfigurationError, match="VOICECORD_TEST_BOOL must be a boolean"
    ):
        parse_bool_env("VOICECORD_TEST_BOOL", False)


@pytest.mark.parametrize(
    ("value", "max_value"),
    [
        ("inf", None),
        ("nan", None),
        ("0", None),
        ("-1", None),
        ("abc", None),
        ("", None),
        ("600.5", 600.0),
        ("1e9", 600.0),
    ],
)
def test_parse_positive_float_env_rejects(monkeypatch, value, max_value):
    monkeypatch.setenv("VOICECORD_TEST_FLOAT", value)
    with pytest.raises(ConfigurationError, match="VOICECORD_TEST_FLOAT"):
        parse_positive_float_env("VOICECORD_TEST_FLOAT", "1", max_value=max_value)


def test_parse_positive_float_env_accepts_bounds_and_default(monkeypatch):
    monkeypatch.delenv("VOICECORD_TEST_FLOAT", raising=False)
    assert parse_positive_float_env("VOICECORD_TEST_FLOAT", "2.5") == 2.5
    monkeypatch.setenv("VOICECORD_TEST_FLOAT", "600")
    assert parse_positive_float_env("VOICECORD_TEST_FLOAT", "1", max_value=600.0) == 600


def test_chunk_sizes_are_derived_from_formats():
    assert samples_for_ms(16000, 80) == 1280
    assert bytes_for_ms(16000, 1, 80) == 2560
    assert Config.DISCORD_CHUNK_SIZE == 3840
    assert Config.WAKE_WORD_CHUNK_SIZE == 2560
    assert Config.WAKE_WORD_CHUNK_SIZE // Config.SAMPLE_WIDTH == 1280
    with pytest.raises(ValueError):
        samples_for_ms(44100, 1)  # 44.1 samples is not a whole sample


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "101", "ten"])
def test_invalid_whole_number_settings(monkeypatch, value):
    monkeypatch.setenv("SOME_LIMIT", value)
    with pytest.raises(ConfigurationError, match="SOME_LIMIT"):
        parse_positive_int_env("SOME_LIMIT", "10", max_value=100)


@pytest.mark.parametrize(
    ("file_level", "console_level", "expected"),
    [("DEBUG", "DEBUG", logging.INFO), ("WARNING", "ERROR", logging.WARNING)],
)
def test_third_party_loggers_clamped(
    log_file, monkeypatch, file_level, console_level, expected
):
    monkeypatch.setattr(Config, "LOG_LEVEL", file_level)
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", console_level)
    logger.configure_logging()
    for name in logger.THIRD_PARTY_LOGGERS:
        assert logging.getLogger(name).level == expected, name
    assert logging.getLogger("httpx2").level == expected
    assert not logging.getLogger("websockets.client").isEnabledFor(logging.DEBUG)
    # The app's own loggers are untouched.
    assert logging.getLogger("src.test").isEnabledFor(logging.getLogger().level)
    # Filters stay installed on both handlers as defense in depth.
    owned = [
        h
        for h in logging.getLogger().handlers
        if (h.get_name() or "").startswith("voicecord.")
    ]
    assert len(owned) == 2
    assert all(
        any(isinstance(f, logger._DebugFilter) for f in h.filters) for h in owned
    )


def test_third_party_loggers_unclamped_with_opt_in(log_file, monkeypatch):
    monkeypatch.setattr(Config, "LOG_LEVEL", "DEBUG")
    monkeypatch.setattr(Config, "LOG_THIRD_PARTY_DEBUG", True)
    logger.configure_logging()
    for name in logger.THIRD_PARTY_LOGGERS:
        assert logging.getLogger(name).level == logging.NOTSET
    assert logging.getLogger("httpx").isEnabledFor(logging.DEBUG)
    assert logging.getLogger("httpx2").isEnabledFor(logging.DEBUG)


def test_third_party_loggers_clamped_even_when_file_setup_fails(log_file, monkeypatch):
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", "DEBUG")
    with patch("pathlib.Path.mkdir", side_effect=PermissionError("denied")):
        logger.configure_logging()
    assert logging.getLogger("openai").level == logging.INFO


def test_voice_recv_chatter_suppressed_while_errors_preserved(
    log_file, monkeypatch, capsys
):
    monkeypatch.setattr(Config, "LOG_LEVEL", "INFO")
    monkeypatch.setattr(Config, "LOG_CONSOLE_LEVEL", "INFO")
    monkeypatch.setattr(Config, "LOG_THIRD_PARTY_DEBUG", False)
    logger.configure_logging()

    logging.getLogger("discord.ext.voice_recv.reader").info(
        "Received unexpected rtcp packet: type=200"
    )
    logging.getLogger("discord.ext.voice_recv.gateway").info(
        "WS payload has extra keys: {'seq': 1}"
    )
    logging.getLogger("discord.ext.voice_recv.reader").error(
        "CryptoError decoding packet data"
    )
    logging.getLogger("discord.ext.voice_recv.opus").error("Opus decode failed")

    for output in (capsys.readouterr().err, log_file.read_text()):
        assert "Received unexpected rtcp packet" not in output
        assert "WS payload has extra keys" not in output
        assert "CryptoError decoding packet data" in output
        assert "Opus decode failed" in output


@pytest.mark.parametrize("emoji", ["🎙", "🎙️"])
def test_old_microphone_cannot_grant_consent(monkeypatch, emoji):
    monkeypatch.setattr(Config, "REACTION_GRANT_CONSENT", emoji)
    with pytest.raises(ConfigurationError, match="REACTION_GRANT_CONSENT.*another"):
        Config.validate()
