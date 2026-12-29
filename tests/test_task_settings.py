import sys
from pathlib import Path

import pytest

from src.ai_services.registry import (
    GEMINI_LIVE,
    OPENAI_LIVE,
    default_preferences,
    resolve_preferences,
    validate_selected_provider,
)
from src.ai_services.harness import PiLaunch
from src.bot.tasks.task_board import TaskBoard
from src.config import config
from src.config.config import Config, parse_int_range_env
from src.core.tasks import DELEGATION_MODES
from src.core.preferences import SessionPreferences
from src.exceptions import ConfigurationError


def test_capabilities_and_modes(monkeypatch):
    from src.core.preferences import SETTINGS

    assert SETTINGS["DELEGATION_MODE"].metadata["choices"] == DELEGATION_MODES
    prefs = SessionPreferences(OPENAI_LIVE.name, "local")
    # A visit to a model without local tools does not forget our preference.
    for model in (OPENAI_LIVE, GEMINI_LIVE):
        switched = resolve_preferences(model, prefs, None)
        assert switched.delegation_mode == "local"
        assert resolve_preferences(OPENAI_LIVE, switched, None) == prefs
        assert resolve_preferences(model, prefs, "local") == switched


def test_default_does_not_enable_pi_or_validate_host(monkeypatch):
    monkeypatch.setattr(Config, "PI_COMMAND", "invalid!")
    for spec in (GEMINI_LIVE, OPENAI_LIVE):
        validate_selected_provider(spec.name)
        assert default_preferences(spec).delegation_mode == "cloud"


def test_vad_aggressiveness(monkeypatch):
    monkeypatch.setenv("VAD_AGGRESSIVENESS", "0")
    assert parse_int_range_env("VAD_AGGRESSIVENESS", 1, lo=0, hi=3) == 0


def test_task_defaults():
    assert Config.PI_JOB_TIMEOUT_S == 1800
    from src.core.preferences import GuildSettings

    assert GuildSettings.PI_MAX_JOBS_PER_GUILD == 3


@pytest.mark.parametrize(
    "key,value",
    [
        ("PI_COMMAND", "../pi"),
        ("PI_COMMAND", "pi;secret"),
        ("PI_MODEL", "--secret"),
        ("PI_MODEL", "x/y\n"),
        ("PI_ENV_ALLOWLIST", {"DISCORD_TOKEN"}),
        ("PI_ENV_ALLOWLIST", {"OPENAI_API_KEY"}),
        ("PI_ENV_ALLOWLIST", {"GEMINI_API_KEY"}),
        ("PI_ENV_ALLOWLIST", {"Bad"}),
    ],
)
def test_rejects_invalid_settings(monkeypatch, key, value):
    monkeypatch.setattr(Config, key, value)
    Config.validate()  # cloud ignores Pi settings, including inherited PI_MODEL
    with pytest.raises(ConfigurationError, match=key) as error:
        Config.validate_local_tasks()
    assert "secret" not in str(error.value)


def test_launch_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        config,
        "_PRE_DOTENV_ENV",
        dict(PATH="/bin", HOME="/home", COPY="secret", EXTRA="url:secret-marker"),
    )
    monkeypatch.setattr(
        Config, "PI_ENV_ALLOWLIST", frozenset({"PATH", "HOME", "COPY", "EXTRA", "LATE"})
    )
    monkeypatch.setattr(Config, "DISCORD_TOKEN", "secret")
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "secret-marker")
    monkeypatch.setenv("LATE", "dotenv")
    assert Config.pi_child_env() == dict(PATH="/bin", HOME="/home")
    monkeypatch.setattr(Config, "PI_COMMAND", sys.executable)
    link = tmp_path / "link"
    link.symlink_to(Config.BASE_DIR)
    for invalid in (
        link,
        Config.BASE_DIR,
        Config.BASE_DIR.parent,
        Config.BASE_DIR / "tests",
        Path("/"),
        Path("relative"),
        tmp_path / "missing",
    ):
        monkeypatch.setattr(Config, "PI_WORKDIR", invalid)
        with pytest.raises(ConfigurationError, match="PI_WORKDIR"):
            Config.resolve_pi_launch()
    monkeypatch.setattr(Config, "PI_WORKDIR", tmp_path)
    assert Config.resolve_pi_launch() == (Path(sys.executable), tmp_path.resolve())
    (tmp_path / ".env").touch()
    with pytest.raises(ConfigurationError, match="PI_WORKDIR"):
        Config.resolve_pi_launch()
    (tmp_path / ".env").unlink()
    tmp_path.chmod(0o777)
    with pytest.raises(ConfigurationError, match="PI_WORKDIR"):
        Config.resolve_pi_launch()


@pytest.mark.asyncio
async def test_local_checks_host_separately_from_each_guild(monkeypatch):
    monkeypatch.setattr(Config, "PI_COMMAND", sys.executable)
    assert await TaskBoard.preflight()


@pytest.mark.asyncio
async def test_the_log_names_the_pi_setting_and_discord_does_not(monkeypatch, caplog):
    monkeypatch.setattr(Config, "PI_COMMAND", "no-such-program")
    with pytest.raises(ConfigurationError) as raised:
        await TaskBoard.preflight()
    assert "PI_COMMAND" in caplog.text and "PI_COMMAND" not in raised.value.message


def test_agent_profile_and_clean_context(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "PI_COMMAND", sys.executable)
    monkeypatch.setattr(Config, "PI_WORKDIR", tmp_path)
    monkeypatch.setattr(Config, "PI_AGENT_DIR", None)
    monkeypatch.setattr(Config, "PI_CLEAN_CONTEXT", False)
    flags = {
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-mcp",
    }
    assert flags.union({"--agent-dir"}).isdisjoint(PiLaunch.from_config().argv)
    profile = tmp_path / "private marker"
    profile.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(profile)
    for invalid in (
        link,
        Path("relative"),
        tmp_path / "missing",
        Config.BASE_DIR,
        Config.BASE_DIR.parent,
        Config.BASE_DIR / "src",
    ):
        monkeypatch.setattr(Config, "PI_AGENT_DIR", invalid)
        with pytest.raises(ConfigurationError, match="PI_AGENT_DIR"):
            PiLaunch.from_config()
    monkeypatch.setattr(Config, "PI_AGENT_DIR", profile)
    monkeypatch.setattr(Config, "PI_CLEAN_CONTEXT", True)
    launch = PiLaunch.from_config()
    assert flags.issubset(launch.argv)
    assert launch.argv[launch.argv.index("--agent-dir") + 1] == str(profile.resolve())
    assert str(profile.resolve()) not in repr(launch)
    profile.chmod(0o755)
    with pytest.raises(ConfigurationError, match="PI_AGENT_DIR"):
        PiLaunch.from_config()
    profile.chmod(0o700)
    with monkeypatch.context() as patch:
        patch.setattr(config.os, "getuid", lambda: -1)
        with pytest.raises(ConfigurationError, match="PI_AGENT_DIR"):
            Config.resolve_pi_agent_dir()
    (profile / ".env").touch()
    with pytest.raises(ConfigurationError, match="PI_AGENT_DIR"):
        PiLaunch.from_config()
