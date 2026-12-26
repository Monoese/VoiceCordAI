import sys
from pathlib import Path

import pytest

from src.ai_services.registry import (
    GEMINI,
    GEMINI_LIVE,
    OPENAI,
    OPENAI_LIVE,
    default_preferences,
    resolve_preferences,
    startup_warnings,
    validate_selected_provider,
)
from src.ai_services.harness import PiLaunch
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.config import config
from src.config.config import Config, parse_int_range_env
from src.core.tasks import DELEGATION_MODES, Principal
from src.core.preferences import SessionPreferences
from src.core.access import AccessPolicy
from src.core.tool_policy import ToolPolicy, authorize
from src.exceptions import ConfigurationError


def test_capabilities_and_modes(monkeypatch):
    assert config.DELEGATION_MODES == DELEGATION_MODES
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({7}))
    prefs = SessionPreferences(OPENAI.name, "local")
    # The mode follows the user to another provider, but not into a shared call.
    for model in (GEMINI, OPENAI_LIVE, GEMINI_LIVE):
        mode = "local" if model.manual_turns else "cloud"
        assert resolve_preferences(model, prefs, None) == SessionPreferences(
            model.name, mode
        )
        if mode == "cloud":
            with pytest.raises(ConfigurationError, match="everybody shares"):
                resolve_preferences(model, prefs, "local")


def test_the_configured_mode_is_ignored_with_a_warning_in_a_shared_call(monkeypatch):
    monkeypatch.setattr(Config, "DELEGATION_MODE", "local")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({7}))
    for model in (OPENAI, OPENAI_LIVE):
        monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", model.name)
        local = default_preferences(model).delegation_mode == "local"
        warned = any("DELEGATION_MODE=local" in text for text in startup_warnings())
        assert local is model.manual_turns and warned is not local


def test_only_a_model_that_can_have_local_tasks_needs_their_settings(monkeypatch):
    monkeypatch.setattr(Config, "DELEGATION_MODE", "local")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset())
    Config.validate()
    validate_selected_provider(OPENAI_LIVE.name)
    with pytest.raises(ConfigurationError, match="ALLOWED_USER_IDS"):
        validate_selected_provider(OPENAI.name)


def test_vad_aggressiveness(monkeypatch):
    monkeypatch.setenv("VAD_AGGRESSIVENESS", "0")
    assert parse_int_range_env("VAD_AGGRESSIVENESS", 1, lo=0, hi=3) == 0


def test_only_consent_owns_versions():
    for path in Path("src").rglob("*.py"):
        if path.name != "consent.py":
            assert not any(
                s in path.read_text() for s in ("live.v1", "live_local.v1", "shared.v1")
            )


def test_authorization():
    principal = Principal(1, 2, 3, "ptt", 4, 5, "live.v1", frozenset({7}))
    for access in (AccessPolicy(), AccessPolicy(frozenset({7}), frozenset({99}))):
        for cap in ("run_task", "steer", "follow_up", "publish_result"):
            assert authorize(principal, cap, ToolPolicy(access)) == "deny"
        assert authorize(principal, "post_card", ToolPolicy(access)) == "allow"
    policy = ToolPolicy(AccessPolicy(allowed_user_ids=frozenset({2})))
    assert authorize(principal, "run_task", policy) == "allow"
    assert authorize(principal, "unknown", policy) == "deny"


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
    monkeypatch.setattr(Config, "DELEGATION_MODE", "local")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({42}))
    with pytest.raises(ConfigurationError, match=key) as error:
        validate_selected_provider(OPENAI.name)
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
@pytest.mark.parametrize("roles", [frozenset(), frozenset({7})])
async def test_local_requires_explicit_users(monkeypatch, roles):
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", roles)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset())
    monkeypatch.setattr(Config, "DELEGATION_MODE", "local")
    prefs = SessionPreferences(OPENAI.name, "local")
    with pytest.raises(ConfigurationError, match="ALLOWED_USER_IDS"):
        validate_selected_provider(OPENAI.name)
    with pytest.raises(ConfigurationError, match="ALLOWED_USER_IDS"):
        resolve_preferences(OPENAI, prefs, None)
    with pytest.raises(ConfigurationError, match="ALLOWED_USER_IDS"):
        await AIServiceCoordinator.preflight(prefs)


@pytest.mark.asyncio
async def test_the_log_names_the_pi_setting_and_discord_does_not(monkeypatch, caplog):
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({1}))
    monkeypatch.setattr(Config, "PI_COMMAND", "no-such-program")
    prefs = SessionPreferences(OPENAI.name, "local")
    with pytest.raises(ConfigurationError) as raised:
        await AIServiceCoordinator.preflight(prefs)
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
