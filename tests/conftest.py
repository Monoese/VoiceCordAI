"""Suite-wide determinism: no .env, no Config bleed, fresh global detector budget."""

import os

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")  # must run before src.config is imported
os.environ.setdefault("DISCORD_TOKEN", "test")

import pytest  # noqa: E402

from src.bot.session.guild_session import GuildSession  # noqa: E402
from src.config.config import Config  # noqa: E402

_MISSING = object()
_CONFIG_SNAPSHOT = {k: v for k, v in vars(Config).items() if k.isupper()}


@pytest.fixture(autouse=True)
def _restore_config():
    """Undo direct `Config.X = ...` writes that bypass monkeypatch."""
    yield
    for key in [k for k in vars(Config) if k.isupper() and k not in _CONFIG_SNAPSHOT]:
        delattr(Config, key)
    for key, value in _CONFIG_SNAPSHOT.items():
        if vars(Config).get(key, _MISSING) is not value:
            setattr(Config, key, value)


@pytest.fixture(autouse=True)
def _fresh_detector_budget():
    GuildSession._global_detectors.clear()
    yield
    GuildSession._global_detectors.clear()
