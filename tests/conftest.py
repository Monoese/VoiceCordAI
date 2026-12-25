"""Suite-wide determinism: no .env, no Config bleed, fresh global detector budget."""

import os
import re
from pathlib import Path

# Before src.config is imported: drop every setting this shell happens to have.
_CONFIG_SOURCE = Path(__file__).parents[1] / "src/config/config.py"
for _name in set(re.findall(r'"([A-Z][A-Z0-9_]+)"', _CONFIG_SOURCE.read_text())):
    if _name not in ("HOME", "PATH"):
        os.environ.pop(_name, None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DISCORD_TOKEN"] = "test"

import pytest  # noqa: E402

from src.bot.session.context import DetectorBudget  # noqa: E402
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
    DetectorBudget.clear()
    yield
    DetectorBudget.clear()
