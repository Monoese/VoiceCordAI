"""Suite-wide determinism: no .env, no Config bleed."""

import os
import re
import sys
from pathlib import Path

from src.core.preferences import SETTINGS

# Before src.config is imported: drop every setting this shell happens to have.
_CONFIG_SOURCE = Path(__file__).parents[1] / "src/config/config.py"
for _name in (
    set(re.findall(r'"([A-Z][A-Z0-9_]+)"', _CONFIG_SOURCE.read_text()))
    | SETTINGS.keys()
    | {"ALLOWED_ROLE_IDS", "ALLOWED_USER_IDS"}
):
    if _name not in ("HOME", "PATH"):
        os.environ.pop(_name, None)
os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ["DISCORD_TOKEN"] = "test"

import pytest  # noqa: E402
import pytest_asyncio  # noqa: E402

from src.config.config import Config  # noqa: E402

_MISSING = object()
_CONFIG_SNAPSHOT = {k: v for k, v in vars(Config).items() if k.isupper()}


@pytest.fixture(autouse=True)
def _restore_config(tmp_path):
    """Undo direct `Config.X = ...` writes that bypass monkeypatch."""
    from tests.support.settings import Scenario

    scenario = vars(Scenario).copy()
    Config.MEMBERS_INTENT = True
    Config.PI_WORKDIR = tmp_path
    Config.DATA_DIR = tmp_path / "data"
    yield
    for key in set(vars(Scenario)) - set(scenario):
        delattr(Scenario, key)
    for key, value in scenario.items():
        if key.isupper():
            setattr(Scenario, key, value)
    for key in [k for k in vars(Config) if k.isupper() and k not in _CONFIG_SNAPSHOT]:
        delattr(Config, key)
    for key, value in _CONFIG_SNAPSHOT.items():
        if vars(Config).get(key, _MISSING) is not value:
            setattr(Config, key, value)


@pytest_asyncio.fixture(autouse=True)
async def _close_test_bots():
    yield
    if "tests.support.commands" in sys.modules:
        from tests.support.commands import opened_bots

        while opened_bots:
            await opened_bots.pop().remove_cog("VoiceCog")
