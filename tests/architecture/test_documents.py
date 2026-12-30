"""The documents must not name what no longer exists."""

import re
from pathlib import Path

import pytest

from src.bot.cogs.voice_cog import VoiceCog
from src.config.config import Config

ROOT = Path(__file__).resolve().parents[2]
SETTING = r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+"
DOCUMENTS = ("README.md", "docs/hosting.md")
DEVELOPMENT_DOCS = tuple(
    path.relative_to(ROOT).as_posix()
    for path in sorted((ROOT / "docs/development").glob("*.md"))
)


def _text(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _anchors(text: str) -> set[str]:
    titles = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles}


@pytest.mark.parametrize("name", [*DOCUMENTS, "AGENTS.md", *DEVELOPMENT_DOCS])
def test_links_lead_somewhere(name):
    for link in re.findall(r"\]\(([^)]+)\)", _text(name)):
        if link.startswith("https://"):
            continue
        path, _, anchor = link.partition("#")
        target = (ROOT / name).parent / path if path else ROOT / name
        assert target.exists(), link
        if anchor:
            assert anchor in _anchors(target.read_text(encoding="utf-8")), link


@pytest.mark.parametrize("name", DOCUMENTS)
def test_named_commands_and_settings_exist(name):
    text = _text(name)
    commands = {c.name for c in VoiceCog.__cog_commands__ if not c.hidden}
    assert set(re.findall(r"`/([a-z]+)[ `]", text)) <= commands
    settings = set(re.findall(rf"^#? ?({SETTING})=", _text(".env.example"), re.M))
    assert set(re.findall(rf"\b({SETTING})\b(?!\.md)", text)) <= settings


def test_every_example_setting_is_known():
    names = set(re.findall(rf"^#? ?({SETTING})=", _text(".env.example"), re.M))
    assert {n for n in names if not hasattr(Config, n)} == set()


def test_readme_stays_short():
    assert len(_text("README.md").splitlines()) < 100
