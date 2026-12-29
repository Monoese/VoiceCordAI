"""Names stay raw until notices or the Discord card are rendered."""

import warnings
from types import SimpleNamespace

import discord
import pytest

from src.bot.session.call_card import CallCard
from src.bot.session.live_call import CallStatus, Participant
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.notices import escape_inline, escape_markdown, member_display_name
from tests.support.sessions import make_session


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_inline_markdown_matches_discord():
    samples = [
        "_\\~|*` **bold** ||spoiler||",
        "## title\n- list\n  - nested\n> quote\n>>> block",
        "[name](https://a_b.example/p*q) https://a_b.example/",
        "@everyone\r\n<@123> - [](#two)\n# three",
    ]
    for raw in samples:
        flat = raw.replace("\r", " ").replace("\n", " ")
        flat = discord.utils.escape_mentions(flat).replace("<@123>", "<@\u200b123>")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            multiline = discord.utils.escape_markdown(raw, ignore_links=False)
            expected = discord.utils.escape_markdown(flat, ignore_links=False)
        assert escape_markdown(raw) == multiline
        assert escape_inline(raw) == expected


def test_name_fallbacks():
    guild = SimpleNamespace(get_member=lambda uid: None)
    assert member_display_name(guild, None) == "another user"
    assert member_display_name(guild, 7) == "User 7"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw, inline",
    [
        (
            "a`b\n@everyone **x**",
            "a\\`b @\u200beveryone \\*\\*x\\*\\*",
        ),
        ("<@123>", "<@\u200b123>"),
        ("https://x.io/```", r"https://x.io/\`\`\`"),
    ],
)
async def test_raw_names_are_escaped_in_cards_and_live_notices(raw, inline):
    assert escape_inline(raw) == inline
    session = await make_session()
    member = SimpleNamespace(display_name=raw, id=1)
    session.guild.get_member = lambda uid: member if uid == 1 else None
    try:
        for phase in (LiveWindowState.OPENING, LiveWindowState.ACTIVE):
            person = Participant(1, raw, "button", phase is LiveWindowState.ACTIVE)
            session.ui_manager.call_card = CallCard(
                CallStatus(phase, (person,), 1), 1_800_000_000, ""
            )
            card = session.ui_manager.get_message_content()
            assert inline in card
            assert raw not in card
    finally:
        await session.cleanup()
