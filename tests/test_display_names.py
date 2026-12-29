"""Names stay raw until notices or the Discord card are rendered."""

import warnings
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.bot.session.live_policy import BusyNotice, LiveWindowState
from src.bot.session.live_window import LiveHealthNotice, LiveWindowStatus
from src.bot.session.notices import escape_markdown, escape_inline, member_display_name
from tests.support import probe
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
            status = LiveWindowStatus(phase, 1, raw, "ptt", None, None)
            session.ui_manager.turn_status = lambda status=status: status
            card = session.ui_manager.get_message_content()
            assert inline in card
            assert ("capturing" in card) is (phase is LiveWindowState.OPENING)

        runtime = MagicMock()
        runtime.wait_idle = AsyncMock()
        runtime.status.consent_source = "wake_word"
        runtime.answers.return_value = False
        runtime.on_ptt_added.return_value = "already_owner"
        probe.install_live_runtime(session, runtime)
        await session.handle_pushtotalk_reaction(1, True, member)
        runtime.on_ptt_added.assert_called_once_with(1, user_name=raw)
        await session.live.on_busy(BusyNotice(2, 1))
        await session.live.on_health(
            LiveHealthNotice(1, "open_failed", "auth", user_id=1)
        )
        await session.wait_quiescent()
        assert session.notices.send_notice.await_count == 3
        for call in session.notices.send_notice.await_args_list:
            assert inline in call.args[0]
            assert raw not in call.args[0]
    finally:
        probe.install_live_runtime(session, None)
        await session.cleanup()
