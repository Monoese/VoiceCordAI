"""Names stay raw until notices or the Discord card are rendered."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.live_window import BusyNotice, LiveHealthNotice
from src.bot.session.notices import code_span_safe, escape_inline, member_display_name
from src.bot.state import BotStateEnum, RecordingMethod
from tests.support import probe
from tests.support.sessions import make_turn_session


def test_name_fallbacks_and_truncation():
    guild = SimpleNamespace(get_member=lambda uid: None)
    assert member_display_name(guild, None) == "another user"
    assert member_display_name(guild, 7) == "User 7"
    assert code_span_safe("a`b\nc", 4) == "aʼb "


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw, span, inline",
    [
        (
            "a`b\n@everyone **x**",
            "aʼb @\u200beveryone **x**",
            "a\\`b @\u200beveryone \\*\\*x\\*\\*",
        ),
        ("<@123>", "<@\u200b123>", "<@\u200b123>"),
    ],
)
async def test_raw_names_are_escaped_in_cards_and_live_notices(raw, span, inline):
    assert escape_inline(raw) == inline
    session = await make_turn_session()
    member = SimpleNamespace(display_name=raw, id=1)
    session.guild.get_member = lambda uid: member if uid == 1 else None
    state = session.bot_state
    try:
        await state.start_recording(
            method=RecordingMethod.PushToTalk, user_id=1, user_name=raw
        )
        assert span in session.ui_manager.get_message_content()
        await state.set_state(BotStateEnum.STANDBY)
        for target in (BotStateEnum.LIVE_OPENING, BotStateEnum.LIVE_ACTIVE):
            await state.set_live_state(target, user_id=1, user_name=raw)
            assert state.get_authority_user_name() == raw
            card = session.ui_manager.get_message_content()
            assert span in card
            opening = target is BotStateEnum.LIVE_OPENING
            assert ("you can speak now" in card) is opening

        runtime = MagicMock()
        runtime.wait_idle = AsyncMock()
        runtime.status.consent_source = "wake_word"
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
