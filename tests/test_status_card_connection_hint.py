"""The CONNECTION_ERROR card names the lost link and never suggests `/set`."""

import pytest

from src.bot.state import BotStateEnum
from tests.support.live_sessions import live_session


@pytest.mark.asyncio
async def test_connection_error_hint_matches_cause():
    session, _provider = await live_session()
    try:
        assert await session.handle_voice_connection_update(7, None) is False
        assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
        assert session.ui_manager.connection_issue == "voice"
        card = session.ui_manager.get_message_content()
        assert "Voice lost" in card and "trying to rejoin" in card
        assert "Add 🎙" not in card and "Remove 👂" in card
        assert "set " not in card
        assert "share one conversation" in card

        session.flags.control_link_down = True
        async with session.deps.lock:
            await session.deps.reconcile_under_lock()
        assert session.ui_manager.connection_issue == "control"
        assert "checking Discord reactions" in session.ui_manager.get_message_content()

        # Discord's control link is back; voice is still down.
        session.flags.control_link_down = False
        async with session.deps.lock:
            await session.deps.reconcile_under_lock()
        assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
        assert session.ui_manager.connection_issue == "voice"

        assert await session.handle_voice_connection_update(None, 7) is False
        assert session.bot_state.current_state is BotStateEnum.STANDBY
        assert session.ui_manager.connection_issue is None
    finally:
        await session.cleanup()
