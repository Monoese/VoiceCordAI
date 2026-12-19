"""The CONNECTION_ERROR card only suggests `/set` when the AI side is down."""

import pytest

from src.bot.state import BotStateEnum
from tests.support.sessions import make_turn_session


async def _lose(session, cause: str) -> None:
    if cause in ("voice", "voice_and_ai"):
        assert await session.handle_voice_connection_update(7, None) is False
    if cause in ("ai", "voice_and_ai"):
        await session.deps.on_ai_disconnect(None)


async def _restore(session, cause: str) -> None:
    if cause in ("voice", "voice_and_ai"):
        assert await session.handle_voice_connection_update(None, 7) is False
    if cause in ("ai", "voice_and_ai"):
        await session.deps.on_ai_connect(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cause", "suggests_set"),
    [("voice", False), ("ai", True), ("voice_and_ai", False)],
)
async def test_connection_error_hint_matches_cause(cause, suggests_set):
    session = await make_turn_session()
    try:
        await _lose(session, cause)

        assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
        assert session.ui_manager.connection_issue == cause
        card = session.ui_manager.get_message_content()
        assert "Reconnecting automatically" in card
        assert "disconnect" in card and "connect" in card
        assert ("set openai" in card) is suggests_set
        if not suggests_set:
            assert "set " not in card
        assert "OPENAI" in card

        await _restore(session, cause)

        assert session.bot_state.current_state is BotStateEnum.STANDBY
        assert session.ui_manager.connection_issue is None
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_partial_recovery_narrows_the_hint():
    session = await make_turn_session()
    try:
        await _lose(session, "voice_and_ai")
        assert session.ui_manager.connection_issue == "voice_and_ai"

        await session.deps.on_ai_connect(None)  # AI is back; voice is still down.

        assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
        assert session.ui_manager.connection_issue == "voice"
        assert "set openai" not in session.ui_manager.get_message_content()
    finally:
        await session.cleanup()
