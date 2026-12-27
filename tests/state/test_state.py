import asyncio

import pytest

from src.bot.state import BotState, BotStateEnum
from src.core.consent import ConsentRegistry
from src.exceptions import StateTransitionError


@pytest.fixture
def consent() -> ConsentRegistry:
    return ConsentRegistry()


@pytest.fixture
def bot_state(consent) -> BotState:
    return BotState(consent)


def test_a_new_session_is_idle(bot_state):
    assert bot_state.current_state == BotStateEnum.IDLE
    assert bot_state.active_ai_provider_name is not None


@pytest.mark.asyncio
async def test_set_state_reports_whether_anything_changed(bot_state):
    assert await bot_state.set_state(BotStateEnum.IDLE) is False
    assert await bot_state.set_state(BotStateEnum.STANDBY) is True
    assert bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_a_step_that_makes_no_sense_changes_nothing(bot_state):
    with pytest.raises(StateTransitionError):
        await bot_state.set_state(BotStateEnum.CONNECTION_ERROR)
    assert bot_state.current_state == BotStateEnum.IDLE


@pytest.mark.asyncio
async def test_reset_to_idle_withdraws_wake_consent(bot_state, consent):
    await bot_state.set_state(BotStateEnum.STANDBY)
    consent.grant(7)

    await bot_state.reset_to_idle()

    assert bot_state.current_state == BotStateEnum.IDLE
    assert bot_state.get_consented_user_ids() == set()
    assert not consent.snapshot.grants


@pytest.mark.asyncio
async def test_connection_error_and_recovery(bot_state):
    # A failed /connect leaves the bot IDLE; flagging an error must not raise.
    assert await bot_state.enter_connection_error_state() is False
    assert await bot_state.recover_to_standby() is False
    assert bot_state.current_state == BotStateEnum.IDLE

    await bot_state.set_state(BotStateEnum.STANDBY)
    assert await bot_state.enter_connection_error_state() is True
    assert await bot_state.enter_connection_error_state() is False
    assert bot_state.current_state == BotStateEnum.CONNECTION_ERROR

    assert await bot_state.recover_to_standby() is True
    assert bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_set_active_ai_provider_name(bot_state):
    assert bot_state.active_ai_provider_name != "gemini-live"
    await bot_state.set_active_ai_provider_name("gemini-live")
    assert bot_state.active_ai_provider_name == "gemini-live"


@pytest.mark.asyncio
async def test_listeners_see_the_new_state(bot_state):
    seen = []

    async def observe():
        seen.append(bot_state.current_state)

    bot_state.subscribe_to_state_changes(observe)
    await bot_state.set_state(BotStateEnum.STANDBY)
    await asyncio.sleep(0)
    assert seen == [BotStateEnum.STANDBY]
