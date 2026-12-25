from dataclasses import FrozenInstanceError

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


async def _in_a_call(state: BotState) -> None:
    await state.set_state(BotStateEnum.STANDBY)
    await state.set_live_state(BotStateEnum.LIVE_OPENING, user_id=42, user_name="Ada")


def test_a_new_session_is_idle(bot_state):
    assert bot_state.current_state == BotStateEnum.IDLE
    assert bot_state.authority_user_id == "anyone"
    assert bot_state.active_ai_provider_name is not None


@pytest.mark.asyncio
async def test_set_state_reports_whether_anything_changed(bot_state):
    assert await bot_state.set_state(BotStateEnum.IDLE) is False
    assert await bot_state.set_state(BotStateEnum.STANDBY) is True
    assert bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
@pytest.mark.parametrize("in_call", [False, True])
async def test_reset_to_idle_withdraws_wake_consent(bot_state, consent, in_call):
    await bot_state.set_state(BotStateEnum.STANDBY)
    consent.grant(7)
    if in_call:
        await bot_state.set_live_state(
            BotStateEnum.LIVE_OPENING, user_id=7, user_name="Ada"
        )

    await bot_state.reset_to_idle()

    assert bot_state.current_state == BotStateEnum.IDLE
    assert bot_state.authority_user_id == "anyone"
    assert bot_state.get_consented_user_ids() == set()
    assert not consent.snapshot.grants


@pytest.mark.asyncio
async def test_connection_error_and_recovery(bot_state):
    # A failed /connect leaves the bot IDLE; flagging an error must not raise.
    assert await bot_state.enter_connection_error_state() is False
    assert await bot_state.recover_to_standby() is False
    assert bot_state.current_state == BotStateEnum.IDLE

    await _in_a_call(bot_state)
    assert await bot_state.enter_connection_error_state() is True
    assert await bot_state.enter_connection_error_state() is False
    assert bot_state.current_state == BotStateEnum.CONNECTION_ERROR
    assert bot_state.authority_user_id == "anyone"

    assert await bot_state.recover_to_standby() is True
    assert bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_set_active_ai_provider_name(bot_state):
    assert bot_state.active_ai_provider_name != "gemini-live"
    await bot_state.set_active_ai_provider_name("gemini-live")
    assert bot_state.active_ai_provider_name == "gemini-live"


@pytest.mark.asyncio
async def test_snapshot_published_before_notification(bot_state):
    await bot_state.set_state(BotStateEnum.STANDBY)
    with pytest.raises(StateTransitionError):
        await bot_state.set_state(BotStateEnum.LIVE_ACTIVE)
    seen = []

    async def observe():
        seen.append(bot_state.snapshot)

    bot_state._notify_listeners = observe
    await _in_a_call(bot_state)
    await bot_state.enter_connection_error_state()
    opening, error = seen
    assert (opening.authority_user_id, opening.authority_user_name) == (42, "Ada")
    assert error.authority_user_id == "anyone"
    with pytest.raises(FrozenInstanceError):
        opening.authority_user_id = 2
