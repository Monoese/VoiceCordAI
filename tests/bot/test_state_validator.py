"""Only the transitions listed in the validator are allowed."""

import pytest

from src.bot.state import BotStateEnum as S
from src.bot.state_validator import StateTransitionValidator
from src.exceptions import StateTransitionError

VALID = {
    S.IDLE: {S.STANDBY},
    S.STANDBY: {S.LIVE_OPENING, S.CONNECTION_ERROR, S.IDLE},
    S.LIVE_OPENING: {
        S.LIVE_ACTIVE,
        S.LIVE_CLOSING,
        S.STANDBY,
        S.CONNECTION_ERROR,
        S.IDLE,
    },
    S.LIVE_ACTIVE: {S.LIVE_CLOSING, S.STANDBY, S.CONNECTION_ERROR, S.IDLE},
    S.LIVE_CLOSING: {S.LIVE_OPENING, S.STANDBY, S.CONNECTION_ERROR, S.IDLE},
    S.CONNECTION_ERROR: {S.STANDBY, S.IDLE},
}


@pytest.mark.parametrize("before", S)
@pytest.mark.parametrize("after", S)
def test_transitions(before, after):
    if before is after or after in VALID[before]:
        StateTransitionValidator.validate(before, after)
        return
    with pytest.raises(StateTransitionError) as error:
        StateTransitionValidator.validate(before, after)
    text = str(error.value)
    assert f"Invalid state transition from {before.value} to {after.value}" in text
    assert all(state.value in text for state in VALID[before])
