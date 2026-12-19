"""
Unit tests for the StateTransitionValidator.

This module tests the state transition validation logic to ensure
that only valid state transitions are allowed and invalid ones
are properly rejected with appropriate error messages.
"""

import pytest
from src.bot.state import BotStateEnum
from src.bot.state_validator import StateTransitionValidator
from src.exceptions import StateTransitionError


class TestStateTransitionValidator:
    """Test cases for the StateTransitionValidator class."""

    def test_valid_transitions_from_idle(self):
        """Test all valid transitions from IDLE state."""
        # IDLE -> STANDBY (connect)
        StateTransitionValidator.validate(BotStateEnum.IDLE, BotStateEnum.STANDBY)

    def test_valid_transitions_from_standby(self):
        """Test all valid transitions from STANDBY state."""
        # STANDBY -> RECORDING (PTT/wake word)
        StateTransitionValidator.validate(BotStateEnum.STANDBY, BotStateEnum.RECORDING)

        # STANDBY -> IDLE (disconnect)
        StateTransitionValidator.validate(BotStateEnum.STANDBY, BotStateEnum.IDLE)

        # STANDBY -> CONNECTION_ERROR (connection issues)
        StateTransitionValidator.validate(
            BotStateEnum.STANDBY, BotStateEnum.CONNECTION_ERROR
        )

    def test_valid_transitions_from_recording(self):
        """Test all valid transitions from RECORDING state."""
        # RECORDING -> STANDBY (recording finished)
        StateTransitionValidator.validate(BotStateEnum.RECORDING, BotStateEnum.STANDBY)

        # RECORDING -> CONNECTION_ERROR (connection issues)
        StateTransitionValidator.validate(
            BotStateEnum.RECORDING, BotStateEnum.CONNECTION_ERROR
        )

        # RECORDING -> IDLE (disconnect mid-recording)
        StateTransitionValidator.validate(BotStateEnum.RECORDING, BotStateEnum.IDLE)

    def test_valid_transitions_from_connection_error(self):
        """Test all valid transitions from CONNECTION_ERROR state."""
        # CONNECTION_ERROR -> STANDBY (recovery)
        StateTransitionValidator.validate(
            BotStateEnum.CONNECTION_ERROR, BotStateEnum.STANDBY
        )

        # CONNECTION_ERROR -> IDLE (disconnect/give up)
        StateTransitionValidator.validate(
            BotStateEnum.CONNECTION_ERROR, BotStateEnum.IDLE
        )

    def test_self_transitions_are_allowed(self):
        """Test that self-transitions (same state) are allowed."""
        for state in BotStateEnum:
            # Self-transitions should not raise an exception
            StateTransitionValidator.validate(state, state)

    def test_invalid_transitions_from_idle(self):
        """Test invalid transitions from IDLE state."""
        with pytest.raises(StateTransitionError) as exc_info:
            StateTransitionValidator.validate(BotStateEnum.IDLE, BotStateEnum.RECORDING)
        assert "Invalid state transition from idle to recording" in str(exc_info.value)

        with pytest.raises(StateTransitionError):
            StateTransitionValidator.validate(
                BotStateEnum.IDLE, BotStateEnum.CONNECTION_ERROR
            )

    def test_invalid_transitions_from_recording(self):
        """Test invalid transitions from RECORDING state."""
        for target in (
            BotStateEnum.LIVE_OPENING,
            BotStateEnum.LIVE_ACTIVE,
            BotStateEnum.LIVE_CLOSING,
        ):
            with pytest.raises(StateTransitionError) as exc_info:
                StateTransitionValidator.validate(BotStateEnum.RECORDING, target)
            assert f"Invalid state transition from recording to {target.value}" in str(
                exc_info.value
            )

    def test_invalid_transitions_from_connection_error(self):
        """Test invalid transitions from CONNECTION_ERROR state."""
        with pytest.raises(StateTransitionError) as exc_info:
            StateTransitionValidator.validate(
                BotStateEnum.CONNECTION_ERROR, BotStateEnum.RECORDING
            )
        assert "Invalid state transition from connection_error to recording" in str(
            exc_info.value
        )

    def test_error_message_includes_valid_transitions(self):
        """Test that error messages include the list of valid transitions."""
        with pytest.raises(StateTransitionError) as exc_info:
            StateTransitionValidator.validate(
                BotStateEnum.CONNECTION_ERROR, BotStateEnum.RECORDING
            )

        error_message = str(exc_info.value)
        assert (
            "Invalid state transition from connection_error to recording"
            in error_message
        )
        assert "Valid transitions from connection_error:" in error_message
        assert "standby" in error_message
        assert "idle" in error_message
