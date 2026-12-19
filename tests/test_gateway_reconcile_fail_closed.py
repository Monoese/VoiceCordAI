"""An uncertain gateway reconcile fails closed on every consent-bearing capture."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.state import BotStateEnum, RecordingMethod
from src.config.config import Config
from tests.support.sessions import drain_turns, fake_turn_provider, make_turn_session


def _break_reconcile(session, failure: str) -> None:
    session.ui_manager.standby_message = MagicMock()
    if failure == "fetch":
        session.ui_manager.fetch_status_message = AsyncMock(
            side_effect=RuntimeError("http 500")
        )
        return

    async def broken():
        raise RuntimeError("http 500")
        yield  # pragma: no cover

    session.ui_manager.fetch_status_message = AsyncMock(
        return_value=SimpleNamespace(
            reactions=[SimpleNamespace(emoji="👂", users=broken)]
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fetch", "enumerate"])
async def test_uncertain_reset_aborts_turn_ptt_without_sending(failure, monkeypatch):
    monkeypatch.setattr(Config, "MAX_RECORDING_SECONDS", 0.05)
    mgr = fake_turn_provider()
    session = await make_turn_session(mgr)
    await session.handle_pushtotalk_reaction(1, True)
    sid = session.bot_state.current_session_id
    assert session.bot_state.current_state is BotStateEnum.RECORDING
    _break_reconcile(session, failure)

    assert await session.reconcile_after_gateway_reset() is True

    assert session.bot_state.current_state is BotStateEnum.STANDBY
    session.turns.audio_sink.abort_recording.assert_called_once_with(sid)
    session.turns.audio_sink.stop_and_get_audio.assert_not_called()
    await asyncio.sleep(0.1)  # past MAX_RECORDING_SECONDS: the timer must be dead
    await drain_turns(session)
    mgr.send_audio_turn.assert_not_awaited()
    session.turns.audio_sink.stop_and_get_audio.assert_not_called()
    session.notices.send_notice.assert_awaited_once()  # notice even though nothing was revoked
    text = session.notices.send_notice.await_args.args[0]
    assert "discarded, not sent" in text
    assert Config.REACTION_TRIGGER_PTT in text
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fetch", "enumerate"])
async def test_uncertain_reset_with_nothing_to_revoke_stays_quiet(failure):
    mgr = fake_turn_provider()
    session = await make_turn_session(mgr)
    _break_reconcile(session, failure)

    assert await session.reconcile_after_gateway_reset() is True

    assert session.bot_state.current_state is BotStateEnum.STANDBY
    session.turns.audio_sink.abort_recording.assert_not_called()
    session.notices.send_notice.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_uncertain_reset_keeps_wake_only_behaviour():
    mgr = fake_turn_provider()
    session = await make_turn_session(mgr)
    await session.handle_consent_reaction(1, True)
    token = session.bot_state.get_consent_token(1)
    await session.on_wake_word_detected(SimpleNamespace(id=1, name="Alice"), token)
    sid = session.bot_state.current_session_id
    assert session.bot_state.recording_method is RecordingMethod.WakeWord
    _break_reconcile(session, "fetch")

    assert await session.reconcile_after_gateway_reset() is True

    assert session.bot_state.current_state is BotStateEnum.STANDBY
    assert session.bot_state.get_consented_user_ids() == set()
    assert session.consent_registry.snapshot.grants == {}
    session.turns.audio_sink.abort_recording.assert_called_once_with(sid)
    session.turns.audio_sink.remove_user.assert_called_once_with(
        1, expected_token=token
    )
    await drain_turns(session)
    mgr.send_audio_turn.assert_not_awaited()
    session.notices.send_notice.assert_awaited_once()
    text = session.notices.send_notice.await_args.args[0]
    assert Config.REACTION_GRANT_CONSENT in text
    assert Config.REACTION_TRIGGER_PTT in text
    assert "discarded, not sent" not in text
    await session.cleanup()
