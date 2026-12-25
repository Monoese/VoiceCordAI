"""An uncertain gateway reconcile fails closed on every consent-bearing capture."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.live_policy import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.support.live_harness import MANUAL_CAPS
from tests.support.live_sessions import live_session, open_call
from tests.support.sessions import wait_until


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
async def test_uncertain_reset_drops_a_press_without_asking(failure):
    session, provider = await live_session(MANUAL_CAPS)
    call = await open_call(session, provider)
    _break_reconcile(session, failure)

    assert await session.reconcile_after_gateway_reset() is True

    assert call.gated and call.ended_after is None
    assert not session.consent_registry.snapshot.permits
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.STANDBY)
    await session.wait_quiescent()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    # A notice, even though no wake-word consent was revoked.
    session.notices.send_notice.assert_awaited_once()
    text = session.notices.send_notice.await_args.args[0]
    assert Config.REACTION_TRIGGER_PTT in text
    assert Config.REACTION_GRANT_CONSENT not in text
    assert not provider.violations
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fetch", "enumerate"])
async def test_uncertain_reset_with_nothing_to_revoke_stays_quiet(failure):
    session, _provider = await live_session()
    _break_reconcile(session, failure)

    assert await session.reconcile_after_gateway_reset() is True

    assert session.bot_state.current_state is BotStateEnum.STANDBY
    session.notices.send_notice.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_uncertain_reset_ends_a_wake_word_call():
    session, provider = await live_session()
    await session.handle_consent_reaction(1, True)
    grant = session.consent_registry.snapshot.grants[1]
    session.live.runtime.on_wake_word_detected(1, grant.token, user_name="Alice")
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.ACTIVE)
    call = provider.sessions[-1]
    _break_reconcile(session, "fetch")

    assert await session.reconcile_after_gateway_reset() is True

    assert call.gated
    assert session.consent_registry.snapshot.grants == {}
    assert not session.live.wake_pool.has_user(1)
    assert session.budget.resident == set()
    await session.wait_quiescent()
    session.notices.send_notice.assert_awaited_once()
    text = session.notices.send_notice.await_args.args[0]
    assert Config.REACTION_GRANT_CONSENT in text
    assert Config.REACTION_TRIGGER_PTT in text
    await session.cleanup()
