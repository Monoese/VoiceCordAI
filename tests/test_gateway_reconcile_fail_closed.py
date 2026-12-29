"""An uncertain gateway reconcile fails closed on every consent-bearing capture."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.call_settings import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.support.ingress import write
from tests.support.live_harness import LIVE_CAPS
from tests.support.live_sessions import live_session
from tests.support.sessions import wait_until


def _break_reconcile(session, failure: str) -> None:
    session.ui_manager.standby_message = MagicMock()
    if failure == "fetch":
        session.ui_manager.fetch_status_message = AsyncMock(
            side_effect=RuntimeError("http 500")
        )
        return

    async def broken(type=None):
        raise RuntimeError("http 500")
        yield  # pragma: no cover

    session.ui_manager.fetch_status_message = AsyncMock(
        return_value=SimpleNamespace(
            reactions=[SimpleNamespace(emoji="👂", burst_count=0, users=broken)]
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fetch", "enumerate"])
async def test_uncertain_reset_drops_ear_bound_call(failure):
    session, provider = await live_session(LIVE_CAPS)
    await session.handle_consent_reaction(1, True)
    ear = session.consent_registry.snapshot.grants[1]
    write(session.live.ingress, 1)
    session.live.on_wake_detected(1, ear.token, 1)
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: provider.sessions)
    call = provider.sessions[-1]
    await session.wait_quiescent()
    session.notices.send_notice.reset_mock()
    _break_reconcile(session, failure)

    assert await session.reconcile_after_gateway_reset() is True

    assert call.gated
    assert not session.consent_registry.snapshot.calls
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.STANDBY)
    await session.wait_quiescent()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    session.notices.send_notice.assert_awaited_once()
    text = session.notices.send_notice.await_args.args[0]
    assert Config.REACTION_GRANT_CONSENT in text
    assert not provider.violations
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["fetch", "enumerate"])
async def test_uncertain_reset_with_nothing_to_revoke_stays_quiet(failure):
    session, _provider = await live_session()
    await session.wait_quiescent()
    session.notices.send_notice.reset_mock()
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
    write(session.live.ingress, 1)
    session.live.on_wake_detected(1, grant.token, 1)
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.ACTIVE)
    call = provider.sessions[-1]
    await session.wait_quiescent()
    session.notices.send_notice.reset_mock()
    _break_reconcile(session, "fetch")

    assert await session.reconcile_after_gateway_reset() is True

    assert call.gated
    assert session.consent_registry.snapshot.grants == {}
    assert not session.live.wake_pool.has_user(1)
    await session.wait_quiescent()
    session.notices.send_notice.assert_awaited_once()
    text = session.notices.send_notice.await_args.args[0]
    assert Config.REACTION_GRANT_CONSENT in text
    await session.cleanup()
