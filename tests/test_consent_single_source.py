"""`ConsentRegistry` is the only consent ledger; `BotState` is a view over it."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.state import BotStateEnum
from tests.support.providers import spec
from tests.support.live_harness import FakeProvider
from tests.support.sessions import make_session


async def _consent_reaction_removed(session):
    await session.handle_consent_reaction(1, False)
    await session.handle_consent_reaction(2, False)


async def _all_reactions_cleared(session):
    await session.handle_reactions_cleared(None)


async def _consent_reactions_cleared(session):
    await session.handle_reactions_cleared("consent")


async def _status_message_deleted(session):
    await session.handle_status_message_deleted()


async def _control_lost(session):
    session.fence_control_lost()


async def _gateway_reconcile_fetch_failure(session):
    session.ui_manager.standby_message = MagicMock()
    session.ui_manager.fetch_status_message = AsyncMock(
        side_effect=RuntimeError("http 500")
    )
    assert await session.reconcile_after_gateway_reset() is True


async def _bot_state_idle(session):
    await session.bot_state.set_state(BotStateEnum.IDLE)


async def _disclosure_changing_set(session):
    live = FakeProvider(session.consent_registry)
    session.ai_coordinator.provider_specs.update(
        {"gemini-live": spec("gemini-live", factory=lambda **_kw: live)}
    )
    session.live.start_live_mode = AsyncMock(return_value=True)
    session.ui_manager.detach_for_disclosure = MagicMock(return_value=(None, None))
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    epoch = session.consent_registry.disclosure_epoch
    ctx = MagicMock()
    ctx.send = AsyncMock()
    await session.set_provider(ctx, "gemini-live")
    assert session.ai_coordinator.active_ai_service_manager is live
    assert session.consent_registry.disclosure_epoch == epoch + 1


REVOKE_ENTRY_POINTS = [
    _consent_reaction_removed,
    _all_reactions_cleared,
    _consent_reactions_cleared,
    _status_message_deleted,
    _control_lost,
    _gateway_reconcile_fetch_failure,
    _bot_state_idle,
    _disclosure_changing_set,
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "revoke", REVOKE_ENTRY_POINTS, ids=lambda f: f.__name__.strip("_")
)
async def test_every_public_revoke_entry_point_clears_the_single_ledger(revoke):
    session = await make_session()
    registry = session.consent_registry
    token = registry.grant(1).token
    registry.grant(2)
    assert session.bot_state.get_consented_user_ids() == {1, 2}

    await revoke(session)

    assert (
        session.bot_state.get_consented_user_ids()
        == set(registry.snapshot.grants)
        == set()
    )
    assert registry.grant(1).token != token
    await session.cleanup()
