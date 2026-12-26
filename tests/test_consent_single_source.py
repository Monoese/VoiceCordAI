"""`ConsentRegistry` is the only consent ledger; `BotState` is a view over it."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.state import BotStateEnum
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


REVOKE_ENTRY_POINTS = [
    _consent_reaction_removed,
    _all_reactions_cleared,
    _consent_reactions_cleared,
    _status_message_deleted,
    _control_lost,
    _gateway_reconcile_fetch_failure,
    _bot_state_idle,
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
