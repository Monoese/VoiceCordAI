"""`ConsentRegistry` is the only consent ledger; `BotState` is a view over it."""

import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.ai_services.interface import LiveProviderBase
from src.audio.sinks import ManualControlSink
from src.bot.state import BotState, BotStateEnum
from src.core.consent import ConsentRegistry
from tests.support.providers import spec
from tests.support.sessions import make_turn_session


class _FakeLive(LiveProviderBase):
    capabilities = SimpleNamespace(modes=frozenset({"live_window"}))
    processing_audio_format = (24000, 1)
    response_audio_format = (24000, 1)

    def __init__(self, **_):
        self.suppress_callbacks = MagicMock()

    async def open_window(self, **_):
        raise AssertionError("not opened in this test")

    def validate_ready(self):
        pass

    def config_fingerprint(self):
        return "fp"

    async def aclose(self):
        pass


def _assert_views_agree(state: BotState, registry: ConsentRegistry) -> None:
    grants = registry.snapshot.grants
    assert state.get_consented_user_ids() == set(grants)
    for uid, grant in grants.items():
        assert state.get_consent_token(uid) == grant.token
        assert state.is_consent_token_valid(uid, grant.token)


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
    live = _FakeLive()
    session.ai_coordinator.provider_specs.update(
        {"openai-live": spec("openai-live", factory=lambda **_kw: live)}
    )
    session.live.start_live_mode = AsyncMock(return_value=True)
    session.ui_manager.detach_for_disclosure = MagicMock(return_value=(None, None))
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    epoch = session.consent_registry.disclosure_epoch
    ctx = MagicMock()
    ctx.send = AsyncMock()
    await session.set_provider(ctx, "openai-live")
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
    session = await make_turn_session()
    registry = session.consent_registry
    token_1 = await session.bot_state.grant_consent(1)
    token_2 = await session.bot_state.grant_consent(2)
    assert {uid: g.token for uid, g in registry.snapshot.grants.items()} == {
        1: token_1,
        2: token_2,
    }

    await revoke(session)

    assert (
        session.bot_state.get_consented_user_ids()
        == set(registry.snapshot.grants)
        == set()
    )
    assert not session.bot_state.is_consent_token_valid(1, token_1)
    await session.cleanup()


@pytest.mark.asyncio
async def test_random_operations_keep_bot_state_and_registry_identical():
    rng = random.Random(0xC0_5E_47)
    registry = ConsentRegistry()
    state = BotState(consent=registry)
    users = range(1, 6)
    ptt_only_seen = 0
    for step in range(1000):
        op = rng.randrange(7)
        uid = rng.choice(users)
        if op == 0:
            token = await state.grant_consent(uid)
            assert registry.snapshot.grants[uid].token == token
        elif op == 1:
            assert registry.grant(uid).token == state.get_consent_token(uid)
        elif op == 2:
            expected = state.get_consent_token(uid)
            assert state.revoke_consent_sync(uid) == expected
        elif op == 3:
            registry.revoke_sync(uid)
        elif op == 4:
            state.revoke_all_consent_sync() if rng.random() < 0.5 else registry.revoke_all_sync()
        elif op == 5:
            if state.current_state is BotStateEnum.IDLE:
                await state.set_state(BotStateEnum.STANDBY)
            else:
                await state.set_state(BotStateEnum.IDLE)
                assert registry.snapshot.grants == {}
        else:
            registry.issue_ptt_permit(uid)  # PTT permits never appear as wake consent
        _assert_views_agree(state, registry)
        snap = registry.snapshot
        for permit_only in set(snap.permits) - set(snap.grants):
            assert state.get_consent_token(permit_only) is None, f"step {step}"
            ptt_only_seen += 1
    assert ptt_only_seen  # the permit-only case was actually exercised


@pytest.mark.asyncio
async def test_manual_control_sink_sees_registry_revoke_without_guild_session():
    registry = ConsentRegistry()
    state = BotState(consent=registry)
    await state.set_state(BotStateEnum.STANDBY)
    sink = ManualControlSink(state, set(), AsyncMock(), AsyncMock())
    try:
        kept = registry.grant(2).token
        with patch("src.audio.sinks.Model"):
            assert sink.add_user(2, kept) is True

        token = registry.grant(1).token

        def revoke_while_loading(**_kwargs):
            registry.revoke_sync(1)  # e.g. a gateway reaction-remove mid ONNX load
            return MagicMock()

        with patch("src.audio.sinks.Model", side_effect=revoke_while_loading):
            assert sink.add_user(1, token) is False
        assert not sink.has_user(1) and sink.has_user(2)
        assert not state.is_consent_token_valid(1, token)
    finally:
        sink.cleanup()
