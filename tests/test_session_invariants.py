"""Public-API invariant kill tests for ``GuildSession``.

Pins surviving mutation-audit sites (M05–M08, M12) using only public
``GuildSession`` methods and ``tests.support.probe`` for internal inspection so
Phase 5's refactor does not have to edit these test bodies.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from src.bot.session.live_window import LiveWindowRuntime
from src.config.config import Config
from tests.support import probe
from tests.support.live_harness import FakeProvider
from tests.support.sessions import make_turn_session
from tests.support.providers import spec


def _reaction_with_users(emoji: str, user_ids: list[int]):
    async def _users():
        for uid in user_ids:
            yield SimpleNamespace(id=uid)

    return SimpleNamespace(emoji=emoji, users=_users)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["ptt", None, "consent"])
async def test_bulk_ptt_clear_revokes_live_permits(kind):
    """Kills M05: bulk PTT (or all) reaction clear revokes Live PTT permits and notifies runtime."""
    session = await make_turn_session()
    try:
        rt_mock = MagicMock(spec=LiveWindowRuntime)
        rt_mock.close = AsyncMock()
        probe.install_live_runtime(session, rt_mock)
        consent = probe.consent(session)
        consent.issue_ptt_permit(1)
        consent.issue_ptt_permit(2)

        await session.handle_reactions_cleared(kind)

        if kind == "ptt":
            assert consent.snapshot.permits == {}
            assert rt_mock.on_ptt_removed.call_count == 2
            rt_mock.on_ptt_removed.assert_has_calls([call(1), call(2)], any_order=True)
        elif kind is None:
            assert consent.snapshot.permits == {}
        else:
            assert set(consent.snapshot.permits) == {1, 2}
            rt_mock.on_ptt_removed.assert_not_called()
    finally:
        await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["fence", "deleted"])
async def test_fence_disconnects_live_runtime(trigger):
    """Kills M06: fencing control loss disconnects the Live runtime exactly once and empties consent."""
    session = await make_turn_session()
    try:
        rt_mock = MagicMock(spec=LiveWindowRuntime)
        rt_mock.close = AsyncMock()
        probe.install_live_runtime(session, rt_mock)
        consent = probe.consent(session)
        consent.grant(1)
        consent.issue_ptt_permit(2)

        if trigger == "fence":
            session.fence_control_lost()
            session.fence_control_lost()
        else:
            assert await session.handle_status_message_deleted() is True
            assert await session.handle_status_message_deleted() is False

        rt_mock.on_disconnect.assert_called_once()
        assert consent.snapshot.grants == {}
        assert consent.snapshot.permits == {}
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_reconcile_revokes_stale_live_permits():
    """Kills M07: gateway reconcile revokes Live PTT permits whose reactions vanished."""
    session = await make_turn_session()
    try:
        rt_mock = MagicMock(spec=LiveWindowRuntime)
        rt_mock.close = AsyncMock()
        probe.install_live_runtime(session, rt_mock)
        consent = probe.consent(session)
        consent.issue_ptt_permit(1)
        consent.issue_ptt_permit(2)

        session.ui_manager.standby_message = MagicMock()
        session.ui_manager.fetch_status_message = AsyncMock(
            return_value=SimpleNamespace(
                reactions=[_reaction_with_users(Config.REACTION_TRIGGER_PTT, [1])]
            )
        )

        assert await session.reconcile_after_gateway_reset() is True
        assert set(consent.snapshot.permits) == {1}
        rt_mock.on_ptt_removed.assert_called_once_with(2)
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_switch_rebuild_failure_fails_closed():
    """Kills M08: failed disclosure status-card rebuild on provider switch fails closed."""
    session = await make_turn_session()
    try:
        consent = probe.consent(session)
        await session.handle_consent_reaction(1, True)
        assert 1 in consent.snapshot.grants

        candidate = FakeProvider(consent)
        session.ai_coordinator.provider_specs["openai-live"] = spec(
            "openai-live", factory=lambda **_: candidate
        )
        session.voice_connection.start_listening = MagicMock(return_value=True)
        session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=False)
        session.on_session_lost = MagicMock()
        ctx = SimpleNamespace(send=AsyncMock(), channel=MagicMock())

        await session.set_provider(ctx, "openai-live")

        session.on_session_lost.assert_called_once_with("status message unavailable")
        ctx.send.assert_awaited_once()
        assert "Failed to update the status message" in ctx.send.await_args.args[0]
        assert consent.snapshot.grants == {}
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_consent_grant_waits_for_action_lock():
    """Kills M12: handle_consent_reaction(add) serializes behind _action_lock and rejects stale tickets."""
    session = await make_turn_session()
    try:
        consent = probe.consent(session)
        state = probe.bot_state(session)

        async with probe.action_lock(session):
            add_task = asyncio.create_task(session.handle_consent_reaction(1, True))
            for _ in range(3):
                await asyncio.sleep(0)
            assert state.get_consented_user_ids() == set()
            assert consent.snapshot.grants == {}

            rem_task = asyncio.create_task(session.handle_consent_reaction(1, False))
            await asyncio.sleep(0)

        await asyncio.gather(add_task, rem_task)
        await session.wait_quiescent()

        assert state.get_consented_user_ids() == set()
        assert consent.snapshot.grants == {}
        assert 1 not in probe.resident_detectors(session)
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_start_cleanup_fences_consent_before_first_await():
    """A direct cleanup() revokes consent synchronously, before teardown awaits anything."""
    session = await make_turn_session()
    consent = probe.consent(session)
    consent.grant(1)
    consent.issue_ptt_permit(2)

    task = session.start_cleanup()
    assert consent.snapshot.grants == {}
    assert consent.snapshot.permits == {}
    await task


@pytest.mark.asyncio
async def test_wait_quiescent_awaits_notices_spawned_during_live_wait_idle():
    """A callback that spawns a notice while the Live runtime drains is awaited too."""
    session = await make_turn_session()
    fired = False

    async def wait_idle():
        nonlocal fired
        if not fired:
            fired = True
            session.ai_coordinator.on_turn_error("server_error")

    rt_mock = MagicMock(spec=LiveWindowRuntime)
    rt_mock.wait_idle = AsyncMock(side_effect=wait_idle)
    probe.install_live_runtime(session, rt_mock)
    try:
        await session.wait_quiescent()
        assert fired
        session.send_notice.assert_awaited_once()
        assert "couldn't get a reply" in session.send_notice.await_args.args[0]
        assert probe.pending_tasks(session) == set()
    finally:
        probe.install_live_runtime(session, None)
        await session.cleanup()


@pytest.mark.asyncio
async def test_cleanup_revokes_all_consent():
    """Teardown leaves no wake grant or PTT permit behind in the session's registry."""
    session = await make_turn_session()
    consent = probe.consent(session)
    consent.grant(1)
    consent.issue_ptt_permit(2)

    await session.cleanup()
    await session.wait_quiescent()

    assert consent.snapshot.grants == {}
    assert consent.snapshot.permits == {}
    assert probe.pending_tasks(session) == set()
