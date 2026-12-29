"""Public-API invariant kill tests for ``GuildSession``.

Pins surviving mutation-audit sites (M05–M08, M12) using only public
``GuildSession`` methods and ``tests.support.probe`` for internal inspection so
Phase 5's refactor does not have to edit these test bodies.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.bot.session.live_call import WakeWord
from tests.support import probe
from tests.support.live_sessions import Card, live_session, open_call
from tests.support.sessions import make_session, wait_until


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [None, "consent"])
async def test_bulk_clear_takes_only_ear_bound_people_out(kind):
    session, provider = await live_session()
    try:
        call = await open_call(session, provider)
        await session.handle_consent_reaction(1, True)
        grant = session.consent_registry.grant(2)
        session.voice_connection.current_channel().voice_states[2] = None
        await session.live.runtime.join(2, "Bob", WakeWord(grant.token))
        await session.handle_reactions_cleared(kind)
        snap = session.consent_registry.snapshot
        assert not snap.grants and set(snap.calls) == {1}
        assert not call.gated
    finally:
        await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["fence", "deleted"])
async def test_fence_disconnects_live_runtime(trigger):
    """Kills M06: fencing control loss disconnects the Live runtime exactly once and empties consent."""
    session, provider = await live_session()
    try:
        call = await open_call(session, provider)
        runtime = session.live.runtime
        runtime.on_disconnect = MagicMock(wraps=runtime.on_disconnect)
        consent = probe.consent(session)
        consent.grant(1)

        if trigger == "fence":
            session.fence_control_lost()
            session.fence_control_lost()
        else:
            assert await session.handle_status_message_deleted() is True
            assert await session.handle_status_message_deleted() is False

        assert call.gated
        runtime.on_disconnect.assert_called_once()
        assert consent.snapshot.grants == {}
        assert consent.snapshot.calls == {}
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_reconcile_revokes_stale_ears():
    session, provider = await live_session()
    try:
        card = Card(session, ear={1})
        card.super_ear.add(3)
        session.consent_registry.grant(3)
        session.consent_registry.grant(1)
        ear = session.consent_registry.grant(2)
        session.voice_connection.current_channel().voice_states[2] = None
        session.live.runtime.join(2, "Bob", WakeWord(ear.token))
        await wait_until(lambda: provider.pending)
        provider.resolve_all()
        await wait_until(lambda: provider.sessions)
        assert await session.reconcile_after_gateway_reset()
        assert set(session.consent_registry.snapshot.grants) == {1, 3}
        assert not session.consent_registry.snapshot.calls
        assert provider.sessions[0].gated
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_consent_changes_apply_in_order_without_waiting_for_an_action():
    """A waiting change would be invisible to a withdrawal or a gateway re-read."""
    session = await make_session()
    try:
        consent = probe.consent(session)

        async with probe.action_lock(session):
            add_task = asyncio.create_task(session.handle_consent_reaction(1, True))
            await asyncio.sleep(0)
            assert set(consent.snapshot.grants) == {1}
            rem_task = asyncio.create_task(session.handle_consent_reaction(1, False))
            await asyncio.sleep(0)
            assert consent.snapshot.grants == {}

        await asyncio.gather(add_task, rem_task)
        await session.wait_quiescent()
        assert consent.snapshot.grants == {}
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_start_cleanup_fences_consent_before_first_await():
    """A direct cleanup() revokes consent synchronously, before teardown awaits anything."""
    session = await make_session()
    consent = probe.consent(session)
    consent.grant(1)
    consent.join_call(2)

    task = session.start_cleanup()
    assert consent.snapshot.grants == {}
    assert consent.snapshot.calls == {}
    await task


@pytest.mark.asyncio
async def test_wait_quiescent_awaits_notices_spawned_during_live_wait_idle():
    """A callback that spawns a notice while the Live runtime drains is awaited too."""
    session, _ = await live_session()
    fired = False

    async def wait_idle():
        nonlocal fired
        if not fired:
            fired = True
            session.notices.spawn_notice("late news")

    session.live.runtime.wait_idle = AsyncMock(side_effect=wait_idle)
    try:
        await session.wait_quiescent()
        assert fired
        session.send_notice.assert_awaited_once_with("late news")
        assert probe.pending_tasks(session) == set()
    finally:
        await session.cleanup()
