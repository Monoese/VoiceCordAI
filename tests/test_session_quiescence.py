"""`GuildSession.wait_quiescent()` waits for session-owned work, never for pollers."""

import asyncio

import pytest

from src.bot.session.call_settings import LiveWindowState
from src.bot.state import BotStateEnum
from tests.support.live_sessions import live_session, open_call
from tests.support.sessions import make_session


@pytest.mark.asyncio
async def test_returns_promptly_during_a_call():
    session, provider = await live_session()
    await open_call(session, provider)

    # The window's ticker and pumps run as long as the call; they must be excluded.
    await asyncio.wait_for(session.wait_quiescent(), timeout=1.0)

    assert session.live.runtime.state is LiveWindowState.ACTIVE
    await session.cleanup()


@pytest.mark.asyncio
async def test_waits_for_pending_notice():
    session = await make_session()
    gate = asyncio.Event()
    delivered: list[str] = []

    async def slow_notice(text: str) -> None:
        await gate.wait()
        delivered.append(text)

    session.notices.send_notice = slow_notice
    session.notices.spawn_notice("hello")
    waiter = asyncio.create_task(session.wait_quiescent())
    await asyncio.sleep(0.02)
    assert not waiter.done()

    gate.set()
    await asyncio.wait_for(waiter, timeout=1.0)
    assert delivered == ["hello"]
    await session.cleanup()


@pytest.mark.asyncio
async def test_returns_after_cleanup_with_a_call_in_flight():
    session, provider = await live_session()
    await open_call(session, provider)
    session.notices.spawn_notice("pending")

    await session.cleanup()

    await asyncio.wait_for(session.wait_quiescent(), timeout=1.0)
    assert session.bot_state.current_state is BotStateEnum.IDLE
