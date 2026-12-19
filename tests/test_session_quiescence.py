"""`GuildSession.wait_quiescent()` waits for session-owned work, never for pollers."""

import asyncio

import pytest

from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.support.sessions import fake_turn_provider, make_turn_session


@pytest.mark.asyncio
async def test_returns_promptly_during_active_recording(monkeypatch):
    monkeypatch.setattr(Config, "MAX_RECORDING_SECONDS", 60.0)
    session = await make_turn_session()
    await session.handle_pushtotalk_reaction(1, True)
    assert session.bot_state.current_state is BotStateEnum.RECORDING

    # The recording timer sleeps MAX_RECORDING_SECONDS; it must be excluded.
    await asyncio.wait_for(session.wait_quiescent(), timeout=1.0)

    assert session.bot_state.current_state is BotStateEnum.RECORDING
    await session.cleanup()


@pytest.mark.asyncio
async def test_waits_for_pending_notice():
    session = await make_turn_session()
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
async def test_waits_for_pending_turn_upload():
    mgr = fake_turn_provider()
    session = await make_turn_session(mgr)
    gate = asyncio.Event()
    uploading = asyncio.Event()
    result = mgr.send_audio_turn.return_value

    async def slow_upload(*_args, **_kwargs):
        uploading.set()
        await gate.wait()
        return result

    mgr.send_audio_turn.side_effect = slow_upload
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await asyncio.wait_for(uploading.wait(), timeout=1.0)

    waiter = asyncio.create_task(session.wait_quiescent())
    await asyncio.sleep(0.02)
    assert not waiter.done()

    gate.set()
    await asyncio.wait_for(waiter, timeout=1.0)
    mgr.send_audio_turn.assert_awaited_once()
    await session.cleanup()


@pytest.mark.asyncio
async def test_returns_after_cleanup_with_recording_in_flight(monkeypatch):
    monkeypatch.setattr(Config, "MAX_RECORDING_SECONDS", 60.0)
    session = await make_turn_session()
    await session.handle_pushtotalk_reaction(1, True)
    session.notices.spawn_notice("pending")

    await session.cleanup()

    await asyncio.wait_for(session.wait_quiescent(), timeout=1.0)
    assert session.bot_state.current_state is BotStateEnum.IDLE
