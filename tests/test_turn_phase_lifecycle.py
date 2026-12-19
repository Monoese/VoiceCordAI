"""The Turn "sending"/"thinking" phase never outlives the turn that owns it."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.bot.state import BotStateEnum
from tests.support.sessions import (
    PCM,
    drain_turns,
    fake_turn_provider,
    make_turn_session,
)


async def _session_with_bob(mgr):
    session = await make_turn_session(mgr)
    session.voice_connection.current_channel = MagicMock(
        return_value=SimpleNamespace(id=7, voice_states={1: None, 2: None})
    )
    return session


async def _start_wake_turn(session, user_id=2):
    token = await session.bot_state.grant_consent(user_id)
    await session.on_wake_word_detected(SimpleNamespace(id=user_id, name="Bob"), token)
    sid = session.bot_state.current_session_id
    assert session.bot_state.current_state is BotStateEnum.RECORDING
    await session.on_vad_speech_end(sid, speech_detected=True)
    return sid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stage", ["before_convert", "cancelled_mid_convert", "after_convert"]
)
async def test_aborted_turn_never_strands_sending_phase(stage):
    mgr = fake_turn_provider()
    session = await _session_with_bob(mgr)
    gate = asyncio.Event()
    converting = asyncio.Event()

    async def convert(**_kw):
        converting.set()
        if stage == "after_convert":
            session.bot_state.revoke_consent_sync(2)  # caught by the post-convert check
        else:
            await gate.wait()
        return PCM

    session.turns.audio_processor.convert = convert
    await _start_wake_turn(session)
    assert session.ui_manager.turn_phase == "sending"
    if stage == "before_convert":
        session.bot_state.revoke_consent_sync(2)  # caught by the first check
    elif stage == "cancelled_mid_convert":
        await asyncio.wait_for(converting.wait(), 1.0)  # task is parked in convert()
        await session.handle_consent_reaction(2, False)  # cancels the task
    gate.set()
    await drain_turns(session)

    assert session.ui_manager.turn_phase is None
    assert session.turns.turn_phase_sid is None
    assert session.turns.turn_phase_task is None
    mgr.send_audio_turn.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_superseded_turn_does_not_clear_newer_turn_phase():
    mgr = fake_turn_provider()
    session = await _session_with_bob(mgr)
    gate_a = asyncio.Event()  # never set: turn A is superseded while parked
    gate_b = asyncio.Event()
    calls = 0

    async def convert(**_kw):
        nonlocal calls
        calls += 1
        await (gate_a if calls == 1 else gate_b).wait()
        return PCM

    session.turns.audio_processor.convert = convert
    sid_a = await _start_wake_turn(session)
    task_a = session.turns.tasks[sid_a][1]
    await asyncio.sleep(0)  # A parks in convert()
    assert calls == 1

    await session.handle_pushtotalk_reaction(
        1, True
    )  # latest turn wins: A is cancelled
    sid_b = session.bot_state.current_session_id
    await session.handle_pushtotalk_reaction(1, False)
    assert session.ui_manager.turn_phase == "sending"
    await asyncio.gather(task_a, return_exceptions=True)
    assert task_a.cancelled()

    # A's unwind must not clobber B's phase.
    assert session.turns.turn_phase_sid == sid_b
    assert session.ui_manager.turn_phase == "sending"

    gate_b.set()
    await drain_turns(session)
    mgr.send_audio_turn.assert_awaited_once()
    assert session.turns.turn_phase_sid == sid_b
    assert session.ui_manager.turn_phase == "thinking"
    await session.cleanup()
