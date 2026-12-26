"""The Live writer and owner pump share one bounded, synchronous gate."""

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

from src.ai_services.live_uplink import GatedPcmUplink


@pytest.mark.asyncio
async def test_a_held_question_keeps_the_large_queue_until_release():
    uplink = opened()
    uplink.hold_question(lambda: pytest.fail("unexpected timeout"))
    assert uplink.push(b"first") and await uplink.next_chunk() == b"first"
    chunks = [bytes([i]) for i in range(250)]
    assert all(uplink.push(pcm) for pcm in chunks)
    assert uplink.finish()
    assert [await uplink.next_chunk() for _ in chunks] == chunks
    assert await uplink.next_chunk() == b""


@pytest.mark.asyncio
@pytest.mark.parametrize("writer_resumes", [True, False])
async def test_stalled_upload_never_reaches_the_end_marker(monkeypatch, writer_resumes):
    uplink = opened()
    failed = asyncio.Event()
    uplink.hold_question(failed.set)
    monkeypatch.setattr(uplink, "DRAIN_TIMEOUT_S", 0)
    assert uplink.push(b"last") and await uplink.next_chunk() == b"last"
    assert uplink.finish()
    if writer_resumes:
        assert await uplink.next_chunk() is None  # Before even the timer can run.
    await asyncio.wait_for(failed.wait(), 1)
    assert await uplink.next_chunk() is None


def opened(preroll_ms=4000):
    uplink = GatedPcmUplink(asyncio.get_running_loop(), preroll_max_ms=preroll_ms)
    uplink.mark_started()
    assert uplink.activate()
    return uplink


@pytest.mark.asyncio
async def test_activation_and_start_are_both_required():
    uplink = GatedPcmUplink(None, preroll_max_ms=4000)
    uplink.bind_loop(asyncio.get_running_loop())
    assert not uplink.push(b"closed")
    assert uplink.activate()
    assert not uplink.push(b"early")
    uplink.mark_started()
    assert uplink.push(b"started")
    assert await uplink.next_chunk() == b"started"
    uplink.mark_settling()
    assert not uplink.push(b"late")
    assert await uplink.next_chunk() is None
    uplink.close_sync(quarantine=False)
    assert not uplink.activate()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "preroll_ms, capacity", [(-1, 314), (4000, 314), (10000, 314), (10001, 315)]
)
async def test_exact_opening_capacity_and_drop_at_steady_boundary(preroll_ms, capacity):
    uplink = opened(preroll_ms)
    chunks = [i.to_bytes(2) for i in range(capacity)]
    assert all(uplink.push(chunk) for chunk in chunks)
    assert not uplink.push(b"overflow")
    for chunk in chunks[:-64]:
        assert await uplink.next_chunk() == chunk
    assert not uplink.push(b"no more burst")
    assert await uplink.next_chunk() == chunks[-64]
    assert uplink.push(b"one slot")
    assert not uplink.push(b"full")


@pytest.mark.asyncio
async def test_empty_writer_drops_burst_before_first_arrival():
    uplink = opened()
    waiter = asyncio.create_task(uplink.next_chunk())
    await asyncio.sleep(0)
    assert all(uplink.push(b"frame") for _ in range(64))
    assert not uplink.push(b"overflow")
    assert await asyncio.wait_for(waiter, 1) == b"frame"


@pytest.mark.asyncio
async def test_close_clears_buffer_and_quarantine_is_sticky():
    uplink = opened()
    assert uplink.push(b"old")

    def detach():
        assert uplink.lock.locked()
        assert not uplink.is_open

    uplink.close_sync(quarantine=False, under_lock=detach)
    assert not uplink.push(b"closed")
    assert await uplink.next_chunk() is None
    assert uplink.activate()
    assert uplink.push(b"fresh")
    assert await uplink.next_chunk() == b"fresh"
    uplink.close_sync(quarantine=True)
    uplink.close_sync(quarantine=False)
    assert uplink.quarantined
    assert not uplink.activate()


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True])
async def test_foreign_thread_wakes_parked_writer(close):
    uplink = opened()
    waiter = asyncio.create_task(uplink.next_chunk())
    await asyncio.sleep(0)
    assert not waiter.done()

    def produce():
        if close:
            uplink.close_sync(quarantine=True)
        else:
            assert uplink.push(b"foreign")

    thread = threading.Thread(target=produce)
    thread.start()
    try:
        assert await asyncio.wait_for(waiter, 1) == (None if close else b"foreign")
    finally:
        await asyncio.to_thread(thread.join, 1)
    assert not thread.is_alive()


def test_closed_loop_drops_wakeups_without_raising():
    loop = asyncio.new_event_loop()
    loop.close()
    uplink = GatedPcmUplink(loop, preroll_max_ms=0)
    callback = MagicMock()
    uplink.call_on_loop(callback)
    callback.assert_not_called()
    uplink.mark_started()
    assert uplink.activate()
    assert uplink.push(b"shutdown")
    uplink.close_sync(quarantine=True)
    assert uplink.quarantined


@pytest.mark.asyncio
async def test_finish_follows_the_queued_audio_once():
    uplink = opened()
    assert uplink.push(b"last")
    assert uplink.finish() and not uplink.finish()
    assert not uplink.push(b"late")
    assert [await uplink.next_chunk() for _ in range(2)] == [b"last", b""]
    parked = asyncio.create_task(uplink.next_chunk())
    await asyncio.sleep(0)
    assert not parked.done()  # The writer stays until the gate closes.
    uplink.close_sync(quarantine=False)
    assert await asyncio.wait_for(parked, 1) is None


@pytest.mark.asyncio
async def test_a_gate_closed_before_the_end_suppresses_it():
    uplink = opened()
    waiter = asyncio.create_task(uplink.next_chunk())
    await asyncio.sleep(0)
    assert uplink.finish()
    uplink.close_sync(quarantine=False)
    assert await asyncio.wait_for(waiter, 1) is None
    assert not uplink.finish()
