import asyncio
import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import discord
from discord.ext import voice_recv

from src.audio.playback import (
    AudioPlaybackManager,
    _PlaybackStream,
    _TrackedAudioSource,
)
from src.config.config import Config


@pytest.fixture
def mock_guild() -> MagicMock:
    """Provides a mock Discord guild object."""
    guild = MagicMock(spec=discord.Guild)
    guild.id = 123456789
    guild.voice_client = None
    return guild


@pytest.fixture
def audio_playback_manager(mock_guild: MagicMock) -> AudioPlaybackManager:
    """Provides a fresh AudioPlaybackManager instance for each test."""
    return AudioPlaybackManager(mock_guild)


@pytest.fixture
def connected_client(mock_guild):
    client = MagicMock(spec=voice_recv.VoiceRecvClient)
    client.is_connected.return_value = True
    client.is_playing.return_value = False
    client.is_paused.return_value = False
    mock_guild.voice_client = client
    return client


@pytest.mark.asyncio
async def test_old_feeder_cannot_consume_new_stream_audio_or_eos(
    audio_playback_manager,
):
    pm = audio_playback_manager
    with patch("src.audio.playback.FFmpegPCMAudio") as ffmpeg:
        await pm.start_new_audio_stream("old", (24000, 1))
        old = pm._prepare_new_playback_stream("old")
        old.feeder_task = asyncio.create_task(pm._feed_audio_to_pipe(old))
        await asyncio.sleep(0)  # Let the old feeder enter queue.get().
        assert old.write_fd_claimed

        await pm.start_new_audio_stream("new", (24000, 1))
        await pm.add_audio_chunk(b"new audio")
        await pm.end_audio_stream()
        await asyncio.sleep(0)  # Give any waiting consumer first access.
        new = pm._prepare_new_playback_stream("new")
        new.feeder_task = asyncio.create_task(pm._feed_audio_to_pipe(new))
        try:
            await asyncio.wait_for(new.feeder_task, 1)
            assert ffmpeg.call_args.args[0].read() == b"new audio"
        finally:
            await pm._cleanup_playback_stream(old)
            await pm._cleanup_playback_stream(new)
            for call in ffmpeg.call_args_list:
                call.args[0].close()


@pytest.mark.asyncio
async def test_full_queue_keeps_contiguous_prefix_and_eos(mock_guild, monkeypatch):
    """Overflow drops the newest chunks, never the unplayed head, and EOS still fits."""
    monkeypatch.setattr(Config, "AUDIO_PLAYBACK_QUEUE_SIZE", 2)
    pm = AudioPlaybackManager(mock_guild)
    await pm.start_new_audio_stream("full", (24000, 1))
    assert not pm.stream_overflowed("full")
    async with asyncio.timeout(1):
        for chunk in (b"A", b"B", b"C"):
            await pm.add_audio_chunk(chunk)
        await pm.end_audio_stream()
        await pm.add_audio_chunk(b"late")
    queue = pm._stream_queues["full"]
    assert queue.get_nowait() == b"A"
    assert queue.get_nowait() is None
    assert queue.empty()
    assert pm.stream_overflowed("full")


@pytest.mark.asyncio
async def test_stop_during_monitor_cleanup_exits_manager(audio_playback_manager):
    pm = audio_playback_manager
    cleaning = asyncio.Event()

    async def slow_monitor():
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await asyncio.Event().wait()

    pm._monitor_task = asyncio.create_task(slow_monitor())
    pm.start()
    await pm.start_new_audio_stream("replacement", (24000, 1))
    await asyncio.wait_for(cleaning.wait(), 1)
    stopping = asyncio.create_task(pm.stop())
    try:
        done, _ = await asyncio.wait({stopping}, timeout=1)
        assert stopping in done
        await stopping
        assert pm._manager_task.done()
    finally:
        if not stopping.done():
            stopping.cancel()
            await asyncio.gather(stopping, return_exceptions=True)


@pytest.mark.asyncio
async def test_manager_recovers_after_prepare_failure(
    audio_playback_manager, connected_client
):
    pm = audio_playback_manager
    failed = asyncio.Event()
    played = asyncio.Event()
    connected_client.play.side_effect = lambda *args, **kwargs: played.set()

    def prepare(stream_id):
        if stream_id == "broken":
            failed.set()
            raise OSError("cannot create pipe")
        return _PlaybackStream(
            stream_id,
            MagicMock(),
            -1,
            write_fd_claimed=True,
            queue=pm._stream_queues[stream_id],
        )

    with patch.object(pm, "_prepare_new_playback_stream", side_effect=prepare):
        pm.start()
        try:
            await pm.start_new_audio_stream("broken", (24000, 1))
            await asyncio.wait_for(failed.wait(), 1)
            assert not pm._manager_task.done()
            await pm.start_new_audio_stream("good", (24000, 1))
            await asyncio.wait_for(played.wait(), 1)
            await asyncio.wait_for(pm._monitor_task, 1)
            assert not pm._stream_queues
        finally:
            await pm.stop()


@pytest.mark.asyncio
async def test_cancel_before_monitor_runs_closes_resources(
    audio_playback_manager, connected_client
):
    pm = audio_playback_manager
    reader, writer = os.pipe()
    stream = _PlaybackStream("early", MagicMock(), writer)
    pm._active_playback_stream = stream
    pm._monitor_task = asyncio.create_task(
        pm._monitor_playback(stream, connected_client)
    )
    try:
        await pm._stop_monitor_task()
        connected_client.play.assert_not_called()
        stream.ffmpeg_audio_source.cleanup.assert_called_once()
        assert pm._active_playback_stream is None
        with pytest.raises(OSError):
            os.fstat(writer)
    finally:
        if not stream.write_fd_claimed:
            os.close(writer)
        os.close(reader)


@pytest.mark.asyncio
async def test_after_callback_completes_playback(
    audio_playback_manager, connected_client
):
    pm = audio_playback_manager
    stream = _PlaybackStream("playing", MagicMock(), -1, write_fd_claimed=True)
    connected_client.is_playing.return_value = True
    with patch.object(pm, "_feed_audio_to_pipe", new_callable=AsyncMock):
        monitor = asyncio.create_task(pm._monitor_playback(stream, connected_client))
        try:
            await asyncio.sleep(0)
            after = connected_client.play.call_args.kwargs["after"]
            await asyncio.to_thread(after, None)
            await asyncio.wait_for(asyncio.shield(monitor), 1)
            stream.ffmpeg_audio_source.cleanup.assert_called_once()
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)


def test_audio_playback_manager_initialization(
    audio_playback_manager: AudioPlaybackManager,
):
    """Tests that the AudioPlaybackManager initializes with the correct default state."""
    assert audio_playback_manager._stream_queues == {}
    assert audio_playback_manager._current_stream_id is None
    assert not audio_playback_manager._playback_control_event.is_set()
    assert audio_playback_manager._current_response_format is None
    assert len(audio_playback_manager._eos_queued_for_streams) == 0


@pytest.mark.asyncio
async def test_start_new_audio_stream(audio_playback_manager: AudioPlaybackManager):
    """Tests starting a new audio stream when none is active."""
    stream_id = "test-stream-1"
    response_format = (24000, 1)
    assert audio_playback_manager._current_stream_id is None
    assert not audio_playback_manager._playback_control_event.is_set()

    await audio_playback_manager.start_new_audio_stream(stream_id, response_format)

    assert audio_playback_manager._current_stream_id == stream_id
    assert audio_playback_manager._current_response_format == response_format
    assert audio_playback_manager._playback_control_event.is_set()


@pytest.mark.asyncio
async def test_start_new_audio_stream_replaces_old(
    audio_playback_manager: AudioPlaybackManager,
):
    """Tests that starting a new stream correctly handles the transition from an old one."""
    old_stream_id = "old-stream"
    new_stream_id = "new-stream"
    response_format = (24000, 1)

    await audio_playback_manager.start_new_audio_stream(old_stream_id, response_format)
    audio_playback_manager._playback_control_event.clear()  # Reset for the next action

    await audio_playback_manager.start_new_audio_stream(new_stream_id, response_format)

    assert audio_playback_manager._current_stream_id == new_stream_id
    assert audio_playback_manager._playback_control_event.is_set()
    assert set(audio_playback_manager._stream_queues) == {new_stream_id}


@pytest.mark.asyncio
async def test_add_audio_chunk(audio_playback_manager: AudioPlaybackManager):
    """Tests that audio chunks are added to the queue for the current stream."""
    stream_id = "test-stream-1"
    audio_chunk = b"\xde\xad\xbe\xef"
    await audio_playback_manager.start_new_audio_stream(stream_id, (24000, 1))

    await audio_playback_manager.add_audio_chunk(audio_chunk)

    assert audio_playback_manager._stream_queues[stream_id].get_nowait() == audio_chunk


@pytest.mark.asyncio
async def test_add_audio_chunk_no_stream(audio_playback_manager: AudioPlaybackManager):
    """Tests that audio chunks are ignored if no stream is active."""
    audio_chunk = b"\xde\xad\xbe\xef"
    assert audio_playback_manager._current_stream_id is None

    await audio_playback_manager.add_audio_chunk(audio_chunk)

    assert not audio_playback_manager._stream_queues


@pytest.mark.asyncio
async def test_end_audio_stream(audio_playback_manager: AudioPlaybackManager):
    """Tests signaling the end of the current audio stream."""
    stream_id = "test-stream-1"
    await audio_playback_manager.start_new_audio_stream(stream_id, (24000, 1))
    audio_playback_manager._playback_control_event.clear()

    await audio_playback_manager.end_audio_stream()

    # Check that an EOS marker was queued
    assert audio_playback_manager._stream_queues[stream_id].get_nowait() is None
    # Check that the stream is marked as having EOS queued
    assert stream_id in audio_playback_manager._eos_queued_for_streams
    # Playback loop signal is not set for end_audio_stream (different from original test)


@pytest.mark.asyncio
async def test_end_audio_stream_with_override(
    audio_playback_manager: AudioPlaybackManager,
):
    """Tests signaling the end of a specific stream using override."""
    pm = audio_playback_manager
    override_stream_id = "override-stream"
    await pm.start_new_audio_stream(override_stream_id, (24000, 1))
    queue = pm._stream_queues[override_stream_id]
    pm._active_playback_stream = _PlaybackStream(
        override_stream_id, MagicMock(), -1, write_fd_claimed=True, queue=queue
    )
    await pm.start_new_audio_stream("replacement", (24000, 1))
    await pm.end_audio_stream(stream_id_override=override_stream_id)
    assert queue.get_nowait() is None
    assert pm._stream_queues["replacement"].empty()
    assert override_stream_id in pm._eos_queued_for_streams
    await pm.clear_stream_playback(override_stream_id)
    assert set(pm._stream_queues) == {"replacement"}


@pytest.mark.asyncio
async def test_end_audio_stream_idempotent(
    audio_playback_manager: AudioPlaybackManager,
):
    """Tests that signaling EOS for a stream is idempotent."""
    stream_id = "test-stream-1"
    await audio_playback_manager.start_new_audio_stream(stream_id, (24000, 1))

    await audio_playback_manager.end_audio_stream()
    await audio_playback_manager.end_audio_stream()  # Second call

    # There should only be one EOS marker in the queue
    queue = audio_playback_manager._stream_queues[stream_id]
    assert queue.get_nowait() is None
    assert queue.empty()
    assert stream_id in audio_playback_manager._eos_queued_for_streams


@pytest.mark.asyncio
async def test_force_terminate_uses_active_playback_stream(
    audio_playback_manager: AudioPlaybackManager,
):
    """Force termination operates directly on _active_playback_stream without frame inspection."""
    raw_source = MagicMock()
    raw_source._process = MagicMock()
    stream = _PlaybackStream(
        stream_id="stuck-stream",
        ffmpeg_audio_source=_TrackedAudioSource(raw_source),
        pipe_write_fd=-1,
        write_fd_claimed=True,
    )
    audio_playback_manager._active_playback_stream = stream

    audio_playback_manager._force_terminate_ffmpeg_process()

    raw_source._process.terminate.assert_called_once()


@pytest.mark.asyncio
async def test_cleanup_closes_unclaimed_write_pipe_fd(
    audio_playback_manager: AudioPlaybackManager,
):
    """If a stream is cleaned up before its feeder opens pipe_write_fd, the FD is still closed."""
    r_fd, w_fd = os.pipe()
    try:
        raw_source = MagicMock()
        stream = _PlaybackStream(
            stream_id="early-cancel",
            ffmpeg_audio_source=_TrackedAudioSource(raw_source),
            pipe_write_fd=w_fd,
        )
        audio_playback_manager._active_playback_stream = stream

        await audio_playback_manager._cleanup_playback_stream(stream)

        assert audio_playback_manager._active_playback_stream is None
        with pytest.raises(OSError):
            os.fstat(w_fd)
    finally:
        os.close(r_fd)


@pytest.mark.asyncio
async def test_play_cue_skips_disconnected_voice_client_and_generates_unique_ids(
    audio_playback_manager: AudioPlaybackManager, mock_guild: MagicMock
):
    """play_cue ignores disconnected clients and gives rapid cues distinct stream IDs."""
    disconnected_vc = MagicMock(spec=voice_recv.VoiceRecvClient)
    disconnected_vc.is_connected.return_value = False
    mock_guild.voice_client = disconnected_vc

    with patch(
        "src.audio.playback.load_audio_file", new_callable=AsyncMock
    ) as mock_load:
        await audio_playback_manager.play_cue("start_recording")
        mock_load.assert_not_called()

    connected_vc = MagicMock(spec=voice_recv.VoiceRecvClient)
    connected_vc.is_connected.return_value = True
    mock_guild.voice_client = connected_vc
    fake_fmt = MagicMock(sample_rate=48000, channels=2)

    with (
        patch.object(
            Config, "AUDIO_CUE_START_RECORDING", MagicMock(exists=lambda: True)
        ),
        patch(
            "src.audio.playback.load_audio_file",
            new_callable=AsyncMock,
            return_value=(b"\x00\x01", fake_fmt),
        ) as mock_load,
    ):
        stream_ids = []
        for _ in range(2):
            await audio_playback_manager.play_cue("start_recording")
            stream_id = audio_playback_manager._current_stream_id
            stream_ids.append(stream_id)
            queue = audio_playback_manager._stream_queues[stream_id]
            assert queue.get_nowait() == b"\x00\x01"
            assert queue.get_nowait() is None
            assert audio_playback_manager._current_response_format == (48000, 2)
        mock_load.assert_awaited_once()
    assert stream_ids[0] != stream_ids[1]


# --- Explicit stream handles (G5) --------------------------------------------

import dataclasses  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402

from src.audio.playback import PlaybackStreamHandle  # noqa: E402


def _drain(queue):
    items = []
    while not queue.empty():
        items.append(queue.get_nowait())
    return items


@pytest.mark.asyncio
async def test_handle_rejects_stale_stream_even_when_id_is_reused(
    audio_playback_manager,
):
    pm = audio_playback_manager
    old = await pm.start_new_audio_stream("resp", (24000, 1))
    new = await pm.start_new_audio_stream("resp", (24000, 1))
    assert isinstance(old, PlaybackStreamHandle)
    assert old.stream_id == new.stream_id and old.token != new.token
    with pytest.raises(dataclasses.FrozenInstanceError):
        old.token = new.token

    await pm.add_audio_chunk(b"stale", handle=old)
    await pm.end_audio_stream(handle=old)
    assert await pm.clear_stream_playback(handle=old) is None
    await pm.add_audio_chunk(b"fresh", handle=new)

    queue = pm._stream_queues["resp"]
    assert _drain(queue) == [b"fresh"]
    assert "resp" not in pm._eos_queued_for_streams

    await pm.end_audio_stream(handle=new)
    assert _drain(queue) == [None]


@pytest.mark.asyncio
async def test_handle_and_stream_id_must_agree(audio_playback_manager):
    pm = audio_playback_manager
    handle = await pm.start_new_audio_stream("a", (24000, 1))
    await pm.add_audio_chunk(b"x", stream_id="b", handle=handle)
    assert pm._stream_queues["a"].empty()


@pytest.mark.asyncio
async def test_stream_id_targets_only_that_stream(audio_playback_manager):
    pm = audio_playback_manager
    first = await pm.start_new_audio_stream("first", (24000, 1))
    pm._active_playback_stream = _PlaybackStream(
        "first",
        MagicMock(),
        -1,
        write_fd_claimed=True,
        queue=pm._stream_queues["first"],
    )
    await pm.start_new_audio_stream("second", (48000, 2))

    await pm.add_audio_chunk(b"to-first", stream_id="first")
    await pm.add_audio_chunk(b"to-second", stream_id="second")
    await pm.add_audio_chunk(b"nowhere", stream_id="unknown")
    await pm.end_audio_stream(handle=first)

    assert _drain(pm._stream_queues["first"]) == [b"to-first", None]
    assert _drain(pm._stream_queues["second"]) == [b"to-second"]
    pm._active_playback_stream = None


@pytest.mark.asyncio
async def test_finished_stream_handle_still_reports_played_ms(audio_playback_manager):
    pm = audio_playback_manager
    handle = await pm.start_new_audio_stream("done", (24000, 1))
    pm._discard_stream("done")  # As after a normal EOS drain.
    pm._record_stream_played_ms("done", 640)
    assert await pm.clear_stream_playback(handle=handle) == 640


@pytest.mark.asyncio
async def test_prepare_uses_each_streams_own_format(audio_playback_manager):
    pm = audio_playback_manager
    await pm.start_new_audio_stream("stereo", (48000, 2))
    await pm.start_new_audio_stream("mono", (24000, 1))
    with patch("src.audio.playback.FFmpegPCMAudio") as ffmpeg:
        stream = pm._prepare_new_playback_stream("mono")
    try:
        assert "-ar 24000 -ac 1" in ffmpeg.call_args.kwargs["before_options"]
        assert stream.token == pm._stream_tokens["mono"]
    finally:
        stream.ffmpeg_audio_source.cleanup()
        os.close(stream.pipe_write_fd)


# --- Contiguous-prefix overflow (X24/C10) ------------------------------------


@pytest.mark.asyncio
async def test_byte_budget_overflow_is_sticky_and_warns_once(
    mock_guild, monkeypatch, caplog
):
    # 0.01 s of 24 kHz mono s16 = 480 bytes of budget.
    monkeypatch.setattr(Config, "AUDIO_PLAYBACK_MAX_BUFFERED_SECONDS", 0.01)
    pm = AudioPlaybackManager(mock_guild)
    handle = await pm.start_new_audio_stream("long", (24000, 1))
    queue = pm._stream_queues["long"]
    with caplog.at_level(logging.WARNING, logger="src.audio.playback"):
        await pm.add_audio_chunk(b"A" * 300, handle=handle)
        await pm.add_audio_chunk(b"B" * 300, handle=handle)  # Would exceed budget.
        assert queue.get_nowait() == b"A" * 300  # Playback drains; space frees up...
        assert queue.queued_bytes == 0
        await pm.add_audio_chunk(b"C" * 10, handle=handle)  # ...but no hole is allowed.
    await pm.end_audio_stream(handle=handle)
    assert _drain(queue) == [None]
    assert pm.stream_overflowed("long")
    assert caplog.text.count("playback buffer for stream 'long' is full") == 1

    await pm.start_new_audio_stream("long", (24000, 1))
    assert not pm.stream_overflowed("long")


@pytest.mark.asyncio
async def test_overflow_preserves_prefix_with_real_feeder(mock_guild, monkeypatch):
    monkeypatch.setattr(Config, "AUDIO_PLAYBACK_QUEUE_SIZE", 3)
    pm = AudioPlaybackManager(mock_guild)
    handle = await pm.start_new_audio_stream("prefix", (24000, 1))
    for chunk in (b"A", b"B", b"C", b"D"):
        await pm.add_audio_chunk(chunk, handle=handle)
    await pm.end_audio_stream(handle=handle)
    reader, writer = os.pipe()
    stream = _PlaybackStream(
        "prefix", MagicMock(), writer, queue=pm._stream_queues["prefix"]
    )
    async with asyncio.timeout(1):
        await pm._feed_audio_to_pipe(stream)
    with os.fdopen(reader, "rb") as read_fp:
        assert read_fp.read() == b"AB"
    assert pm.stream_overflowed("prefix")


# --- G8 interrupt ordering ---------------------------------------------------


@pytest.mark.asyncio
async def test_interrupt_kills_ffmpeg_before_joining_blocked_feeder(
    audio_playback_manager, connected_client
):
    pm = audio_playback_manager
    order = []
    raw = MagicMock()
    raw.cleanup.side_effect = lambda: order.append("ffmpeg_killed")
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb", buffering=0)
    source = _TrackedAudioSource(raw, pipe_reader=reader)
    handle = await pm.start_new_audio_stream("g8", (24000, 1))
    stream = _PlaybackStream(
        "g8", source, write_fd, queue=pm._stream_queues["g8"], token=handle.token
    )
    # Far larger than any OS pipe buffer and nobody reads: the write blocks.
    await pm.add_audio_chunk(b"\x00" * (8 << 20), handle=handle)
    connected_client.is_playing.return_value = True
    pm._active_playback_stream = stream
    pm._monitor_task = asyncio.create_task(
        pm._monitor_playback(stream, connected_client)
    )
    for _ in range(200):  # Until the feeder has taken the chunk (<= 2 s).
        if stream.feeder_task is not None and stream.queue.empty():
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)
    assert not stream.feeder_task.done()  # Blocked in the pipe write.
    stream.feeder_task.add_done_callback(lambda _: order.append("feeder_joined"))

    async with asyncio.timeout(3):
        await pm._stop_monitor_task()

    assert order == ["ffmpeg_killed", "feeder_joined"]
    raw.cleanup.assert_called_once()
    assert reader.closed
    assert pm._active_playback_stream is None
    with pytest.raises(OSError):
        os.fstat(write_fd)


@pytest.mark.asyncio
async def test_normal_eos_drain_cleans_up_after_feeder(
    audio_playback_manager, connected_client
):
    pm = audio_playback_manager
    order = []
    raw = MagicMock()
    raw.cleanup.side_effect = lambda: order.append("source_cleanup")
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb", buffering=0)
    handle = await pm.start_new_audio_stream("eos", (24000, 1))
    stream = _PlaybackStream(
        "eos",
        _TrackedAudioSource(raw, pipe_reader=reader),
        write_fd,
        queue=pm._stream_queues["eos"],
    )
    await pm.add_audio_chunk(b"pcm", handle=handle)
    await pm.end_audio_stream(handle=handle)
    stream.feeder_task = asyncio.create_task(pm._feed_audio_to_pipe(stream))
    stream.feeder_task.add_done_callback(lambda _: order.append("feeder_done"))
    async with asyncio.timeout(1):
        await stream.feeder_task
        await pm._cleanup_playback_stream(stream)
    assert order == ["feeder_done", "source_cleanup"]


def test_tracked_source_cleanup_is_thread_safe_and_idempotent():
    raw = MagicMock()
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "rb", buffering=0)
    source = _TrackedAudioSource(raw, pipe_reader=reader)
    barrier = threading.Barrier(8)

    def cleanup():
        barrier.wait()
        source.cleanup()

    threads = [threading.Thread(target=cleanup) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    source.cleanup()
    raw.cleanup.assert_called_once()
    assert reader.closed and source.closed
    assert source.read() == b""
    raw.read.assert_not_called()
    os.close(write_fd)


def test_tracked_source_read_errors_propagate_until_cleaned_up():
    raw = MagicMock()
    raw.read.side_effect = AttributeError("_stdout")
    source = _TrackedAudioSource(raw)
    with pytest.raises(AttributeError):
        source.read()

    def cleanup_then_fail():
        source.cleanup()
        raise AttributeError("_stdout")

    raw.read.side_effect = cleanup_then_fail
    source = _TrackedAudioSource(raw)
    assert source.read() == b""


# --- Cue prewarm and cue detection (C18, G2) ---------------------------------


@pytest.fixture
def cue_file(tmp_path, monkeypatch):
    path = tmp_path / "start.mp3"
    path.write_bytes(b"cue")
    monkeypatch.setattr(Config, "AUDIO_CUE_START_RECORDING", path)
    return path


@pytest.mark.asyncio
async def test_prewarm_cue_loads_once_outside_play_cue(
    audio_playback_manager, connected_client, cue_file
):
    pm = audio_playback_manager
    fmt = MagicMock(sample_rate=48000, channels=2)
    with patch(
        "src.audio.playback.load_audio_file",
        new_callable=AsyncMock,
        return_value=(b"cue-pcm", fmt),
    ) as load:
        pm.prewarm_cue()
        pm.prewarm_cue()  # Already loading: no second load.
        await asyncio.gather(*pm._cue_loads.values())
        load.assert_awaited_once_with(cue_file.resolve())
        assert not pm._cue_loads

        await pm.play_cue("start_recording")
        load.assert_awaited_once()
    stream_id = pm._current_stream_id
    assert _drain(pm._stream_queues[stream_id]) == [b"cue-pcm", None]


@pytest.mark.asyncio
async def test_play_cue_joins_in_flight_prewarm(
    audio_playback_manager, connected_client, cue_file
):
    pm = audio_playback_manager
    release = asyncio.Event()
    fmt = MagicMock(sample_rate=24000, channels=1)

    async def slow_load(_path):
        await release.wait()
        return b"pcm", fmt

    with patch("src.audio.playback.load_audio_file", side_effect=slow_load) as load:
        pm.prewarm_cue("start_recording")
        playing = asyncio.create_task(pm.play_cue("start_recording"))
        await asyncio.sleep(0)
        release.set()
        async with asyncio.timeout(1):
            await playing
    assert load.call_count == 1
    assert pm._stream_formats[pm._current_stream_id] == (24000, 1)


@pytest.mark.asyncio
async def test_prewarm_failure_is_logged_and_retried(
    audio_playback_manager, connected_client, cue_file, caplog
):
    pm = audio_playback_manager
    fmt = MagicMock(sample_rate=24000, channels=1)
    with patch(
        "src.audio.playback.load_audio_file",
        new_callable=AsyncMock,
        side_effect=[OSError("disk"), (b"pcm", fmt)],
    ) as load:
        with caplog.at_level(logging.WARNING, logger="src.audio.playback"):
            pm.prewarm_cue()
            await asyncio.gather(*pm._cue_loads.values(), return_exceptions=True)
            await asyncio.sleep(0)
        assert "Prewarming audio cue" in caplog.text
        await pm.play_cue("start_recording")
        assert load.await_count == 2


def test_prewarm_missing_cue_is_a_logged_noop(
    audio_playback_manager, monkeypatch, tmp_path
):
    monkeypatch.setattr(Config, "AUDIO_CUE_START_RECORDING", tmp_path / "missing.mp3")
    audio_playback_manager.prewarm_cue()
    audio_playback_manager.prewarm_cue("unknown")
    assert not audio_playback_manager._cue_loads


@pytest.mark.asyncio
async def test_is_playing_cue_tracks_active_and_pending_streams(audio_playback_manager):
    pm = audio_playback_manager
    assert not pm.is_playing_cue()
    await pm.start_new_audio_stream("cue_start_recording_1", (48000, 2))
    assert pm.is_playing_cue()  # Pending cue.
    pm._active_playback_stream = _PlaybackStream(
        "cue_start_recording_1",
        MagicMock(),
        -1,
        write_fd_claimed=True,
        queue=pm._stream_queues["cue_start_recording_1"],
    )
    await pm.start_new_audio_stream("resp-1", (24000, 1))
    assert pm.is_playing_cue()  # The cue is still the one playing.
    pm._active_playback_stream = None
    assert not pm.is_playing_cue()
    await pm.clear_stream_playback("resp-1")
    assert not pm.is_playing_cue()
