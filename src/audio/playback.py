"""Per-guild streaming playback of PCM audio through FFmpeg into Discord.

Legacy Turn-mode audio stack: MAINTENANCE-ONLY (bug fixes only). New audio work
belongs in ingress.py / owner_pump.py / wakeword.py / output.py.
"""

import asyncio
import itertools
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import discord
from discord import FFmpegPCMAudio
from discord.ext import voice_recv

from src.audio.contracts import (
    OutputProfile,
    OutputStateSnapshot,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.audio.processing import load_audio_file
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

DISCORD_FRAME_DURATION_MS = 20
_MAX_TRACKED_STREAMS = 16


class _StreamQueue(asyncio.Queue):
    """Per-stream PCM queue that tracks unplayed bytes and overflow."""

    def __init__(self, maxsize: int = 0) -> None:
        super().__init__(maxsize)
        self.queued_bytes = 0
        self.overflowed = False

    def _put(self, item: bytes | None) -> None:
        super()._put(item)
        if item:
            self.queued_bytes += len(item)

    def _get(self) -> bytes | None:
        item = super()._get()
        if item:
            self.queued_bytes -= len(item)
        return item


def _new_stream_queue() -> _StreamQueue:
    return _StreamQueue(maxsize=Config.AUDIO_PLAYBACK_QUEUE_SIZE)


def _close_process_pipes(process: object) -> None:
    """Close any Popen stdio pipes left open by discord.py's FFmpegAudio.cleanup()."""
    if process is None:
        return
    for attr in ("stdout", "stdin", "stderr"):
        pipe = getattr(process, attr, None)
        if pipe is not None and getattr(pipe, "closed", True) is False:
            try:
                pipe.close()
            except OSError:
                pass


class _TrackedAudioSource(discord.AudioSource):
    """Wraps an AudioSource to count 20 ms PCM frames actually read by Discord.

    `cleanup()` is thread-safe and idempotent: the event loop (on interrupt) and
    Discord's player thread (when playback stops) may both call it. It kills
    FFmpeg and then closes the read end of the input pipe, which makes a feeder
    blocked writing into a full pipe fail fast with EPIPE instead of hanging.
    """

    def __init__(
        self, source: discord.AudioSource, pipe_reader: IO[bytes] | None = None
    ) -> None:
        self._source = source
        self._pipe_reader = pipe_reader
        self._frames_read = 0
        self._cleanup_lock = threading.Lock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def played_ms(self) -> int:
        return self._frames_read * DISCORD_FRAME_DURATION_MS

    @property
    def process(self):
        """The wrapped FFmpegAudio's Popen; discord.py exposes no public handle."""
        return getattr(self._source, "_process", None)

    def read(self) -> bytes:
        if self._closed:
            return b""
        try:
            data = self._source.read()
        except Exception:
            if self._closed:  # Cleaned up concurrently; treat as end of stream.
                return b""
            raise
        if data:
            self._frames_read += 1
        return data

    def is_opus(self) -> bool:
        return self._source.is_opus()

    def cleanup(self) -> None:
        with self._cleanup_lock:
            if self._closed:
                return
            self._closed = True
        process = self.process
        try:
            self._source.cleanup()
        finally:
            _close_process_pipes(process)
            if self._pipe_reader is not None:
                try:
                    self._pipe_reader.close()
                except OSError:
                    pass


@dataclass
class _PlaybackStream:
    """Encapsulates resources for a single audio playback instance."""

    stream_id: str
    ffmpeg_audio_source: _TrackedAudioSource
    pipe_write_fd: int
    write_fd_claimed: bool = False
    feeder_task: asyncio.Task | None = field(default=None, repr=False)
    queue: asyncio.Queue[bytes | None] = field(default_factory=_new_stream_queue)
    token: int | None = None
    source_cleaned: bool = False

    def cleanup_source(self) -> None:
        """Clean up the AudioSource at most once from this manager."""
        if not self.source_cleaned:
            self.source_cleaned = True
            self.ffmpeg_audio_source.cleanup()


def _write_and_flush(writer_fp, data: bytes) -> None:
    writer_fp.write(data)
    writer_fp.flush()


class AudioPlaybackManager:
    """
    Manages streaming audio playback for a specific guild using a self-contained,
    task-based approach for each playback instance to ensure isolation.
    """

    def __init__(self, guild: discord.Guild) -> None:
        """
        Initialize the AudioPlaybackManager for streaming playback.
        """
        self.guild = guild
        self._stream_queues: dict[str, asyncio.Queue[bytes | None]] = {}
        self._playback_control_event = asyncio.Event()
        self._current_stream_id: str | None = None
        self._current_response_format: tuple[int, int] | None = None
        self._eos_queued_for_streams: set[str] = set()
        self._manager_task: asyncio.Task | None = None
        self._monitor_task: asyncio.Task | None = None
        self._active_playback_stream: _PlaybackStream | None = None
        self._stream_played_ms: dict[str, int] = {}
        self._stream_played_order: deque[str] = deque()
        self._cue_counter: int = 0
        self._cue_cache: dict[Path, tuple[bytes, tuple[int, int]]] = {}
        self._cue_loads: dict[Path, asyncio.Task] = {}
        self._token_counter = itertools.count(1)
        self._stream_tokens: dict[str, int] = {}
        self._stream_formats: dict[str, tuple[int, int]] = {}
        self._overflowed_streams: set[str] = set()
        self._flush_tasks: set[asyncio.Task] = set()
        self._last_delta_at: float | None = None
        logger.debug("AudioPlaybackManager initialized for guild %s.", self.guild.id)

    def start(self) -> None:
        """Starts the main manager loop as a background task."""
        if self._manager_task is None or self._manager_task.done():
            logger.info("Starting manager loop task for guild %s.", self.guild.id)
            self._manager_task = asyncio.create_task(self._manager_loop())

    async def stop(self) -> None:
        """Stops all background tasks gracefully."""
        if self._manager_task and not self._manager_task.done():
            self._manager_task.cancel()
            try:
                await self._manager_task
            except asyncio.CancelledError:
                caller = asyncio.current_task()
                if caller is not None and caller.cancelling():
                    raise
        else:
            await self._stop_monitor_task()
        await self.clear_stream_playback()
        if self._flush_tasks:
            await asyncio.gather(*tuple(self._flush_tasks), return_exceptions=True)
        self._playback_control_event.clear()
        logger.info("AudioPlaybackManager stopped for guild %s.", self.guild.id)

    def _record_stream_played_ms(self, stream_id: str, played_ms: int) -> None:
        """Persists the final AudioSource.read()-tracked duration for a stream."""
        if stream_id not in self._stream_played_ms:
            if len(self._stream_played_order) >= _MAX_TRACKED_STREAMS:
                oldest = self._stream_played_order.popleft()
                self._stream_played_ms.pop(oldest, None)
                self._overflowed_streams.discard(oldest)
            self._stream_played_order.append(stream_id)
        self._stream_played_ms[stream_id] = played_ms

    def get_stream_played_ms(self, stream_id: str) -> int | None:
        """Returns milliseconds consumed by Discord's AudioSource.read() for `stream_id`."""
        active = self._active_playback_stream
        if active is not None and active.stream_id == stream_id:
            return active.ffmpeg_audio_source.played_ms
        return self._stream_played_ms.get(stream_id)

    def get_played_ms(self, stream_id: str) -> int | None:
        """OutputPort method: alias for `get_stream_played_ms`."""
        return self.get_stream_played_ms(stream_id)

    def on_owner_vad(self, event: OwnerVadChanged) -> None:
        """OutputPort hook (no-op on the legacy FFmpeg backend)."""
        return None

    def snapshot(self) -> OutputStateSnapshot:
        """OutputPort read-only state snapshot."""
        active = self._active_playback_stream
        if active is not None:
            fmt = self._stream_formats.get(active.stream_id) or (24000, 1)
            handle = PlaybackStreamHandle(active.stream_id, active.token or 0, fmt)
            queued_bytes = getattr(active.queue, "queued_bytes", 0)
            bps = fmt[0] * fmt[1] * Config.SAMPLE_WIDTH
            queued_ms = (queued_bytes * 1000.0 / bps) if bps > 0 else 0.0
            return OutputStateSnapshot(
                state="playing",
                active_handle=handle,
                queued_ms=queued_ms,
                last_delta_at=self._last_delta_at,
                underrun_frames=0,
            )
        return OutputStateSnapshot(
            state="priming" if self._current_stream_id else "idle",
            active_handle=None,
            queued_ms=0.0,
            last_delta_at=self._last_delta_at,
            underrun_frames=0,
        )

    def stream_overflowed(self, stream_id: str) -> bool:
        """True if chunks for `stream_id` were dropped because its buffer was full.

        Only chunks after the overflow point are dropped, so the audio that
        plays (and `get_stream_played_ms`) is still a contiguous prefix of the
        stream from byte 0.
        """
        return stream_id in self._overflowed_streams

    def overlay_cue(self, cue_name: str) -> bool:
        """Live cues require the PCM backend."""
        return False

    def reset_owner_vad(self) -> None:
        """Only the PCM backend tracks Live owner activity."""

    def is_playing_cue(self) -> bool:
        """True while an audio cue (stream ID starting with "cue_") is playing or pending."""
        active = self._active_playback_stream
        if active is not None and active.stream_id.startswith("cue_"):
            return True
        current = self._current_stream_id
        return bool(current and current.startswith("cue_"))

    def _handle_is_live(self, handle: PlaybackStreamHandle) -> bool:
        return self._stream_tokens.get(handle.stream_id) == handle.token

    def _handle_superseded(self, handle: PlaybackStreamHandle) -> bool:
        """True if a newer stream has reused `handle.stream_id`."""
        live = self._stream_tokens.get(handle.stream_id)
        return live is not None and live != handle.token

    def _discard_stream(self, stream_id: str) -> None:
        queue = self._stream_queues.pop(stream_id, None)
        if queue is not None:
            while not queue.empty():
                queue.get_nowait()
                queue.task_done()
        self._eos_queued_for_streams.discard(stream_id)
        self._stream_tokens.pop(stream_id, None)
        self._stream_formats.pop(stream_id, None)
        if self._current_stream_id == stream_id:
            self._current_stream_id = None
            self._current_response_format = None

    async def _stop_monitor_task(
        self, expected_stream: _PlaybackStream | None = None
    ) -> None:
        """Interrupts the active playback monitor and force-terminates FFmpeg on timeout.

        FFmpeg is killed and the input pipe closed *before* the monitor (and with
        it the feeder task) is joined, so a feeder blocked writing into a full
        pipe is released instead of stalling the join.
        """
        task = self._monitor_task
        stream = self._active_playback_stream
        if expected_stream is not None and stream is not expected_stream:
            return
        try:
            if not task or task.done():
                return
            if stream is not None:
                try:
                    stream.cleanup_source()
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Guild %s: failed to stop FFmpeg for stream '%s'",
                        self.guild.id,
                        stream.stream_id,
                        exc=exc,
                        level=logging.ERROR,
                    )
            if not task.cancelling():
                task.cancel()
            await asyncio.wait_for(
                task,
                timeout=Config.FFMPEG_PROCESS_CLEANUP_TIMEOUT,
            )
        except asyncio.CancelledError:
            caller = asyncio.current_task()
            if caller is not None and caller.cancelling():
                raise
        except TimeoutError:
            logger.warning(
                "Guild %s: Monitor task cleanup timed out after %ss. Attempting force termination.",
                self.guild.id,
                Config.FFMPEG_PROCESS_CLEANUP_TIMEOUT,
            )
            self._force_terminate_ffmpeg_process(stream)
        finally:
            # A task cancelled before its first instruction never runs its finally.
            if stream is not None and self._active_playback_stream is stream:
                await self._cleanup_playback_stream(stream)
            if self._monitor_task is task:
                self._monitor_task = None

    async def clear_stream_playback(
        self,
        stream_id: str | None = None,
        *,
        handle: PlaybackStreamHandle | None = None,
    ) -> int | None:
        """Stops and clears queued playback for one stream without blocking future streams.

        With `handle`, a stream that has since been replaced under the same ID
        is left alone and None is returned.

        Returns:
            Milliseconds consumed by Discord's AudioSource.read() for the cleared stream,
            or None if that stream never started an AudioSource.
        """
        if handle is not None:
            if self._handle_superseded(handle) or (
                stream_id is not None and stream_id != handle.stream_id
            ):
                return None
            target_id = handle.stream_id
        else:
            target_id = stream_id or self._current_stream_id
        if not target_id:
            return None

        played_ms = self.get_stream_played_ms(target_id)
        self._discard_stream(target_id)

        active = self._active_playback_stream
        if active is not None and active.stream_id == target_id:
            if handle is None or active.token == handle.token:
                await self._stop_monitor_task(expected_stream=active)
                played_ms = self.get_stream_played_ms(target_id)

        return played_ms

    def begin(
        self,
        stream_id: str,
        response_format: tuple[int, int],
        *,
        profile: OutputProfile = OutputProfile.TURN,
    ) -> PlaybackStreamHandle:
        """OutputPort synchronous stream allocation."""
        previous = self._current_stream_id
        active = self._active_playback_stream
        if previous and (active is None or previous != active.stream_id):
            self._discard_stream(previous)
        token = next(self._token_counter)
        self._stream_queues[stream_id] = _new_stream_queue()
        self._stream_tokens[stream_id] = token
        self._stream_formats[stream_id] = response_format
        self._eos_queued_for_streams.discard(stream_id)
        self._overflowed_streams.discard(stream_id)
        self._current_stream_id = stream_id
        self._current_response_format = response_format
        self._record_stream_played_ms(stream_id, 0)
        self._playback_control_event.set()
        return PlaybackStreamHandle(stream_id, token, response_format, profile)

    def enqueue(self, handle: PlaybackStreamHandle, pcm: bytes) -> None:
        """OutputPort synchronous PCM enqueue."""
        target = self._resolve_target(None, handle)
        if target:
            self._last_delta_at = time.monotonic()
            self._enqueue(target, pcm)

    def end_stream(self, handle: PlaybackStreamHandle) -> None:
        """OutputPort synchronous EOS marker."""
        target = self._resolve_target(None, handle)
        if target:
            self._enqueue(target, None)

    def flush(self, handle: PlaybackStreamHandle | None = None) -> int | None:
        """OutputPort synchronous flush: invalidates stream immediately and schedules teardown."""
        if handle is not None:
            if self._handle_superseded(handle):
                return None
            target_id = handle.stream_id
        else:
            target_id = self._current_stream_id
        if not target_id:
            return None

        played_ms = self.get_stream_played_ms(target_id)
        self._discard_stream(target_id)

        active = self._active_playback_stream
        if active is not None and active.stream_id == target_id:
            if handle is None or active.token == handle.token:
                active.cleanup_source()
                played_ms = active.ffmpeg_audio_source.played_ms
                self._record_stream_played_ms(target_id, played_ms)
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    task = loop.create_task(
                        self._stop_monitor_task(expected_stream=active)
                    )
                    self._flush_tasks.add(task)
                    task.add_done_callback(self._flush_tasks.discard)
        return played_ms

    @staticmethod
    def _cue_path(cue_name: str) -> Path | None:
        return (
            Config.AUDIO_CUE_START_RECORDING if cue_name == "start_recording" else None
        )

    async def _load_cue(self, cue_path: Path) -> tuple[bytes, tuple[int, int]]:
        """Returns cached cue PCM, joining an in-flight prewarm instead of reloading."""
        cached = self._cue_cache.get(cue_path)
        if cached is not None:
            return cached
        task = self._cue_loads.get(cue_path)
        if task is None:
            task = asyncio.create_task(self._read_cue(cue_path))
            self._cue_loads[cue_path] = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._cue_loads.get(cue_path) is task:
                del self._cue_loads[cue_path]

    async def _read_cue(self, cue_path: Path) -> tuple[bytes, tuple[int, int]]:
        pcm_data, audio_format = await load_audio_file(cue_path)
        entry = (pcm_data, (audio_format.sample_rate, audio_format.channels))
        self._cue_cache[cue_path] = entry
        return entry

    def prewarm_cue(self, cue_name: str = "start_recording") -> None:
        """Starts loading and caching a cue's PCM in the background.

        Call when a session starts so `play_cue` at recording start only
        enqueues cached PCM. Safe to call repeatedly; failures are logged and
        retried by the next `play_cue`.
        """
        cue_path = self._cue_path(cue_name)
        if cue_path is None or not cue_path.exists():
            logger.error("Audio cue '%s' not found at path: %s", cue_name, cue_path)
            return
        cue_path = cue_path.resolve()
        if cue_path in self._cue_cache or cue_path in self._cue_loads:
            return
        task = asyncio.create_task(self._read_cue(cue_path))
        self._cue_loads[cue_path] = task

        def done(finished: asyncio.Task) -> None:
            if self._cue_loads.get(cue_path) is finished:
                del self._cue_loads[cue_path]
            if not finished.cancelled() and (error := finished.exception()):
                log_unexpected(
                    logger, "Prewarming audio cue %r failed", cue_name, exc=error
                )

        task.add_done_callback(done)

    async def play_cue(self, cue_name: str) -> None:
        """
        Plays a short audio cue file by treating it as a high-priority stream.

        This method leverages the existing stream management infrastructure to
        play a cue, ensuring it doesn't conflict with ongoing AI responses.

        Args:
            cue_name: The name of the cue (currently "start_recording").
        """
        voice_client = self.guild.voice_client
        if not (
            isinstance(voice_client, voice_recv.VoiceRecvClient)
            and voice_client.is_connected()
        ):
            return

        cue_path = self._cue_path(cue_name)
        if not cue_path or not cue_path.exists():
            logger.error("Audio cue '%s' not found at path: %s", cue_name, cue_path)
            return

        self._cue_counter += 1
        cue_stream_id = f"cue_{cue_name}_{self._cue_counter}"
        handle: PlaybackStreamHandle | None = None
        try:
            pcm_data, cue_format = await self._load_cue(cue_path.resolve())

            # The manager loop will see this new stream and interrupt any current playback
            handle = await self.start_new_audio_stream(cue_stream_id, cue_format)
            await self.add_audio_chunk(pcm_data, handle=handle)

        except Exception as e:
            log_unexpected(
                logger,
                "Error processing audio cue file %s",
                cue_name,
                exc=e,
                level=logging.ERROR,
            )
        finally:
            # Signal the end of this specific cue stream so the manager can clean it up
            if handle is not None:
                await self.end_audio_stream(handle=handle)

    async def start_new_audio_stream(
        self, stream_id: str, response_format: tuple[int, int]
    ) -> PlaybackStreamHandle:
        """Signals the manager loop to prepare for a new audio stream.

        Returns:
            A handle that addresses exactly this stream in `add_audio_chunk`,
            `end_audio_stream` and `clear_stream_playback`, even if the same
            `stream_id` is reused later.
        """
        return self.begin(stream_id, response_format)

    def _byte_budget(self, stream_id: str) -> int:
        rate, channels = self._stream_formats.get(stream_id) or (24000, 1)
        return int(
            rate
            * channels
            * Config.SAMPLE_WIDTH
            * Config.AUDIO_PLAYBACK_MAX_BUFFERED_SECONDS
        )

    def _enqueue(self, stream_id: str, chunk: bytes | None) -> None:
        queue = self._stream_queues.get(stream_id)
        if queue is None or stream_id in self._eos_queued_for_streams:
            return
        # Never stall the websocket receiver. One slot is always reserved for
        # EOS, so the stream can still end even if playback stalled.
        if chunk is None:
            queue.put_nowait(None)
            self._eos_queued_for_streams.add(stream_id)
            return
        if not chunk or getattr(queue, "overflowed", False):
            return
        queued_bytes = getattr(queue, "queued_bytes", 0)
        if (queue.maxsize > 0 and queue.qsize() >= queue.maxsize - 1) or (
            queued_bytes + len(chunk) > self._byte_budget(stream_id)
        ):
            # Keep the contiguous prefix already queued: dropping the oldest
            # unplayed audio would leave a hole that played_ms cannot describe.
            if isinstance(queue, _StreamQueue):
                queue.overflowed = True
            self._overflowed_streams.add(stream_id)
            logger.warning(
                "Guild %s: playback buffer for stream '%s' is full (%d chunks, "
                "%d bytes); dropping the rest of the stream.",
                self.guild.id,
                stream_id,
                queue.qsize(),
                queued_bytes,
            )
            return
        queue.put_nowait(chunk)

    def _resolve_target(
        self, stream_id: str | None, handle: PlaybackStreamHandle | None
    ) -> str | None:
        if handle is not None:
            if not self._handle_is_live(handle) or (
                stream_id is not None and stream_id != handle.stream_id
            ):
                return None
            return handle.stream_id
        if stream_id is not None:
            return stream_id
        # Transitional fallback for callers that do not pass a stream yet.
        return self._current_stream_id

    async def add_audio_chunk(
        self,
        audio_chunk: bytes,
        *,
        stream_id: str | None = None,
        handle: PlaybackStreamHandle | None = None,
    ) -> None:
        """Queues PCM for one stream.

        With `handle`, the chunk is dropped silently unless that exact stream is
        still live. With `stream_id`, it goes only to that stream. With neither,
        it goes to the most recently started stream.
        """
        target = self._resolve_target(stream_id, handle)
        if target:
            self._enqueue(target, audio_chunk)

    async def end_audio_stream(
        self,
        stream_id_override: str | None = None,
        *,
        handle: PlaybackStreamHandle | None = None,
    ) -> None:
        """Signals the end of an audio stream by placing an EOS marker into the queue."""
        target = self._resolve_target(stream_id_override, handle)
        if target:
            self._enqueue(target, None)

    def _prepare_new_playback_stream(self, stream_id: str) -> _PlaybackStream:
        """Prepares OS pipes and tracked FFmpegPCMAudio source for a new playback stream."""
        r_pipe, w_pipe = os.pipe()
        rate, channels = (
            self._stream_formats.get(stream_id)
            or self._current_response_format
            or (24000, 1)
        )
        read_fp = None
        try:
            # Unbuffered so cleanup can close it while FFmpeg's stdin-writer
            # thread is blocked in read() without contending for a buffer lock.
            read_fp = os.fdopen(r_pipe, "rb", buffering=0)
            raw_source = FFmpegPCMAudio(
                read_fp,
                pipe=True,
                before_options=f"-f {Config.FFMPEG_PCM_FORMAT} -ar {rate} -ac {channels}",
                options=f"-ar {Config.DISCORD_AUDIO_FRAME_RATE} -ac {Config.DISCORD_AUDIO_CHANNELS}",
            )
        except Exception:
            if read_fp is not None:
                read_fp.close()
            else:
                os.close(r_pipe)
            os.close(w_pipe)
            raise

        audio_source = _TrackedAudioSource(raw_source, pipe_reader=read_fp)
        return _PlaybackStream(
            stream_id=stream_id,
            ffmpeg_audio_source=audio_source,
            pipe_write_fd=w_pipe,
            queue=self._stream_queues.get(stream_id) or _new_stream_queue(),
            token=self._stream_tokens.get(stream_id),
        )

    async def _feed_audio_to_pipe(self, stream: _PlaybackStream) -> None:
        """Task to feed audio chunks from the queue to the FFmpeg pipe."""
        writer_fp = None
        loop = asyncio.get_running_loop()
        try:
            stream.write_fd_claimed = True
            try:
                writer_fp = os.fdopen(stream.pipe_write_fd, "wb")
            except OSError as e:
                log_unexpected(
                    logger,
                    "Failed to open pipe writer for stream '%s'",
                    stream.stream_id,
                    exc=e,
                    level=logging.ERROR,
                )
                try:
                    os.close(stream.pipe_write_fd)
                except OSError:
                    pass
                return

            while True:
                item_data = await stream.queue.get()
                try:
                    if item_data is None:
                        break
                    await loop.run_in_executor(
                        None, _write_and_flush, writer_fp, item_data
                    )
                finally:
                    stream.queue.task_done()
        except asyncio.CancelledError:
            logger.debug("Feeder task for stream '%s' cancelled.", stream.stream_id)
        except OSError as e:
            # EPIPE is expected once an interrupt has closed the pipe reader.
            log_unexpected(
                logger,
                "OS error in pipe feeder for stream '%s'",
                stream.stream_id,
                exc=e,
                level=logging.DEBUG if stream.source_cleaned else logging.ERROR,
            )
        finally:
            if writer_fp:
                try:
                    await loop.run_in_executor(None, writer_fp.close)
                except Exception as e:
                    log_unexpected(
                        logger,
                        "Error closing pipe writer for guild %s",
                        self.guild.id,
                        exc=e,
                        level=logging.DEBUG if stream.source_cleaned else logging.ERROR,
                    )

    async def _cleanup_playback_stream(self, stream: _PlaybackStream) -> None:
        """Safely cleans up all resources for a given _PlaybackStream instance.

        A feeder that is still running means playback was interrupted rather
        than drained to EOS, so FFmpeg and the pipe reader are shut down first
        to release a feeder blocked on a full pipe before it is joined.
        """
        try:
            live_token = self._stream_tokens.get(stream.stream_id)
            if stream.token is None or live_token in (None, stream.token):
                self._record_stream_played_ms(
                    stream.stream_id, stream.ffmpeg_audio_source.played_ms
                )
            if stream.feeder_task and not stream.feeder_task.done():
                stream.cleanup_source()
                stream.feeder_task.cancel()
                await asyncio.gather(stream.feeder_task, return_exceptions=True)
        finally:
            if not stream.write_fd_claimed:
                stream.write_fd_claimed = True
                try:
                    os.close(stream.pipe_write_fd)
                except OSError:
                    pass
            if self._active_playback_stream is stream:
                self._active_playback_stream = None
            # A replacement may have reused the same stream ID.
            if self._stream_queues.get(stream.stream_id) is stream.queue:
                self._discard_stream(stream.stream_id)
            stream.cleanup_source()
            logger.debug("Cleaned up resources for stream '%s'.", stream.stream_id)

    async def _monitor_playback(
        self, stream: _PlaybackStream, voice_client: voice_recv.VoiceRecvClient
    ) -> None:
        """A self-contained task to play one audio stream and clean up."""
        self._active_playback_stream = stream
        try:
            loop = asyncio.get_running_loop()
            done = asyncio.Event()

            def after(error: Exception | None) -> None:
                if error:
                    log_unexpected(
                        logger,
                        "Playback failed for stream %s",
                        stream.stream_id,
                        exc=error,
                        level=logging.ERROR,
                    )
                try:
                    loop.call_soon_threadsafe(done.set)
                except RuntimeError:
                    pass  # Event loop already closed during shutdown.

            stream.feeder_task = asyncio.create_task(self._feed_audio_to_pipe(stream))
            voice_client.play(stream.ffmpeg_audio_source, after=after)
            while voice_client.is_playing() or voice_client.is_paused():
                try:
                    await asyncio.wait_for(done.wait(), timeout=1)
                    break
                except TimeoutError:
                    # Some clients stop without delivering the callback.
                    continue
        except asyncio.CancelledError:
            logger.info(
                "Playback monitor for stream '%s' in guild %s cancelled.",
                stream.stream_id,
                self.guild.id,
            )
            if voice_client.is_playing() or voice_client.is_paused():
                # Use stop_playing() instead of stop() to preserve audio reception
                voice_client.stop_playing()
            raise
        except Exception as e:
            log_unexpected(
                logger,
                "Error in playback monitor for guild %s",
                self.guild.id,
                exc=e,
                level=logging.ERROR,
            )
        finally:
            await self._cleanup_playback_stream(stream)
            logger.info(
                "Finished playback for stream '%s' in guild %s.",
                stream.stream_id,
                self.guild.id,
            )

    def _force_terminate_ffmpeg_process(
        self, stream: _PlaybackStream | None = None
    ) -> None:
        """Force terminate the active FFmpeg process if monitor cleanup times out."""
        target = stream or self._active_playback_stream
        if not target:
            return
        process = target.ffmpeg_audio_source.process
        if not process:
            return
        try:
            process.terminate()
            logger.warning(
                "Force terminated FFmpeg process for guild %s", self.guild.id
            )
        except Exception as e:
            log_unexpected(
                logger, "Failed to force terminate FFmpeg", exc=e, level=logging.ERROR
            )

    async def _manager_loop(self) -> None:
        """Main loop that manages starting and stopping playback monitors."""
        logger.debug("Manager loop for guild %s: Entering main loop.", self.guild.id)
        try:
            while True:
                await self._playback_control_event.wait()
                try:
                    await self._stop_monitor_task()
                    # Include requests that arrived while the old monitor stopped.
                    self._playback_control_event.clear()
                    stream_id = self._current_stream_id
                    if not stream_id:
                        continue
                    voice_client = self.guild.voice_client
                    if not (
                        isinstance(voice_client, voice_recv.VoiceRecvClient)
                        and voice_client.is_connected()
                    ):
                        self._discard_stream(stream_id)
                        continue
                    stream = self._prepare_new_playback_stream(stream_id)
                    self._active_playback_stream = stream
                    self._monitor_task = asyncio.create_task(
                        self._monitor_playback(stream, voice_client)
                    )
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Guild %s: Failed to start playback",
                        self.guild.id,
                        exc=exc,
                        level=logging.ERROR,
                    )
                    await self.clear_stream_playback()
        finally:
            await self._stop_monitor_task()
            logger.info("Manager loop for guild %s exited.", self.guild.id)
