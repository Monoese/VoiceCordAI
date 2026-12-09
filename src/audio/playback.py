import asyncio
import os
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

import discord
from discord import FFmpegPCMAudio
from discord.ext import voice_recv

from src.audio.processing import load_audio_file
from src.config.config import Config
from src.exceptions import AudioProcessingError
from src.utils.logger import get_logger

logger = get_logger(__name__)

DISCORD_FRAME_DURATION_MS = 20
_MAX_TRACKED_STREAMS = 16


class _TrackedAudioSource(discord.AudioSource):
    """Wraps an AudioSource to count 20 ms PCM frames actually read by Discord."""

    def __init__(self, source: discord.AudioSource) -> None:
        self._source = source
        self._frames_read = 0

    @property
    def played_ms(self) -> int:
        return self._frames_read * DISCORD_FRAME_DURATION_MS

    @property
    def _process(self):
        return getattr(self._source, "_process", None)

    def read(self) -> bytes:
        data = self._source.read()
        if data:
            self._frames_read += 1
        return data

    def is_opus(self) -> bool:
        return self._source.is_opus()

    def cleanup(self) -> None:
        self._source.cleanup()


@dataclass
class _PlaybackStream:
    """Encapsulates resources for a single audio playback instance."""

    stream_id: str
    ffmpeg_audio_source: _TrackedAudioSource
    pipe_write_fd: int
    write_fd_claimed: bool = False
    feeder_task: Optional[asyncio.Task] = field(default=None, repr=False)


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
        self.audio_chunk_queue: asyncio.Queue[Tuple[str, Optional[bytes]]] = (
            asyncio.Queue(maxsize=Config.AUDIO_PLAYBACK_QUEUE_SIZE)
        )
        self._playback_control_event = asyncio.Event()
        self._current_stream_id: Optional[str] = None
        self._current_response_format: Optional[Tuple[int, int]] = None
        self._eos_queued_for_streams: set[str] = set()
        self._manager_task: Optional[asyncio.Task] = None
        self._monitor_task: Optional[asyncio.Task] = None
        self._active_playback_stream: Optional[_PlaybackStream] = None
        self._stream_played_ms: dict[str, int] = {}
        self._stream_played_order: deque[str] = deque()
        self._cue_counter: int = 0
        logger.debug(f"AudioPlaybackManager initialized for guild {self.guild.id}.")

    def start(self) -> None:
        """Starts the main manager loop as a background task."""
        if self._manager_task is None or self._manager_task.done():
            logger.info(f"Starting manager loop task for guild {self.guild.id}.")
            self._manager_task = asyncio.create_task(self._manager_loop())

    async def stop(self) -> None:
        """Stops all background tasks gracefully."""
        if self._manager_task and not self._manager_task.done():
            self._manager_task.cancel()
            try:
                await self._manager_task
            except asyncio.CancelledError:
                pass  # Expected
        else:
            await self._stop_monitor_task()
        logger.info(f"AudioPlaybackManager stopped for guild {self.guild.id}.")

    def _record_stream_played_ms(self, stream_id: str, played_ms: int) -> None:
        """Persists the final AudioSource.read()-tracked duration for a stream."""
        if stream_id not in self._stream_played_ms:
            if len(self._stream_played_order) >= _MAX_TRACKED_STREAMS:
                oldest = self._stream_played_order.popleft()
                self._stream_played_ms.pop(oldest, None)
            self._stream_played_order.append(stream_id)
        self._stream_played_ms[stream_id] = played_ms

    def get_stream_played_ms(self, stream_id: str) -> Optional[int]:
        """Returns milliseconds consumed by Discord's AudioSource.read() for `stream_id`."""
        active = self._active_playback_stream
        if active is not None and active.stream_id == stream_id:
            return active.ffmpeg_audio_source.played_ms
        return self._stream_played_ms.get(stream_id)

    def _drain_stream_chunks(self, stream_id: str) -> None:
        """Removes queued chunks for `stream_id` while preserving chunks for other streams."""
        preserved: list[Tuple[str, Optional[bytes]]] = []
        while not self.audio_chunk_queue.empty():
            try:
                queued_id, chunk = self.audio_chunk_queue.get_nowait()
                self.audio_chunk_queue.task_done()
            except asyncio.QueueEmpty:
                break
            if queued_id != stream_id:
                preserved.append((queued_id, chunk))
        for item in preserved:
            self.audio_chunk_queue.put_nowait(item)

    async def _stop_monitor_task(self) -> None:
        """Cancels the active playback monitor task and force-terminates FFmpeg on timeout."""
        task = self._monitor_task
        if not task or task.done():
            return
        task.cancel()
        try:
            await asyncio.wait_for(
                task,
                timeout=Config.FFMPEG_PROCESS_CLEANUP_TIMEOUT,
            )
        except asyncio.CancelledError:
            pass
        except asyncio.TimeoutError:
            logger.warning(
                f"Guild {self.guild.id}: Monitor task cleanup timed out after "
                f"{Config.FFMPEG_PROCESS_CLEANUP_TIMEOUT}s. Attempting force termination."
            )
            self._force_terminate_ffmpeg_process()

    async def clear_stream_playback(
        self, stream_id: Optional[str] = None
    ) -> Optional[int]:
        """Stops and clears queued playback for one stream without blocking future streams.

        Returns:
            Milliseconds consumed by Discord's AudioSource.read() for the cleared stream,
            or None if that stream never started an AudioSource.
        """
        target_id = stream_id or self._current_stream_id
        if not target_id:
            return None

        played_ms = self.get_stream_played_ms(target_id)
        self._drain_stream_chunks(target_id)
        self._eos_queued_for_streams.discard(target_id)

        if self._current_stream_id == target_id:
            self._current_stream_id = None
            self._current_response_format = None

        active = self._active_playback_stream
        if (
            active is not None
            and active.stream_id == target_id
            and self._monitor_task
            and not self._monitor_task.done()
        ):
            await self._stop_monitor_task()
            played_ms = self.get_stream_played_ms(target_id)

        return played_ms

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

        cue_path = (
            Config.AUDIO_CUE_START_RECORDING
            if cue_name == "start_recording"
            else None
        )

        if not cue_path or not cue_path.exists():
            logger.error(f"Audio cue '{cue_name}' not found at path: {cue_path}")
            return

        self._cue_counter += 1
        cue_stream_id = f"cue_{cue_name}_{self._cue_counter}"
        stream_started = False
        try:
            # Load audio file using unified processing framework
            pcm_data, audio_format = await load_audio_file(cue_path)
            cue_format = (audio_format.sample_rate, audio_format.channels)

            # The manager loop will see this new stream and interrupt any current playback
            await self.start_new_audio_stream(cue_stream_id, cue_format)
            stream_started = True

            # Audio is already in PCM format from unified processor
            await self.add_audio_chunk(pcm_data)

        except AudioProcessingError as e:
            logger.error(
                f"Audio processing error with cue file {cue_name}: {e}", exc_info=True
            )
        except Exception as e:
            logger.error(
                f"Unexpected error processing audio cue file {cue_name}: {e}",
                exc_info=True,
            )
        finally:
            # Signal the end of this specific cue stream so the manager can clean it up
            if stream_started:
                await self.end_audio_stream(stream_id_override=cue_stream_id)

    async def start_new_audio_stream(
        self, stream_id: str, response_format: Tuple[int, int]
    ) -> None:
        """Signals the manager loop to prepare for a new audio stream."""
        if self._current_stream_id is not None and self._current_stream_id != stream_id:
            logger.warning(
                f"Guild {self.guild.id}: Request to start new stream '{stream_id}' while '{self._current_stream_id}' is active."
            )
        self._current_stream_id = stream_id
        self._current_response_format = response_format
        self._record_stream_played_ms(stream_id, 0)
        self._playback_control_event.set()

    async def add_audio_chunk(self, audio_chunk: bytes) -> None:
        """Adds an audio chunk to the queue for the current target stream."""
        if self._current_stream_id:
            await self.audio_chunk_queue.put((self._current_stream_id, audio_chunk))

    async def end_audio_stream(self, stream_id_override: Optional[str] = None) -> None:
        """Signals the end of an audio stream by placing an EOS marker into the queue."""
        target_stream_id = stream_id_override or self._current_stream_id
        if target_stream_id and target_stream_id not in self._eos_queued_for_streams:
            logger.info(
                f"Guild {self.guild.id}: Signaling end of audio stream '{target_stream_id}'."
            )
            await self.audio_chunk_queue.put((target_stream_id, None))
            self._eos_queued_for_streams.add(target_stream_id)

    def _prepare_new_playback_stream(self, stream_id: str) -> _PlaybackStream:
        """Prepares OS pipes and tracked FFmpegPCMAudio source for a new playback stream."""
        r_pipe, w_pipe = os.pipe()
        rate, channels = self._current_response_format or (24000, 1)
        read_fp = None
        try:
            read_fp = os.fdopen(r_pipe, "rb")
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

        audio_source = _TrackedAudioSource(raw_source)
        return _PlaybackStream(
            stream_id=stream_id,
            ffmpeg_audio_source=audio_source,
            pipe_write_fd=w_pipe,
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
                logger.error(
                    f"Failed to open pipe writer for stream '{stream.stream_id}': {e}"
                )
                try:
                    os.close(stream.pipe_write_fd)
                except OSError:
                    pass
                return

            while True:
                item_stream_id, item_data = await self.audio_chunk_queue.get()
                try:
                    if item_stream_id != stream.stream_id:
                        continue
                    if item_data is None:
                        break
                    await loop.run_in_executor(
                        None, _write_and_flush, writer_fp, item_data
                    )
                finally:
                    self.audio_chunk_queue.task_done()
        except asyncio.CancelledError:
            logger.debug(f"Feeder task for stream '{stream.stream_id}' cancelled.")
        except OSError as e:
            logger.error(
                f"OS error in pipe feeder for stream '{stream.stream_id}': {e}"
            )
        finally:
            if writer_fp:
                try:
                    await loop.run_in_executor(None, writer_fp.close)
                except Exception as e:
                    logger.error(
                        f"Error closing pipe writer for guild {self.guild.id}: {e}"
                    )

    async def _cleanup_playback_stream(self, stream: _PlaybackStream) -> None:
        """Safely cleans up all resources for a given _PlaybackStream instance."""
        try:
            self._record_stream_played_ms(
                stream.stream_id, stream.ffmpeg_audio_source.played_ms
            )
            if stream.feeder_task and not stream.feeder_task.done():
                stream.feeder_task.cancel()
                try:
                    await stream.feeder_task
                except asyncio.CancelledError:
                    pass
            if not stream.write_fd_claimed:
                stream.write_fd_claimed = True
                try:
                    os.close(stream.pipe_write_fd)
                except OSError:
                    pass
            stream.ffmpeg_audio_source.cleanup()
        finally:
            if self._active_playback_stream is stream:
                self._active_playback_stream = None
            if self._current_stream_id == stream.stream_id:
                self._current_stream_id = None
                self._current_response_format = None
            self._eos_queued_for_streams.discard(stream.stream_id)
            logger.debug(f"Cleaned up resources for stream '{stream.stream_id}'.")

    async def _monitor_playback(
        self, stream: _PlaybackStream, voice_client: voice_recv.VoiceRecvClient
    ) -> None:
        """A self-contained task to play one audio stream and clean up."""
        self._active_playback_stream = stream
        try:
            stream.feeder_task = asyncio.create_task(self._feed_audio_to_pipe(stream))
            voice_client.play(stream.ffmpeg_audio_source)
            while voice_client.is_playing() or voice_client.is_paused():
                await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            logger.info(
                f"Playback monitor for stream '{stream.stream_id}' in guild {self.guild.id} cancelled."
            )
            if voice_client.is_playing() or voice_client.is_paused():
                # Use stop_playing() instead of stop() to preserve audio reception
                voice_client.stop_playing()
        except Exception as e:
            logger.error(
                f"Error in playback monitor for guild {self.guild.id}: {e}",
                exc_info=True,
            )
        finally:
            await self._cleanup_playback_stream(stream)
            logger.info(
                f"Finished playback for stream '{stream.stream_id}' in guild {self.guild.id}."
            )

    def _force_terminate_ffmpeg_process(
        self, stream: Optional[_PlaybackStream] = None
    ) -> None:
        """Force terminate the active FFmpeg process if monitor cleanup times out."""
        target = stream or self._active_playback_stream
        if not target:
            return
        process = target.ffmpeg_audio_source._process
        if not process:
            return
        try:
            process.terminate()
            logger.warning(f"Force terminated FFmpeg process for guild {self.guild.id}")
        except Exception as e:
            logger.error(f"Failed to force terminate FFmpeg process: {e}")

    async def _manager_loop(self) -> None:
        """Main loop that manages starting and stopping playback monitors."""
        logger.debug(f"Manager loop for guild {self.guild.id}: Entering main loop.")
        try:
            while True:
                logger.debug(
                    f"Manager loop for guild {self.guild.id}: Waiting for playback control event..."
                )
                await self._playback_control_event.wait()
                logger.debug(
                    f"Manager loop for guild {self.guild.id}: Event received, processing stream '{self._current_stream_id}'."
                )
                self._playback_control_event.clear()

                await self._stop_monitor_task()

                voice_client = self.guild.voice_client
                if (
                    self._current_stream_id
                    and isinstance(voice_client, voice_recv.VoiceRecvClient)
                    and voice_client.is_connected()
                ):
                    logger.info(
                        f"Manager loop for guild {self.guild.id}: Starting new playback monitor for stream '{self._current_stream_id}'."
                    )
                    new_stream = self._prepare_new_playback_stream(
                        self._current_stream_id
                    )
                    self._active_playback_stream = new_stream
                    self._monitor_task = asyncio.create_task(
                        self._monitor_playback(new_stream, voice_client)
                    )
                    logger.debug(
                        f"Manager loop for guild {self.guild.id}: Monitor task created, continuing loop."
                    )
                elif not voice_client or not voice_client.is_connected():
                    logger.warning(
                        f"Manager loop for guild {self.guild.id}: No valid voice client, cannot start playback."
                    )

        except asyncio.CancelledError:
            logger.info(f"Manager loop for guild {self.guild.id} cancelled.")
        except Exception as e:
            logger.error(
                f"Manager loop for guild {self.guild.id} encountered unexpected error: {e}",
                exc_info=True,
            )
        finally:
            await self._stop_monitor_task()
            logger.info(f"Manager loop for guild {self.guild.id} exited.")
