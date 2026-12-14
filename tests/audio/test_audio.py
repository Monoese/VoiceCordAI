"""
Integration tests for audio subsystem components working together.

This module tests the interaction between different audio components:
- AudioPlaybackManager for playback operations
- Audio processing functions for format conversion
- Audio sinks for recording
"""

import pytest
from unittest.mock import MagicMock
import discord

from src.audio.playback import AudioPlaybackManager
from src.audio.processing import (
    UnifiedAudioProcessor,
    AudioFormat,
    ProcessingStrategy,
    DISCORD_FORMAT,
    encode_pcm_to_base64,
)
from src.config.config import Config


@pytest.fixture
def mock_guild() -> MagicMock:
    """Provides a mock Discord guild object."""
    guild = MagicMock(spec=discord.Guild)
    guild.id = 123456789
    guild.voice_client = None
    return guild


@pytest.mark.asyncio
async def test_audio_pipeline_integration(mock_guild: MagicMock):
    """
    Test the full audio pipeline from recording through processing to playback.
    """
    # Setup
    playback_manager = AudioPlaybackManager(mock_guild)
    raw_audio = b"\x01\x02\x03\x04" * 1000  # Simulate recorded audio

    # Process the recorded audio using unified processor
    target_format = AudioFormat(
        sample_rate=24000,
        channels=1,
        sample_width=Config.SAMPLE_WIDTH,
    )
    processor = UnifiedAudioProcessor()
    processed_audio = await processor.convert(
        source_format=DISCORD_FORMAT,
        target_format=target_format,
        audio_data=raw_audio,
        strategy=ProcessingStrategy.QUALITY,
    )
    assert len(processed_audio) > 0

    # Encode for transmission
    encoded_audio = encode_pcm_to_base64(processed_audio)
    assert isinstance(encoded_audio, str)

    # Setup playback stream
    stream_id = "test-stream"
    await playback_manager.start_new_audio_stream(stream_id, (24000, 1))

    # Add audio chunk to playback
    await playback_manager.add_audio_chunk(processed_audio)

    # Verify the audio is queued
    queue = playback_manager._stream_queues[stream_id]
    assert queue.get_nowait() == processed_audio

    # End the stream
    await playback_manager.end_audio_stream()

    # Verify EOS marker is queued
    assert queue.get_nowait() is None


@pytest.mark.asyncio
async def test_handle_based_pipeline_ignores_late_audio_from_replaced_stream(
    mock_guild: MagicMock,
):
    """A late chunk from a replaced response never reaches the next one."""
    playback_manager = AudioPlaybackManager(mock_guild)
    first = await playback_manager.start_new_audio_stream("turn", (24000, 1))
    second = await playback_manager.start_new_audio_stream("turn", (24000, 1))

    await playback_manager.add_audio_chunk(b"late-from-first", handle=first)
    await playback_manager.add_audio_chunk(b"second", handle=second)
    await playback_manager.end_audio_stream(handle=first)
    await playback_manager.end_audio_stream(handle=second)

    queue = playback_manager._stream_queues["turn"]
    assert queue.get_nowait() == b"second"
    assert queue.get_nowait() is None
    assert queue.empty()
