"""
Voice Connection module for managing Discord voice channel connections.

This module provides the VoiceConnectionManager class which handles:
- Connecting to voice channels
- Disconnecting from voice channels
- Managing voice client instances
- Setting up audio recording and playback
"""

import asyncio
import logging
import os
from collections.abc import Callable

import discord
from discord.ext import voice_recv

from src.audio.dave_adapter import (
    install_dave_receive_adapter,
    retire_voice_client,
)
from src.audio.contracts import OutputPort
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


_OPUS_FALLBACK_PATHS: tuple[str, ...] = (
    "/opt/homebrew/opt/opus/lib/libopus.dylib",
    "/opt/homebrew/lib/libopus.dylib",
    "/usr/local/opt/opus/lib/libopus.dylib",
    "/usr/local/lib/libopus.dylib",
    "/opt/local/lib/libopus.dylib",
)


def _try_load_opus_fallback() -> None:
    if discord.opus.is_loaded():
        return
    for candidate in _OPUS_FALLBACK_PATHS:
        if os.path.exists(candidate):
            try:
                discord.opus.load_opus(candidate)
                if discord.opus.is_loaded():
                    logger.info("Loaded libopus from fallback path: %s", candidate)
                    return
            except OSError:
                continue


def verify_opus_available() -> None:
    """Exercise both codec paths before accepting a Discord connection."""
    try:
        try:
            discord.opus.Encoder()
            discord.opus.Decoder()
            return
        except discord.opus.OpusNotLoaded:
            _try_load_opus_fallback()
        discord.opus.Encoder()
        discord.opus.Decoder()
    except Exception as exc:
        raise RuntimeError(
            "Install libopus and make it visible to discord.py."
        ) from exc


class VoiceConnectionManager:
    """Own the exact Discord client and reader installed by this session."""

    def __init__(
        self,
        guild: discord.Guild,
        audio_playback_manager: OutputPort,
    ) -> None:
        """
        Initialize the VoiceConnectionManager with required dependencies.

        Args:
            guild: The discord.Guild instance this manager is responsible for.
            audio_playback_manager: Handles audio playback for this guild.
        """
        self.guild = guild
        self.audio_playback_manager = audio_playback_manager

        self._owned_client: voice_recv.VoiceRecvClient | None = None
        self._listening_sink: voice_recv.AudioSink | None = None

    def _get_voice_client(self) -> voice_recv.VoiceRecvClient | None:
        vc = self.guild.voice_client
        return self._owned_client if vc is self._owned_client else None

    async def connect_to_channel(self, voice_channel: discord.VoiceChannel) -> bool:
        """
        Connect to a voice channel or move to it if already connected elsewhere.

        Args:
            voice_channel: The voice channel to connect to.

        Returns:
            bool: True if connection was successful, False otherwise.
        """
        voice_client = self.guild.voice_client
        if voice_client is not None and not isinstance(
            voice_client, voice_recv.VoiceRecvClient
        ):
            return False
        self._owned_client = voice_client
        try:
            if voice_client and voice_client.is_connected():
                if voice_client.channel != voice_channel:
                    await voice_client.move_to(voice_channel)
                    logger.info("Moved to voice channel: %s", voice_channel.name)
            else:
                # Install version-guarded in-repo DAVE inbound receive adapter before voice connect.
                install_dave_receive_adapter()
                # Let discord.py handle the state. It will set guild.voice_client.
                try:
                    self._owned_client = await voice_channel.connect(
                        cls=voice_recv.VoiceRecvClient
                    )
                except BaseException:
                    # discord.py can register a half-open client before connect raises.
                    partial = self.guild.voice_client
                    if isinstance(partial, voice_recv.VoiceRecvClient):
                        self._owned_client = partial
                    raise
                logger.info("Connected to voice channel: %s", voice_channel.name)

            # After connecting/moving, get the authoritative client again to start playback.
            current_vc = self._get_voice_client()
            if current_vc and current_vc.is_connected():
                self.audio_playback_manager.start()
                return True

            logger.warning(
                "Failed to get a valid voice client after connection attempt."
            )
            return False
        except Exception as e:
            log_unexpected(
                logger, "Error connecting to voice channel", exc=e, level=logging.ERROR
            )
            return False

    async def disconnect(self) -> bool:
        """Release even a half-connected client still registered with Discord."""
        self._listening_sink = None
        client = self._owned_client
        self._owned_client = None
        if client is None:
            return True
        try:
            if getattr(client, "is_listening", lambda: False)():
                client.stop_listening()
        except Exception as exc:
            log_unexpected(
                logger, "Error stopping voice receive", exc=exc, level=logging.ERROR
            )
        try:
            await self.audio_playback_manager.stop()
        except Exception as exc:
            log_unexpected(
                logger, "Error stopping voice playback", exc=exc, level=logging.ERROR
            )
        try:
            registered = self.guild.voice_client  # Read after the awaits above.
            if registered is client and client.is_connected():
                await client.disconnect(force=True)
                return True
            # Reconnecting, kicked (already cleaned up) or orphaned by a new gateway
            # session. discord.py's own disconnect would wait 30 s for an event that
            # never comes, and its retry loop would then join the channel again.
            await retire_voice_client(
                client, leave_channel=registered is None or registered is client
            )
            if self.guild.voice_client is client:
                client.cleanup()  # Unregisters by guild, so only while it is ours.
            return True
        except Exception as exc:
            log_unexpected(
                logger,
                "Error disconnecting from voice channel",
                exc=exc,
                level=logging.ERROR,
            )
            return False

    def stop_listening(self) -> None:
        """Stops the active voice reader without triggering the failure callback."""
        client = self._get_voice_client()
        self._listening_sink = None
        if client is not None and getattr(client, "is_listening", lambda: False)():
            try:
                client.stop_listening()
            except Exception as exc:
                log_unexpected(
                    logger, "Error stopping voice reader", exc=exc, level=logging.ERROR
                )

    def start_listening(
        self, sink: voice_recv.AudioSink, on_failure: Callable[[], None]
    ) -> bool:
        client = self._get_voice_client()
        if not client or not client.is_connected():
            return False
        loop = asyncio.get_running_loop()

        def reader_stopped() -> None:
            if self._listening_sink is sink and self._owned_client is client:
                self._listening_sink = None
                on_failure()

        def after(error: Exception | None) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(reader_stopped)

        self._listening_sink = sink
        try:
            client.listen(sink, after=after)
            return True
        except Exception as exc:
            self._listening_sink = None
            log_unexpected(
                logger, "Error starting voice reader", exc=exc, level=logging.ERROR
            )
            return False

    def stop_playback(self) -> None:
        """Stops any ongoing or paused audio playback without affecting audio reception."""
        voice_client = self._get_voice_client()
        if voice_client and (
            voice_client.is_playing()
            or getattr(voice_client, "is_paused", lambda: False)()
        ):
            voice_client.stop_playing()
            logger.info("Stopped audio playback.")

    def is_playing(self) -> bool:
        """True while the owned Discord voice client is actively playing audio."""
        voice_client = self._get_voice_client()
        return bool(
            voice_client is not None
            and voice_client.is_connected()
            and voice_client.is_playing()
        )

    def is_registered(self) -> bool:
        """False once Discord dropped our client for good, e.g. after a kick."""
        return self._get_voice_client() is not None

    def is_connected(self) -> bool:
        """
        Check if the bot is connected to a voice channel.

        Returns:
            bool: True if connected, False otherwise.
        """
        voice_client = self._get_voice_client()
        return voice_client is not None and voice_client.is_connected()

    def current_channel(self) -> discord.abc.Connectable | None:
        """Returns the voice channel the bot is connected to, if any."""
        voice_client = self._get_voice_client()
        if voice_client is None or not voice_client.is_connected():
            return None
        return voice_client.channel
