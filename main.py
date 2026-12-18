"""
Main entry point for the Discord bot application.

This module initializes all the necessary components for the bot to function:
- Real-time AI service communication via a factory pattern
- Discord bot setup with appropriate intents and command prefix

The bot is configured to use the VoiceCog, which manages all voice-related commands
and events by delegating to per-guild session managers.
"""

import asyncio
import signal

import discord
from discord.ext import commands

from src.ai_services.providers.gemini.config import GEMINI_SERVICE_CONFIG
from src.ai_services.providers.gemini.manager import GeminiRealtimeManager
from src.ai_services.providers.gemini_live import (
    GeminiLiveProvider,
    get_gemini_live_service_config,
)
from src.ai_services.providers.openai.config import OPENAI_SERVICE_CONFIG
from src.ai_services.providers.openai.manager import OpenAIRealtimeManager
from src.ai_services.providers.openai_live import (
    OpenAILiveProvider,
    get_openai_live_service_config,
)
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.voice_connection_manager import verify_opus_available
from src.audio.dave_adapter import verify_dave_receive_environment
from src.config.config import Config
from src.utils.logger import configure_logging, get_logger

logger = get_logger(__name__)

# --- Set up AI Service Communication Layer ---
# Instead of instances, we create a factory registry.
ai_service_factories: dict[str, tuple] = {
    "openai": (OpenAIRealtimeManager, OPENAI_SERVICE_CONFIG),
    "openai-live": (OpenAILiveProvider, get_openai_live_service_config()),
    "gemini": (GeminiRealtimeManager, GEMINI_SERVICE_CONFIG),
    "gemini-live": (GeminiLiveProvider, get_gemini_live_service_config()),
}


# --- Configure Discord Bot ---
intents = discord.Intents.default()
intents.message_content = True
bot: commands.Bot = commands.Bot(
    command_prefix=Config.COMMAND_PREFIX,
    intents=intents,
    allowed_mentions=discord.AllowedMentions.none(),
)


async def main() -> None:
    """
    Main asynchronous function that starts the Discord bot.

    This function:
    1. Adds the VoiceCog to the bot, which handles voice commands and events
    2. Starts the bot with the Discord token from the configuration

    The function uses an async context manager to ensure proper cleanup when the bot stops.
    """
    configure_logging()
    logger.info("AI service factories registered for: %s", list(ai_service_factories))
    try:
        verify_dave_receive_environment()
        verify_opus_available()
    except Exception as exc:
        # Text commands still work; voice connects will fail until fixed.
        logger.error(
            "Voice preflight failed (%s): install libopus and the pinned "
            "discord.py / discord-ext-voice-recv / davey packages.",
            exc,
        )

    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    handlers = []
    stopping = False

    def stop() -> None:
        nonlocal stopping
        if not stopping and main_task is not None:
            stopping = True
            main_task.cancel()

    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            handlers.append(sig)
        async with bot:
            await bot.add_cog(VoiceCog(bot=bot, ai_service_factories=ai_service_factories))
            await bot.start(Config.DISCORD_TOKEN)
    except asyncio.CancelledError:
        if not stopping:
            raise
        # Our own signal-driven cancel: teardown already ran in `async with bot`.
        if main_task is not None:
            main_task.uncancel()
    finally:
        for sig in handlers:
            loop.remove_signal_handler(sig)


if __name__ == "__main__":
    asyncio.run(main())
