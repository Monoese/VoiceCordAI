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
from src.utils.model_catalog import check_configured_models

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


@bot.event
async def on_command_error(ctx: commands.Context, error: commands.CommandError) -> None:
    if isinstance(error, commands.CommandNotFound):
        logger.debug("Ignoring unknown command: %s", getattr(ctx, "invoked_with", "?"))
        return
    cmd, cog = ctx.command, ctx.cog
    if (cmd and cmd.has_error_handler()) or (cog and cog.has_error_handler()):
        return
    logger.error("Unhandled command error in %s", cmd, exc_info=error)


async def main() -> None:
    """
    Main asynchronous function that starts the Discord bot.

    This function:
    1. Adds the VoiceCog to the bot, which handles voice commands and events
    2. Starts the bot with the Discord token from the configuration

    The function uses an async context manager to ensure proper cleanup when the bot stops.
    """
    configure_logging()
    for warning in Config.startup_warnings():
        logger.warning(warning)
    logger.info("AI service factories registered for: %s", list(ai_service_factories))
    voice_preflight_error = None
    try:
        verify_dave_receive_environment()
    except Exception as exc:
        voice_preflight_error = "DAVE"
        logger.error("DAVE preflight failed (%s): %s", type(exc).__name__, exc)
    try:
        verify_opus_available()
    except Exception as exc:
        voice_preflight_error = voice_preflight_error or "libopus"
        logger.error("libopus preflight failed (%s): %s", type(exc).__name__, exc)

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
            await bot.add_cog(
                VoiceCog(
                    bot=bot,
                    ai_service_factories=ai_service_factories,
                    voice_preflight_error=voice_preflight_error,
                )
            )
            catalog_task = None
            if Config.CHECK_LATEST_MODELS:
                catalog_task = asyncio.create_task(check_configured_models())
            try:
                await bot.start(Config.DISCORD_TOKEN)
            finally:
                if catalog_task is not None:
                    catalog_task.cancel()
                    await asyncio.gather(catalog_task, return_exceptions=True)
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
