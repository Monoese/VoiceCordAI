"""
Main entry point for the Discord bot application.

This module initializes all the necessary components for the bot to function:
- Real-time AI service communication via the ProviderSpec registry
- Discord bot setup with appropriate intents and command prefix

The bot is configured to use the VoiceCog, which manages all voice-related commands
and events by delegating to per-guild session managers.
"""

import asyncio
import logging
import signal
import sys
from typing import Any

import discord
from discord.ext import commands

from src.exceptions import EXIT_CONFIG, ConfigurationError

try:
    from src.config.config import Config
except ConfigurationError as error:
    if __name__ != "__main__":
        raise
    print(f"Configuration error: {error.message}", file=sys.stderr)
    raise SystemExit(EXIT_CONFIG) from None

from src.ai_services import registry
from src.ai_services.registry import PROVIDERS
from src.bot.cogs.voice_cog import PUBLIC_COMMANDS, MenuContext, VoiceCog
from src.bot.session.notices import RECEIPT_S
from src.audio.opus import verify_opus_available
from src.audio.dave_adapter import verify_dave_receive_environment
from src.utils.logger import configure_logging, get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

# --- Set up AI Service Communication Layer ---
# Provider specs build fresh settings from Config each time a manager is created.
provider_specs = PROVIDERS


class VoiceBot(commands.Bot):
    async def setup_hook(self) -> None:
        cog = self.get_cog("VoiceCog")
        if isinstance(cog, VoiceCog) and Config.TASK_APPROVAL == "owner":
            if app := self.application:
                cog.task_owner_id = app.team.owner_id if app.team else app.owner.id
        # Once after login, before the gateway supplies guilds. One global
        # registration covers current and future servers without duplicates.
        try:
            await self.tree.sync()
        except Exception as exc:
            log_unexpected(
                logger,
                "Could not register menu commands; text commands still work",
                exc=exc,
            )

    async def get_context(self, origin, /, *, cls=commands.Context):
        if isinstance(origin, discord.Interaction) and cls is commands.Context:
            return await MenuContext.from_interaction(origin)
        return await super().get_context(origin, cls=cls)


# --- Configure Discord Bot ---
def bot_intents() -> discord.Intents:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = bool(Config.ALLOWED_ROLE_IDS)
    return intents


bot = VoiceBot(
    command_prefix=Config.COMMAND_PREFIX,
    help_command=None,
    intents=bot_intents(),
    allowed_mentions=discord.AllowedMentions.none(),
)


@bot.tree.error
async def on_menu_error(
    interaction: discord.Interaction, error: discord.app_commands.AppCommandError
) -> None:
    """A stale menu entry can fail before discord.py reaches the cog."""
    log_unexpected(logger, "Could not run menu command", exc=error)
    if not interaction.response.is_done():
        await interaction.response.send_message(
            f"The menu is out of date. Send `{Config.COMMAND_PREFIX}help` in chat.",
            ephemeral=isinstance(error, discord.app_commands.CheckFailure)
            or (interaction.data or {}).get("name") not in PUBLIC_COMMANDS,
            delete_after=RECEIPT_S,
        )


@bot.event
async def on_command_error(ctx: commands.Context, error: commands.CommandError) -> None:
    if isinstance(error, commands.CommandNotFound):
        logger.debug("Ignoring unknown command.")  # Its name is user content.
        return
    if isinstance(error, commands.CheckFailure):
        logger.debug("Ignoring command that failed its checks: %s", ctx.command)
        return
    cmd, cog = ctx.command, ctx.cog
    if (cmd and cmd.has_error_handler()) or (cog and cog.has_error_handler()):
        return
    cause = error.original if isinstance(error, commands.CommandInvokeError) else error
    log_unexpected(
        logger, "Unhandled command error in %s", cmd, exc=cause, level=logging.ERROR
    )


def log_loop_error(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
    """asyncio's own handler prints the exception text and the failed task's repr."""
    # In debug mode the message ends with the callback's arguments. Drop them.
    message = context.get("message", "Unhandled event loop error").partition("(")[0]
    exc = context.get("exception")
    if exc is None:
        logger.error("asyncio: %s", message)
    else:
        log_unexpected(logger, "asyncio: %s", message, exc=exc, level=logging.ERROR)


def _voice_preflight() -> str | None:
    """Name the first missing voice requirement. These messages are our own text."""
    failed = None
    for name, check in (
        ("DAVE", verify_dave_receive_environment),
        ("libopus", verify_opus_available),
    ):
        try:
            check()
        except Exception as exc:
            failed = failed or name
            logger.error("%s preflight failed (%s): %s", name, type(exc).__name__, exc)
    return failed


async def main() -> None:
    """
    Main asynchronous function that starts the Discord bot.

    This function:
    1. Adds the VoiceCog to the bot, which handles voice commands and events
    2. Starts the bot with the Discord token from the configuration

    The function uses an async context manager to ensure proper cleanup when the bot stops.
    """
    configure_logging()
    # Missing keys are only warnings: another provider may be usable.
    registry.validate_selected_provider(Config.AI_SERVICE_PROVIDER)
    for warning in registry.startup_warnings():
        logger.warning(warning)
    registry.load_usable_providers()
    logger.info("AI providers registered: %s", list(provider_specs))
    voice_preflight_error = _voice_preflight()

    loop = asyncio.get_running_loop()
    loop.set_exception_handler(log_loop_error)
    stop_requested = asyncio.Event()
    handlers = []
    try:
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop_requested.set)
            except (NotImplementedError, RuntimeError, ValueError):
                continue
            handlers.append(sig)
        async with bot:
            await bot.add_cog(
                VoiceCog(
                    bot=bot,
                    provider_specs=provider_specs,
                    voice_preflight_error=voice_preflight_error,
                )
            )
            assert Config.DISCORD_TOKEN is not None  # Checked by Config.validate().
            running = asyncio.create_task(bot.start(Config.DISCORD_TOKEN))
            stopping = asyncio.create_task(stop_requested.wait())
            tasks = (running, stopping)
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                if stop_requested.is_set():
                    # Close before cancelling `running`: it reads the gateway, where
                    # Discord confirms that we left voice. Without that confirmation
                    # discord.py waits 30 s for each voice connection.
                    logger.info("Stopping; leaving voice and closing sessions.")
                    await bot.close()
                else:
                    running.result()  # Raises a login or gateway failure.
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for sig in handlers:
            loop.remove_signal_handler(sig)


def run() -> None:
    """Exit without printing a foreign exception's text."""
    try:
        asyncio.run(main())
    except ConfigurationError as error:
        problem = error.message
    except discord.LoginFailure:
        problem = "Discord rejected DISCORD_TOKEN."
    except discord.PrivilegedIntentsRequired:
        required = "Message Content Intent"
        if Config.ALLOWED_ROLE_IDS:
            required += " and Server Members Intent"
        problem = f"Enable {required} for this bot in the Discord Developer Portal."
    except Exception as exc:
        log_unexpected(logger, "The bot stopped", exc=exc, level=logging.CRITICAL)
        sys.exit(1)
    else:
        return
    logger.critical("Configuration error: %s", problem)
    sys.exit(EXIT_CONFIG)


if __name__ == "__main__":
    run()
