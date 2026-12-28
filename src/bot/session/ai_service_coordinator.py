"""Create, validate, replace and dispose the session's AI provider."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Mapping

from discord.ext import commands

from src.ai_services.interface import LiveProvider
from src.ai_services.registry import (
    ProviderSpec,
    usable_provider_names,
    default_preferences,
)
from src.ai_services.harness import PiLaunch
from src.core.preferences import SessionPreferences
from src.bot.session.notices import receipt
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


PI_PAUSED = "Pi paused on this model · resumes on supported models."
PI_UNAVAILABLE = "Pi unavailable. Check access and Pi setup on the host."


def model_line(spec: ProviderSpec, preferences: SessionPreferences) -> str:
    enabled = "on" if preferences.delegation_mode == "local" else "off"
    text = f"{spec.label} · Pi {enabled}."
    return text if preferences.local_supported else f"{text} {PI_PAUSED}"


class AIServiceCoordinator:
    """Manages the lifecycle and interactions with AI service providers."""

    def __init__(
        self,
        bot_state: BotState,
        provider_specs: Mapping[str, ProviderSpec],
        guild_id: int,
    ):
        self.bot_state = bot_state
        self.provider_specs = provider_specs
        self.guild_id = guild_id
        self.preferences = SessionPreferences(bot_state.active_ai_provider_name)
        self.active_pi_launch: PiLaunch | None = None
        self.active_ai_service_manager: LiveProvider | None = None

    async def dispose_manager(
        self,
        manager: LiveProvider | None,
        provider_label: str = "provider",
    ) -> None:
        """Silence callbacks, end open windows and release client resources."""
        if manager is None:
            return

        manager.suppress_callbacks()
        try:
            await manager.aclose()
        except Exception as exc:
            log_unexpected(
                logger,
                "Error closing '%s' client for guild %s",
                provider_label,
                self.guild_id,
                exc=exc,
                level=logging.ERROR,
            )

    @property
    def active_spec(self) -> ProviderSpec | None:
        """The spec of the provider named in `BotState`, if it is registered."""
        return self.provider_specs.get(self.bot_state.active_ai_provider_name)

    async def shutdown(self) -> None:
        """Shuts down the current AI provider, including its open windows."""
        manager = self.active_ai_service_manager
        self.active_ai_service_manager = None
        self.active_pi_launch = None
        if manager is not None:
            provider_name = self.bot_state.active_ai_provider_name
            logger.info(
                "Shutting down AI provider '%s' for guild %s",
                provider_name,
                self.guild_id,
            )
            await self.dispose_manager(manager, provider_label=provider_name)

    async def ensure_ready(self, ctx: commands.Context) -> bool:
        """Create the default provider if there is none. Nothing connects yet."""
        if self.active_ai_service_manager is not None:
            return True
        name = Config.AI_SERVICE_PROVIDER
        if not await self._create_and_set_manager(name, ctx):
            return False
        manager = self.active_ai_service_manager
        assert manager is not None
        try:
            manager.validate_ready()
            return True
        except Exception as exc:
            await self._report_failure(ctx, provider_name=name, exc=exc, initial=True)
            await self.dispose_manager(manager, provider_label=name)
            self.active_ai_service_manager = None
            return False

    async def promote_candidate_provider(
        self,
        provider_name: str,
        candidate: LiveProvider,
        preferences: SessionPreferences | None = None,
        launch: PiLaunch | None = None,
    ) -> LiveProvider | None:
        """Publish a ready candidate without doing network I/O under the session lock."""
        old = self.active_ai_service_manager
        self.active_ai_service_manager = candidate
        self.preferences = preferences or SessionPreferences(provider_name)
        self.active_pi_launch = launch
        await self.bot_state.set_active_ai_provider_name(provider_name)
        return old

    def _config_error_text(
        self,
        provider_name: str,
        exc: ConfigurationError,
        initial: bool,
    ) -> str:
        spec = self.provider_specs.get(provider_name)
        if spec is not None and not spec.is_usable():
            problem = f"Check `{spec.key_env}` in `.env` for `{provider_name}`."
        else:
            problem = exc.message

        alternative = next(
            (
                p
                for p in usable_provider_names(self.provider_specs)
                if p != provider_name
            ),
            None,
        )
        if alternative:
            if initial:
                problem += f" Or set `AI_SERVICE_PROVIDER={alternative}` in `.env` and restart."
            else:
                problem += f" Or use `{Config.COMMAND_PREFIX}set {alternative}`."
        return problem

    async def _report_failure(
        self,
        ctx: commands.Context,
        *,
        provider_name: str,
        exc: Exception,
        initial: bool = False,
    ) -> None:
        reference = secrets.token_hex(4)
        if isinstance(exc, ConfigurationError):
            logger.error(
                "AI configuration failed guild=%s provider=%s ref=%s: %s",
                self.guild_id,
                provider_name,
                reference,
                type(exc).__name__,
            )
            problem = self._config_error_text(provider_name, exc, initial)
            await receipt(ctx, f"{problem} (ref `{reference}`)")
            return
        # Provider exceptions may contain credentials or user content.
        logger.error(
            "AI configuration failed guild=%s provider=%s ref=%s error_type=%s",
            self.guild_id,
            provider_name,
            reference,
            type(exc).__name__,
        )
        problem = f"AI configuration failed for `{provider_name}`."
        await receipt(ctx, f"{problem} Reference {reference}.")

    async def _create_and_set_manager(
        self, provider_name: str, ctx: commands.Context
    ) -> bool:
        """Creates and sets the AI service manager instance."""
        try:
            spec = self.provider_specs[provider_name]
            preferences = default_preferences(spec)
            spec.validate(preferences)
            launch = await self.preflight(preferences)
            manager_instance = spec.create(preferences)
            self.preferences = preferences
            self.active_pi_launch = launch
            self.active_ai_service_manager = manager_instance
            await self.bot_state.set_active_ai_provider_name(provider_name)
            logger.info(
                "Successfully created AI manager for '%s' in guild %s.",
                provider_name,
                self.guild_id,
            )
            return True
        except Exception as exc:
            await self._report_failure(
                ctx, provider_name=provider_name, exc=exc, initial=True
            )
            self.active_ai_service_manager = None
            return False

    @staticmethod
    async def preflight(preferences: SessionPreferences) -> PiLaunch | None:
        if preferences.delegation_mode == "local":
            Config.validate_local_tasks()
            try:
                return await asyncio.to_thread(PiLaunch.from_config)
            except ConfigurationError as error:
                # Fixed text that names the setting. Discord gets only the advice.
                logger.warning("Local tasks unavailable: %s", error.message)
            except Exception as exc:
                log_unexpected(logger, "Local tasks unavailable", exc=exc)
            raise ConfigurationError(PI_UNAVAILABLE)
        return None

    async def prepare_candidate_provider(
        self,
        provider_name: str,
        ctx: commands.Context,
        is_voice_connected: bool,
        preferences: SessionPreferences | None = None,
    ) -> LiveProvider | None:
        """Build a candidate without disturbing the active provider."""
        preferences = preferences or SessionPreferences(provider_name)
        if not is_voice_connected:
            await receipt(ctx, "Connect to voice before switching providers.")
            return None
        if (
            self.bot_state.active_ai_provider_name == provider_name
            and preferences.requested_mode == self.preferences.requested_mode
            and self.active_ai_service_manager is not None
            and self.bot_state.current_state != BotStateEnum.CONNECTION_ERROR
        ):
            await receipt(
                ctx,
                "Already using "
                + model_line(self.provider_specs[provider_name], preferences),
            )
            return None

        candidate: LiveProvider | None = None
        try:
            spec = self.provider_specs[provider_name]
            spec.validate(preferences)
            candidate = spec.create(preferences)
            candidate.validate_ready()
            return candidate
        except Exception as exc:
            await self.dispose_manager(candidate, provider_name)
            await self._report_failure(ctx, provider_name=provider_name, exc=exc)
            return None
