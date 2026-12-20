"""
AI Service Coordinator module.

This module defines the AIServiceCoordinator class, which is responsible for
managing the lifecycle and interactions with the AI service providers.
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import Awaitable, Callable, Mapping

from discord.ext import commands

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
    LiveProviderBase,
    ShouldAbort,
    TurnSendResult,
    is_live_provider,
)
from src.ai_services.registry import (
    ProviderSpec,
    usable_provider_names,
    default_preferences,
)
from src.ai_services.harness import PiLaunch
from src.core.preferences import SessionPreferences
from src.audio.contracts import OutputPort
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.exceptions import AIAuthenticationError, AIModelError, ConfigurationError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
_SAFE_CONFIG_ERRORS = (ConfigurationError, AIAuthenticationError, AIModelError)


class AIServiceCoordinator:
    """Manages the lifecycle and interactions with AI service providers."""

    def __init__(
        self,
        bot_state: BotState,
        audio_playback_manager: OutputPort,
        provider_specs: Mapping[str, ProviderSpec],
        guild_id: int,
    ):
        self.bot_state = bot_state
        self.audio_playback_manager = audio_playback_manager
        self.provider_specs = provider_specs
        self.guild_id = guild_id
        self.preferences = SessionPreferences(bot_state.active_ai_provider_name)
        self.active_pi_launch: PiLaunch | None = None
        self.on_turn_error: Callable[[str], None] | None = None
        self.active_ai_service_manager: (
            IRealtimeAIServiceManager | LiveProviderBase | None
        ) = None

    def _guard_callbacks(
        self,
        manager: IRealtimeAIServiceManager,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
    ) -> tuple[Callable[[], Awaitable[None]], Callable[[], Awaitable[None]]]:
        """Bind lifecycle callbacks to `manager` so stale/replaced providers cannot fire them."""

        async def guarded_on_connect() -> None:
            if self.active_ai_service_manager is manager:
                await on_connect(manager)

        async def guarded_on_disconnect() -> None:
            if self.active_ai_service_manager is manager:
                await on_disconnect(manager)

        def forward(code: str) -> None:
            if (
                self.active_ai_service_manager is manager
                and self.on_turn_error is not None
            ):
                self.on_turn_error(code)

        manager.set_turn_error_listener(forward)
        return guarded_on_connect, guarded_on_disconnect

    async def dispose_manager(
        self,
        manager: IRealtimeAIServiceManager | LiveProviderBase | None,
        provider_label: str = "provider",
    ) -> None:
        """Suppresses callbacks, stops playback/generation, and disconnects even if retrying."""
        if manager is None:
            return

        manager.suppress_callbacks()
        if not isinstance(manager, LiveProviderBase):
            try:
                await manager.disconnect()
                logger.info(
                    "Disconnected from %s for guild %s.", provider_label, self.guild_id
                )
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Error disconnecting '%s' for guild %s",
                    provider_label,
                    self.guild_id,
                    exc=exc,
                    level=logging.ERROR,
                )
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

    @property
    def is_live_mode(self) -> bool:
        return is_live_provider(self.active_ai_service_manager)

    def is_connected(self) -> bool:
        """Checks if the active AI service manager is connected (or configured if Live)."""
        manager = self.active_ai_service_manager
        if manager is None:
            return False
        if isinstance(manager, LiveProviderBase):
            return True
        return manager.is_connected()

    def get_processing_audio_format(self) -> tuple[int, int] | None:
        """Gets the audio format required by the current AI service for processing."""
        if self.active_ai_service_manager:
            return self.active_ai_service_manager.processing_audio_format
        return None

    def is_healthy(self) -> bool:
        manager = self.active_ai_service_manager
        if manager is None:
            return False
        if isinstance(manager, LiveProviderBase):
            # Live providers are intentionally disconnected between windows ($0 idle).
            return True
        return manager.is_connected() or manager.is_replacing_socket() is True

    def cancel_for_manager(
        self,
        manager: IRealtimeAIServiceManager | LiveProviderBase | None,
        owner_key: object = None,
    ) -> asyncio.Task[bool] | None:
        """Synchronously suppress local output and return the remote control task."""
        if manager is None or isinstance(manager, LiveProviderBase):
            return None
        return manager.suppress_owner(owner_key)

    async def send_audio_turn(
        self,
        pcm_data: bytes,
        expected_format: tuple[int, int] | None = None,
        *,
        should_abort: ShouldAbort = None,
        manager: IRealtimeAIServiceManager | None = None,
        owner_key: object = None,
    ) -> TurnSendResult:
        """Sends a full audio turn to the active AI service on a single socket/session.

        When `manager` is given, the turn is only sent if that manager is still
        the active one, so a turn frozen before a provider switch never leaks
        into the new provider.
        """
        active = self.active_ai_service_manager
        if manager is not None and manager is not active:
            logger.info(
                "Dropping audio turn for guild %s: provider changed.", self.guild_id
            )
            return TurnSendResult.ABORTED
        if not active or isinstance(active, LiveProviderBase):
            logger.error(
                "Cannot send audio for guild %s: Not connected.", self.guild_id
            )
            return TurnSendResult.FAILED
        if not active.is_connected():
            if should_abort is not None and should_abort():
                return TurnSendResult.ABORTED
            reconnected = await active.wait_for_quarantine_reconnect()
            if should_abort is not None and should_abort():
                return TurnSendResult.ABORTED
            if self.active_ai_service_manager is not active:
                return TurnSendResult.ABORTED
            if not reconnected or not active.is_connected():
                logger.error(
                    "Cannot send audio for guild %s: Not connected.", self.guild_id
                )
                return TurnSendResult.FAILED

        if (
            expected_format is not None
            and active.processing_audio_format != expected_format
        ):
            logger.warning(
                "Aborting audio turn for guild %s: provider audio format changed from %s to %s.",
                self.guild_id,
                expected_format,
                active.processing_audio_format,
            )
            return TurnSendResult.FAILED

        kwargs = {}
        if should_abort is not None:
            kwargs["should_abort"] = should_abort
        if owner_key is not None:
            kwargs["owner_key"] = owner_key
        try:
            result = await active.send_audio_turn(pcm_data, **kwargs)
        except Exception:
            if active is not self.active_ai_service_manager:
                return TurnSendResult.ABORTED
            raise
        if not isinstance(result, TurnSendResult):
            result = TurnSendResult.SENT if result else TurnSendResult.FAILED
        if (
            active is not self.active_ai_service_manager
            and result is not TurnSendResult.SENT
        ):
            return TurnSendResult.ABORTED

        if result is TurnSendResult.ABORTED:
            logger.info("Audio turn for guild %s was aborted.", self.guild_id)
        elif result is TurnSendResult.FAILED:
            logger.error(
                "Failed to send audio turn to AI service for guild %s.", self.guild_id
            )
        else:
            logger.info(
                "Successfully sent audio and requested response from AI service for guild %s.",
                self.guild_id,
            )
        return result

    async def shutdown(self) -> None:
        """Shuts down the current AI provider, even if it is mid-reconnect/retrying."""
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

    async def ensure_connected(
        self,
        ctx: commands.Context,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
    ) -> bool:
        """Ensures the AI service is initialized and connected, creating it if necessary."""
        if not self.is_connected():
            if not self.active_ai_service_manager:
                default_provider = Config.AI_SERVICE_PROVIDER
                if not await self._create_and_set_manager(default_provider, ctx):
                    return False

            manager = self.active_ai_service_manager
            assert manager is not None
            provider_name = self.bot_state.active_ai_provider_name
            if isinstance(manager, LiveProviderBase):
                try:
                    manager.validate_ready()
                    return True
                except Exception as exc:
                    await self._report_failure(
                        ctx,
                        "configuration",
                        provider_name=provider_name,
                        exc=exc,
                        initial=True,
                    )
                    await self.dispose_manager(
                        manager, provider_label=self.bot_state.active_ai_provider_name
                    )
                    self.active_ai_service_manager = None
                    return False
            guarded_connect, guarded_disconnect = self._guard_callbacks(
                manager, on_connect, on_disconnect
            )
            failure = None
            try:
                if await manager.connect(
                    on_connect=guarded_connect, on_disconnect=guarded_disconnect
                ):
                    return True
            except Exception as exc:
                failure = exc
            await self._report_failure(
                ctx,
                "connection",
                provider_name=provider_name,
                exc=failure,
                initial=True,
            )
            await self.dispose_manager(manager, provider_label=provider_name)
            self.active_ai_service_manager = None
            return False
        return True

    async def promote_candidate_provider(
        self,
        provider_name: str,
        candidate: IRealtimeAIServiceManager | LiveProviderBase,
        preferences: SessionPreferences | None = None,
        launch: PiLaunch | None = None,
    ) -> IRealtimeAIServiceManager | LiveProviderBase | None:
        """Publish a ready candidate without doing network I/O under the session lock."""
        old = self.active_ai_service_manager
        if old:
            old.suppress_callbacks()
        self.active_ai_service_manager = candidate
        self.preferences = preferences or SessionPreferences(provider_name)
        self.active_pi_launch = launch
        await self.bot_state.set_active_ai_provider_name(provider_name)
        return old

    def _config_error_text(
        self,
        provider_name: str,
        exc: ConfigurationError | AIAuthenticationError | AIModelError,
        initial: bool,
    ) -> str:
        spec = self.provider_specs.get(provider_name)
        if spec is not None and (
            isinstance(exc, AIAuthenticationError)
            or (isinstance(exc, ConfigurationError) and not spec.is_usable())
        ):
            problem = f"Check `{spec.key_env}` in `.env` for `{provider_name}`."
        elif spec is not None and isinstance(exc, AIModelError):
            problem = f"Check `{spec.model_env}` in `.env` for `{provider_name}`."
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
        category: str,
        *,
        provider_name: str,
        exc: Exception | None = None,
        initial: bool = False,
    ) -> None:
        reference = secrets.token_hex(4)
        if isinstance(exc, _SAFE_CONFIG_ERRORS):
            logger.error(
                "AI %s failed guild=%s provider=%s ref=%s: %s",
                category,
                self.guild_id,
                provider_name,
                reference,
                type(exc).__name__,
            )
            problem = self._config_error_text(provider_name, exc, initial)
            await ctx.send(f"{problem} (ref `{reference}`)")
            return
        # Provider exceptions may contain credentials or user content.
        logger.error(
            "AI %s failed guild=%s provider=%s ref=%s error_type=%s",
            category,
            self.guild_id,
            provider_name,
            reference,
            type(exc).__name__ if exc is not None else "none",
        )
        if category == "connection":
            problem = (
                f"Couldn't connect to `{provider_name}`. Check the network and API key."
            )
        else:
            problem = f"AI {category} failed for `{provider_name}`."
        await ctx.send(f"{problem} Reference {reference}.")

    async def _create_and_set_manager(
        self, provider_name: str, ctx: commands.Context
    ) -> bool:
        """Creates and sets the AI service manager instance."""
        try:
            spec = self.provider_specs[provider_name]
            preferences = default_preferences(spec)
            spec.validate(preferences)
            launch = await self.preflight(preferences)
            manager_instance = spec.create(self.audio_playback_manager, preferences)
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
                ctx, "configuration", provider_name=provider_name, exc=exc, initial=True
            )
            self.active_ai_service_manager = None
            return False

    @staticmethod
    async def preflight(preferences: SessionPreferences) -> PiLaunch | None:
        if preferences.delegation_mode == "local":
            Config.validate_local_tasks()
            try:
                return await asyncio.to_thread(PiLaunch.from_config)
            except Exception:
                raise ConfigurationError(
                    "Local tasks unavailable. Check Pi configuration on the host."
                ) from None
        return None

    async def prepare_candidate_provider(
        self,
        provider_name: str,
        ctx: commands.Context,
        is_voice_connected: bool,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        preferences: SessionPreferences | None = None,
    ) -> IRealtimeAIServiceManager | LiveProviderBase | None:
        """Open a candidate without disturbing the active provider."""
        preferences = preferences or SessionPreferences(provider_name)
        if not is_voice_connected:
            await ctx.send("Connect to voice before switching providers.")
            return None
        if (
            self.bot_state.active_ai_provider_name == provider_name
            and preferences.delegation_mode == self.preferences.delegation_mode
            and self.is_connected()
            and self.bot_state.current_state != BotStateEnum.CONNECTION_ERROR
        ):
            await ctx.send(f"AI provider is already set to '{provider_name.upper()}'.")
            return None

        try:
            spec = self.provider_specs[provider_name]
            spec.validate(preferences)
            candidate = spec.create(self.audio_playback_manager, preferences)
        except Exception as exc:
            await self._report_failure(
                ctx, "configuration", provider_name=provider_name, exc=exc
            )
            return None

        if is_live_provider(candidate):
            try:
                candidate.validate_ready()
                return candidate
            except Exception as exc:
                await self.dispose_manager(candidate, provider_name)
                await self._report_failure(
                    ctx, "configuration", provider_name=provider_name, exc=exc
                )
                return None

        guarded_connect, guarded_disconnect = self._guard_callbacks(
            candidate, on_connect, on_disconnect
        )
        failure = None
        try:
            if await candidate.connect(
                on_connect=guarded_connect, on_disconnect=guarded_disconnect
            ):
                return candidate
        except asyncio.CancelledError:
            await self.dispose_manager(candidate, provider_name)
            raise
        except Exception as exc:
            failure = exc
        await self.dispose_manager(candidate, provider_name)
        await self._report_failure(
            ctx, "connection", provider_name=provider_name, exc=failure
        )
        return None
