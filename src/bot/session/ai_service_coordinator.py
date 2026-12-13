"""
AI Service Coordinator module.

This module defines the AIServiceCoordinator class, which is responsible for
managing the lifecycle and interactions with the AI service providers.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from discord.ext import commands

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
    ShouldAbort,
    TurnSendResult,
)
from src.audio.playback import AudioPlaybackManager
from src.bot.state import BotState
from src.config.config import Config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AIServiceCoordinator:
    """Manages the lifecycle and interactions with AI service providers."""

    active_ai_service_manager: IRealtimeAIServiceManager | None = None

    def __init__(
        self,
        bot_state: BotState,
        audio_playback_manager: AudioPlaybackManager,
        ai_service_factories: dict[str, tuple],
        guild_id: int,
    ):
        self.bot_state = bot_state
        self.audio_playback_manager = audio_playback_manager
        self.ai_service_factories = ai_service_factories
        self.guild_id = guild_id
        self.active_ai_service_manager: IRealtimeAIServiceManager | None = None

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

        return guarded_on_connect, guarded_on_disconnect

    async def _teardown_manager(
        self,
        manager: IRealtimeAIServiceManager | None,
        provider_label: str = "provider",
    ) -> None:
        """Suppresses callbacks, stops playback/generation, and disconnects even if retrying."""
        if manager is None:
            return

        manager.suppress_callbacks()
        try:
            await manager.cancel_ongoing_response()
        except Exception:
            logger.exception(
                f"Error cancelling ongoing response for '{provider_label}' in guild {self.guild_id}"
            )
        try:
            await manager.disconnect()
            logger.info(f"Disconnected from {provider_label} for guild {self.guild_id}.")
        except Exception:
            logger.exception(
                f"Error disconnecting '{provider_label}' for guild {self.guild_id}"
            )
        if isinstance(manager, IRealtimeAIServiceManager):
            try:
                await manager.aclose()
            except Exception:
                logger.exception(
                    f"Error closing '{provider_label}' client for guild {self.guild_id}"
                )

    def is_connected(self) -> bool:
        """Checks if the active AI service manager is connected."""
        return (
            self.active_ai_service_manager is not None
            and self.active_ai_service_manager.is_connected()
        )

    def get_processing_audio_format(self) -> tuple[int, int] | None:
        """Gets the audio format required by the current AI service for processing."""
        if self.active_ai_service_manager:
            return self.active_ai_service_manager.processing_audio_format
        return None

    async def cancel_ongoing_response(self) -> bool:
        """Cancels any ongoing response from the AI service."""
        manager = self.active_ai_service_manager
        if manager:
            return await manager.cancel_ongoing_response()
        return False

    async def send_audio_turn(
        self,
        pcm_data: bytes,
        expected_format: tuple[int, int] | None = None,
        *,
        should_abort: ShouldAbort = None,
        manager: IRealtimeAIServiceManager | None = None,
    ) -> TurnSendResult:
        """Sends a full audio turn to the active AI service on a single socket/session.

        When `manager` is given, the turn is only sent if that manager is still
        the active one, so a turn frozen before a provider switch never leaks
        into the new provider.
        """
        active = self.active_ai_service_manager
        if manager is not None and manager is not active:
            logger.info(
                f"Dropping audio turn for guild {self.guild_id}: provider changed."
            )
            return TurnSendResult.ABORTED
        if not active:
            logger.error(f"Cannot send audio for guild {self.guild_id}: Not connected.")
            return TurnSendResult.FAILED
        if not active.is_connected():
            if should_abort is not None and should_abort():
                return TurnSendResult.ABORTED
            wait_fn = getattr(active, "wait_for_quarantine_reconnect", None)
            reconnected = bool(await wait_fn()) if callable(wait_fn) else False
            if should_abort is not None and should_abort():
                return TurnSendResult.ABORTED
            if self.active_ai_service_manager is not active:
                return TurnSendResult.ABORTED
            if not reconnected or not active.is_connected():
                logger.error(
                    f"Cannot send audio for guild {self.guild_id}: Not connected."
                )
                return TurnSendResult.FAILED

        if (
            expected_format is not None
            and active.processing_audio_format != expected_format
        ):
            logger.warning(
                f"Aborting audio turn for guild {self.guild_id}: provider audio format "
                f"changed from {expected_format} to {active.processing_audio_format}."
            )
            return TurnSendResult.FAILED

        if should_abort is None:
            result = await active.send_audio_turn(pcm_data)
        else:
            result = await active.send_audio_turn(pcm_data, should_abort=should_abort)
        if not isinstance(result, TurnSendResult):
            result = TurnSendResult.SENT if result else TurnSendResult.FAILED

        if result is TurnSendResult.ABORTED:
            logger.info(f"Audio turn for guild {self.guild_id} was aborted.")
        elif result is TurnSendResult.FAILED:
            logger.error(
                f"Failed to send audio turn to AI service for guild {self.guild_id}."
            )
        else:
            logger.info(
                f"Successfully sent audio and requested response from AI service for guild {self.guild_id}."
            )
        return result

    async def shutdown(self) -> None:
        """Shuts down the current AI provider, even if it is mid-reconnect/retrying."""
        manager = self.active_ai_service_manager
        self.active_ai_service_manager = None
        if manager is not None:
            provider_name = self.bot_state.active_ai_provider_name
            logger.info(
                f"Shutting down AI provider '{provider_name}' for guild {self.guild_id}"
            )
            await self._teardown_manager(manager, provider_label=provider_name)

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
            guarded_connect, guarded_disconnect = self._guard_callbacks(
                manager, on_connect, on_disconnect
            )
            if not await manager.connect(
                on_connect=guarded_connect, on_disconnect=guarded_disconnect
            ):
                await ctx.send(
                    "Failed to connect to the AI service. Please try again later."
                )
                await self._teardown_manager(
                    manager, provider_label=self.bot_state.active_ai_provider_name
                )
                self.active_ai_service_manager = None
                return False
        return True

    async def switch_provider(
        self,
        provider_name: str,
        ctx: commands.Context,
        is_voice_connected: bool,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        is_closed: Callable[[], bool] = lambda: False,
    ) -> bool:
        """Switches AI provider atomically, retaining the old provider if candidate fails."""
        if (
            self.bot_state.active_ai_provider_name == provider_name
            and self.is_connected()
        ):
            await ctx.send(f"AI provider is already set to '{provider_name.upper()}'.")
            return False

        new_manager = await self._validate_new_provider(
            provider_name, ctx, is_voice_connected, on_connect, on_disconnect
        )
        if not new_manager:
            return False

        if is_closed():
            await self._teardown_manager(new_manager, provider_name)
            return False

        old_manager = self.active_ai_service_manager
        old_provider_name = self.bot_state.active_ai_provider_name

        # Suppress old manager callbacks/audio before promoting new_manager
        if old_manager is not None:
            old_manager.suppress_callbacks()

        self.active_ai_service_manager = new_manager
        await self.bot_state.set_active_ai_provider_name(provider_name)

        if old_manager is not None:
            await self._teardown_manager(old_manager, provider_label=old_provider_name)

        return True

    async def _create_and_set_manager(
        self, provider_name: str, ctx: commands.Context
    ) -> bool:
        """Creates and sets the AI service manager instance."""
        manager_class, service_config = self.ai_service_factories[provider_name]
        try:
            manager_instance = manager_class(
                audio_playback_manager=self.audio_playback_manager,
                service_config=service_config,
            )
            self.active_ai_service_manager = manager_instance
            await self.bot_state.set_active_ai_provider_name(provider_name)
            logger.info(
                f"Successfully created AI manager for '{provider_name}' in guild {self.guild_id}."
            )
            return True
        except Exception as e:
            logger.exception(
                f"Failed to create AI manager for '{provider_name}' in guild {self.guild_id}"
            )
            await ctx.send(
                f"Failed to initialize AI provider '{provider_name.upper()}'. "
                f"Check configuration (e.g., API key). Error: {e}"
            )
            self.active_ai_service_manager = None
            return False

    async def _validate_new_provider(
        self,
        provider_name: str,
        ctx: commands.Context,
        is_voice_connected: bool,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
    ) -> IRealtimeAIServiceManager | None:
        """Creates and connects a candidate provider without disturbing the active provider."""
        manager_class, service_config = self.ai_service_factories[provider_name]
        try:
            new_manager = manager_class(
                audio_playback_manager=self.audio_playback_manager,
                service_config=service_config,
            )
        except Exception as e:
            logger.exception(
                f"Failed to create AI manager for '{provider_name}' in guild {self.guild_id}"
            )
            await ctx.send(
                f"Failed to initialize AI provider '{provider_name.upper()}'. "
                f"Check configuration. Error: {e}"
            )
            return None

        if is_voice_connected:
            guarded_connect, guarded_disconnect = self._guard_callbacks(
                new_manager, on_connect, on_disconnect
            )
            try:
                connected = await new_manager.connect(
                    on_connect=guarded_connect, on_disconnect=guarded_disconnect
                )
            except BaseException:
                await self._teardown_manager(new_manager, provider_name)
                raise
            if not connected:
                await self._teardown_manager(new_manager, provider_name)
                await ctx.send(
                    f"Failed to connect to '{provider_name.upper()}'. Switch aborted."
                )
                return None
        return new_manager
