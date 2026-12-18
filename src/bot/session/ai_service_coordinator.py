"""
AI Service Coordinator module.

This module defines the AIServiceCoordinator class, which is responsible for
managing the lifecycle and interactions with the AI service providers.
"""

from __future__ import annotations

import asyncio
import secrets
from collections.abc import Awaitable, Callable

from discord.ext import commands

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
    LiveProvider,
    ShouldAbort,
    TurnSendResult,
    is_live_provider,
)
from src.audio.contracts import OutputPort
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.exceptions import AIAuthenticationError, AIModelError, ConfigurationError
from src.utils.logger import get_logger

logger = get_logger(__name__)
_SAFE_CONFIG_ERRORS = (ConfigurationError, AIAuthenticationError, AIModelError)


class AIServiceCoordinator:
    """Manages the lifecycle and interactions with AI service providers."""

    active_ai_service_manager: IRealtimeAIServiceManager | LiveProvider | None = None

    def __init__(
        self,
        bot_state: BotState,
        audio_playback_manager: OutputPort,
        ai_service_factories: dict[str, tuple],
        guild_id: int,
    ):
        self.bot_state = bot_state
        self.audio_playback_manager = audio_playback_manager
        self.ai_service_factories = ai_service_factories
        self.guild_id = guild_id
        self.on_turn_error: Callable[[str], None] | None = None
        self.active_ai_service_manager: (
            IRealtimeAIServiceManager | LiveProvider | None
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

        setter = getattr(manager, "set_turn_error_listener", None)
        if callable(setter):

            def forward(code: str) -> None:
                if (
                    self.active_ai_service_manager is manager
                    and self.on_turn_error is not None
                ):
                    self.on_turn_error(code)

            setter(forward)

        return guarded_on_connect, guarded_on_disconnect

    async def _teardown_manager(
        self,
        manager: IRealtimeAIServiceManager | LiveProvider | None,
        provider_label: str = "provider",
    ) -> None:
        """Suppresses callbacks, stops playback/generation, and disconnects even if retrying."""
        if manager is None:
            return

        manager.suppress_callbacks()
        if not is_live_provider(manager):
            try:
                await manager.disconnect()
                logger.info(
                    f"Disconnected from {provider_label} for guild {self.guild_id}."
                )
            except Exception:
                logger.exception(
                    f"Error disconnecting '{provider_label}' for guild {self.guild_id}"
                )
        if isinstance(manager, IRealtimeAIServiceManager) or is_live_provider(manager):
            try:
                await manager.aclose()
            except Exception:
                logger.exception(
                    f"Error closing '{provider_label}' client for guild {self.guild_id}"
                )

    @property
    def is_live_mode(self) -> bool:
        return is_live_provider(self.active_ai_service_manager)

    def is_connected(self) -> bool:
        """Checks if the active AI service manager is connected (or configured if Live)."""
        manager = self.active_ai_service_manager
        if manager is None:
            return False
        if is_live_provider(manager):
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
        if is_live_provider(manager):
            # Live providers are intentionally disconnected between windows ($0 idle).
            return True
        replacing = getattr(manager, "is_replacing_socket", None)
        return self.is_connected() or (callable(replacing) and replacing() is True)

    def cancel_for_manager(
        self,
        manager: IRealtimeAIServiceManager | LiveProvider | None,
        owner_key: object = None,
    ) -> asyncio.Task[bool] | None:
        """Synchronously suppress local output and return the remote control task."""
        if manager is None or is_live_provider(manager):
            return None
        suppress = getattr(manager, "suppress_owner", None)
        if callable(suppress):
            return suppress(owner_key)
        return asyncio.create_task(manager.cancel_ongoing_response())

    async def cancel_ongoing_response(self) -> bool:
        """Cancels any ongoing response from the AI service."""
        manager = self.active_ai_service_manager
        if manager and not is_live_provider(manager):
            return await manager.cancel_ongoing_response()
        return False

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
                f"Dropping audio turn for guild {self.guild_id}: provider changed."
            )
            return TurnSendResult.ABORTED
        if not active or is_live_provider(active):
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
            provider_name = self.bot_state.active_ai_provider_name
            if is_live_provider(manager):
                try:
                    manager.validate_ready()
                    return True
                except Exception as exc:
                    await self._report_failure(
                        ctx, "configuration", provider_name=provider_name, exc=exc, initial=True
                    )
                    await self._teardown_manager(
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
                ctx, "connection", provider_name=provider_name, exc=failure, initial=True
            )
            await self._teardown_manager(manager, provider_label=provider_name)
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
        """Convenience wrapper for callers without session-level promotion guards."""
        candidate = await self.prepare_candidate_provider(
            provider_name, ctx, is_voice_connected, on_connect, on_disconnect
        )
        if candidate is None:
            return False
        if is_closed() or (
            not is_live_provider(candidate) and not candidate.is_connected()
        ):
            await self._teardown_manager(candidate, provider_name)
            return False
        old = await self.promote_candidate_provider(provider_name, candidate)
        await self._teardown_manager(old)
        return True

    async def promote_candidate_provider(self, provider_name, candidate):
        """Publish a ready candidate without doing network I/O under the session lock."""
        old = self.active_ai_service_manager
        if old:
            old.suppress_callbacks()
        self.active_ai_service_manager = candidate
        await self.bot_state.set_active_ai_provider_name(provider_name)
        return old

    def _config_error_text(
        self,
        provider_name: str,
        exc: ConfigurationError | AIAuthenticationError | AIModelError,
        initial: bool,
    ) -> str:
        key_env = Config.provider_key_env(provider_name)
        _, service_config = self.ai_service_factories[provider_name]
        if isinstance(exc, AIAuthenticationError) or (
            isinstance(exc, ConfigurationError) and not (service_config.get("api_key") or "").strip()
        ):
            problem = f"Check `{key_env}` in `.env` for `{provider_name}`."
        elif isinstance(exc, AIModelError):
            model_env = f"{provider_name.upper()}_REALTIME_MODEL_NAME"
            problem = f"Check `{model_env}` in `.env` for `{provider_name}`."
        else:
            problem = exc.message

        alternative = next((p for p in Config.usable_providers() if p != provider_name), None)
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
                "AI %s failed guild=%s provider=%s ref=%s: %s: %s",
                category, self.guild_id, provider_name, reference, type(exc).__name__, exc,
            )
            problem = self._config_error_text(provider_name, exc, initial)
            await ctx.send(f"{problem} (ref `{reference}`)")
            return
        # Provider exceptions may contain credentials or user content.
        logger.error(
            "AI %s failed guild=%s provider=%s ref=%s error_type=%s",
            category, self.guild_id, provider_name, reference,
            type(exc).__name__ if exc is not None else "none",
        )
        if category == "connection":
            problem = f"Couldn't connect to `{provider_name}`. Check the network and API key."
        else:
            problem = f"AI {category} failed for `{provider_name}`."
        await ctx.send(f"{problem} Reference {reference}.")

    async def _create_and_set_manager(
        self, provider_name: str, ctx: commands.Context
    ) -> bool:
        """Creates and sets the AI service manager instance."""
        try:
            manager_class, service_config = self.ai_service_factories[provider_name]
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
        except Exception as exc:
            await self._report_failure(
                ctx, "configuration", provider_name=provider_name, exc=exc, initial=True
            )
            self.active_ai_service_manager = None
            return False

    async def prepare_candidate_provider(
        self,
        provider_name: str,
        ctx: commands.Context,
        is_voice_connected: bool,
        on_connect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
        on_disconnect: Callable[[IRealtimeAIServiceManager], Awaitable[None]],
    ) -> IRealtimeAIServiceManager | LiveProvider | None:
        """Open a candidate without disturbing the active provider."""
        if not is_voice_connected:
            await ctx.send("Connect to voice before switching providers.")
            return None
        if (
            self.bot_state.active_ai_provider_name == provider_name
            and self.is_connected()
            and self.bot_state.current_state != BotStateEnum.CONNECTION_ERROR
        ):
            await ctx.send(f"AI provider is already set to '{provider_name.upper()}'.")
            return None

        try:
            factory, config = self.ai_service_factories[provider_name]
            candidate = factory(
                audio_playback_manager=self.audio_playback_manager,
                service_config=config,
            )
        except Exception as exc:
            await self._report_failure(ctx, "configuration", provider_name=provider_name, exc=exc)
            return None

        if is_live_provider(candidate):
            try:
                candidate.validate_ready()
                return candidate
            except Exception as exc:
                await self._teardown_manager(candidate, provider_name)
                await self._report_failure(ctx, "configuration", provider_name=provider_name, exc=exc)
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
            await self._teardown_manager(candidate, provider_name)
            raise
        except Exception as exc:
            failure = exc
        await self._teardown_manager(candidate, provider_name)
        await self._report_failure(ctx, "connection", provider_name=provider_name, exc=failure)
        return None
