"""
Defines the BaseRealtimeManager class, an abstract base for real-time AI service managers.

This class uses the Template Method design pattern to encapsulate common logic for
connection management, configuration, and state checking, while deferring
provider-specific implementation details to subclasses.
"""

from __future__ import annotations

import asyncio
from abc import abstractmethod
from typing import Any, Protocol
from collections.abc import Awaitable, Callable

from src.ai_services.interface import IRealtimeAIServiceManager, TurnProviderSettings
from src.audio.contracts import OutputPort
from src.exceptions import AIAuthenticationError, AIModelError
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Using a Protocol to define the expected interface for connection handlers.
# This avoids a circular dependency if we were to import the concrete connection classes.
class ConnectionHandler(Protocol):
    """Defines the interface for connection handler classes."""

    async def connect(
        self,
        event_callback: Callable[[Any], Awaitable[None]],
        on_connect: Callable[[], Awaitable[None]],
        on_disconnect: Callable[[], Awaitable[None]],
    ) -> None: ...

    async def disconnect(self) -> None: ...

    def is_connected(self) -> bool: ...

    async def wait_until_connected(self) -> None: ...

    def suppress_callbacks(self) -> None: ...

    def is_quarantine_reconnecting(self) -> bool: ...

    async def wait_for_quarantine_reconnect(self) -> bool: ...


class BaseRealtimeManager(IRealtimeAIServiceManager):
    """
    Abstract base class for real-time AI service managers.

    This class provides a template for managing AI service interactions,
    handling common tasks like connection, disconnection, and configuration.
    Subclasses must implement abstract properties and methods to provide
    provider-specific logic.
    """

    def __init__(
        self,
        audio_playback_manager: OutputPort,
        service_config: TurnProviderSettings,
    ) -> None:
        """
        Initializes the BaseRealtimeManager.

        Args:
            audio_playback_manager: An OutputPort implementation.
            service_config: The provider's frozen settings for this instance.

        Raises:
            AIAuthenticationError: If the API key is missing.
            AIModelError: If the model name is missing.
        """
        super().__init__(audio_playback_manager, service_config)
        api_key = service_config.api_key
        if not api_key:
            raise AIAuthenticationError(
                "API key is missing in the service configuration."
            )
        self._api_key: str = api_key

        self._model_name: str = service_config.model_name
        if not self._model_name:
            raise AIModelError("Model name is missing in the service configuration.")

    @property
    @abstractmethod
    def _connection_handler(self) -> ConnectionHandler:
        """
        Abstract property for the provider-specific connection handler.
        Subclasses must return an object that conforms to the ConnectionHandler protocol.
        """
        pass

    @property
    @abstractmethod
    def _event_callback(self) -> Callable[[Any], Awaitable[None]]:
        """
        Abstract property for the provider-specific event callback.
        Subclasses must return the callable that dispatches events from the connection.
        """
        pass

    @abstractmethod
    async def _post_connect_hook(self) -> bool:
        """
        Abstract hook for post-connection logic.
        This is called after a connection is established.
        Subclasses can implement this to perform provider-specific setup
        (e.g., sending initial session data).

        Returns:
            True if successful, False on failure. A False return will trigger a disconnect.
        """
        pass

    async def connect(
        self,
        on_connect: Callable[[], Awaitable[None]],
        on_disconnect: Callable[[], Awaitable[None]],
    ) -> bool:
        """
        Establishes a connection using the provider-specific connection handler.
        This method implements the common connection logic.

        Returns:
            True if the connection was successful, False otherwise.
        """
        manager_name = self.__class__.__name__
        logger.info("%s: Attempting to connect...", manager_name)
        if self.is_connected():
            logger.info("%s: Already connected.", manager_name)
            return True

        timeout = self._service_config.connection_timeout
        try:
            await self._connection_handler.connect(
                self._event_callback, on_connect, on_disconnect
            )

            await asyncio.wait_for(
                self._connection_handler.wait_until_connected(), timeout=timeout
            )
            logger.info(
                "%s: Connection successfully established with handler.", manager_name
            )

            if not await self._post_connect_hook():
                logger.error(
                    "%s: Post-connect hook failed. Disconnecting.", manager_name
                )
                await self.disconnect()
                return False

            return True
        except TimeoutError:
            logger.warning(
                "%s: Failed to establish connection within %ss timeout.",
                manager_name,
                timeout,
            )
            await self.disconnect()
            return False
        except Exception as e:
            logger.error("%s: Connection failed (%s)", manager_name, type(e).__name__)
            await self.disconnect()
            return False

    async def disconnect(self) -> None:
        """
        Closes the connection using the provider-specific connection handler.

        Returns:
            None.
        """
        manager_name = self.__class__.__name__
        logger.info("%s: Attempting to disconnect...", manager_name)
        await self._connection_handler.disconnect()
        logger.info("%s: Disconnected.", manager_name)

    def is_connected(self) -> bool:
        """
        Checks connection status by delegating to the provider-specific connection handler.

        Returns:
            True if connected, False otherwise.
        """
        # Ensure connection handler is available before checking status.
        # It might not be initialized if the subclass __init__ fails.
        try:
            return self._connection_handler.is_connected()
        except AttributeError:
            return False

    def suppress_callbacks(self) -> None:
        """Suppresses stale lifecycle/event callbacks on the underlying connection handler."""
        try:
            self._connection_handler.suppress_callbacks()
        except AttributeError:
            return None

    def is_replacing_socket(self) -> bool:
        return self._connection_handler.is_quarantine_reconnecting()

    async def wait_for_quarantine_reconnect(self) -> bool:
        """Waits for a deliberate socket quarantine reconnect to become ready."""
        if self.is_connected():
            return True
        try:
            wait_fn = self._connection_handler.wait_for_quarantine_reconnect
        except AttributeError:
            return False
        budget = min(float(self._service_config.connection_timeout), 10.0)
        try:
            async with asyncio.timeout(budget):
                return await wait_fn()
        except TimeoutError:
            return False
