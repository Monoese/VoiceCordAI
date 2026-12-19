"""
Defines a base class for real-time AI service connection handlers.

This module provides BaseConnectionHandler, which encapsulates common logic
for managing WebSocket-like connections, including:
- First-ready / first-failure synchronization (`wait_until_connected`)
- Per-attempt readiness tracking (`_mark_ready`)
- Ordered disconnect notification on unexpected loss of a ready socket
- Exponential backoff reconnection and immediate cancellation-based shutdown
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from enum import Enum, auto
from typing import Any

from src.exceptions import AIConnectionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class AttemptExitReason(Enum):
    SHUTDOWN = auto()
    QUARANTINE_REPLACE = auto()
    PLANNED_ROTATION = auto()
    UNEXPECTED_LOSS = auto()


def _consume_future_exception(fut: asyncio.Future[None]) -> None:
    """Prevent 'Future exception was never retrieved' if no caller awaits it."""
    if not fut.cancelled():
        fut.exception()


class BaseConnectionHandler(ABC):
    """Abstract base class for managing a resilient real-time connection."""

    def __init__(
        self,
        *,
        initial_retry_delay: float = 1.0,
        max_retry_delay: float = 30.0,
    ) -> None:
        """Initializes the BaseConnectionHandler."""
        self._event_loop_task: asyncio.Task[None] | None = None
        self._connected_event = asyncio.Event()
        self._shutdown_signal = asyncio.Event()
        self._is_attempting_connection: bool = False
        self._attempt_became_ready: bool = False
        self._callbacks_suppressed: bool = False
        self._first_connect_future: asyncio.Future[None] | None = None
        self._attempt_task: asyncio.Task[None] | None = None
        self._reconnect_requested = False
        self._planned_rotation = False
        self._quarantine_reconnecting: bool = False
        self._quarantine_done_event = asyncio.Event()
        self._quarantine_done_event.set()

        self._event_callback: Callable[[Any], Awaitable[None]] | None = None
        self._on_connect_callback: Callable[[], Awaitable[None]] | None = None
        self._on_disconnect_callback: Callable[[], Awaitable[None]] | None = None

        self._initial_retry_delay = initial_retry_delay
        self._retry_delay = initial_retry_delay
        self._max_retry_delay = max_retry_delay

    @abstractmethod
    async def _connection_logic(self) -> None:
        """Provider-specific connection establishment, setup, and receive loop.

        Implementations MUST call `await self._mark_ready()` only after the
        socket and any required per-socket session setup have succeeded.
        """

    def suppress_callbacks(self) -> None:
        """Prevents any subsequent connect/disconnect/event callbacks from firing."""
        self._callbacks_suppressed = True

    def request_reconnect(self) -> bool:
        """Drops the current socket and reconnects without shutting down.

        Used to quarantine a socket that received partial input which must
        never be finalized (e.g. audio whose consent was revoked mid-upload).
        The deliberate quarantine suppresses `on_disconnect` unless the
        replacement attempt itself fails, and reconnects immediately without
        backoff.
        """
        attempt = self._attempt_task
        if self._shutdown_signal.is_set() or attempt is None or attempt.done():
            return False
        logger.warning(
            "%s: Quarantining current socket; reconnecting.", self.__class__.__name__
        )
        self._reconnect_requested = True
        self._quarantine_reconnecting = True
        self._quarantine_done_event.clear()
        self._connected_event.clear()
        attempt.cancel()
        return True

    @property
    def planned_rotation(self) -> bool:
        """True while the provider is retiring the current socket on purpose."""
        return self._planned_rotation

    def request_planned_rotation(self) -> None:
        """The provider is retiring this socket. Its receive loop will exit cleanly."""
        self._planned_rotation = True
        self._quarantine_reconnecting = True
        self._quarantine_done_event.clear()
        self._connected_event.clear()

    def _exit_reason(self, cancelled: bool) -> AttemptExitReason:
        parent = asyncio.current_task()
        if self._shutdown_signal.is_set() or (parent and parent.cancelling()):
            return AttemptExitReason.SHUTDOWN
        if self._reconnect_requested:
            return AttemptExitReason.QUARANTINE_REPLACE
        if self._planned_rotation:
            return AttemptExitReason.PLANNED_ROTATION
        if cancelled:
            return AttemptExitReason.SHUTDOWN
        return AttemptExitReason.UNEXPECTED_LOSS

    def is_quarantine_reconnecting(self) -> bool:
        """True during either deliberate socket replacement."""
        return self._quarantine_reconnecting and not self._shutdown_signal.is_set()

    async def wait_for_quarantine_reconnect(self) -> bool:
        """Waits for an active quarantine reconnect to finish (ready or failed)."""
        if self._connected_event.is_set():
            return True
        if not self.is_quarantine_reconnecting():
            return False
        await self._quarantine_done_event.wait()
        return self._connected_event.is_set()

    async def _mark_ready(self) -> None:
        """Marks the current socket attempt ready and notifies listeners."""
        if self._shutdown_signal.is_set() or self._callbacks_suppressed:
            return
        self._attempt_became_ready = True
        self._quarantine_reconnecting = False
        self._retry_delay = self._initial_retry_delay
        self._connected_event.set()
        self._quarantine_done_event.set()
        if self._first_connect_future and not self._first_connect_future.done():
            self._first_connect_future.set_result(None)
        if self._on_connect_callback and not self._callbacks_suppressed:
            await self._on_connect_callback()

    async def _dispatch_event(self, event: Any) -> None:
        """Forwards an event unless shutdown or callback suppression is active."""
        if (
            self._event_callback
            and not self._shutdown_signal.is_set()
            and not self._callbacks_suppressed
            and not self._reconnect_requested
        ):
            await self._event_callback(event)

    async def connect(
        self,
        event_callback: Callable[[Any], Awaitable[None]],
        on_connect: Callable[[], Awaitable[None]],
        on_disconnect: Callable[[], Awaitable[None]],
    ) -> None:
        """Establishes the connection and starts the event processing loop."""
        class_name = self.__class__.__name__
        if self._is_attempting_connection:
            logger.info("%s: Connection attempt already in progress.", class_name)
            return
        if self._event_loop_task and not self._event_loop_task.done():
            logger.info("%s: Connection task is already active.", class_name)
            return

        self._is_attempting_connection = True
        self._shutdown_signal.clear()
        self._callbacks_suppressed = False
        self._attempt_became_ready = False
        self._event_callback = event_callback
        self._on_connect_callback = on_connect
        self._on_disconnect_callback = on_disconnect

        loop = asyncio.get_running_loop()
        self._first_connect_future = loop.create_future()
        self._first_connect_future.add_done_callback(_consume_future_exception)

        async def _connect_task_wrapper() -> None:
            try:
                await self._run_event_loop()
            finally:
                self._is_attempting_connection = False

        self._event_loop_task = asyncio.create_task(_connect_task_wrapper())
        logger.info("%s: Connection task initiated.", class_name)

    async def _run_event_loop(self) -> None:
        """Manages the connection and event stream with exponential backoff retries."""
        class_name = self.__class__.__name__

        while not self._shutdown_signal.is_set():
            self._attempt_became_ready = False
            self._reconnect_requested = False
            attempt_error: Exception | None = None
            self._planned_rotation = False
            cancelled = False
            self._attempt_task = asyncio.create_task(self._connection_logic())
            try:
                await self._attempt_task
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                attempt_error = exc

            # SDK cleanup may swallow cancellation or replace it with a close
            # error. Intent takes precedence over how the context manager exited.
            reason = self._exit_reason(cancelled)
            self._attempt_task = None
            self._connected_event.clear()
            notify = self._attempt_became_ready or self._quarantine_reconnecting
            self._attempt_became_ready = False
            logger.info("%s socket exit: %s", class_name, reason.name)
            if reason in (
                AttemptExitReason.QUARANTINE_REPLACE,
                AttemptExitReason.PLANNED_ROTATION,
            ):
                continue

            self._quarantine_reconnecting = False
            self._quarantine_done_event.set()
            if reason is AttemptExitReason.SHUTDOWN:
                if self._first_connect_future and not self._first_connect_future.done():
                    self._first_connect_future.cancel()
                raise asyncio.CancelledError

            if self._first_connect_future and not self._first_connect_future.done():
                self._first_connect_future.set_exception(
                    attempt_error
                    or AIConnectionError(
                        f"{class_name}: Connection closed before becoming ready."
                    )
                )
            if (
                notify
                and not self._callbacks_suppressed
                and self._on_disconnect_callback
            ):
                try:
                    await self._on_disconnect_callback()
                except Exception:
                    logger.error("%s: Disconnect callback failed.", class_name)

            logger.info(
                "Waiting %.1f seconds before next connection attempt.",
                self._retry_delay,
            )
            try:
                await asyncio.wait_for(
                    self._shutdown_signal.wait(), timeout=self._retry_delay
                )
                logger.info(
                    "%s: Shutdown signal received while waiting to retry. Exiting loop.",
                    class_name,
                )
                break
            except TimeoutError:
                pass

            self._retry_delay = min(self._retry_delay * 2, self._max_retry_delay)

        logger.info("%s event loop has terminated.", class_name)

    async def disconnect(self) -> None:
        """Signals the connection to shut down cleanly and cancels active reads."""
        class_name = self.__class__.__name__
        logger.info("Attempting to disconnect from %s...", class_name)
        self._shutdown_signal.set()
        self._callbacks_suppressed = True

        task = self._event_loop_task
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.CancelledError:
                logger.info("%s: Event loop task was cancelled.", class_name)
            except TimeoutError:
                logger.warning(
                    "%s: Timed out waiting for cancelled event loop task.", class_name
                )
            except Exception as exc:
                log_unexpected(
                    logger,
                    "%s: Error during event loop task shutdown.",
                    class_name,
                    exc=exc,
                    level=logging.ERROR,
                )

        if self._first_connect_future and not self._first_connect_future.done():
            self._first_connect_future.cancel()

        self._event_loop_task = None
        self._connected_event.clear()
        self._quarantine_reconnecting = False
        self._quarantine_done_event.set()
        self._attempt_became_ready = False
        self._is_attempting_connection = False
        logger.info("Disconnected from %s.", class_name)

    def is_connected(self) -> bool:
        """Checks if the connection is currently validated and active."""
        return self._connected_event.is_set()

    async def wait_until_connected(self) -> None:
        """Waits until currently ready, or surfaces initial setup failure.

        If the initial connection already succeeded earlier and the handler is now
        reconnecting (`_connected_event` is clear), this awaits `_connected_event`
        rather than returning prematurely on the already-resolved initial Future.
        """
        if self._connected_event.is_set():
            return
        fut = self._first_connect_future
        if fut is not None and (
            not fut.done() or fut.cancelled() or fut.exception() is not None
        ):
            await fut
            return
        await self._connected_event.wait()
