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
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from src.exceptions import AIConnectionError
from src.utils.logger import get_logger

logger = get_logger(__name__)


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
        self._reconnect_requested: bool = False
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
            f"{self.__class__.__name__}: Quarantining current socket; reconnecting."
        )
        self._reconnect_requested = True
        self._quarantine_reconnecting = True
        self._quarantine_done_event.clear()
        self._connected_event.clear()
        attempt.cancel()
        return True

    def is_quarantine_reconnecting(self) -> bool:
        """True while replacing a deliberately quarantined socket."""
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
            logger.info(f"{class_name}: Connection attempt already in progress.")
            return
        if self._event_loop_task and not self._event_loop_task.done():
            logger.info(f"{class_name}: Connection task is already active.")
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
        logger.info(f"{class_name}: Connection task initiated.")

    async def _run_event_loop(self) -> None:
        """Manages the connection and event stream with exponential backoff retries."""
        class_name = self.__class__.__name__

        while not self._shutdown_signal.is_set():
            self._attempt_became_ready = False
            self._reconnect_requested = False
            attempt_error: Exception | None = None
            reconnect_now = False
            attempt = asyncio.create_task(self._connection_logic())
            self._attempt_task = attempt
            try:
                await attempt
                logger.info(
                    f"{class_name}: Event stream ended. Connection likely closed by server."
                )
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if (
                    self._reconnect_requested
                    and attempt.cancelled()
                    and current is not None
                    and not current.cancelling()
                ):
                    logger.info(f"{class_name}: Socket quarantined; reconnecting.")
                    reconnect_now = True
                else:
                    attempt.cancel()
                    await asyncio.gather(attempt, return_exceptions=True)
                    logger.info(f"{class_name}: Connection attempt cancelled.")
                    raise
            except AIConnectionError as e:
                attempt_error = e
                logger.exception(
                    f"{class_name} AI connection error. Will attempt to reconnect."
                )
            except Exception as e:
                attempt_error = e
                logger.exception(
                    f"{class_name} unexpected connection error. Will attempt to reconnect."
                )
            finally:
                self._attempt_task = None
                was_ready = self._attempt_became_ready
                was_quarantine = self._quarantine_reconnecting
                self._attempt_became_ready = False
                self._connected_event.clear()

                if not reconnect_now:
                    self._quarantine_reconnecting = False
                    self._quarantine_done_event.set()

                if (
                    not reconnect_now
                    and (was_ready or was_quarantine)
                    and not self._shutdown_signal.is_set()
                    and not self._callbacks_suppressed
                    and self._on_disconnect_callback
                ):
                    try:
                        await self._on_disconnect_callback()
                    except Exception:
                        logger.exception(
                            f"{class_name}: Error in on_disconnect callback."
                        )

                if (
                    not was_ready
                    and self._first_connect_future
                    and not self._first_connect_future.done()
                ):
                    if self._shutdown_signal.is_set():
                        self._first_connect_future.set_exception(
                            AIConnectionError(
                                f"{class_name}: Shut down before connection became ready."
                            )
                        )
                    else:
                        err = attempt_error or AIConnectionError(
                            f"{class_name}: Connection closed before becoming ready."
                        )
                        self._first_connect_future.set_exception(err)

            if self._shutdown_signal.is_set():
                logger.info(
                    f"{class_name}: Shutdown signal detected. Halting reconnection attempts."
                )
                break
            if reconnect_now:
                continue

            logger.info(
                f"Waiting {self._retry_delay:.1f} seconds before next connection attempt."
            )
            try:
                await asyncio.wait_for(
                    self._shutdown_signal.wait(), timeout=self._retry_delay
                )
                logger.info(
                    f"{class_name}: Shutdown signal received while waiting to retry. Exiting loop."
                )
                break
            except TimeoutError:
                pass

            self._retry_delay = min(self._retry_delay * 2, self._max_retry_delay)

        logger.info(f"{class_name} event loop has terminated.")

    async def disconnect(self) -> None:
        """Signals the connection to shut down cleanly and cancels active reads."""
        class_name = self.__class__.__name__
        logger.info(f"Attempting to disconnect from {class_name}...")
        self._shutdown_signal.set()
        self._callbacks_suppressed = True

        task = self._event_loop_task
        if task and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except asyncio.CancelledError:
                logger.info(f"{class_name}: Event loop task was cancelled.")
            except TimeoutError:
                logger.warning(
                    f"{class_name}: Timed out waiting for cancelled event loop task."
                )
            except Exception:
                logger.exception(
                    f"{class_name}: Error during event loop task shutdown."
                )

        if self._first_connect_future and not self._first_connect_future.done():
            self._first_connect_future.cancel()

        self._event_loop_task = None
        self._connected_event.clear()
        self._quarantine_reconnecting = False
        self._quarantine_done_event.set()
        self._attempt_became_ready = False
        self._is_attempting_connection = False
        logger.info(f"Disconnected from {class_name}.")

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
