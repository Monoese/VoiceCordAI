"""What every provider does the same way: open a window, go silent, shut down."""

import asyncio
from collections.abc import Coroutine
from itertools import count
from typing import Any, Protocol

from src.ai_services.events import (
    AttemptCancelSignal,
    ControlEvent,
    ControlEventSink,
    WindowCloseResult,
)
from src.ai_services.interface import LiveProvider, LiveWindowSession
from src.exceptions import AIConnectionError


class ProviderWindow(LiveWindowSession, Protocol):
    def activate(self) -> None: ...


class WindowOpenCancelledError(AIConnectionError):
    """Activation was revoked. The remote attempt has already settled."""

    def __init__(self, result: WindowCloseResult) -> None:
        super().__init__("Window opening cancelled")
        self.result = result


class WindowProvider[S: ProviderWindow](LiveProvider):
    def __init__(self) -> None:
        self._socket_epoch = count(1)
        self._sessions: set[S] = set()
        self._opening: dict[asyncio.Future[Any], AttemptCancelSignal] = {}
        self._suppressed = False

    def _unless_suppressed(self, events: ControlEventSink) -> ControlEventSink:
        def emit(event: ControlEvent) -> None:
            if not self._suppressed:
                events(event)

        return emit

    async def _cancel_opened(
        self, session: S, signal: AttemptCancelSignal
    ) -> WindowCloseResult:
        return await session.close(
            signal.reason or "open_cancelled", quarantine=signal.quarantine
        )

    async def _open_shielded(
        self, opening: Coroutine[Any, Any, S], signal: AttemptCancelSignal
    ) -> S:
        """Finish or settle an attempt that may already be billed.

        Even `Task.cancel()` does not interrupt it: we need the session's ID to end it.
        """
        attempt = asyncio.create_task(opening)
        self._opening[attempt] = signal
        try:
            session = await asyncio.shield(attempt)
            # Cancellation can also arrive while the shield schedules our wakeup.
            if signal.cancelled:
                raise WindowOpenCancelledError(
                    await self._cancel_opened(session, signal)
                )
            session.activate()
            return session
        except asyncio.CancelledError:
            signal.cancel()
            try:
                session = await asyncio.shield(attempt)
            except Exception:
                pass  # The attempt cleaned up its transport before raising.
            else:
                await self._cancel_opened(session, signal)
            raise
        finally:
            # After a second cancellation it is still running, and `aclose` waits for it.
            attempt.add_done_callback(lambda done: self._opening.pop(done, None))

    def suppress_callbacks(self) -> None:
        self._suppressed = True
        for signal in self._opening.values():
            signal.cancel("disconnect")
        for session in self._sessions:
            session.gate_close_sync()

    async def _close_windows(self) -> None:
        """One window that fails to close must not leave the others open."""
        self.suppress_callbacks()
        await asyncio.gather(
            *(asyncio.shield(attempt) for attempt in self._opening),
            return_exceptions=True,
        )
        results = await asyncio.gather(
            *(session.close("disconnect") for session in self._sessions),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
