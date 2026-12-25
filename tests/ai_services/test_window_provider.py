"""Opening and closing that every provider shares, with a session that misbehaves."""

import asyncio

import pytest

from src.ai_services.events import AttemptCancelSignal, WindowCloseResult
from src.ai_services.providers.window_provider import WindowProvider

pytestmark = pytest.mark.asyncio


class Session:
    closed = False

    def __init__(self, error=None):
        self.error = error

    def activate(self):
        pass

    def gate_close_sync(self, *, quarantine=False):
        pass

    async def close(self, reason, *, quarantine=False):
        self.closed = True
        if self.error:
            raise self.error
        return WindowCloseResult(None, reason, None, True, False, quarantine, None)


class Provider(WindowProvider):
    capabilities = processing_audio_format = response_audio_format = None

    def config_fingerprint(self):
        return ""

    def validate_ready(self):
        pass

    async def open_window(self, session, ready):
        async def connect():
            await ready.wait()
            self._sessions.add(session)
            return session

        return await self._open_shielded(connect(), AttemptCancelSignal())

    async def aclose(self):
        await self._close_windows()


async def test_a_failed_close_is_reported_after_the_others_are_closed():
    provider, ready = Provider(), asyncio.Event()
    ready.set()
    sessions = [Session(RuntimeError("close failed")), Session()]
    for session in sessions:
        await provider.open_window(session, ready)
    with pytest.raises(RuntimeError):
        await provider.aclose()
    assert all(session.closed for session in sessions)


async def test_closing_waits_for_an_attempt_that_was_cancelled_twice():
    provider, session, ready = Provider(), Session(), asyncio.Event()
    opening = asyncio.create_task(provider.open_window(session, ready))
    for _ in range(2):
        await asyncio.sleep(0.01)
        opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    closing = asyncio.create_task(provider.aclose())
    await asyncio.sleep(0.01)
    assert not closing.done()
    ready.set()
    await closing
    assert session.closed
