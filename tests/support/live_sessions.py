"""A GuildSession in Live mode on fakes, and its status card."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from src.config.config import Config
from tests.support.live_harness import FakeOutput, FakeProvider
from tests.support.sessions import make_turn_session

EAR, MIC = Config.REACTION_GRANT_CONSENT, Config.REACTION_TRIGGER_PTT


class Card:
    """A status message whose reactions are read over a REST call tests can hold."""

    def __init__(self, session, *, ear=(), mic=()):
        self.ear, self.mic = set(ear), set(mic)
        self.reading = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.listing = asyncio.Event()
        self.finish_listing = asyncio.Event()
        self.finish_listing.set()
        self.error: Exception | None = None
        session.ui_manager.standby_message = MagicMock(id=42)
        session.ui_manager.fetch_status_message = self._fetch

    async def _fetch(self):
        ear, mic = set(self.ear), set(self.mic)  # What Discord saw at request time.
        self.reading.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error

        async def users(ids):
            self.listing.set()
            await self.finish_listing.wait()
            for uid in ids:
                yield SimpleNamespace(id=uid)

        return SimpleNamespace(
            reactions=[
                SimpleNamespace(emoji=EAR, users=lambda: users(ear)),
                SimpleNamespace(emoji=MIC, users=lambda: users(mic)),
            ]
        )


async def live_session(capabilities=FakeProvider.capabilities) -> tuple:
    session = await make_turn_session()
    provider = FakeProvider(session.consent_registry)
    provider.capabilities = capabilities
    voice = session.voice_connection
    voice.start_listening = MagicMock(return_value=True)
    voice.stop_listening = MagicMock()
    voice.audio_playback_manager = FakeOutput()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    session.ai_coordinator.active_ai_service_manager = provider
    assert await session.live.start_live_mode(provider)
    return session, provider
