"""A GuildSession in Live mode on fakes, and its status card."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord

from src.ai_services.providers.gemini_live.config import (
    GEMINI_LIVE_CAPABILITIES,
)
from src.ai_services.providers.openai_live.config import OPENAI_LIVE_CAPABILITIES
from src.bot.session.guild_session import GuildSession
from tests.support.sessions import session_with_board
from src.bot.session.call_settings import LiveWindowState
from src.config.config import Config
from tests.support.live_harness import LIVE_CAPS, FakeProvider
from tests.support.providers import spec
from tests.support.sessions import make_session, wait_until

CAPABILITIES = {
    "openai-live": OPENAI_LIVE_CAPABILITIES,
    "gemini-live": GEMINI_LIVE_CAPABILITIES,
}
EAR = Config.REACTION_GRANT_CONSENT


class Card:
    """A status message whose reactions are read over a REST call tests can hold."""

    def __init__(self, session, *, ear=()):
        self.ear = set(ear)
        self.super_ear: set[int] = set()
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
        # What Discord saw at request time.
        ear, burst = set(self.ear), set(self.super_ear)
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
                SimpleNamespace(
                    emoji=EAR,
                    burst_count=len(burst),
                    users=lambda type=None, n=ear, b=burst: users(
                        b if type is discord.ReactionType.burst else n
                    ),
                )
            ]
        )


def session_on_fakes(guild, bot, *names) -> GuildSession:
    """A session whose providers are fakes, for tests that switch between them."""

    def fake(name):
        def factory(**_kwargs):
            provider = FakeProvider(session.consent_registry)
            provider.capabilities = CAPABILITIES[name]
            return provider

        return spec(name, factory=factory, api_key=lambda: "offline")

    session = session_with_board(
        guild=guild,
        bot=bot,
        provider_specs={name: fake(name) for name in names},
    )
    return session


async def live_session(capabilities=LIVE_CAPS) -> tuple:
    session = await make_session()
    provider = session.ai_coordinator.active_ai_service_manager
    provider.capabilities = capabilities
    assert await session.live.start_live_mode(provider)
    return session, provider


async def open_call(session, provider, uid=1):
    joined = session.live.runtime.join(uid, str(uid))
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    runtime = session.live.runtime
    await wait_until(lambda: runtime.state is LiveWindowState.ACTIVE)
    assert await joined == "joined"
    await session.wait_quiescent()
    return provider.sessions[-1]
