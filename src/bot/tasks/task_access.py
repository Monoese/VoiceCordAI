"""A guild cache is authoritative only after READY or RESUMED."""

import asyncio
from collections.abc import Callable

import discord

from src.bot.settings import GuildConfig

GATEWAY_WAIT_S = 60.0


class TaskAccess:
    def __init__(self, settings: GuildConfig, ready: bool) -> None:
        self.settings = settings
        self.guild_id = settings.guild_id
        self._ready = ready
        self._changed = asyncio.Event()

    @property
    def guild(self) -> discord.Guild | None:
        return self.settings.lookup(self.guild_id)

    def gateway(self, ready: bool) -> None:
        self._ready = ready
        self.wake()

    def wake(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def available(self) -> bool:
        guild = self.guild
        return bool(self._ready and guild and not guild.unavailable)

    def allowed(self, users: tuple[int, ...]) -> bool:
        guild = self.guild
        return bool(
            guild and all(self.settings.allows(uid, task=True) for uid in users)
        )

    async def wait(self, needed: Callable[[], bool]) -> bool:
        if not self.available():
            try:
                async with asyncio.timeout(GATEWAY_WAIT_S):
                    while needed() and not self.available():
                        await self._changed.wait()
            except TimeoutError:
                return False
        return needed()
