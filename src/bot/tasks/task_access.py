"""A guild cache is authoritative only after READY or RESUMED."""

import asyncio
from collections.abc import Callable

import discord

from src.bot.session.context import current_access_policy, may_interact

GATEWAY_WAIT_S = 60.0


class TaskAccess:
    def __init__(
        self, guild_id: int, lookup: Callable[[int], discord.Guild | None], ready: bool
    ) -> None:
        self.guild_id = guild_id
        self._lookup = lookup
        self._ready = ready
        self._changed = asyncio.Event()

    @property
    def guild(self) -> discord.Guild | None:
        return self._lookup(self.guild_id)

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
            guild
            and current_access_policy().is_restricted
            and all(may_interact(guild, uid) for uid in users)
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
