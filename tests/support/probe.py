"""Single isolation seam for inspecting or wiring ``GuildSession`` internals in tests.

Kill tests and the interleaving fuzz use this module instead of touching
``session._*`` directly, so Phase 5's collaborator extraction only updates this
file without editing those test bodies.
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.audio.wakeword import WakeWordPool
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotState
from src.core.consent import ConsentRegistry


def consent(session: GuildSession) -> ConsentRegistry:
    return session.consent_registry


def bot_state(session: GuildSession) -> BotState:
    return session.bot_state


def action_lock(session: GuildSession) -> asyncio.Lock:
    return session.deps.lock


def live_runtime(session: GuildSession):
    return session.live.runtime


def pending_tasks(session: GuildSession) -> set[asyncio.Task]:
    tasks = {*session.task_registry.background, *session.task_registry.control}
    return {t for t in tasks if not t.done()}


def live_ingress(session: GuildSession) -> Any:
    return session.live.ingress


def word_was_found(pool: WakeWordPool, user_id: int) -> bool:
    """The worker heard the wake word; its callback still waits for the event loop."""
    return pool._users[user_id].callback_pending


async def invoke_menu(bot, interaction):
    await bot.tree._call(interaction)


def register_session(cog: VoiceCog, session: GuildSession) -> None:
    cog_sessions(cog)[session.guild.id] = session
    cog._boards[session.guild.id] = session.board


def cog_sessions(cog: VoiceCog) -> dict[int, GuildSession]:
    return cog._sessions


def cog_session_lock(cog: VoiceCog, guild_id: int) -> asyncio.Lock:
    return cog._session_lock(guild_id)


def cog_cleanup_tasks(cog: VoiceCog) -> set[asyncio.Task]:
    return cog._cleanup_tasks


def cog_disconnect_timers(cog: VoiceCog) -> dict[int, asyncio.Task]:
    return cog._disconnect_timers


def start_empty_channel_timer(cog: VoiceCog, guild: Any) -> asyncio.Task:
    cog._update_empty_channel_timer(guild)
    return cog._empty_channel_timers[guild.id]


def cancel_disconnect_timer(cog: VoiceCog, guild_id: int) -> None:
    cog._cancel_disconnect_timer(guild_id)
