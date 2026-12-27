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
from src.core.consent import ConsentRegistry
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowRuntime
from src.bot.state import BotState


def consent(session: GuildSession) -> ConsentRegistry:
    return session.consent_registry


def bot_state(session: GuildSession) -> BotState:
    return session.bot_state


def action_lock(session: GuildSession) -> asyncio.Lock:
    return session._action_lock


def live_runtime(session: GuildSession) -> LiveWindowRuntime | None:
    return session.live.turns


def install_live_runtime(session: GuildSession, rt: Any) -> None:
    session.live.turns = rt


def pending_tasks(session: GuildSession) -> set[asyncio.Task]:
    tasks = {*session.task_registry.background, *session.task_registry.control}
    return {t for t in tasks if not t.done()}


def live_pump(session: GuildSession) -> Any:
    return session.live.pump


def pretend_speech(session: GuildSession) -> None:
    """The caller's silent test audio counts as speech from here on."""
    session.live.pump._stream.speech_windows = 99


def install_live_pump(session: GuildSession, pump: Any) -> None:
    session.live.pump = pump


def live_ingress(session: GuildSession) -> Any:
    return session.live.ingress


def patch_fuzz_edges(monkeypatch: Any, clock: Any, pumps: list[Any]) -> None:
    """Patch slow/threaded capture edges of GuildSession for deterministic fuzzing.

    Kept inside ``probe.py`` so Phase 5's collaborator split only updates this
    module without touching ``tests/test_session_interleaving_fuzz.py``.
    """
    from unittest.mock import AsyncMock

    from src.bot.session import guild_session as gs_mod, live_controller
    from src.bot.session.live_window import LiveWindowRuntime as RealLiveWindowRuntime
    from tests.support.live_harness import FakeOutput, FakePump
    from tests.support.shared_room import HandDrivenWakePool

    class _FastOwnerPump(FakePump):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__(asyncio.get_running_loop())
            pumps.append(self)

        def start(self) -> None:
            pass

        def close(self) -> None:
            self.gate_close_sync()

    class _DeterministicLiveRuntime(RealLiveWindowRuntime):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("clock", clock)
            kwargs.setdefault("tick_interval_s", None)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(live_controller, "WakeWordPool", HandDrivenWakePool)
    monkeypatch.setattr(live_controller, "OwnerStreamPump", _FastOwnerPump)
    monkeypatch.setattr(live_controller, "LiveWindowRuntime", _DeterministicLiveRuntime)
    monkeypatch.setattr(gs_mod, "OutputController", lambda *_a, **_kw: FakeOutput())
    monkeypatch.setattr(gs_mod.SessionNotices, "send_notice", AsyncMock())


def word_was_found(pool: WakeWordPool, user_id: int) -> bool:
    """The worker heard the wake word; its callback still waits for the event loop."""
    return pool._users[user_id].callback_pending


async def invoke_menu(bot, interaction):
    await bot.tree._call(interaction)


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
