"""Single isolation seam for inspecting or wiring ``GuildSession`` internals in tests.

Kill tests and the interleaving fuzz use this module instead of touching
``session._*`` directly, so Phase 5's collaborator extraction only updates this
file without editing those test bodies.
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.bot.cogs.voice_cog import VoiceCog
from src.core.consent import ConsentRegistry
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.context import GLOBAL_DETECTORS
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
    return session.live.runtime


def install_live_runtime(session: GuildSession, rt: Any) -> None:
    session.live.runtime = rt


def sink(session: GuildSession) -> Any:
    return session.turns.audio_sink


def install_sink(session: GuildSession, audio_sink: Any) -> None:
    session.turns.audio_sink = audio_sink


def resident_detectors(session: GuildSession) -> set[int]:
    return session.budget.resident


def turn_tasks(session: GuildSession) -> dict[int, tuple[Any, asyncio.Task]]:
    return session.turns.tasks


def uploading_sessions(session: GuildSession) -> set[int]:
    return session.turns.uploading


def pending_tasks(session: GuildSession) -> set[asyncio.Task]:
    tasks: set[asyncio.Task] = {
        *session.task_registry.background,
        *(task for _sub, task in session.turns.tasks.values()),
        *session.task_registry.control,
    }
    tasks.discard(session.turns.recording_timer)  # type: ignore[arg-type]
    return {t for t in tasks if not t.done()}


def conversation_memory(session: GuildSession) -> ConversationMemory:
    return session.conversation_memory


def audio_processor(session: GuildSession) -> Any:
    return session.turns.audio_processor


def global_detectors() -> set[tuple[int, int]]:
    return GLOBAL_DETECTORS


def live_pump(session: GuildSession) -> Any:
    return session.live.pump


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

    from src.bot.session import (
        guild_session as gs_mod,
        live_controller,
        turn_controller,
    )
    from src.bot.session.live_window import LiveWindowRuntime as RealLiveWindowRuntime
    from tests.support.live_harness import FakeOutput, FakePump
    from tests.support.sessions import PCM

    class _FastManualSink:
        def __init__(self, **_kwargs: Any) -> None:
            self._closed = False
            self._detectors: dict[int, int | None] = {}

        def start_recording(self, session_id: int) -> None:
            pass

        def enable_vad(self, enabled: bool) -> None:
            pass

        def stop_and_get_audio(self, session_id: int | None = None) -> bytes:
            return PCM

        def abort_recording(self, session_id: int | None = None) -> None:
            pass

        def add_user(
            self, user_id: int, token: int | None = None, *, retired=None
        ) -> bool:
            if self._closed or (retired is not None and retired.is_set()):
                return False
            self._detectors[user_id] = token
            return True

        def has_user(self, user_id, expected_token=None):
            return user_id in self._detectors and (
                expected_token is None or self._detectors[user_id] == expected_token
            )

        def remove_user(self, user_id: int, expected_token=None) -> None:
            if expected_token is None or self._detectors.get(user_id) == expected_token:
                self._detectors.pop(user_id, None)

        def clear_all_users(self) -> None:
            self._detectors.clear()

        def cleanup(self) -> None:
            self._closed = True
            self._detectors.clear()

    class _FastWakeWordPool:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            self._closed = False
            self._users: set[int] = set()

        def add_user(self, user_id: int, _token: int) -> bool:
            if self._closed:
                return False
            self._users.add(user_id)
            return True

        def has_user(self, user_id: int) -> bool:
            return user_id in self._users

        def remove_user(self, user_id: int) -> None:
            self._users.discard(user_id)

        def close(self) -> None:
            self._closed = True
            self._users.clear()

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

    monkeypatch.setattr(turn_controller, "ManualControlSink", _FastManualSink)
    monkeypatch.setattr(live_controller, "WakeWordPool", _FastWakeWordPool)
    monkeypatch.setattr(live_controller, "OwnerStreamPump", _FastOwnerPump)
    monkeypatch.setattr(live_controller, "LiveWindowRuntime", _DeterministicLiveRuntime)
    monkeypatch.setattr(gs_mod, "create_output_port", lambda *_a, **_kw: FakeOutput())
    monkeypatch.setattr(
        live_controller, "create_output_port", lambda *_a, **_kw: FakeOutput()
    )
    monkeypatch.setattr(gs_mod.SessionNotices, "send_notice", AsyncMock())


def cog_sessions(cog: VoiceCog) -> dict[int, GuildSession]:
    return cog._sessions


def cog_disconnect_timers(cog: VoiceCog) -> dict[int, asyncio.Task]:
    return cog._disconnect_timers


def start_empty_channel_timer(cog: VoiceCog, guild: Any) -> asyncio.Task:
    cog._update_empty_channel_timer(guild)
    return cog._empty_channel_timers[guild.id]


def cancel_disconnect_timer(cog: VoiceCog, guild_id: int) -> None:
    cog._cancel_disconnect_timer(guild_id)
