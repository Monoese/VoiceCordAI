"""Single isolation seam for inspecting or wiring ``GuildSession`` internals in tests.

Kill tests and the interleaving fuzz use this module instead of touching
``session._*`` directly, so Phase 5's collaborator extraction only updates this
file without editing those test bodies.
"""

from __future__ import annotations

import asyncio
from typing import Any

from src.bot.session.consent import ConsentRegistry
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowRuntime
from src.bot.state import BotState


def consent(session: GuildSession) -> ConsentRegistry:
    return session._consent_registry


def bot_state(session: GuildSession) -> BotState:
    return session.bot_state


def action_lock(session: GuildSession) -> asyncio.Lock:
    return session._action_lock


def live_runtime(session: GuildSession) -> LiveWindowRuntime | None:
    return session._live_runtime


def install_live_runtime(session: GuildSession, rt: Any) -> None:
    session._live_runtime = rt


def sink(session: GuildSession) -> Any:
    return session._audio_sink


def install_sink(session: GuildSession, audio_sink: Any) -> None:
    session._audio_sink = audio_sink


def resident_detectors(session: GuildSession) -> set[int]:
    return session._resident_detectors


def turn_tasks(session: GuildSession) -> dict[int, tuple[Any, asyncio.Task]]:
    return session._turn_tasks


def uploading_sessions(session: GuildSession) -> set[int]:
    return session._uploading_sessions


def pending_tasks(session: GuildSession) -> set[asyncio.Task]:
    tasks: set[asyncio.Task] = {
        *session._background_tasks,
        *(task for _sub, task in session._turn_tasks.values()),
        *session._control_tasks,
    }
    tasks.discard(session._recording_timer)  # type: ignore[arg-type]
    return {t for t in tasks if not t.done()}


def conversation_memory(session: GuildSession) -> ConversationMemory:
    return session._conversation_memory


def audio_processor(session: GuildSession) -> Any:
    return session._audio_processor


def global_detectors() -> set[tuple[int, int]]:
    return GuildSession._global_detectors


def live_pump(session: GuildSession) -> Any:
    return session._live_pump


def install_live_pump(session: GuildSession, pump: Any) -> None:
    session._live_pump = pump


def live_ingress(session: GuildSession) -> Any:
    return session._live_ingress


def patch_fuzz_edges(monkeypatch: Any, clock: Any, pumps: list[Any]) -> None:
    """Patch slow/threaded capture edges of GuildSession for deterministic fuzzing.

    Kept inside ``probe.py`` so Phase 5's collaborator split only updates this
    module without touching ``tests/test_session_interleaving_fuzz.py``.
    """
    from unittest.mock import MagicMock

    from src.bot.session import guild_session as gs_mod
    from src.bot.session.live_window import LiveWindowRuntime as RealLiveWindowRuntime
    from tests.support.live_harness import FakeOutput, FakePump
    from tests.support.sessions import PCM

    class _FastManualSink:
        def __init__(self, **_kwargs: Any) -> None:
            self._closed = False
            self._detectors: set[int] = set()

        def start_recording(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def stop_and_get_audio(self, *_args: Any, **_kwargs: Any) -> bytes:
            return PCM

        def abort_recording(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def add_user(self, user_id: int, _token: int | None = None) -> bool:
            if self._closed:
                return False
            self._detectors.add(user_id)
            return True

        def has_user(self, user_id):
            return user_id in self._detectors

        def remove_user(self, user_id: int) -> None:
            self._detectors.discard(user_id)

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

    monkeypatch.setattr(gs_mod, "ManualControlSink", _FastManualSink)
    monkeypatch.setattr(gs_mod, "WakeWordPool", _FastWakeWordPool)
    monkeypatch.setattr(gs_mod, "OwnerStreamPump", _FastOwnerPump)
    monkeypatch.setattr(gs_mod, "LiveWindowRuntime", _DeterministicLiveRuntime)
    monkeypatch.setattr(gs_mod, "create_output_port", lambda *_a, **_kw: FakeOutput())
    _ = MagicMock  # keep import symmetry if extended

