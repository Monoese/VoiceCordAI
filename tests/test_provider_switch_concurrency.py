"""`/set` is serialized per session and never rebuilds capture after teardown began."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.interface import LiveProviderBase
from tests.support.fakes import FakeTurnManager
from src.bot.session import live_controller, turn_controller
from src.bot.state import BotStateEnum
from tests.support.sessions import drain_turns, fake_turn_provider, make_turn_session
from tests.support.providers import spec

IN_PROGRESS = "A provider switch is already in progress"


class FakeLive(LiveProviderBase):
    capabilities = SimpleNamespace(modes=frozenset({"live_window"}))
    processing_audio_format = (24000, 1)
    response_audio_format = (24000, 1)

    def __init__(self, **_):
        self.closed = False
        self.suppress_callbacks = MagicMock()

    async def open_window(self, **_):
        raise AssertionError("not opened in this test")

    def validate_ready(self):
        pass

    def config_fingerprint(self):
        return "fp"

    async def aclose(self):
        self.closed = True


def _ctx():
    ctx = MagicMock()
    ctx.send = AsyncMock()
    return ctx


def _replies(ctx) -> list[str]:
    return [c.args[0] for c in ctx.send.await_args_list]


class GatedTurnCandidate(FakeTurnManager):
    """A Turn candidate whose `connect` parks until released."""

    processing_audio_format = (24000, 1)

    def __init__(self, entered: asyncio.Event, release: asyncio.Event):
        self._entered, self._release = entered, release
        self._connected = False
        self.disconnect = AsyncMock()
        self.suppress_callbacks = MagicMock()

    async def connect(self, on_connect, on_disconnect):
        self._entered.set()
        await self._release.wait()
        self._connected = True
        return True

    def is_connected(self):
        return self._connected


@pytest.mark.asyncio
async def test_second_set_during_phase2_is_rejected_and_first_completes():
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    a = FakeLive()
    factory_b = MagicMock(return_value=FakeLive())
    session.ai_coordinator.provider_specs.update(
        {
            "openai-live": spec("openai-live", factory=lambda **_kw: a),
            "gemini-live": spec("gemini-live", factory=factory_b),
        }
    )
    session.live.start_live_mode = AsyncMock(return_value=True)
    session.ui_manager.detach_for_disclosure = MagicMock(return_value=(None, None))
    entered, release = asyncio.Event(), asyncio.Event()
    rebuilds = 0

    async def finish_disclosure_rebuild(*_args):
        nonlocal rebuilds
        rebuilds += 1
        if rebuilds == 1:
            entered.set()
            await release.wait()
        return True

    session.ui_manager.finish_disclosure_rebuild = finish_disclosure_rebuild
    ctx1, ctx2 = _ctx(), _ctx()

    first = asyncio.create_task(session.set_provider(ctx1, "openai-live"))
    await asyncio.wait_for(entered.wait(), 1.0)
    await asyncio.wait_for(session.set_provider(ctx2, "gemini-live"), 1.0)

    assert len(_replies(ctx2)) == 1 and IN_PROGRESS in _replies(ctx2)[0]
    factory_b.assert_not_called()
    release.set()
    await asyncio.wait_for(first, 1.0)

    assert session.ai_coordinator.active_ai_service_manager is a
    assert session.bot_state.active_ai_provider_name == "openai-live"
    assert session.switcher.switch_ticket is None
    assert session.flags.switching_provider is False
    mgr1.disconnect.assert_awaited_once()
    session.live.start_live_mode.assert_awaited_once_with(a)
    assert rebuilds == 1
    assert "Switched to 'OPENAI-LIVE'" in _replies(ctx1)[-1]
    assert not a.closed
    await session.cleanup()


@pytest.mark.asyncio
async def test_second_set_during_candidate_staging_is_rejected():
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    entered, release = asyncio.Event(), asyncio.Event()
    candidate = GatedTurnCandidate(entered, release)
    factory_b = MagicMock(return_value=FakeLive())
    session.ai_coordinator.provider_specs.update(
        {
            "gemini": spec("gemini", factory=lambda **_kw: candidate),
            "openai-live": spec("openai-live", factory=factory_b),
        }
    )
    ctx1, ctx2 = _ctx(), _ctx()

    first = asyncio.create_task(session.set_provider(ctx1, "gemini"))
    await asyncio.wait_for(entered.wait(), 1.0)
    await asyncio.wait_for(session.set_provider(ctx2, "openai-live"), 1.0)

    assert len(_replies(ctx2)) == 1 and IN_PROGRESS in _replies(ctx2)[0]
    factory_b.assert_not_called()
    release.set()
    await asyncio.wait_for(first, 1.0)
    assert session.ai_coordinator.active_ai_service_manager is candidate
    assert _replies(ctx1) == ["AI provider switched to 'GEMINI'."]
    assert session.switcher.switch_ticket is None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["invalid_name", "busy", "already_set", "connect_failure", "cancel_reason"]
)
async def test_ticket_released_on_every_exit(case):
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    factories = session.ai_coordinator.provider_specs
    factories["openai"] = spec("openai", factory=lambda **_kw: fake_turn_provider())
    target = "gemini"
    if case == "invalid_name":
        target = "nope"
    elif case == "busy":
        await session.handle_pushtotalk_reaction(1, True)
        assert session.bot_state.current_state is BotStateEnum.RECORDING
    elif case == "already_set":
        target = "openai"
    elif case == "connect_failure":
        failing = fake_turn_provider()
        failing.connect = AsyncMock(return_value=False)
        factories["gemini"] = spec("gemini", factory=lambda **_kw: failing)
    else:  # connect succeeds, but the socket is already closed at promotion
        closed = fake_turn_provider()
        closed.is_connected = lambda: False
        factories["gemini"] = spec("gemini", factory=lambda **_kw: closed)
    ctx = _ctx()

    await asyncio.wait_for(session.set_provider(ctx, target), 1.0)

    assert session.switcher.switch_ticket is None
    assert session.ai_coordinator.active_ai_service_manager is mgr1
    assert not any(IN_PROGRESS in r for r in _replies(ctx))
    if case == "busy":
        await session.handle_pushtotalk_reaction(1, False)
        await drain_turns(session)
    good = fake_turn_provider()
    factories["gemini-ok"] = spec(
        "gemini", name="gemini-ok", factory=lambda **_kw: good
    )
    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert session.ai_coordinator.active_ai_service_manager is good
    assert _replies(follow_up) == ["AI provider switched to 'GEMINI-OK'."]
    assert session.switcher.switch_ticket is None
    await session.cleanup()


@pytest.mark.asyncio
async def test_cancel_during_old_provider_dispose_does_not_wedge_later_switches():
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def parked_disconnect():
        entered.set()
        await release.wait()

    mgr1.disconnect = AsyncMock(side_effect=parked_disconnect)
    factories = session.ai_coordinator.provider_specs
    candidate, good = fake_turn_provider(), fake_turn_provider()
    factories["gemini"] = spec("gemini", factory=lambda **_kw: candidate)
    factories["gemini-ok"] = spec(
        "gemini", name="gemini-ok", factory=lambda **_kw: good
    )

    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini"))
    await asyncio.wait_for(entered.wait(), 1.0)  # promoted; disposing the old provider
    switch.cancel()
    with pytest.raises(asyncio.CancelledError):
        await switch
    assert session.ai_coordinator.active_ai_service_manager is candidate

    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert _replies(follow_up) == ["AI provider switched to 'GEMINI-OK'."]
    assert session.ai_coordinator.active_ai_service_manager is good
    await session.cleanup()


@pytest.mark.asyncio
async def test_disconnect_during_phase2_does_not_resurrect_turn_sink(monkeypatch):
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    await session.bot_state.set_active_ai_provider_name("openai-live")
    session.live.runtime = MagicMock()
    session.live.runtime.shutdown = AsyncMock()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    sink_cls = MagicMock()
    monkeypatch.setattr(turn_controller, "ManualControlSink", sink_cls)
    candidate = fake_turn_provider()
    session.ai_coordinator.provider_specs["openai"] = spec(
        "openai", factory=lambda **_kw: candidate
    )

    original_teardown = session.live.teardown_live_mode
    entered, release = asyncio.Event(), asyncio.Event()
    teardowns = 0

    async def teardown_live_mode():
        nonlocal teardowns
        teardowns += 1
        if teardowns == 1:
            entered.set()
            await release.wait()
        await original_teardown()

    session.live.teardown_live_mode = teardown_live_mode
    ctx = _ctx()

    switch = asyncio.create_task(session.set_provider(ctx, "openai"))
    await asyncio.wait_for(entered.wait(), 1.0)
    cleanup = session.start_cleanup()
    release.set()
    await asyncio.wait_for(switch, 1.0)
    await asyncio.wait_for(cleanup, 1.0)

    session.voice_connection.start_listening.assert_not_called()
    sink_cls.assert_not_called()
    assert session.turns.audio_sink is None
    assert session.live.runtime is None
    assert session.flags.switching_provider is False
    assert session.switcher.switch_ticket is None
    assert not any("switched" in r.lower() for r in _replies(ctx))


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_at", ["entry", "after_output"])
async def test_start_live_mode_returns_false_when_closed(closed_at, monkeypatch):
    session = await make_turn_session()
    sink = session.turns.audio_sink
    create_output_port = MagicMock()
    runtime_cls = MagicMock()
    monkeypatch.setattr(live_controller, "create_output_port", create_output_port)
    monkeypatch.setattr(live_controller, "LiveWindowRuntime", runtime_cls)

    async def ensure_output():
        session.flags.closed = True

    session.live.ensure_pcm_output_for_live = AsyncMock(side_effect=ensure_output)
    if closed_at == "entry":
        session.flags.closed = True

    assert await session.live.start_live_mode(FakeLive()) is False

    if closed_at == "entry":
        session.live.ensure_pcm_output_for_live.assert_not_awaited()
        sink.cleanup.assert_not_called()
    else:
        session.live.ensure_pcm_output_for_live.assert_awaited_once()
    create_output_port.assert_not_called()
    runtime_cls.assert_not_called()
    assert session.live.runtime is None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["returns_false", "raises"])
async def test_initialize_sink_failure_cleans_up_sink(failure, monkeypatch):
    session = await make_turn_session()
    session.turns.audio_sink = None
    sink_cls = MagicMock()
    monkeypatch.setattr(turn_controller, "ManualControlSink", sink_cls)
    if failure == "raises":
        session.voice_connection.start_listening = MagicMock(
            side_effect=RuntimeError("listen")
        )
    else:
        session.voice_connection.start_listening = MagicMock(return_value=False)

    assert await session.turns.initialize_sink() is False

    sink_cls.return_value.cleanup.assert_called_once_with()
    assert session.turns.audio_sink is None
    await session.cleanup()


@pytest.mark.asyncio
async def test_initialize_sink_refuses_after_close(monkeypatch):
    session = await make_turn_session()
    session.turns.audio_sink = None
    sink_cls = MagicMock()
    monkeypatch.setattr(turn_controller, "ManualControlSink", sink_cls)
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.flags.closed = True

    assert await session.turns.initialize_sink() is False

    sink_cls.assert_not_called()
    session.voice_connection.start_listening.assert_not_called()
    assert session.turns.audio_sink is None
    await session.cleanup()
