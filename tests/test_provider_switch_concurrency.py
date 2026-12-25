"""`/set` is serialized per session and never rebuilds capture after teardown began."""

import asyncio
import threading
from dataclasses import replace
from unittest.mock import ANY, AsyncMock, MagicMock

import discord
import pytest
import pytest_asyncio

from src.ai_services.interface import LiveProviderBase
from tests.support.fakes import FakeTurnManager
from tests.support.live_harness import LIVE_CAPS
from src.bot.session import live_controller, session_ui_manager, turn_controller
from src.bot.state import BotStateEnum
from src.audio import sinks, wakeword
from src.config.config import Config
from src.bot.session.context import GLOBAL_DETECTORS
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import LiveHealthNotice, LiveWindowStatus
from tests.support.sessions import (
    drain_turns,
    fake_turn_provider,
    flush_background,
    make_turn_session,
    make_guild_and_channel,
    wait_until,
)
from tests.support.providers import spec

IN_PROGRESS = "A provider switch is already in progress"


class FakeLive(LiveProviderBase):
    capabilities = LIVE_CAPS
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
    session.ai_coordinator.provider_specs["openai"] = spec("openai")
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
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
    assert "Privacy terms changed" in _replies(ctx1)[0]
    session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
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
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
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
    assert "Privacy terms changed" in _replies(follow_up)[0]
    session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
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
    factories["openai"] = spec("openai")
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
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
    blocked = _ctx()
    await session.set_provider(blocked, "gemini-ok")
    assert IN_PROGRESS in _replies(blocked)[0]
    release.set()
    await asyncio.wait_for(session.wait_quiescent(), 1)
    session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
    await session.handle_consent_reaction(1, True)
    token = session.bot_state.get_consent_token(1)
    assert token is not None

    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert _replies(follow_up) == ["AI provider switched to 'GEMINI-OK'."]
    assert session.bot_state.get_consent_token(1) == token
    session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
    assert session.ai_coordinator.active_ai_service_manager is good
    await session.cleanup()


@pytest.mark.asyncio
async def test_cross_vendor_turn_switch_rebuilds_card_and_releases_detector():
    session = await make_turn_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "gemini": spec("gemini", factory=lambda **_: fake_turn_provider()),
        }
    )
    _, _, channel, _, _ = make_guild_and_channel()
    assert await session.ui_manager.create(channel)
    old = session.ui_manager.standby_message
    assert "sent to OpenAI" in old.content
    sink = session.turns.audio_sink
    await session.handle_consent_reaction(1, True)
    first_token = session.bot_state.get_consent_token(1)
    assert first_token is not None and 1 in session.budget.resident
    memory = session.conversation_memory
    key = memory.key_for(session.guild.id, user_id=1, channel_id=7)
    memory.record_transcript_delta(key, "user", "private")
    ctx = _ctx()

    await session.set_provider(ctx, "gemini")
    assert "Privacy terms changed" in _replies(ctx)[0]
    assert not session.consent_registry.snapshot.grants and not memory
    old.delete.assert_awaited_once()
    new = session.ui_manager.standby_message
    assert new is not old and "Turn Privacy" in new.content
    assert "sent to Google Gemini" in new.content
    assert session.turns.audio_sink is sink
    sink.clear_all_users.assert_called_once_with()
    assert not session.budget.resident and (session.guild.id, 1) not in GLOBAL_DETECTORS

    await session.handle_consent_reaction(1, True)
    token = session.bot_state.get_consent_token(1)
    assert token is not None and token != first_token
    assert sink.add_user.call_count == 2 and 1 in session.budget.resident
    sink.add_user.assert_called_with(1, token, retired=ANY)
    await session.cleanup()


@pytest_asyncio.fixture
async def detector_session(monkeypatch):
    """Exercise real sink publication/removal locks with a cheap local model."""
    session = await make_turn_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "gemini": spec("gemini", factory=lambda **_: fake_turn_provider()),
        }
    )
    monkeypatch.setattr(sinks, "Model", MagicMock())
    monkeypatch.setattr(sinks, "snapshot_wake_word_model", lambda _: None)
    session.voice_connection.start_listening = MagicMock(return_value=True)
    assert await session.turns.initialize_sink()
    try:
        yield session
    finally:
        await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reader", "vendor"])
async def test_late_turn_loader_cannot_evict_replacement(detector_session, change):
    session = detector_session
    entered, release = threading.Event(), threading.Event()
    old_sink = session.turns.audio_sink

    def slow_first_load(**kwargs):
        if not entered.is_set():
            entered.set()
            release.wait(5)
        return MagicMock()

    sinks.Model.side_effect = slow_first_load
    prior = asyncio.create_task(session.handle_consent_reaction(1, True))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        first_token = session.bot_state.get_consent_token(1)
        if change == "reader":
            async with session.deps.lock:
                assert session.turns.restart_reader_locked()
            await session.deps.restore_detectors()
            assert session.turns.audio_sink is not old_sink
            assert session.bot_state.get_consent_token(1) == first_token
        else:
            await session.set_provider(_ctx(), "gemini")
            await session.handle_consent_reaction(1, True)
            assert session.turns.audio_sink is old_sink
            assert session.bot_state.get_consent_token(1) != first_token
        sink = session.turns.audio_sink
        token = session.bot_state.get_consent_token(1)
        assert token is not None and sink.has_user(1, token)
        assert not prior.done()
        release.set()
        await prior
        assert sink.has_user(1, token)
        assert session.budget.resident == {1}
        assert (session.guild.id, 1) in GLOBAL_DETECTORS
        assert not session.notices.send_notice.called

        if change == "reader":
            # Bulk eviction must clear even an actual detector missing from the ledger.
            extra = await session.bot_state.grant_consent(2)
            assert await asyncio.to_thread(sink.add_user, 2, extra)
            assert 2 not in session.budget.resident
            await session.set_provider(_ctx(), "gemini")
            assert not session.consent_registry.snapshot.grants
            assert sink.detector_count() == 0
            assert (
                not session.budget.resident
                and (session.guild.id, 1) not in GLOBAL_DETECTORS
            )
            await session.handle_consent_reaction(1, True)
            new_token = session.bot_state.get_consent_token(1)
            assert new_token is not None and new_token != first_token
            assert sink.has_user(1, new_token)
    finally:
        release.set()
        await prior


@pytest.mark.asyncio
async def test_stale_removal_cannot_delete_regrant_after_turn_switch(
    detector_session, monkeypatch
):
    session = detector_session
    sink = session.turns.audio_sink
    await session.handle_consent_reaction(1, True)
    first = session.bot_state.get_consent_token(1)
    assert first is not None and sink.has_user(1, first)
    entered, release = threading.Event(), threading.Event()
    remove = sink.remove_user

    def delayed_remove(uid, expected_token=None):
        entered.set()
        release.wait(5)
        remove(uid, expected_token=expected_token)

    monkeypatch.setattr(sink, "remove_user", delayed_remove)
    prior = asyncio.create_task(session.handle_consent_reaction(1, False))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert not session.consent_registry.snapshot.grants
        await session.set_provider(_ctx(), "gemini")
        assert session.turns.audio_sink is sink and not sink.has_user(1)
        await session.handle_consent_reaction(1, True)
        new = session.bot_state.get_consent_token(1)
        assert new is not None and new != first and sink.has_user(1, new)
        assert not prior.done()
        release.set()
        await prior
        assert sink.has_user(1, new) and not sink.has_user(1, first)
        assert session.budget.resident == {1}
        assert (session.guild.id, 1) in GLOBAL_DETECTORS
    finally:
        release.set()
        await prior


@pytest.mark.asyncio
@pytest.mark.parametrize("published", [False, True])
async def test_cancelled_turn_load_cannot_leave_untracked_detector(
    detector_session, monkeypatch, published
):
    session = detector_session
    sink = session.turns.audio_sink
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    add = sink.add_user

    def pause(**kwargs):
        entered.set()
        release.wait(5)
        return MagicMock()

    def tracked_add(*args, **kwargs):
        try:
            result = add(*args, **kwargs)
            if published:
                pause()
            return result
        finally:
            finished.set()

    if not published:
        sinks.Model.side_effect = pause
    monkeypatch.setattr(sink, "add_user", tracked_add)
    load = asyncio.create_task(session.handle_consent_reaction(1, True))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert sink.has_user(1) is published
        load.cancel()
        with pytest.raises(asyncio.CancelledError):
            await load
        await session.wait_quiescent()
        assert not session.budget.resident and not finished.is_set()
        release.set()
        assert await asyncio.to_thread(finished.wait, 2)
        assert not sink.has_user(1) and (session.guild.id, 1) not in GLOBAL_DETECTORS
        await session.turns.ensure_detector(1)
        assert sink.has_user(1) and 1 in session.budget.resident
    finally:
        release.set()
        await asyncio.gather(load, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["dispose", "rebuild", "dispose_then_cleanup"])
async def test_cancel_after_live_promotion_finishes_capture_and_disclosure(
    cancel_at, caplog
):
    caplog.set_level("INFO")
    old = fake_turn_provider()
    session = await make_turn_session(old)
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    candidate = FakeLive()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "openai-live": spec("openai-live", factory=lambda **_: candidate),
        }
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(*_):
        entered.set()
        await release.wait()
        return True

    if cancel_at != "rebuild":
        old.disconnect = AsyncMock(side_effect=pause)
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(
        side_effect=pause if cancel_at == "rebuild" else None, return_value=True
    )
    switch = asyncio.create_task(session.set_provider(_ctx(), "openai-live"))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert session.ai_coordinator.active_ai_service_manager is candidate
        switch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await switch
        assert session.flags.switching_provider
        if cancel_at == "dispose_then_cleanup":
            cleanup = session.start_cleanup()
            await asyncio.sleep(0)
            assert not cleanup.done()
            release.set()
            await asyncio.wait_for(cleanup, 1)
            old.aclose.assert_awaited_once()
            assert candidate.closed
            assert session.switcher.switch_ticket is None
            assert not session.task_registry.control
            session.voice_connection.start_listening.assert_not_called()
            return
        waiter = asyncio.create_task(session.wait_quiescent())
        await asyncio.sleep(0)
        assert not waiter.done()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        release.set()
        await asyncio.wait_for(session.wait_quiescent(), 1)
        assert "Provider switched to openai-live" in caplog.text
        assert "disclosure_changed=True capture_ok=True card_ok=True" in caplog.text
        assert session.turns.audio_sink is None
        assert session.live.runtime.provider is candidate
        assert session.live.ingress is not None
        session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
        old.aclose.assert_awaited_once()
        assert not session.flags.switching_provider
        assert session.switcher.switch_ticket is None
    finally:
        release.set()
        await session.cleanup()


@pytest.mark.asyncio
async def test_live_worker_load_failure_releases_budget_and_allows_retry(monkeypatch):
    session = await make_turn_session()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    model = MagicMock(side_effect=[RuntimeError("load failed"), MagicMock()])
    monkeypatch.setattr(wakeword, "Model", model)
    monkeypatch.setattr(wakeword, "snapshot_wake_word_model", lambda _: None)
    assert await session.live.start_live_mode(FakeLive())
    pool = session.live.wake_pool
    try:
        await session.handle_consent_reaction(1, True)
        await wait_until(lambda: session.notices.send_notice.await_count == 1)
        assert not pool.has_user(1)
        assert 1 not in session.budget.resident
        assert (session.guild.id, 1) not in GLOBAL_DETECTORS
        session.live.ensure_detector(1)
        await wait_until(lambda: model.call_count == 2)
        assert pool.has_user(1) and 1 in session.budget.resident
        assert (session.guild.id, 1) in GLOBAL_DETECTORS
    finally:
        await session.cleanup()
        await asyncio.to_thread(pool.join, 1)


@pytest.mark.asyncio
async def test_new_live_runtime_cues_and_reports_failures_again(monkeypatch):
    """Epochs restart per runtime: the old one's first call must not mute the new one's."""
    monkeypatch.setattr(Config, "LIVE_READY_CUE", True)
    session = await make_turn_session()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    output = MagicMock()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    session.voice_connection.audio_playback_manager = output
    active = LiveWindowStatus(
        state=LiveWindowState.ACTIVE,
        owner_user_id=1,
        owner_user_name="Alice",
        consent_source="ptt",
        session_id="s1",
        usage_seconds=None,
        pending_delegations=0,
        stored=False,
        disclosure_version="live.v1",
        stale_ptt_hint=False,
        window_epoch=1,
    )
    failed = LiveHealthNotice(1, "open_failed", "auth", user_id=1)
    try:
        for runtime in (1, 2):
            assert await session.live.start_live_mode(FakeLive())
            output.overlay_cue.reset_mock()
            for _ in range(2):  # Still deduplicated within one runtime.
                await session.live.on_status_change(active)
                await session.live.on_health(failed)
            await flush_background(session)
            output.overlay_cue.assert_called_once_with("live_start")
            for state in (LiveWindowState.CLOSING, LiveWindowState.STANDBY):
                await session.live.on_status_change(replace(active, state=state))
            assert [c.args for c in output.overlay_cue.call_args_list] == [
                ("live_start",),
                ("live_end",),
            ]
            # A call that never became ready ends silently.
            for state in (LiveWindowState.OPENING, LiveWindowState.CLOSING):
                await session.live.on_status_change(
                    replace(active, state=state, window_epoch=2)
                )
            assert output.overlay_cue.call_count == 2
            # An end missed during a voice drop is not played into the next call.
            await session.live.on_status_change(replace(active, window_epoch=3))
            await session.live.on_status_change(
                replace(active, state=LiveWindowState.OPENING, window_epoch=4)
            )
            assert output.overlay_cue.call_count == 3
            assert session.notices.send_notice.await_count == runtime
            await session.live.teardown_live_mode()
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_disconnect_during_phase2_does_not_resurrect_turn_sink(monkeypatch):
    mgr1 = fake_turn_provider()
    session = await make_turn_session(mgr1)
    await session.bot_state.set_active_ai_provider_name("openai-live")
    session.live.runtime = MagicMock(state=LiveWindowState.STANDBY)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ok", "second_seed_fails"])
async def test_click_on_the_new_card_counts_before_the_switch_command_ends(outcome):
    """The first reaction appears while the second one is still being added."""
    session = await make_turn_session()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.stop_listening = MagicMock()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "openai-live": spec("openai-live", factory=lambda **_: FakeLive()),
        }
    )
    seeding, release = asyncio.Event(), asyncio.Event()
    channel = MagicMock(id=5)

    async def seed(emoji):
        if emoji == Config.REACTION_TRIGGER_PTT:
            seeding.set()
            await release.wait()
            if outcome != "ok":
                raise discord.DiscordException("missing permission")

    card = MagicMock(id=43, channel=channel, add_reaction=seed, delete=AsyncMock())
    old = MagicMock(id=42, channel=channel, delete=AsyncMock())
    channel.send = AsyncMock(return_value=card)
    session.ui_manager.standby_message = old

    switch = asyncio.create_task(session.set_provider(_ctx(), "openai-live"))
    await asyncio.wait_for(seeding.wait(), 1)
    await session.handle_consent_reaction(1, True)
    assert session.bot_state.get_consented_user_ids() == {1}
    second = _ctx()
    await session.set_provider(second, "openai")
    assert _replies(second) == [IN_PROGRESS + ". Try again in a moment."]

    release.set()
    await asyncio.wait_for(switch, 1)
    kept = {1} if outcome == "ok" else set()
    assert session.bot_state.get_consented_user_ids() == kept
    assert session.flags.control_lost is (outcome != "ok")
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_switch_that_fails_after_consent_was_reset_ends_the_session():
    session = await make_turn_session()
    session.on_session_lost = MagicMock()
    coord = session.ai_coordinator
    coord.provider_specs["openai-live"] = spec(
        "openai-live", factory=lambda **_: FakeLive()
    )

    async def fail(*_):
        # A click now would be for the provider being replaced.
        await session.handle_consent_reaction(1, True)
        assert not session.consent_registry.snapshot.grants
        raise asyncio.CancelledError

    coord.promote_candidate_provider = fail
    with pytest.raises(asyncio.CancelledError):
        await session.set_provider(_ctx(), "openai-live")
    assert session.flags.control_lost and not session.flags.switching_provider
    session.on_session_lost.assert_called_once()
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("stalls", ["delete", "send", "reaction", "late_send"])
async def test_a_stalled_card_does_not_hold_shutdown_during_a_switch(
    monkeypatch, stalls
):
    monkeypatch.setattr(session_ui_manager, "DELETE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(session_ui_manager, "CREATE_TIMEOUT_S", 0.05)
    session = await make_turn_session()
    session.ai_coordinator.provider_specs["openai-live"] = spec(
        "openai-live", factory=lambda **_: FakeLive()
    )
    session.live.start_live_mode = AsyncMock(return_value=True)
    session.voice_connection.disconnect = AsyncMock()
    stalled = asyncio.Event()

    async def stall(*_):
        stalled.set()
        await asyncio.Event().wait()

    def step(name, result=None):
        return AsyncMock(
            side_effect=stall if stalls == name else None, return_value=result
        )

    card = MagicMock(add_reaction=step("reaction"), delete=AsyncMock())
    channel = MagicMock(send=step("send", card))
    if stalls == "late_send":

        async def send(_text):
            stalled.set()
            await wait_until(lambda: session.is_closed)
            return card

        channel.send = send
    session.ui_manager.standby_message = MagicMock(
        delete=step("delete"), channel=channel
    )
    switch = asyncio.create_task(session.set_provider(_ctx(), "openai-live"))
    await asyncio.wait_for(stalled.wait(), 1)
    await asyncio.wait_for(session.cleanup(), 1)
    await asyncio.wait_for(switch, 1)
    session.voice_connection.disconnect.assert_awaited_once()
    if stalls == "delete":
        channel.send.assert_not_awaited()  # No new card for a session that is gone.
    if stalls == "reaction":
        card.add_reaction.assert_awaited_once()
        card.delete.assert_awaited_once()  # The posted card does not stay behind.
    if stalls == "late_send":
        card.add_reaction.assert_not_awaited()
        card.delete.assert_awaited_once()


async def _connecting(monkeypatch):
    """A `/connect` whose status card can be held at each step."""
    session = await make_turn_session()
    session.guild.me = MagicMock()
    monkeypatch.setattr(
        session.notices, "check_permissions", AsyncMock(return_value=True)
    )
    session.ai_coordinator.ensure_connected = AsyncMock(return_value=True)
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.switcher.initialize_capture = AsyncMock(return_value=True)
    session.live.start_live_mode = AsyncMock(return_value=True)
    session.ai_coordinator.provider_specs["openai-live"] = spec(
        "openai-live", factory=lambda **_: FakeLive()
    )
    return session


@pytest.mark.asyncio
@pytest.mark.parametrize("held", ["send", "reaction"])
async def test_a_card_overtaken_by_a_switch_never_becomes_current(monkeypatch, held):
    """It names the old provider, so a click on it is not consent to the new one."""
    session = await _connecting(monkeypatch)
    reached, release = asyncio.Event(), asyncio.Event()
    cards = []

    async def hold(step, card):
        if held == step and card is cards[0]:
            reached.set()
            await release.wait()
        if step == "reaction" and card.delete.await_count:
            raise discord.DiscordException("unknown message")

    async def send(text):
        card = MagicMock(id=50 + len(cards), text=text, delete=AsyncMock())
        card.channel = channel
        card.add_reaction = lambda _emoji: hold("reaction", card)
        cards.append(card)
        await hold("send", card)
        return card

    channel = MagicMock(id=5, send=send)
    ctx = _ctx()
    ctx.channel = channel
    connect = asyncio.create_task(session.initialize_session(ctx))
    await asyncio.wait_for(reached.wait(), 1)
    await session.set_provider(_ctx(), "openai-live")
    release.set()
    assert await asyncio.wait_for(connect, 1)

    old, new = cards
    old.delete.assert_awaited_once()
    new.delete.assert_not_awaited()
    assert "OPENAI-LIVE" in new.text and "OPENAI-LIVE" not in old.text
    assert session.ui_manager.get_message_id() == new.id
    assert not session.flags.control_lost
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_card_that_could_not_be_finished_accepts_no_clicks(monkeypatch):
    session = await _connecting(monkeypatch)
    card = MagicMock(id=50, delete=AsyncMock())
    card.add_reaction = AsyncMock(side_effect=discord.DiscordException("forbidden"))
    ctx = _ctx()
    ctx.channel.send = AsyncMock(return_value=card)

    async def told(*_):
        await session.handle_consent_reaction(1, True)
        granted.append(session.bot_state.get_consented_user_ids())

    granted: list[set[int]] = []
    ctx.send = AsyncMock(side_effect=told)
    assert not await session.initialize_session(ctx)
    assert granted == [set()]
    await session.cleanup()
    card.delete.assert_awaited_once()
