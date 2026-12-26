"""`/set` is serialized per session and never rebuilds capture after teardown began."""

import asyncio
import threading
from dataclasses import replace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.ai_services.interface import LiveProvider
from src.audio import wakeword
from src.bot.session import live_controller, session_ui_manager
from src.bot.session.context import GLOBAL_DETECTORS
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import LiveHealthNotice, LiveWindowStatus
from src.config.config import Config
from src.exceptions import ConfigurationError
from tests.support.live_harness import MANUAL_CAPS
from tests.support.live_sessions import live_session, open_call
from tests.support.providers import spec
from tests.support.sessions import (
    grant_token,
    make_guild_and_channel,
    make_session,
    wait_until,
)

IN_PROGRESS = "A provider switch is already in progress"


class FakeLive(LiveProvider):
    capabilities = MANUAL_CAPS
    processing_audio_format = (24000, 1)
    response_audio_format = (24000, 1)

    def __init__(self, **_):
        self.closed = False
        self.suppress_callbacks = MagicMock()
        self.closing = AsyncMock()

    async def open_window(self, **_):
        raise AssertionError("not opened in this test")

    def validate_ready(self):
        pass

    def config_fingerprint(self):
        return "fp"

    async def aclose(self):
        await self.closing()
        self.closed = True


def _ctx():
    ctx = MagicMock()
    ctx.send = AsyncMock()
    return ctx


def _replies(ctx) -> list[str]:
    return [c.args[0] for c in ctx.send.await_args_list]


def hold_staging(session) -> tuple[asyncio.Event, asyncio.Event]:
    """Park the next `/set` off-lock, before its candidate exists."""
    entered, release = asyncio.Event(), asyncio.Event()

    async def preflight(_preferences):
        entered.set()
        await release.wait()

    session.ai_coordinator.preflight = preflight
    return entered, release


@pytest.mark.asyncio
async def test_second_set_during_phase2_is_rejected_and_first_completes():
    mgr1 = FakeLive()
    session = await make_session(mgr1)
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
    assert mgr1.closed
    session.live.start_live_mode.assert_awaited_once_with(a)
    assert rebuilds == 1
    assert "Switched to 'OPENAI-LIVE'" in _replies(ctx1)[-1]
    assert not a.closed
    await session.cleanup()


@pytest.mark.asyncio
async def test_second_set_during_candidate_staging_is_rejected():
    mgr1 = FakeLive()
    session = await make_session(mgr1)
    entered, release = hold_staging(session)
    session.ai_coordinator.provider_specs["openai"] = spec("openai")
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    candidate = FakeLive()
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
    "case", ["invalid_name", "busy", "already_set", "not_ready", "cancel_reason"]
)
async def test_ticket_released_on_every_exit(case):
    session, mgr1 = await live_session()
    factories = session.ai_coordinator.provider_specs
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    factories["openai"] = spec("openai", factory=lambda **_kw: FakeLive())
    refused = FakeLive()
    factories["gemini"] = spec("gemini", factory=lambda **_kw: refused)
    target = "gemini"
    if case == "invalid_name":
        target = "nope"
    elif case == "busy":
        await open_call(session, mgr1)
    elif case == "already_set":
        target = "openai"
    elif case == "not_ready":
        refused.validate_ready = MagicMock(side_effect=ConfigurationError("no key"))
    else:  # The voice link was replaced while the candidate was being built.

        def factory(**_kw):
            session.flags.voice_epoch += 1
            return refused

        factories["gemini"] = spec("gemini", factory=factory)
    ctx = _ctx()

    await asyncio.wait_for(session.set_provider(ctx, target), 1.0)

    assert session.switcher.switch_ticket is None
    assert session.ai_coordinator.active_ai_service_manager is mgr1
    assert not any(IN_PROGRESS in r for r in _replies(ctx))
    assert refused.closed is (case in ("not_ready", "cancel_reason"))
    if case == "busy":
        assert "Finish the current call" in _replies(ctx)[0]
        await session.handle_pushtotalk_reaction(1, False)
        runtime = session.live.runtime
        await wait_until(lambda: runtime.state is LiveWindowState.STANDBY)
        await session.wait_quiescent()
    if case == "cancel_reason":
        assert "the session changed meanwhile" in _replies(ctx)[0]
    good = FakeLive()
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
async def test_a_call_started_while_staging_cancels_the_switch():
    session, provider = await live_session()
    entered, release = hold_staging(session)
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **_kw: FakeLive()
    )
    ctx = _ctx()
    switch = asyncio.create_task(session.set_provider(ctx, "gemini"))
    await asyncio.wait_for(entered.wait(), 1.0)
    call = await open_call(session, provider)
    release.set()
    await switch

    assert "Provider switch cancelled: a call started meanwhile" in _replies(ctx)[-1]
    assert session.ai_coordinator.active_ai_service_manager is provider
    assert not call.gated
    await session.cleanup()


@pytest.mark.asyncio
async def test_revoke_during_staging_is_not_undone_by_the_switch():
    """The withdrawal wins at once, although the switch promotes afterwards."""
    session, provider = await live_session()
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    await session.handle_consent_reaction(1, True)
    entered, release = hold_staging(session)
    candidate = FakeLive()
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **_kw: candidate
    )
    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini"))
    await asyncio.wait_for(entered.wait(), 1.0)
    assert not session.deps.lock.locked()
    async with session.deps.lock:
        revoke = asyncio.create_task(session.handle_consent_reaction(1, False))
        await asyncio.sleep(0)
        assert not session.consent_registry.snapshot.grants
        assert not session.live.wake_pool.has_user(1)
    await revoke
    release.set()
    await switch
    assert session.ai_coordinator.active_ai_service_manager is candidate
    assert not session.consent_registry.snapshot.grants
    assert not provider.calls
    await session.cleanup()


@pytest.mark.asyncio
async def test_cancel_during_old_provider_dispose_does_not_wedge_later_switches():
    mgr1 = FakeLive()
    session = await make_session(mgr1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def parked_close():
        entered.set()
        await release.wait()

    mgr1.closing = parked_close
    factories = session.ai_coordinator.provider_specs
    factories["openai"] = spec("openai")
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(return_value=True)
    candidate, good = FakeLive(), FakeLive()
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
    token = grant_token(session, 1)
    assert token is not None

    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert _replies(follow_up) == ["AI provider switched to 'GEMINI-OK'."]
    assert grant_token(session, 1) == token
    session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
    assert session.ai_coordinator.active_ai_service_manager is good
    await session.cleanup()


@pytest.mark.asyncio
async def test_cross_vendor_switch_rebuilds_card_and_releases_detector():
    session, _provider = await live_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "gemini": spec("gemini", factory=lambda **_: FakeLive()),
        }
    )
    _, _, channel, _, _ = make_guild_and_channel()
    assert await session.ui_manager.create(channel)
    old = session.ui_manager.standby_message
    assert "audio goes to OpenAI" in old.content
    pool = session.live.wake_pool
    await session.handle_consent_reaction(1, True)
    first_token = grant_token(session, 1)
    assert first_token is not None and pool.has_user(1)
    assert 1 in session.budget.resident
    memory = session.conversation_memory
    memory.current.record("user", "private", speakers=[1])
    ctx = _ctx()

    await session.set_provider(ctx, "gemini")
    assert "Privacy terms changed" in _replies(ctx)[0]
    assert not session.consent_registry.snapshot.grants
    assert [line.text for line in memory.current.lines] == ["private"]
    assert not session.consent_registry.snapshot.agreed
    old.delete.assert_awaited_once()
    new = session.ui_manager.standby_message
    assert new is not old and "audio goes to Google Gemini" in new.content
    assert session.live.wake_pool is not pool and not pool.has_user(1)
    assert not session.budget.resident and (session.guild.id, 1) not in GLOBAL_DETECTORS

    await session.handle_consent_reaction(1, True)
    token = grant_token(session, 1)
    assert token is not None and token != first_token
    assert session.live.wake_pool.has_user(1) and 1 in session.budget.resident
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["reader", "grant"])
async def test_late_loader_failure_cannot_evict_its_replacement(monkeypatch, change):
    entered, release = threading.Event(), threading.Event()

    def load(_path):
        if entered.is_set():
            return MagicMock()
        entered.set()
        release.wait(5)
        raise RuntimeError("load failed")

    model = MagicMock(side_effect=load)
    monkeypatch.setattr(wakeword, "WakeWordModel", model)
    session, _provider = await live_session()
    old = session.live.wake_pool
    try:
        await session.handle_consent_reaction(1, True)
        assert await asyncio.to_thread(entered.wait, 2)
        if change == "reader":
            session.flags.reader_ok = False
            async with session.deps.lock:
                assert session.live.restore_capture_locked()
            session.deps.restore_detectors()
            assert session.live.wake_pool is not old
        else:
            await session.handle_consent_reaction(1, False)
            await session.handle_consent_reaction(1, True)
        release.set()
        await wait_until(lambda: model.call_count == 2)
        if change == "reader":
            await asyncio.to_thread(old.join, 2)
        await asyncio.sleep(0.02)
        assert session.live.wake_pool.has_user(1)
        assert session.budget.resident == {1}
        assert (session.guild.id, 1) in GLOBAL_DETECTORS
        session.notices.send_notice.assert_not_awaited()
    finally:
        release.set()
        pool = session.live.wake_pool
        await session.cleanup()
        await asyncio.to_thread(pool.join, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["dispose", "rebuild", "dispose_then_cleanup"])
async def test_cancel_after_live_promotion_finishes_capture_and_disclosure(
    cancel_at, caplog
):
    caplog.set_level("INFO")
    old = FakeLive()
    session = await make_session(old)
    candidate = FakeLive()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "gemini-live": spec("gemini-live", factory=lambda **_: candidate),
        }
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(*_):
        entered.set()
        await release.wait()
        return True

    if cancel_at != "rebuild":
        old.closing = pause
    session.ui_manager.finish_disclosure_rebuild = AsyncMock(
        side_effect=pause if cancel_at == "rebuild" else None, return_value=True
    )
    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini-live"))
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
            assert old.closed and candidate.closed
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
        assert "Provider switched to gemini-live" in caplog.text
        assert "disclosure_changed=True capture_ok=True card_ok=True" in caplog.text
        assert session.live.runtime.provider is candidate
        assert session.live.ingress is not None
        session.ui_manager.finish_disclosure_rebuild.assert_awaited_once()
        assert old.closed
        assert not session.flags.switching_provider
        assert session.switcher.switch_ticket is None
    finally:
        release.set()
        await session.cleanup()


@pytest.mark.asyncio
async def test_live_worker_load_failure_releases_budget_and_allows_retry(monkeypatch):
    session = await make_session()
    model = MagicMock(side_effect=[RuntimeError("load failed"), MagicMock()])
    monkeypatch.setattr(wakeword, "WakeWordModel", model)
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
    session = await make_session()
    output = MagicMock()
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
            await session.wait_quiescent()
            output.overlay_cue.assert_called_once_with("live_start")
            for state in (LiveWindowState.CLOSING, LiveWindowState.STANDBY):
                await session.live.on_status_change(
                    replace(
                        active, state=state, owner_user_id=None, owner_user_name=None
                    )
                )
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
            # A takeover already has its speaker before the old socket closes.
            await session.live.on_status_change(replace(active, window_epoch=4))
            await session.live.on_status_change(
                replace(
                    active,
                    state=LiveWindowState.CLOSING,
                    window_epoch=4,
                    owner_user_id=2,
                    owner_user_name="Bob",
                )
            )
            assert output.overlay_cue.call_count == 4
            assert session.notices.send_notice.await_count == runtime
            await session.live.teardown_live_mode()
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_disconnect_during_phase2_does_not_restart_capture():
    session, _provider = await live_session()
    session.voice_connection.start_listening.reset_mock()
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **_kw: FakeLive()
    )
    original_teardown = session.live.teardown_live_mode
    entered, release = asyncio.Event(), asyncio.Event()

    async def teardown_live_mode():
        if not entered.is_set():
            entered.set()
            await release.wait()
        await original_teardown()

    session.live.teardown_live_mode = teardown_live_mode
    ctx = _ctx()

    switch = asyncio.create_task(session.set_provider(ctx, "gemini"))
    await asyncio.wait_for(entered.wait(), 1.0)
    cleanup = session.start_cleanup()
    release.set()
    await asyncio.wait_for(switch, 1.0)
    await asyncio.wait_for(cleanup, 1.0)

    session.voice_connection.start_listening.assert_not_called()
    assert session.live.runtime is None and session.live.ingress is None
    assert session.flags.switching_provider is False
    assert session.switcher.switch_ticket is None
    assert not any("switched" in r.lower() for r in _replies(ctx))


@pytest.mark.asyncio
async def test_start_live_mode_refuses_after_close(monkeypatch):
    session = await make_session()
    runtime_cls = MagicMock()
    monkeypatch.setattr(live_controller, "LiveWindowRuntime", runtime_cls)
    session.flags.closed = True

    assert await session.live.start_live_mode(FakeLive()) is False

    session.voice_connection.start_listening.assert_not_called()
    runtime_cls.assert_not_called()
    assert session.live.runtime is None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["returns_false", "raises"])
async def test_failed_capture_start_leaves_nothing_behind(failure):
    session = await make_session()
    session.voice_connection.start_listening = MagicMock(
        return_value=False,
        side_effect=RuntimeError("listen") if failure == "raises" else None,
    )

    assert await session.live.start_live_mode(FakeLive()) is False

    live = session.live
    assert (live.runtime, live.ingress, live.wake_pool, live.pump) == (None,) * 4
    assert not session.reader_ok
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["ok", "second_seed_fails"])
async def test_click_on_the_new_card_counts_before_the_switch_command_ends(outcome):
    """The first reaction appears while the second one is still being added."""
    session = await make_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "gemini": spec("gemini", factory=lambda **_: FakeLive()),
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

    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini"))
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
    session = await make_session()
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
    session = await make_session()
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
    session = await make_session()
    session.guild.me = MagicMock()
    monkeypatch.setattr(
        session.notices, "check_permissions", AsyncMock(return_value=True)
    )
    session.ai_coordinator.ensure_ready = AsyncMock(return_value=True)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["release", "clear"])
async def test_a_press_that_ends_during_the_handoff_leaves_no_permit(how):
    """Same vendor and terms: consent survives, and no runtime exists meanwhile."""
    session, provider = await live_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai"),
            "openai-live": spec(
                "openai-live", factory=lambda **_: FakeLive(), manual_turns=True
            ),
        }
    )
    await open_call(session, provider)
    session.live.runtime.hangup()  # The reaction, and with it the permit, stays.
    await session.live.runtime.wait_idle()
    await session.wait_quiescent()
    assert session.consent_registry.snapshot.permits
    start = session.live.start_live_mode

    async def start_live_mode(candidate):
        assert session.live.runtime is None
        if how == "release":
            await session.handle_pushtotalk_reaction(1, False)
        else:
            await session.handle_reactions_cleared("ptt")
        return await start(candidate)

    session.live.start_live_mode = start_live_mode
    ctx = _ctx()
    await session.set_provider(ctx, "openai-live")
    assert _replies(ctx) == ["AI provider switched to 'OPENAI-LIVE'."]
    assert not session.consent_registry.snapshot.permits
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step", ["prepare_candidate_provider", "promote_candidate_provider"]
)
@pytest.mark.parametrize("target", ["gemini", "openai"])
async def test_agreeing_during_a_switch_never_counts_for_the_next_vendor(step, target):
    session, _provider = await live_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai": spec("openai", factory=lambda **_: FakeLive()),
            "gemini": spec("gemini", factory=lambda **_: FakeLive()),
        }
    )
    consent = session.consent_registry
    original = getattr(session.ai_coordinator, step)
    clicks = []

    async def with_a_click(*args):
        click = asyncio.create_task(session.handle_consent_reaction(1, True))
        clicks.append(click)
        await asyncio.wait({click}, timeout=0.05)  # It may need the session's lock.
        return await original(*args)

    setattr(session.ai_coordinator, step, with_a_click)
    await session.set_provider(_ctx(), target)
    await asyncio.gather(*clicks)
    # The same vendor and terms: the click counts, unless it came too late.
    counts = target == "openai" and step == "prepare_candidate_provider"
    assert consent.snapshot.agreed == ({1} if counts else set())
    assert set(consent.snapshot.grants) == consent.snapshot.agreed
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("restarts", [True, False])
async def test_a_switch_that_cannot_listen_again_keeps_no_conversation(restarts):
    """Nobody would end it after the long pause."""
    session, _provider = await live_session()
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=lambda **_: FakeLive()
    )
    memory = session.conversation_memory
    memory.current.record("user", "earlier", speakers=[1])
    session.voice_connection.start_listening.return_value = restarts
    await session.set_provider(_ctx(), "gemini")
    assert session.ai_coordinator.active_spec.name == "gemini"
    assert (session.live.runtime is not None) is restarts
    assert bool(memory.current) is restarts
    await session.cleanup()
