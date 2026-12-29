"""`/set` is serialized per session and never refreshes capture after teardown began."""

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.ai_services.interface import LiveProvider
from src.audio import wakeword
from src.bot.session import live_controller
from src.bot.session.call_settings import LiveWindowState
from src.exceptions import ConfigurationError
from tests.support.live_harness import LIVE_CAPS, FakeProvider
from tests.support.live_sessions import live_session, open_call
from tests.support.providers import spec
from tests.support.sessions import (
    grant_token,
    make_guild_and_channel,
    make_session,
    wait_until,
)

IN_PROGRESS = "A switch is in progress"


class FakeLive(LiveProvider):
    capabilities = LIVE_CAPS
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

    prepare = session.ai_coordinator.prepare_candidate_provider

    async def stage(*args):
        entered.set()
        await release.wait()
        return await prepare(*args)

    session.ai_coordinator.prepare_candidate_provider = stage
    return entered, release


@pytest.mark.asyncio
async def test_second_set_during_phase2_is_rejected_and_first_completes():
    mgr1 = FakeLive()
    session = await make_session(mgr1)
    await session.bot_state.set_active_ai_provider_name("gemini-live")
    a = FakeLive()
    factory_b = MagicMock(return_value=FakeLive())
    session.ai_coordinator.provider_specs.update(
        {
            "openai-live": spec("openai-live", factory=lambda **_kw: a),
            "gemini-live": spec("gemini-live", factory=factory_b),
        }
    )
    session.live.start_live_mode = AsyncMock(return_value=True)
    entered, release = asyncio.Event(), asyncio.Event()
    refreshes = 0

    async def refresh_controls(*_args):
        nonlocal refreshes
        refreshes += 1
        if refreshes == 1:
            entered.set()
            await release.wait()
        return True

    session.ui_manager.refresh_controls = refresh_controls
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
    assert refreshes == 1
    assert "OpenAI" in _replies(ctx1)[-1]
    assert not a.closed
    await session.cleanup()


@pytest.mark.asyncio
async def test_second_set_during_candidate_staging_is_rejected():
    mgr1 = FakeLive()
    session = await make_session(mgr1)
    entered, release = hold_staging(session)
    session.ui_manager.refresh_controls = AsyncMock(return_value=True)
    candidate = FakeLive()
    factory_b = MagicMock(return_value=FakeLive())
    session.ai_coordinator.provider_specs.update(
        {
            "gemini-live": spec("gemini-live", factory=lambda **_kw: candidate),
            "openai-live": spec("openai-live", factory=factory_b),
        }
    )
    ctx1, ctx2 = _ctx(), _ctx()

    first = asyncio.create_task(session.set_provider(ctx1, "gemini-live"))
    await asyncio.wait_for(entered.wait(), 1.0)
    await asyncio.wait_for(session.set_provider(ctx2, "openai-live"), 1.0)

    assert len(_replies(ctx2)) == 1 and IN_PROGRESS in _replies(ctx2)[0]
    factory_b.assert_not_called()
    release.set()
    await asyncio.wait_for(first, 1.0)
    assert session.ai_coordinator.active_ai_service_manager is candidate
    assert "Pi off" in _replies(ctx1)[0]
    session.ui_manager.refresh_controls.assert_awaited_once()
    assert session.switcher.switch_ticket is None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["invalid_name", "already_set", "not_ready", "cancel_reason"]
)
async def test_ticket_released_on_every_exit(case):
    session, mgr1 = await live_session()
    factories = session.ai_coordinator.provider_specs
    session.ui_manager.refresh_controls = AsyncMock(return_value=True)
    factories["openai-live"] = spec("openai-live", factory=lambda **_kw: FakeLive())
    refused = FakeLive()
    factories["gemini-live"] = spec("gemini-live", factory=lambda **_kw: refused)
    target = "gemini-live"
    if case == "invalid_name":
        target = "nope"
    elif case == "already_set":
        target = "openai-live"
    elif case == "not_ready":
        refused.validate_ready = MagicMock(side_effect=ConfigurationError("no key"))
    else:  # The voice link was replaced while the candidate was being built.

        def factory(**_kw):
            session.flags.voice_epoch += 1
            return refused

        factories["gemini-live"] = spec("gemini-live", factory=factory)
    ctx = _ctx()

    await asyncio.wait_for(session.set_provider(ctx, target), 1.0)

    assert session.switcher.switch_ticket is None
    assert session.ai_coordinator.active_ai_service_manager is mgr1
    assert not any(IN_PROGRESS in r for r in _replies(ctx))
    assert refused.closed is (case in ("not_ready", "cancel_reason"))
    if case == "cancel_reason":
        assert "the session changed meanwhile" in _replies(ctx)[0]
    good = FakeLive()
    factories["gemini-ok"] = spec(
        "gemini-live", name="gemini-ok", factory=lambda **_kw: good
    )
    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert session.ai_coordinator.active_ai_service_manager is good
    assert "Pi off" in _replies(follow_up)[0]
    session.ui_manager.refresh_controls.assert_awaited_once()
    assert session.switcher.switch_ticket is None
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_call_started_while_staging_reconnects():
    session, provider = await live_session()
    entered, release = hold_staging(session)
    candidate = FakeProvider(session.consent_registry)
    session.ai_coordinator.provider_specs["gemini-live"] = spec(
        "gemini-live", factory=lambda **_: candidate
    )
    ctx = _ctx()
    switch = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
    await asyncio.wait_for(entered.wait(), 1.0)
    call = await open_call(session, provider)
    release.set()
    await switch

    assert "Reconnecting everyone" in _replies(ctx)[-1]
    assert session.ai_coordinator.active_ai_service_manager is candidate
    assert call.gated and set(session.consent_registry.snapshot.calls) == {1}
    await wait_until(lambda: candidate.pending)
    candidate.resolve_all()
    await wait_until(lambda: session.live.runtime.state is LiveWindowState.ACTIVE)
    await session.cleanup()


@pytest.mark.asyncio
async def test_revoke_during_staging_is_not_undone_by_the_switch():
    """The withdrawal wins at once, although the switch promotes afterwards."""
    session, provider = await live_session()
    session.ui_manager.refresh_controls = AsyncMock(return_value=True)
    await session.handle_consent_reaction(1, True)
    entered, release = hold_staging(session)
    candidate = FakeLive()
    session.ai_coordinator.provider_specs["gemini-live"] = spec(
        "gemini-live", factory=lambda **_kw: candidate
    )
    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini-live"))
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
    factories["openai-live"] = spec("openai-live")
    session.ui_manager.refresh_controls = AsyncMock(return_value=True)
    candidate, good = FakeLive(), FakeLive()
    factories["gemini-live"] = spec("gemini-live", factory=lambda **_kw: candidate)
    factories["gemini-ok"] = spec(
        "gemini-live", name="gemini-ok", factory=lambda **_kw: good
    )

    switch = asyncio.create_task(session.set_provider(_ctx(), "gemini-live"))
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
    session.ui_manager.refresh_controls.assert_awaited_once()
    await session.handle_consent_reaction(1, True)
    token = grant_token(session, 1)
    assert token is not None

    follow_up = _ctx()
    await asyncio.wait_for(session.set_provider(follow_up, "gemini-ok"), 1.0)
    assert "Pi off" in _replies(follow_up)[0]
    assert grant_token(session, 1) == token
    assert session.ui_manager.refresh_controls.await_count == 2
    assert session.ai_coordinator.active_ai_service_manager is good
    await session.cleanup()


@pytest.mark.asyncio
async def test_cross_vendor_switch_keeps_card_and_grant():
    session, _provider = await live_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai-live": spec("openai-live"),
            "gemini-live": spec("gemini-live", factory=lambda **_: FakeLive()),
        }
    )
    _, _, channel, _, _ = make_guild_and_channel()
    session.guild.get_member = lambda _: None
    assert await session.ui_manager.create(channel)
    old = session.ui_manager.standby_message
    assert "OpenAI" in old.content
    pool = session.live.wake_pool
    await session.handle_consent_reaction(1, True)
    first_token = grant_token(session, 1)
    assert first_token is not None and pool.has_user(1)
    memory = session.conversation_memory
    memory.current.record("user", "private")
    ctx = _ctx()

    await session.set_provider(ctx, "gemini-live")
    assert "Pi off" in _replies(ctx)[0]
    assert [line.text for line in memory.current.begin()] == ["private"]
    old.delete.assert_not_awaited()
    assert session.ui_manager.standby_message is old
    assert "Google Gemini" in session.ui_manager.get_message_content()
    assert grant_token(session, 1) == first_token
    assert session.live.wake_pool.has_user(1)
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
        session.notices.send_notice.assert_not_awaited()
    finally:
        release.set()
        pool = session.live.wake_pool
        await session.cleanup()
        await asyncio.to_thread(pool.join, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["dispose", "controls", "dispose_then_cleanup"])
async def test_cancel_after_live_promotion_finishes_capture_and_controls(
    cancel_at, caplog
):
    caplog.set_level("INFO")
    old = FakeLive()
    session = await make_session(old)
    candidate = FakeLive()
    session.ai_coordinator.provider_specs.update(
        {
            "openai-live": spec("openai-live"),
            "gemini-live": spec("gemini-live", factory=lambda **_: candidate),
        }
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause(*_):
        entered.set()
        await release.wait()
        return True

    if cancel_at != "controls":
        old.closing = pause
    session.ui_manager.refresh_controls = AsyncMock(
        side_effect=pause if cancel_at == "controls" else None, return_value=True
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
        assert "capture_ok=True" in caplog.text
        assert session.live.runtime.provider is candidate
        assert session.live.ingress is not None
        session.voice_connection.start_listening.assert_called_once()
        session.ui_manager.refresh_controls.assert_awaited_once()
        assert old.closed
        assert not session.flags.switching_provider
        assert session.switcher.switch_ticket is None
    finally:
        release.set()
        await session.cleanup()


@pytest.mark.asyncio
async def test_live_worker_load_failure_notifies_and_allows_retry(monkeypatch):
    session = await make_session()
    model = MagicMock(side_effect=[RuntimeError("load failed"), MagicMock()])
    monkeypatch.setattr(wakeword, "WakeWordModel", model)
    assert await session.live.start_live_mode(FakeLive())
    pool = session.live.wake_pool
    try:
        await session.handle_consent_reaction(1, True)
        await wait_until(lambda: session.notices.send_notice.await_count == 1)
        assert not pool.has_user(1)
        text = session.notices.send_notice.await_args.args[0]
        assert "can’t detect" in text
        session.live.ensure_detector(1)
        await wait_until(lambda: model.call_count == 2)
        assert pool.has_user(1)
    finally:
        await session.cleanup()
        await asyncio.to_thread(pool.join, 1)


@pytest.mark.asyncio
async def test_disconnect_during_phase2_does_not_restart_capture():
    session, _provider = await live_session()
    session.flags.reader_ok = False
    session.voice_connection.start_listening.reset_mock()
    session.ai_coordinator.provider_specs["gemini-live"] = spec(
        "gemini-live", factory=lambda **_kw: FakeLive()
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

    switch = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
    await asyncio.wait_for(entered.wait(), 1.0)
    cleanup = session.start_cleanup()
    release.set()
    await asyncio.wait_for(switch, 1.0)
    await asyncio.wait_for(cleanup, 1.0)

    session.voice_connection.start_listening.assert_not_called()
    assert session.live.runtime is None and session.live.ingress is None
    assert session.flags.switching_provider is False
    assert session.switcher.switch_ticket is None
    assert not any("· pi " in r.lower() for r in _replies(ctx))


@pytest.mark.asyncio
async def test_start_live_mode_refuses_after_close(monkeypatch):
    session = await make_session()
    runtime_cls = MagicMock()
    monkeypatch.setattr(live_controller, "CallDesk", runtime_cls)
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
    assert (live.runtime, live.ingress, live.wake_pool, live.mixer) == (None,) * 4
    assert not session.reader_ok
    await session.cleanup()


async def _connecting(monkeypatch):
    """A `/connect` whose status card can be held at each step."""
    session = await make_session()
    await session.bot_state.set_active_ai_provider_name("gemini-live")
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
async def test_a_card_overtaken_by_a_switch_stays_current(monkeypatch, held):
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
        card = MagicMock(
            id=50 + len(cards), text=text, delete=AsyncMock(), edit=AsyncMock()
        )
        card.channel = channel
        card.add_reaction = lambda _emoji: hold("reaction", card)
        card.remove_reaction = AsyncMock()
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

    (card,) = cards
    card.delete.assert_not_awaited()
    assert "OpenAI Live" in session.ui_manager.get_message_content()
    assert session.ui_manager.get_message_id() == card.id
    assert not session.flags.control_lost
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_card_that_could_not_be_finished_accepts_no_clicks(monkeypatch):
    session = await _connecting(monkeypatch)
    card = MagicMock(id=50, delete=AsyncMock())
    card.add_reaction = AsyncMock(side_effect=discord.DiscordException("forbidden"))
    ctx = _ctx()
    ctx.channel.send = AsyncMock(return_value=card)

    async def told(*_, **__):
        await session.handle_consent_reaction(1, True)
        granted.append(session.bot_state.get_consented_user_ids())

    granted: list[set[int]] = []
    ctx.send = AsyncMock(side_effect=told)
    assert not await session.initialize_session(ctx)
    assert granted == [set()]
    await session.cleanup()
    card.delete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step", ["prepare_candidate_provider", "set_active_ai_provider_name"]
)
async def test_agreeing_during_staging_counts_for_the_new_vendor(step):
    session, _provider = await live_session()
    session.ai_coordinator.provider_specs.update(
        {
            "openai-live": spec("openai-live", factory=lambda **_: FakeLive()),
            "gemini-live": spec("gemini-live", factory=lambda **_: FakeLive()),
        }
    )
    consent = session.consent_registry
    target = (
        session.ai_coordinator
        if step == "prepare_candidate_provider"
        else session.bot_state
    )
    original = getattr(target, step)
    clicks = []

    async def with_a_click(*args):
        click = asyncio.create_task(session.handle_consent_reaction(1, True))
        clicks.append(click)
        await asyncio.wait({click}, timeout=0.05)  # It may need the session's lock.
        return await original(*args)

    setattr(target, step, with_a_click)
    await session.set_provider(_ctx(), "gemini-live")
    await asyncio.gather(*clicks)
    assert set(consent.snapshot.grants) == {1}
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("restarts", [True, False])
async def test_a_switch_keeps_the_conversation_even_if_capture_cannot_restart(restarts):
    session, _provider = await live_session()
    session.flags.reader_ok = False
    session.voice_connection.start_listening.reset_mock()
    session.ai_coordinator.provider_specs["gemini-live"] = spec(
        "gemini-live", factory=lambda **_: FakeLive()
    )
    memory = session.conversation_memory
    memory.current.record("user", "earlier")
    session.voice_connection.start_listening.return_value = restarts
    await session.set_provider(_ctx(), "gemini-live")
    session.voice_connection.start_listening.assert_called_once()
    assert session.ai_coordinator.active_spec.name == "gemini-live"
    assert (session.live.runtime is not None) is restarts
    assert memory.current
    await session.cleanup()
