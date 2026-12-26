"""Session safety contracts: fault-injected consent, teardown and links."""

import asyncio
import os
import signal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

import main as main_module
from src.ai_services.registry import PROVIDERS
from src.audio import wakeword
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session import session_ui_manager
from src.bot.session.context import GLOBAL_DETECTORS
from src.bot.session.guild_session import GuildSession
from src.bot.session.notices import escape_inline
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.core.consent import ConsentRegistry, live_disclosure
from tests.support import probe
from tests.support.ingress import write
from tests.support.live_harness import FakeProvider
from tests.support.live_sessions import live_session, open_call
from tests.support.providers import spec
from tests.support.sessions import make_session, wait_until

MARKER = "PRIVATE_UTTERANCE"


@pytest.mark.asyncio
async def test_offline_switch_and_same_provider_recovery(caplog):
    session, _provider = await live_session()
    ctx = AsyncMock()
    new = FakeProvider(session.consent_registry)
    factory = MagicMock(return_value=new)
    session.ai_coordinator.provider_specs["openai"] = spec("openai", factory=factory)
    await session.bot_state.enter_connection_error_state()
    session.voice_connection.is_connected.return_value = False
    await session.set_provider(ctx, "openai")
    factory.assert_not_called()
    session.voice_connection.is_connected.return_value = True
    factory.side_effect = ValueError(MARKER)
    await session.set_provider(ctx, "openai")
    assert MARKER not in caplog.text + str(ctx.send.await_args_list)
    assert "Reference" in str(ctx.send.await_args)
    factory.side_effect = None
    await session.set_provider(ctx, "openai")
    assert session.ai_coordinator.active_ai_service_manager is new
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,ends",
    [
        ([(7, 8)], True),
        ([(7, None), (None, 8)], True),
        ([(7, None), (None, 7)], False),
    ],
    ids=["A-B", "A-disc-B", "A-disc-A"],
)
async def test_channel_isolation(path, ends):
    """X03: only a return to the origin channel keeps the session."""
    session, provider = await live_session()
    grant = session.consent_registry.grant(1)
    call = await open_call(session, provider)
    results = [await session.handle_voice_connection_update(*hop) for hop in path]
    assert results[:-1] == [False] * (len(path) - 1)
    assert results[-1] is ends
    assert call.gated
    await session.wait_quiescent()
    if ends:
        assert session.flags.control_lost
        assert not session.consent_registry.snapshot.grants
        session.voice_connection.stop_playback.assert_called()
    else:
        assert session.bot_state.current_state == BotStateEnum.STANDBY
        assert session.consent_registry.snapshot.grants[1] is grant
    await session.cleanup()


def cog_with(session, guild_id=1):
    bot = MagicMock()
    bot.user.id = 99
    cog = VoiceCog(bot, {})
    cog._sessions[guild_id] = session
    return cog


def mock_session(**kwargs):
    session = MagicMock(spec=GuildSession)
    session.cleanup = AsyncMock()
    session.send_notice = AsyncMock()
    session.is_closed = False
    session.ui_manager = SimpleNamespace(channel_id=5, parent_channel_id=4)
    session.notices = MagicMock()
    for key, value in kwargs.items():
        setattr(session, key, value)
    return session


@pytest.mark.asyncio
async def test_cog_ends_session_when_moved_to_another_channel():
    session = mock_session(handle_voice_connection_update=AsyncMock(return_value=True))
    cog = cog_with(session)
    member = SimpleNamespace(id=99, guild=SimpleNamespace(id=1))
    await cog.on_voice_state_update(
        member,
        SimpleNamespace(channel=SimpleNamespace(id=7)),
        SimpleNamespace(channel=SimpleNamespace(id=8)),
    )
    assert 1 not in cog._sessions
    session.cleanup.assert_awaited_once()
    assert "moved out" in session.send_notice.await_args.args[0]
    assert not probe.cog_disconnect_timers(cog)


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["channel", "parent", "thread", "guild", "other"])
async def test_control_plane_loss_fails_closed(event):
    """X04: deleting the status channel/thread or losing the guild ends the session."""
    session = mock_session()
    cog = cog_with(session)
    guild = SimpleNamespace(id=1)
    if event in ("channel", "parent", "other"):
        cid = {"channel": 5, "parent": 4, "other": 6}[event]
        await cog.on_guild_channel_delete(SimpleNamespace(id=cid, guild=guild))
    elif event == "thread":
        await cog.on_raw_thread_delete(SimpleNamespace(guild_id=1, thread_id=5))
    else:
        await cog.on_guild_unavailable(guild)
    if event == "other":
        assert cog._sessions[1] is session
        session.fence_control_lost.assert_not_called()
    else:
        session.fence_control_lost.assert_called_once()
        session.cleanup.assert_awaited_once()
        assert 1 not in cog._sessions


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [discord.NotFound, discord.Forbidden])
async def test_status_edit_loss_fails_closed(error):
    session = await make_session()
    cog = cog_with(session)
    ended = asyncio.get_running_loop().create_future()
    session.on_session_lost = lambda reason: ended.set_result(
        cog._request_end(1, session, reason)
    )
    response = SimpleNamespace(status=404, reason="x")
    message = MagicMock()
    message.edit = AsyncMock(side_effect=error(response, "gone"))
    message.delete = AsyncMock()
    session.ui_manager.standby_message = message
    session.ui_manager.start()
    session.ui_manager.schedule_update()
    await asyncio.wait_for(await asyncio.wait_for(ended, 1), 1)
    assert session.flags.control_lost
    assert 1 not in cog._sessions
    assert session.is_cleaned_up
    assert message.edit.await_count == (2 if error is discord.Forbidden else 1)


@pytest.mark.asyncio
async def test_failed_status_edit_is_retried_without_another_event(monkeypatch):
    monkeypatch.setattr(session_ui_manager, "EDIT_RETRY_S", 0.01)
    session = await make_session()
    message = MagicMock(delete=AsyncMock())
    message.edit = AsyncMock(side_effect=[TimeoutError, TimeoutError, None])
    session.ui_manager.standby_message = message
    session.ui_manager.start()
    session.ui_manager.schedule_update()
    await asyncio.sleep(0.1)
    assert message.edit.await_count == 3

    message.edit.side_effect = TimeoutError
    session.ui_manager.schedule_update()
    await asyncio.sleep(0.005)
    await session.cleanup()
    edits = message.edit.await_count
    await asyncio.sleep(0.05)
    assert message.edit.await_count == edits


@pytest.fixture
def wake_models(monkeypatch):
    """Cheap wake-word models. A test may make a load fail."""
    model = MagicMock(side_effect=lambda _: MagicMock())
    monkeypatch.setattr(wakeword, "WakeWordModel", model)
    return model


@pytest.mark.asyncio
async def test_out_of_channel_grants_load_no_detectors(wake_models):
    """X10/C5: consent is cheap; detectors load only for in-channel users."""
    session, _provider = await live_session()
    pool = session.live.wake_pool
    for user_id in range(100, 150):
        await session.handle_consent_reaction(user_id, True)
    assert len(session.bot_state.get_consented_user_ids()) == 50
    assert pool.detector_count() == 0
    await session.handle_consent_reaction(1, True)
    assert pool.has_user(1)
    channel = session.voice_connection.current_channel()
    member = SimpleNamespace(id=1)
    await session.handle_member_voice_update(
        member, SimpleNamespace(channel=channel), SimpleNamespace(channel=None)
    )
    assert not pool.has_user(1) and not GLOBAL_DETECTORS
    await session.handle_member_voice_update(
        member, SimpleNamespace(channel=None), SimpleNamespace(channel=channel)
    )
    assert pool.has_user(1)
    await session.handle_consent_reaction(1, False)
    assert pool.detector_count() == 0 and not session.budget.resident
    await session.cleanup()


@pytest.mark.asyncio
async def test_detector_budgets(monkeypatch, wake_models):
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_PER_GUILD", 2)
    monkeypatch.setattr(Config, "MAX_WAKE_WORD_DETECTORS_GLOBAL", 3)
    users = {uid: None for uid in range(1, 6)}
    sessions = []
    for guild_id in (1, 2):
        session, _provider = await live_session()
        session.guild.id = guild_id
        session.voice_connection.current_channel.return_value = SimpleNamespace(
            id=7, voice_states=users
        )
        session.notices.send_notice = AsyncMock()
        sessions.append(session)
    first, second = sessions
    for uid in (1, 2, 3):
        await first.handle_consent_reaction(uid, True)
    assert first.budget.resident == {1, 2}  # Per-guild cap of 2.
    await first.wait_quiescent()
    (notice,) = first.notices.send_notice.await_args_list  # Only the third is told.
    assert "User 3: I can't listen" in notice.args[0]
    for uid in (3, 4):
        await second.handle_consent_reaction(uid, True)
    assert second.budget.resident == {3}  # Global cap of 3.
    assert len(GLOBAL_DETECTORS) == 3
    await first.handle_consent_reaction(1, False)
    await first.handle_consent_reaction(3, True)
    assert first.budget.resident == {2, 3}
    await first.cleanup()
    assert GLOBAL_DETECTORS == {(2, 3)}
    await second.cleanup()
    assert not GLOBAL_DETECTORS


@pytest.mark.asyncio
async def test_failing_reader_after_hook_ends_the_call_and_recovers():
    """X11: an unexpected reader exit is noticed, ends the call and is
    restarted when the voice connection returns to the origin channel."""
    loop = asyncio.get_running_loop()
    client = MagicMock()
    client.is_connected.return_value = True
    guild = SimpleNamespace(id=1, voice_client=client)
    vcm = VoiceConnectionManager(guild, MagicMock())
    vcm._owned_client = client
    stopped = asyncio.Event()
    assert vcm.start_listening(sink := object(), stopped.set)
    after = client.listen.call_args.kwargs["after"]
    await loop.run_in_executor(None, after, RuntimeError("reader died"))
    await asyncio.wait_for(stopped.wait(), 1)

    # Our own disconnect never reports a failure.
    stopped.clear()
    assert vcm.start_listening(sink, stopped.set)
    after = client.listen.call_args.kwargs["after"]
    client.disconnect = AsyncMock()
    await vcm.disconnect()
    await loop.run_in_executor(None, after, None)
    await asyncio.sleep(0)
    assert not stopped.is_set()

    session, provider = await live_session()
    call = await open_call(session, provider)
    # A report that waited behind a restart is about the replaced reader.
    session.deps.on_reader_stopped()
    session.flags.reader_epoch += 1
    session.flags.reader_ok = True
    await session.wait_quiescent()
    assert session.reader_ok and call.gated
    session.deps.on_reader_stopped()
    await session.wait_quiescent()
    assert not session.reader_ok
    assert session.bot_state.current_state == BotStateEnum.CONNECTION_ERROR
    session.notices.send_notice.assert_awaited_once()
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)
    assert session.reader_ok
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["raise", "cancel"])
async def test_connect_rollback_survives_send_failure_and_cancel(failure):
    """X06: a send error or cancellation during connect never leaves a zombie."""
    session = mock_session()
    gate = asyncio.Event()

    async def initialize(ctx):
        if failure == "raise":
            raise RuntimeError(MARKER)
        await gate.wait()

    session.initialize_session = initialize
    ctx = MagicMock()
    ctx.guild.id = 1
    ctx.send = AsyncMock(side_effect=discord.DiscordException("send failed"))
    cog = cog_with(session)
    cog._sessions.clear()
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        task = asyncio.create_task(cog._handle_connect_command(ctx))
        if failure == "cancel":
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    assert 1 not in cog._sessions
    session.cleanup.assert_awaited_once()


@pytest.mark.asyncio
async def test_cancelled_disconnect_joins_owned_cleanup():
    """X07: cancelling `disconnect` neither cancels nor orphans the teardown."""
    session = await make_session()
    gate = asyncio.Event()
    shutdown_started = asyncio.Event()

    async def shutdown():
        shutdown_started.set()
        await gate.wait()

    session.ai_coordinator.shutdown = shutdown
    session.voice_connection.disconnect = AsyncMock(return_value=True)
    cog = cog_with(session)
    ctx = MagicMock()
    ctx.guild.id = 1
    ctx.send = AsyncMock()
    command = asyncio.create_task(cog.disconnect_command.callback(cog, ctx))
    await asyncio.wait_for(shutdown_started.wait(), 1)
    cleanup = session.cleanup_task
    command.cancel()
    await asyncio.sleep(0)
    assert not command.done() and not cleanup.done()
    assert 1 not in cog._sessions and cog._cleanup_tasks
    joiner = asyncio.create_task(session.cleanup())
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await command
    await joiner
    assert session.cleanup_task is cleanup
    assert cleanup.done() and not cleanup.cancelled()
    session.voice_connection.disconnect.assert_awaited_once()
    await cog.cog_unload()


@pytest.mark.asyncio
async def test_status_message_bounded_and_escaped():
    """X16/C11/C12: 50 uncached users stay under Discord's limit; names are escaped."""
    consent = ConsentRegistry()
    state = BotState(consent)
    members = {1: SimpleNamespace(display_name="**@everyone** _x_")}
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=members.get), state)
    for offset in range(50):
        consent.grant(10**17 + offset)
    consent.grant(1)
    content = ui.get_message_content()
    assert len(content) <= 2000
    assert "more" in content and "Use `" in content
    escaped = escape_inline("**@everyone** _x_")
    assert "@everyone" not in escaped and "\\*\\*" in escaped
    assert escaped in content


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [n for n, s in PROVIDERS.items() if s.manual_turns])
async def test_the_card_explains_every_model_in_plain_words(name):
    model = PROVIDERS[name]
    ui = SessionUIManager(SimpleNamespace(id=1), BotState(), spec_lookup=lambda: model)
    stores = model.stored_retention_notice
    ui.disclosure_version = live_disclosure(stored=bool(stores), local=True)
    card = ui.get_message_content()
    assert "**Memory**" in card and len(card) <= 2000
    assert f"audio goes to {model.vendor_label} only during a call" in card
    assert (stores or "storage there is off") in card
    assert "Pi can execute commands on the host" in card
    # The wake word needs the consent reaction, so that is named first.
    assert card.index(Config.REACTION_GRANT_CONSENT) < card.index("then say")
    assert "remove it to get the answer" in card
    assert ui.disclosure_version not in card


@pytest.mark.asyncio
async def test_status_updates_coalesce_while_an_edit_is_in_flight():
    state = BotState()
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=lambda _id: None), state)
    gate = asyncio.Event()
    entered = asyncio.Event()

    async def edit(**_):
        entered.set()
        await gate.wait()

    ui.standby_message = SimpleNamespace(edit=AsyncMock(side_effect=edit))
    ui.start()
    ui.schedule_update()
    await asyncio.wait_for(entered.wait(), 1)
    for _ in range(50):
        ui.schedule_update()
    gate.set()
    for _ in range(10):
        await asyncio.sleep(0)
    assert ui.standby_message.edit.await_count == 2
    await ui.stop()


@pytest.fixture
def fake_bot(monkeypatch):
    bot = MagicMock()
    bot.__aenter__ = AsyncMock(return_value=bot)
    bot.__aexit__ = AsyncMock(return_value=False)
    bot.add_cog = AsyncMock()
    monkeypatch.setattr(main_module, "bot", bot)
    monkeypatch.setattr(main_module, "check_configured_models", AsyncMock())
    monkeypatch.setattr(main_module, "configure_logging", MagicMock())
    monkeypatch.setattr(main_module, "verify_opus_available", MagicMock())
    monkeypatch.setattr(main_module, "verify_dave_receive_environment", MagicMock())
    return bot


@pytest.mark.asyncio
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_signal_closes_the_bot_while_the_gateway_is_still_read(fake_bot, sig):
    """Discord confirms a voice leave there; without it discord.py waits 30 s."""
    started = asyncio.Event()
    gateway_stopped = asyncio.Event()

    async def start(_token):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            gateway_stopped.set()

    async def close():
        await asyncio.sleep(0.01)
        assert not gateway_stopped.is_set()

    fake_bot.start = start
    fake_bot.close = AsyncMock(side_effect=close)
    runner = asyncio.create_task(main_module.main())
    await asyncio.wait_for(started.wait(), 1)
    os.kill(os.getpid(), sig)
    await asyncio.wait_for(runner, 1)
    fake_bot.close.assert_awaited_once()
    fake_bot.__aexit__.assert_awaited_once()
    assert gateway_stopped.is_set()
    main_module.verify_opus_available.assert_called_once()


@pytest.mark.asyncio
async def test_login_failure_still_ends_the_process_with_its_error(fake_bot):
    fake_bot.start = AsyncMock(side_effect=discord.LoginFailure("bad token"))
    with pytest.raises(discord.LoginFailure):
        await asyncio.wait_for(main_module.main(), 1)
    fake_bot.__aexit__.assert_awaited_once()


def test_bot_never_pings_by_default():
    mentions = main_module.bot.allowed_mentions
    assert not (mentions.everyone or mentions.users or mentions.roles)


@pytest.mark.asyncio
async def test_reader_restart_replaces_closed_ingress_and_reloads_detectors(
    wake_models,
):
    """B1: voice_recv calls sink.cleanup() when its reader stops."""
    session, provider = await live_session()
    old = session.live.ingress
    await session.handle_consent_reaction(1, True)
    assert session.live.wake_pool.has_user(1)
    session.voice_connection.start_listening.reset_mock()

    # Simulate voice_recv AudioReader._stop(): after() then sink.cleanup().
    session.deps.on_reader_stopped()
    old.cleanup()
    await session.wait_quiescent()
    assert session.reader_ok is False
    assert session.bot_state.current_state == BotStateEnum.CONNECTION_ERROR

    # discord.py voice reconnect emits A -> None -> A on the same client.
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)

    assert session.reader_ok is True
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    ingress = session.live.ingress
    assert ingress is not old
    assert session.voice_connection.start_listening.call_args.args[0] is ingress
    assert session.live.wake_pool.has_user(1)

    # Push-to-talk on the restarted reader actually captures audio.
    call = await open_call(session, provider)
    for seq in range(1, 6):
        write(ingress, seq, value=5000)
    await wait_until(lambda: any(any(pcm) for pcm in call.pushes))
    await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_ready_reconciles_missed_consent_revoke_and_deleted_message(
    wake_models,
):
    """B2 (X04 part 2): on_ready / on_resumed reconciles missed consent revokes and deleted status messages."""
    bot = MagicMock()
    bot.user = SimpleNamespace(id=999)
    cog = VoiceCog(bot, {})

    session, _provider = await live_session()
    cog._sessions[session.guild.id] = session
    bot.get_guild.return_value = session.guild
    session.on_session_lost = lambda reason: cog._request_end(
        session.guild.id, session, reason
    )

    session.voice_connection.current_channel().voice_states[2] = object()
    await session.handle_consent_reaction(1, True)
    await session.handle_consent_reaction(2, True)
    assert session.budget.resident == {1, 2}

    async def _users(ids):
        for uid in ids:
            yield SimpleNamespace(id=uid)

    # User 2 removed 👂 while gateway was down; only user 1 and bot remain.
    channel = SimpleNamespace(fetch_message=None)
    fetched = SimpleNamespace(
        id=42,
        channel=channel,
        reactions=[
            SimpleNamespace(
                emoji=Config.REACTION_GRANT_CONSENT,
                users=lambda: _users([999, 1]),
            ),
            SimpleNamespace(
                emoji=Config.REACTION_TRIGGER_PTT,
                users=lambda: _users([999]),
            ),
        ],
    )
    channel.fetch_message = AsyncMock(return_value=fetched)
    session.ui_manager.standby_message = SimpleNamespace(id=42, channel=channel)

    await cog.on_ready()
    assert session.bot_state.get_consented_user_ids() == {1}
    assert 2 not in session.budget.resident
    assert session.guild.id in cog._sessions

    # Now status message was deleted during outage -> NotFound fails closed and ends session.
    channel.fetch_message = AsyncMock(
        side_effect=discord.NotFound(
            SimpleNamespace(status=404, reason="Not Found"), "gone"
        )
    )
    await cog.on_resumed()
    if cog._cleanup_tasks:
        await asyncio.gather(*tuple(cog._cleanup_tasks), return_exceptions=True)
    assert session.is_closed is True
    assert session.guild.id not in cog._sessions


@pytest.mark.asyncio
async def test_disconnect_does_not_wait_behind_slow_set_provider_staging():
    """N2: /disconnect completes at once even while /set is staging off-lock."""
    session, provider = await live_session()
    cog = cog_with(session)
    built = MagicMock(side_effect=lambda **_: FakeProvider(session.consent_registry))
    session.ai_coordinator.provider_specs["gemini"] = spec("gemini", factory=built)
    started, release = asyncio.Event(), asyncio.Event()

    async def preflight(_preferences):
        started.set()
        await release.wait()

    session.ai_coordinator.preflight = preflight
    ctx = MagicMock()
    ctx.guild.id = 1
    ctx.send = AsyncMock()
    switch = asyncio.create_task(cog.set_provider_command.callback(cog, ctx, "gemini"))
    await asyncio.wait_for(started.wait(), 1)

    await asyncio.wait_for(cog.disconnect_command.callback(cog, ctx), 1)
    assert session.is_closed is True
    assert 1 not in probe.cog_sessions(cog)

    release.set()
    await asyncio.wait_for(switch, 1)
    assert session.live.runtime is None
    assert session.ai_coordinator.active_ai_service_manager is None


@pytest.mark.asyncio
async def test_slow_card_deletion_does_not_hold_the_session_teardown(monkeypatch):
    monkeypatch.setattr(session_ui_manager, "DELETE_TIMEOUT_S", 0.02)
    session = await make_session()
    session.ui_manager.standby_message = MagicMock(
        delete=AsyncMock(side_effect=asyncio.Event().wait)
    )
    session.voice_connection.disconnect = AsyncMock()
    await asyncio.wait_for(session.cleanup(), 1)
    session.voice_connection.disconnect.assert_awaited_once()
    assert session.ui_manager.standby_message is None
