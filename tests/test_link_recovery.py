"""Losing one Discord link stops capture; it returns only once that is verified safe."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.audio import sinks, wakeword
from src.bot.cogs import voice_cog
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session import link_recovery
from src.bot.session.live_window import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.support import probe
from tests.support.ingress import BlockingModel, write
from tests.support.live_harness import FakeOutput, FakeProvider
from tests.support.sessions import (
    PCM,
    fake_turn_provider,
    make_turn_session,
    wait_until,
)

EAR, MIC = Config.REACTION_GRANT_CONSENT, Config.REACTION_TRIGGER_PTT


class Card:
    """A status message whose reactions are read over a REST call tests can hold."""

    def __init__(self, session, *, ear=(), mic=()):
        self.ear, self.mic = set(ear), set(mic)
        self.reading = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.listing = asyncio.Event()
        self.finish_listing = asyncio.Event()
        self.finish_listing.set()
        self.error: Exception | None = None
        session.ui_manager.standby_message = MagicMock(id=42)
        session.ui_manager.fetch_status_message = self._fetch

    async def _fetch(self):
        ear, mic = set(self.ear), set(self.mic)  # What Discord saw at request time.
        self.reading.set()
        await self.release.wait()
        if self.error is not None:
            raise self.error

        async def users(ids):
            self.listing.set()
            await self.finish_listing.wait()
            for uid in ids:
                yield SimpleNamespace(id=uid)

        return SimpleNamespace(
            reactions=[
                SimpleNamespace(emoji=EAR, users=lambda: users(ear)),
                SimpleNamespace(emoji=MIC, users=lambda: users(mic)),
            ]
        )


@pytest.fixture
def short_grace(monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0.02)
    monkeypatch.setattr(link_recovery, "VOICE_POLL_S", 0.01)


async def live_session() -> tuple:
    session = await make_turn_session()
    provider = FakeProvider(session.consent_registry)
    voice = session.voice_connection
    voice.start_listening = MagicMock(return_value=True)
    voice.stop_listening = MagicMock()
    voice.audio_playback_manager = FakeOutput()
    session.live.ensure_pcm_output_for_live = AsyncMock()
    session.ai_coordinator.active_ai_service_manager = provider
    assert await session.live.start_live_mode(provider)
    return session, provider


async def open_call(session, provider, uid=1):
    await session.handle_pushtotalk_reaction(uid, True)
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    runtime = session.live.runtime
    await wait_until(lambda: runtime.state is LiveWindowState.ACTIVE)
    await session.wait_quiescent()
    return provider.sessions[-1]


def set_voice(session, *, connected: bool) -> None:
    voice = session.voice_connection
    voice.is_connected.return_value = connected
    voice.current_channel.return_value = (
        SimpleNamespace(id=7, voice_states={1: None}) if connected else None
    )


# ------------------------------------------------------------- gateway outage
@pytest.mark.asyncio
async def test_short_gateway_reconnect_keeps_the_call(monkeypatch):
    session, provider = await live_session()
    card = Card(session, mic={1})
    call = await open_call(session, provider)
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0.1)

    session.links.gateway_lost()
    assert await session.reconcile_after_gateway_reset()
    await asyncio.sleep(0.15)

    assert card.reading.is_set() and not call.gated
    assert not session.flags.control_link_down
    session.notices.send_notice.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_long_gateway_outage_ends_the_call_until_reactions_are_read(short_grace):
    session, provider = await live_session()
    Card(session, mic={1})
    call = await open_call(session, provider)

    session.links.gateway_lost()
    await asyncio.sleep(0.005)
    session.links.gateway_lost()  # A failed retry must not restart the deadline.
    await wait_until(lambda: call.gated)
    await session.wait_quiescent()
    assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
    assert "can't see reactions" in session.ui_manager.get_message_content()
    await session.handle_pushtotalk_reaction(1, False)
    await session.handle_pushtotalk_reaction(1, True)
    assert not provider.pending

    assert await session.reconcile_after_gateway_reset()

    assert session.bot_state.current_state is BotStateEnum.STANDBY
    session.notices.send_notice.assert_awaited_once()
    await session.handle_pushtotalk_reaction(1, False)
    await open_call(session, provider)  # Capture stayed attached.
    await session.cleanup()


@pytest.mark.asyncio
async def test_repeated_losses_do_not_postpone_the_deadline(monkeypatch):
    monkeypatch.setattr(link_recovery, "GATEWAY_GRACE_S", 0.1)
    session, provider = await live_session()
    card = Card(session, mic={1})
    call = await open_call(session, provider)

    async def retry_forever():
        while not call.gated:
            session.links.gateway_lost()  # discord.py reports every failed retry.
            await asyncio.sleep(0.01)

    await asyncio.wait_for(retry_forever(), 2)
    assert await session.reconcile_after_gateway_reset()

    # A read begun before the newest loss must not cancel that loss's deadline.
    card.release.clear()
    session.links.gateway_lost()
    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await asyncio.sleep(0)
    session.links.gateway_lost()
    card.release.set()
    assert await reread
    await wait_until(lambda: session.flags.control_link_down, limit_s=1)
    await session.cleanup()


@pytest.mark.asyncio
async def test_stalled_reread_does_not_extend_the_grace_period(short_grace):
    """RESUMED alone proves nothing: a removal may have been missed."""
    session, provider = await live_session()
    card = Card(session, mic={1})
    call = await open_call(session, provider)
    card.release.clear()

    session.links.gateway_lost()
    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    await wait_until(lambda: call.gated)
    session.links.gateway_lost()  # Lost again: the first read is now out of date.
    card.release.set()

    assert await reread
    assert session.flags.control_link_down
    assert await session.reconcile_after_gateway_reset()
    assert not session.flags.control_link_down
    await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_outage_discards_the_turn_and_stops_uploads(short_grace):
    manager = fake_turn_provider()
    session = await make_turn_session(manager)
    Card(session, mic={1})
    converting = asyncio.Event()

    async def convert(**_):
        await converting.wait()
        return PCM

    session.turns.audio_processor.convert = convert
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await session.handle_pushtotalk_reaction(1, True)

    session.links.gateway_lost()
    await wait_until(
        lambda: session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR
    )
    converting.set()
    await session.handle_pushtotalk_reaction(1, False)
    await session.wait_quiescent()

    manager.send_audio_turn.assert_not_awaited()
    assert await session.reconcile_after_gateway_reset()
    assert "discarded, not sent" in session.notices.send_notice.await_args.args[0]
    await session.cleanup()


@pytest.mark.asyncio
async def test_recording_from_before_the_outage_is_dropped_in_any_order(short_grace):
    """A finished re-read may win the lock before the suspension settles."""
    manager = fake_turn_provider()
    session = await make_turn_session(manager)
    Card(session, mic={1})  # The read sees the button still held.
    fetch = session.ui_manager.fetch_status_message

    async def fetch_as_the_grace_expires():
        message = await fetch()
        # Block on purpose: the deadline is due once this returns to the loop.
        time.sleep(0.03)  # noqa: ASYNC251
        await asyncio.sleep(0)
        assert not session.flags.control_link_down
        await asyncio.sleep(0)
        assert session.flags.control_link_down  # Its settling task is still queued.
        return message

    session.ui_manager.fetch_status_message = fetch_as_the_grace_expires
    await session.handle_pushtotalk_reaction(1, True)
    session.links.gateway_lost()
    assert await session.reconcile_after_gateway_reset()
    assert session.bot_state.current_state is BotStateEnum.STANDBY

    await session.handle_pushtotalk_reaction(1, False)
    await session.wait_quiescent()
    manager.send_audio_turn.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_upload_pending_before_the_outage_stays_cancelled(short_grace):
    manager = fake_turn_provider()
    session = await make_turn_session(manager)
    Card(session)
    entered, release = asyncio.Event(), asyncio.Event()

    async def convert(**_):
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            pass  # A conversion thread cannot be interrupted either.
        return PCM

    session.turns.audio_processor.convert = convert
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await entered.wait()
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    assert await session.reconcile_after_gateway_reset()
    release.set()
    await session.wait_quiescent()
    manager.send_audio_turn.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_failed_notice_does_not_leave_the_session_suspended(short_grace):
    session = await make_turn_session()
    await session.handle_consent_reaction(1, True)
    card = Card(session)
    card.error = TimeoutError()
    message = session.ui_manager.standby_message
    message.channel.send = AsyncMock(side_effect=TimeoutError)
    message.delete = AsyncMock()
    session.notices.send_notice = session.ui_manager.send_notice
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)

    assert await session.reconcile_after_gateway_reset()
    message.channel.send.assert_awaited()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    assert not session.flags.control_link_down
    await session.cleanup()


@pytest.mark.asyncio
async def test_old_resume_cannot_vouch_for_a_newer_loss(short_grace):
    """Every server is read at once, each against the loss that was current then."""
    first, second = await make_turn_session(), await make_turn_session()
    slow, card = Card(first), Card(second)
    slow.release.clear()
    card.release.clear()
    cog = cog_for(first)
    probe.cog_sessions(cog)[2] = second
    await cog.on_disconnect()
    resumed = asyncio.create_task(cog.on_resumed())
    await slow.reading.wait()
    await asyncio.wait_for(card.reading.wait(), 1)  # Not queued behind the first.
    await cog.on_disconnect()
    card.release.set()
    slow.release.set()
    await resumed
    await wait_until(
        lambda: first.flags.control_link_down and second.flags.control_link_down
    )
    await cog.on_resumed()
    assert not second.flags.control_link_down
    for session in (first, second):
        session.ui_manager.standby_message = None
        await session.cleanup()


@pytest.mark.asyncio
async def test_loss_right_after_a_resume_is_not_covered_by_it(short_grace):
    session = await make_turn_session()
    Card(session)
    cog = cog_for(session)
    await cog.on_disconnect()
    resumed = asyncio.create_task(cog.on_resumed())
    await asyncio.sleep(0)  # The event was handled, its re-read has not begun.
    await cog.on_disconnect()
    await resumed
    await wait_until(lambda: session.flags.control_link_down)
    await session.cleanup()


@pytest.mark.asyncio
async def test_session_that_cannot_be_verified_ends():
    session = await make_turn_session()
    session.voice_connection.disconnect = AsyncMock()
    session.links.reconcile = AsyncMock(side_effect=RuntimeError("bug"))
    cog = cog_for(session)
    await cog.on_resumed()
    assert session.flags.control_lost
    await wait_until(lambda: not probe.cog_sessions(cog))


# ------------------------------------------------- stale REST reads on resume
@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_reaction_added_during_the_read_is_kept(fails):
    session = await make_turn_session()
    session.voice_connection.current_channel.return_value.voice_states[2] = None
    await session.handle_consent_reaction(2, True)  # Removed while we were blind.
    card = Card(session)
    card.release.clear()
    card.error = RuntimeError("503") if fails else None

    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    await session.handle_consent_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, True)
    card.release.set()

    assert await reread
    assert session.bot_state.get_consented_user_ids() == {1}
    assert session.bot_state.current_state is BotStateEnum.RECORDING
    await session.cleanup()


@pytest.mark.asyncio
async def test_regrant_and_new_press_during_the_read_survive():
    """The same user may hold a newer grant and permit than the one being checked."""
    session, provider = await live_session()
    await session.handle_consent_reaction(1, True)
    first = await open_call(session, provider)
    card = Card(session)
    card.release.clear()

    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await card.reading.wait()
    for added in (False, True):
        await session.handle_consent_reaction(1, added)
    await session.handle_pushtotalk_reaction(1, False)
    await session.live.runtime.wait_idle()
    second = await open_call(session, provider)
    card.release.set()

    assert await reread
    assert first.gated and not second.gated
    assert session.bot_state.get_consented_user_ids() == {1}
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [None, RuntimeError("503"), discord.NotFound(MagicMock(status=404), "gone")],
)
async def test_answer_for_a_replaced_card_is_ignored(error):
    session = await make_turn_session()
    old = Card(session)
    old.release.clear()
    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await old.reading.wait()
    session.ui_manager.detach_for_disclosure("turn.v1")
    Card(session, ear={1})
    await session.handle_consent_reaction(1, True)
    old.error = error
    old.release.set()

    assert await reread
    assert not session.flags.control_lost
    assert session.bot_state.get_consented_user_ids() == {1}
    await session.cleanup()


@pytest.mark.asyncio
async def test_card_replaced_while_listing_reactions_is_read_again():
    session = await make_turn_session()
    old = Card(session)
    old.finish_listing.clear()
    reread = asyncio.create_task(session.reconcile_after_gateway_reset())
    await old.listing.wait()
    session.ui_manager.detach_for_disclosure("turn.v1")
    new = Card(session)
    old.finish_listing.set()

    assert await reread
    assert new.listing.is_set()
    await session.cleanup()


# --------------------------------------------------------------- voice link
@pytest.mark.asyncio
@pytest.mark.parametrize("live", [False, True])
async def test_session_recovers_when_the_join_precedes_the_handshake(
    live, short_grace, caplog
):
    caplog.set_level("INFO")
    if live:
        session, provider = await live_session()
    else:
        session, provider = await make_turn_session(), None
    set_voice(session, connected=False)
    await session.handle_voice_connection_update(7, None)
    await session.handle_voice_connection_update(None, 7)
    assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR

    set_voice(session, connected=True)
    await wait_until(lambda: session.bot_state.current_state is BotStateEnum.STANDBY)
    assert "Voice connected again" in caplog.text

    if live:
        await open_call(session, provider)
    else:
        await session.handle_pushtotalk_reaction(1, True)
        assert session.bot_state.current_state is BotStateEnum.RECORDING
    await session.cleanup()


@pytest.mark.asyncio
async def test_reader_missing_after_a_switch_is_created_on_reconnect(short_grace):
    """`/set` to a Turn provider while voice reconnects has nothing to attach to."""
    session = await make_turn_session()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.turns.audio_sink = None
    session.flags.reader_ok = False
    set_voice(session, connected=False)
    async with probe.action_lock(session):
        await session.deps.reconcile_under_lock()
    set_voice(session, connected=True)
    await wait_until(lambda: session.bot_state.current_state is BotStateEnum.STANDBY)
    assert session.turns.audio_sink is not None
    await session.cleanup()


@pytest.mark.asyncio
async def test_voice_return_does_not_lift_a_gateway_suspension(short_grace):
    session = await make_turn_session()
    Card(session)
    set_voice(session, connected=False)
    await session.handle_voice_connection_update(7, None)
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    await session.handle_voice_connection_update(None, 7)
    set_voice(session, connected=True)
    await asyncio.sleep(0.05)
    assert session.bot_state.current_state is BotStateEnum.CONNECTION_ERROR

    assert await session.reconcile_after_gateway_reset()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
async def test_owner_leaving_during_a_voice_migration_ends_the_call():
    session, provider = await live_session()
    call = await open_call(session, provider)
    set_voice(session, connected=False)  # Discord moves servers without a leave event.

    await session.handle_member_voice_update(
        SimpleNamespace(id=1),
        SimpleNamespace(channel=SimpleNamespace(id=7)),
        SimpleNamespace(channel=None),
    )
    assert call.gated
    await session.cleanup()


@pytest.mark.asyncio
async def test_turn_released_without_a_known_channel_is_not_sent():
    manager = fake_turn_provider()
    session = await make_turn_session(manager)
    await session.handle_pushtotalk_reaction(1, True)
    set_voice(session, connected=False)
    await session.handle_pushtotalk_reaction(1, False)
    await session.wait_quiescent()
    manager.send_audio_turn.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_dead_reader_ends_the_call_and_refuses_new_ones():
    session, provider = await live_session()
    call = await open_call(session, provider)

    session.deps.on_reader_stopped()
    assert call.gated  # Synchronously, before any notice.
    await session.wait_quiescent()
    await session.handle_pushtotalk_reaction(1, False)
    await session.handle_pushtotalk_reaction(1, True)
    await session.wait_quiescent()

    assert len(provider.calls) == 1
    session.notices.send_notice.assert_awaited_once()
    await session.cleanup()


# ----------------------------------------------------------------- notices
@pytest.mark.asyncio
async def test_second_speaker_is_told_why_push_to_talk_did_nothing():
    session = await make_turn_session()
    session.guild.get_member = lambda _uid: SimpleNamespace(display_name="Bob")
    session.voice_connection.current_channel.return_value.voice_states[2] = None
    await session.handle_pushtotalk_reaction(1, True)
    for added in (True, False, True):
        await session.handle_pushtotalk_reaction(2, added)
    await session.wait_quiescent()

    assert session.bot_state.authority_user_id == 1
    session.notices.send_notice.assert_awaited_once()
    assert "Bob" in session.notices.send_notice.await_args.args[0]
    await session.cleanup()


# --------------------------------------------------------------------- cog
def cog_for(session) -> VoiceCog:
    bot = MagicMock()
    bot.user.id = 99
    bot.get_guild.return_value = session.guild
    cog = VoiceCog(bot, {})
    probe.cog_sessions(cog)[1] = session
    return cog


@pytest.mark.asyncio
async def test_new_gateway_session_ends_sessions_of_replaced_guilds_only():
    session, provider = await live_session()
    call = await open_call(session, provider)
    cog = cog_for(session)
    sessions = probe.cog_sessions(cog)
    await cog.on_ready()
    assert sessions and not call.gated

    cog.bot.get_guild.return_value = SimpleNamespace(id=1)  # READY rebuilt the cache.
    await cog.on_ready()
    assert call.gated
    await wait_until(lambda: not sessions and session.is_cleaned_up)
    assert "was reset" in session.send_notice.await_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("retrying", [False, True])
async def test_kick_ends_the_session_soon_but_a_retry_keeps_its_deadline(
    retrying, monkeypatch
):
    monkeypatch.setattr(voice_cog, "KICK_GRACE_S", 0.02)
    monkeypatch.setattr(voice_cog, "VOICE_CHECK_S", 0.01)
    session = await make_turn_session()
    set_voice(session, connected=False)
    session.voice_connection.is_registered = MagicMock(return_value=retrying)
    session.voice_connection.disconnect = AsyncMock()
    cog = cog_for(session)
    sessions = probe.cog_sessions(cog)
    member = SimpleNamespace(id=99, guild=session.guild)
    here = SimpleNamespace(channel=SimpleNamespace(id=7), mute=False, deaf=False)
    gone = SimpleNamespace(channel=None, mute=False, deaf=False)

    await cog.on_voice_state_update(member, here, gone)
    timer = probe.cog_disconnect_timers(cog)[1]
    await asyncio.sleep(0.1)
    assert bool(sessions) is retrying
    if retrying:
        await cog.on_voice_state_update(member, gone, here)
        await asyncio.sleep(0.05)
        assert not timer.done()  # Joined, but the handshake is still running.
        set_voice(session, connected=True)
        await asyncio.wait_for(timer, 1)
        assert sessions and not probe.cog_disconnect_timers(cog)
        await session.cleanup()
    else:
        assert "disconnected from" in session.send_notice.await_args.args[0]


@pytest.mark.asyncio
async def test_second_voice_loss_gets_its_own_deadline(short_grace, monkeypatch):
    monkeypatch.setattr(voice_cog, "VOICE_CHECK_S", 60)  # Too slow to notice itself.
    session = await make_turn_session()
    cog = cog_for(session)
    timers = probe.cog_disconnect_timers(cog)
    session.on_voice_restored = lambda: probe.cancel_disconnect_timer(cog, 1)
    member = SimpleNamespace(id=99, guild=session.guild)
    here = SimpleNamespace(channel=SimpleNamespace(id=7), mute=False, deaf=False)
    gone = SimpleNamespace(channel=None, mute=False, deaf=False)

    set_voice(session, connected=False)
    await cog.on_voice_state_update(member, here, gone)
    first = timers[1]
    await cog.on_voice_state_update(member, gone, here)
    set_voice(session, connected=True)
    await wait_until(lambda: not timers)
    set_voice(session, connected=False)
    await cog.on_voice_state_update(member, here, gone)
    assert timers[1] is not first
    probe.cancel_disconnect_timer(cog, 1)
    await session.cleanup()


@pytest.mark.asyncio
async def test_empty_channel_exit_survives_a_stuck_notice(monkeypatch):
    monkeypatch.setattr(voice_cog, "NOTICE_TIMEOUT_S", 0.02)
    monkeypatch.setattr(Config, "EMPTY_CHANNEL_TIMEOUT_SECONDS", 0)
    session = await make_turn_session()

    async def stuck(_text):
        await asyncio.Event().wait()

    session.send_notice = stuck
    session.guild.me = SimpleNamespace(id=99)
    session.guild.voice_client = SimpleNamespace(
        channel=SimpleNamespace(voice_states={99: None})
    )
    session.voice_connection.disconnect = AsyncMock()
    cog = cog_for(session)
    sessions = probe.cog_sessions(cog)
    await asyncio.wait_for(probe.start_empty_channel_timer(cog, session.guild), 1)
    assert not sessions and session.is_cleaned_up


@pytest.mark.asyncio
async def test_server_mute_and_deafen_are_explained_once():
    session = await make_turn_session()
    session.ui_manager.standby_message = MagicMock()
    cog = cog_for(session)
    member = SimpleNamespace(id=99, guild=session.guild)
    channel = SimpleNamespace(id=7)

    def state(mute, deaf):
        return SimpleNamespace(channel=channel, mute=mute, deaf=deaf)

    await cog.on_voice_state_update(member, state(False, False), state(True, False))
    await cog.on_voice_state_update(member, state(True, False), state(True, True))
    await session.wait_quiescent()
    texts = [c.args[0] for c in session.notices.send_notice.await_args_list]
    assert len(texts) == 2 and "muted" in texts[0] and "deafened" in texts[1]
    session.ui_manager.standby_message = None
    await session.cleanup()


# ------------------------------------------------- wake audio while suspended
@pytest.mark.asyncio
@pytest.mark.parametrize("replaced_reader", [False, True])
async def test_wake_audio_from_a_suspension_never_opens_a_call(
    short_grace, monkeypatch, replaced_reader
):
    # Every scan "hears" the wake word; the first one is still running at the loss.
    model = BlockingModel(0 if replaced_reader else 1)
    monkeypatch.setattr(wakeword, "Model", lambda **_: model)
    session, provider = await live_session()
    Card(session, ear={1})
    grant = session.consent_registry.grant(1)
    live = session.live
    if not replaced_reader:
        assert live.wake_pool.add_user(1, grant.token)
        for seq in range(1, 5):
            write(live.ingress, seq, value=9000)
        assert await asyncio.to_thread(model.entered.wait, 3)
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    await session.wait_quiescent()
    if replaced_reader:
        session.flags.reader_ok = False
        async with session.deps.lock:
            assert live.restore_capture_locked()
        assert live.wake_pool.add_user(1, grant.token)
    for seq in range(5, 25):
        write(live.ingress, seq, value=9000)
    late = time.monotonic()  # Arrived now, decoded only after the resume.

    assert await session.reconcile_after_gateway_reset()
    assert session.consent_registry.snapshot.grants[1] is grant
    for seq in range(25, 35):
        write(live.ingress, seq, at=late, value=9000)
    scans = len(model.samples)
    model.resume.set()
    write(live.ingress, 35, value=0)  # Too short to scan; proves the worker moved on.
    await wait_until(lambda: live.wake_pool.preroll(1, grant.token, after_seq=0))
    await asyncio.sleep(0.02)
    assert len(model.samples) == scans and not provider.calls

    for seq in range(36, 50):  # Listening again, from the resume onwards only.
        write(live.ingress, seq, value=0)
    await wait_until(lambda: provider.pending)
    provider.resolve_all()
    await wait_until(lambda: provider.sessions and provider.sessions[-1].pushes)
    assert not any(any(pcm) for pcm in provider.sessions[-1].pushes)
    await session.cleanup()


@pytest.mark.asyncio
async def test_turn_wake_ignores_packets_that_arrived_before_the_resume(
    short_grace, monkeypatch
):
    model = BlockingModel(0)
    monkeypatch.setattr(sinks, "Model", lambda **_: model)
    session = await make_turn_session()
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.voice_connection.audio_playback_manager.play_cue = AsyncMock()
    Card(session, ear={1})
    assert await session.turns.initialize_sink()
    await session.handle_consent_reaction(1, True)
    sink = session.turns.audio_sink
    write(sink, 1)  # Half a window from before the outage.
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    await session.wait_quiescent()
    late = time.monotonic()
    assert await session.reconcile_after_gateway_reset()
    for seq in range(2, 10):
        write(sink, seq, at=late)
    for seq in range(10, 13):
        write(sink, seq)
    assert not model.samples
    write(sink, 13)
    assert len(model.samples) == 1
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("on_card", [False, True])
@pytest.mark.parametrize("when", ["before", "suspended", "during_read"])
async def test_a_consent_click_around_an_outage_follows_the_card(
    short_grace, when, on_card
):
    """The re-read sees every earlier click, even while an action holds the lock."""
    session = await make_turn_session()
    card = Card(session, ear={1} if on_card else ())
    card.release.clear()
    if when == "suspended":  # Discord replays missed events before RESUMED.
        session.links.gateway_lost()
        await wait_until(lambda: session.flags.control_link_down)
        await session.wait_quiescent()
    clicks = []

    async def click():
        clicks.append(asyncio.create_task(session.handle_consent_reaction(1, True)))
        await asyncio.sleep(0)

    async with session.deps.lock:
        if when != "during_read":
            await click()
        if when != "suspended":
            session.links.gateway_lost()
        reread = asyncio.create_task(session.reconcile_after_gateway_reset())
        await card.reading.wait()
        if when == "during_read":
            await click()
    card.release.set()
    assert await reread
    await asyncio.gather(*clicks)
    # A click newer than the read is right whatever the read says.
    kept = on_card or when == "during_read"
    assert (1 in session.consent_registry.snapshot.grants) is kept
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_sent_turn_is_not_answered_during_an_outage(short_grace):
    manager = fake_turn_provider()
    session = await make_turn_session(manager)
    Card(session, mic={1})
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await session.wait_quiescent()
    manager.send_audio_turn.assert_awaited_once()
    manager.suppress_owner.reset_mock()

    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    manager.suppress_owner.assert_called_once()
    await session.cleanup()


# ---------------------------------------------------- withdrawal that breaks
@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [False, True])
async def test_a_broken_revocation_listener_ends_the_session(ending):
    session, provider = await live_session()
    ended = []
    session.on_session_lost = ended.append
    session.consent_registry.grant(1)
    call = await open_call(session, provider)

    def broken(*_):
        raise RuntimeError

    # The runtime's own listener fails before it closes the call's gate.
    session.deps.memory.clear_user = broken
    session.consent_registry.subscribe_clear(broken)

    if ending:
        session.fence_cleanup()
    else:
        await session.handle_consent_reaction(1, False)
        assert ended == ["consent withdrawal did not complete"]
        # Teardown is only queued; nothing may be granted in the meantime.
        await session.handle_consent_reaction(1, True)
        await session.handle_pushtotalk_reaction(1, True)
    assert call.gated and session.flags.control_lost
    assert not session.consent_registry.snapshot.grants
    assert not session.consent_registry.snapshot.permits
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("step", ["revoke_tasks_sync", "suspend_wake"])
async def test_a_broken_step_never_leaves_a_suspended_call_open(short_grace, step):
    session, provider = await live_session()
    ended = []
    session.on_session_lost = ended.append
    call = await open_call(session, provider)
    setattr(session.live, step, MagicMock(side_effect=RuntimeError))
    session.links.gateway_lost()
    await wait_until(lambda: session.flags.control_link_down)
    assert call.gated and session.flags.control_lost and len(ended) == 1
    assert not session.consent_registry.snapshot.permits
    await session.cleanup()


@pytest.mark.asyncio
async def test_a_reply_that_cannot_be_suppressed_ends_the_session():
    session = await make_turn_session()
    ended = []
    session.on_session_lost = ended.append
    session.consent_registry.grant(1)
    session.turns.revoke_sync = MagicMock(side_effect=RuntimeError)
    await session.handle_consent_reaction(1, False)
    session.voice_connection.stop_playback.assert_called()
    await session.handle_consent_reaction(2, True)
    assert len(ended) == 1 and not session.consent_registry.snapshot.grants
    await session.cleanup()
