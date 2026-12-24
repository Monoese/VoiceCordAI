"""
Tests for GuildSession - The main session orchestrator.

These tests verify that GuildSession correctly manages per-guild state,
coordinates between components, handles user interactions, and provides
proper cleanup and error handling.
"""

import asyncio
from tests.support.ingress import write_turn
from types import SimpleNamespace
from src.audio.sinks import ManualControlSink
from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import pytest_asyncio
import discord
from discord.ext import commands
from discord.voice_state import ConnectionFlowState

from src.audio.playback import AudioPlaybackManager
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.guild_session import GuildSession
from src.bot.session.session_ui_manager import SessionUIManager
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState
from src.config.config import Config
from src.bot.state import BotStateEnum, RecordingMethod
from tests.support.providers import spec, specs


class TestGuildSessionRecordingLimits:
    """Recordings must not get stuck in RECORDING."""

    @pytest.fixture
    def session(self):
        guild = MagicMock(spec=discord.Guild)
        guild.id = 123
        bot = AsyncMock(spec=commands.Bot)
        with patch.multiple(
            "src.bot.session.guild_session",
            SessionUIManager=MagicMock(),
            AudioPlaybackManager=MagicMock(),
            VoiceConnectionManager=MagicMock(
                return_value=AsyncMock(spec=VoiceConnectionManager)
            ),
            AIServiceCoordinator=MagicMock(
                return_value=AsyncMock(spec=AIServiceCoordinator)
            ),
            InteractionHandler=MagicMock(),
        ):
            session = GuildSession(
                guild, bot, specs(spec("openai", factory=MagicMock()))
            )
        session.ai_coordinator.active_ai_service_manager = None
        session.turns.audio_sink = MagicMock()
        session.turns.audio_sink.stop_and_get_audio.return_value = b"captured"
        session.turns.handle_finished_recording = MagicMock()
        return session

    @pytest.fixture
    def user(self):
        user = MagicMock(spec=discord.Member)
        user.id = 42
        return user

    async def _start_ptt(self, session, user):
        session.voice_connection.current_channel.return_value.voice_states = {
            user.id: None
        }
        await session.bot_state.set_state(BotStateEnum.STANDBY)
        await session.handle_pushtotalk_reaction(user.id, added=True, member=user)
        assert session.bot_state.current_state == BotStateEnum.RECORDING

    @pytest.mark.asyncio
    async def test_recording_is_sent_when_time_limit_is_reached(self, session, user):
        with patch.object(Config, "MAX_RECORDING_SECONDS", 0.01):
            await self._start_ptt(session, user)
            await asyncio.sleep(0.05)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        session.turns.handle_finished_recording.assert_called_once()
        assert session.turns.handle_finished_recording.call_args.args[0] == b"captured"

    @pytest.mark.asyncio
    async def test_time_limit_does_not_touch_a_finished_recording(self, session, user):
        with patch.object(Config, "MAX_RECORDING_SECONDS", 0.05):
            await self._start_ptt(session, user)
            await session.handle_pushtotalk_reaction(user.id, added=False)
            await asyncio.sleep(0.1)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        # Only the manual release sent audio; the timer was cancelled.
        session.turns.handle_finished_recording.assert_called_once()
        assert session.turns.recording_timer is None

    @pytest.mark.asyncio
    async def test_recording_is_discarded_when_speaker_leaves_channel(
        self, session, user
    ):
        channel = MagicMock()
        session.origin_channel_id = channel.id
        session.voice_connection.current_channel = MagicMock(return_value=channel)
        await self._start_ptt(session, user)

        before = MagicMock(channel=channel)
        after = MagicMock(channel=None)
        await session.handle_member_voice_update(user, before, after)

        assert session.bot_state.current_state == BotStateEnum.STANDBY
        session.turns.audio_sink.abort_recording.assert_called_once_with(1)
        session.turns.handle_finished_recording.assert_not_called()

    @pytest.mark.asyncio
    async def test_other_member_leaving_does_not_stop_recording(self, session, user):
        channel = MagicMock()
        session.voice_connection.current_channel = MagicMock(return_value=channel)
        await self._start_ptt(session, user)

        other = MagicMock(spec=discord.Member)
        other.id = 7
        await session.handle_member_voice_update(
            other, MagicMock(channel=channel), MagicMock(channel=None)
        )

        assert session.bot_state.current_state == BotStateEnum.RECORDING


@pytest_asyncio.fixture
async def live_session(monkeypatch):
    guild = SimpleNamespace(id=55, voice_client=None)
    with patch.multiple(
        "src.bot.session.guild_session",
        VoiceConnectionManager=MagicMock(
            return_value=MagicMock(spec=VoiceConnectionManager)
        ),
        AIServiceCoordinator=MagicMock(
            return_value=MagicMock(spec=AIServiceCoordinator)
        ),
    ):
        session = GuildSession(guild, MagicMock(), {})
    session.voice_connection.current_channel.return_value = SimpleNamespace(
        id=7, voice_states={1: None, 2: None}
    )
    session.voice_connection.audio_playback_manager = MagicMock(
        spec=AudioPlaybackManager
    )
    session.audio_playback_manager.is_playing_cue.return_value = False
    # No active spec, so no minimum turn length: these tests use tiny marker
    # payloads; the 100 ms guard has its own tests.
    session.ai_coordinator.active_spec = None
    session.ai_coordinator.active_ai_service_manager = MagicMock()
    session.ai_coordinator.get_processing_audio_format.return_value = (24000, 1)
    session.turns.audio_processor.convert = AsyncMock(
        side_effect=lambda **kw: kw["audio_data"]
    )
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    session.turns.audio_sink = ManualControlSink(
        session.bot_state,
        set(),
        session.on_wake_word_detected,
        session.on_vad_speech_end,
    )
    yield session
    await session.cleanup()


async def start_wake(session, uid=1):
    token = await session.bot_state.grant_consent(uid)
    user = SimpleNamespace(id=uid, name=str(uid))
    await session.on_wake_word_detected(user, token)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    return user


@pytest.mark.parametrize("reason", ["ai", "voice"])
@pytest.mark.asyncio
async def test_interrupted_recording_isolated(live_session, reason):
    session = live_session
    sink = session.turns.audio_sink
    a = await start_wake(session)
    write_turn(sink, a, SimpleNamespace(pcm=b"A"))
    if reason == "ai":
        await session.deps.on_ai_disconnect(None)
        await session.deps.on_ai_connect(None)
    elif reason == "voice":
        await session.handle_voice_connection_update(7, None)
        await session.handle_voice_connection_update(None, 7)
    assert session.turns.recording_timer is None and sink._vad_monitor_task is None
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    b = await start_wake(session, 2)
    await session.on_vad_speech_end(1)
    write_turn(sink, b, SimpleNamespace(pcm=b"B"))
    await session.on_vad_speech_end(2)
    await session.wait_quiescent()
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"B"


@pytest.mark.asyncio
async def test_vad_empty_and_off_channel_users(live_session):
    session = live_session
    await session.handle_pushtotalk_reaction(3, True)
    await session.on_wake_word_detected(
        SimpleNamespace(id=3), await session.bot_state.grant_consent(3)
    )
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await start_wake(session)
    await session.on_vad_speech_end(1)
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session.turns.recording_timer is None
    session.ai_coordinator.send_audio_turn.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("connected", [False, True])
async def test_teardown_releases_the_registered_client(connected):
    """A half-connected one is unregistered without waiting for Discord's reply."""
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    client = MagicMock(_connection=idle, disconnect=AsyncMock())
    client.is_connected.return_value = connected
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=client), AsyncMock())
    manager._owned_client = client
    assert await manager.disconnect()
    assert client.disconnect.await_count == int(connected)
    assert client.cleanup.call_count == int(not connected)


@pytest.mark.asyncio
async def test_client_replaced_while_playback_stops_is_left_alone():
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    ours = MagicMock(_connection=idle, disconnect=AsyncMock())
    guild, playback = SimpleNamespace(voice_client=ours), AsyncMock()

    async def replaced():
        guild.voice_client = MagicMock()

    playback.stop.side_effect = replaced
    manager = VoiceConnectionManager(guild, playback)
    manager._owned_client = ours
    assert await manager.disconnect()
    ours.disconnect.assert_not_awaited()
    ours.cleanup.assert_not_called()


@pytest.mark.asyncio
async def test_disconnect_never_touches_a_client_this_session_does_not_own():
    """X04: a superseded session's teardown stops its own client, not its successor."""
    idle = MagicMock(
        _connector=None, _runner=None, state=ConnectionFlowState.disconnected
    )
    ours, theirs = MagicMock(_connection=idle), MagicMock()
    ours.disconnect = AsyncMock()
    theirs.disconnect = AsyncMock()
    manager = VoiceConnectionManager(SimpleNamespace(voice_client=theirs), AsyncMock())
    assert await manager.disconnect()
    manager._owned_client = ours
    assert await manager.disconnect()
    ours.disconnect.assert_not_awaited()
    ours.stop.assert_called_once_with()
    theirs.disconnect.assert_not_awaited()
    theirs.stop.assert_not_called()
    assert manager._get_voice_client() is None


@pytest.mark.parametrize("failure", ["left", "listen", "exception"])
@pytest.mark.asyncio
async def test_failed_initialization_rolls_back(failure):
    from src.bot.cogs.voice_cog import VoiceCog

    ctx = MagicMock()
    ctx.guild.id = 5
    ctx.send = AsyncMock()
    cog = VoiceCog(MagicMock(), {})
    with patch.multiple(
        "src.bot.session.guild_session",
        VoiceConnectionManager=MagicMock(
            return_value=MagicMock(spec=VoiceConnectionManager)
        ),
        AIServiceCoordinator=MagicMock(
            return_value=MagicMock(spec=AIServiceCoordinator)
        ),
        SessionUIManager=MagicMock(return_value=MagicMock(spec=SessionUIManager)),
    ):
        session = GuildSession(ctx.guild, cog.bot, {})
    session.ai_coordinator.active_ai_service_manager = None
    session.voice_connection.audio_playback_manager = MagicMock(
        spec=AudioPlaybackManager
    )
    session.audio_playback_manager.is_playing_cue.return_value = False

    async def connect(*args, **kwargs):
        if failure == "left":
            ctx.author.voice = None
        return True

    session.ai_coordinator.ensure_connected.side_effect = connect
    session.voice_connection.start_listening.return_value = False
    if failure == "exception":
        session.voice_connection.start_listening.side_effect = RuntimeError("listen")
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        await cog._handle_connect_command(ctx)
    assert not cog._sessions and session.flags.closed
    session.ai_coordinator.shutdown.assert_awaited_once()
    session.voice_connection.disconnect.assert_awaited_once()
    if failure == "left":
        session.voice_connection.connect_to_channel.assert_not_called()


# --- P0-3: per-grant consent revocation through upload ---

from src.ai_services.interface import TurnSendResult  # noqa: E402
from tests.support.sessions import drain_turns  # noqa: E402


async def finish_wake(session, user, pcm):
    write_turn(session.turns.audio_sink, user, SimpleNamespace(pcm=pcm))
    await session.on_vad_speech_end(session.bot_state.current_session_id)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


def gate_conversion(session):
    started, release = asyncio.Event(), asyncio.Event()

    async def convert(**kwargs):
        started.set()
        await release.wait()
        return kwargs["audio_data"]

    session.turns.audio_processor.convert = AsyncMock(side_effect=convert)
    return started, release


def gate_upload(session, result=TurnSendResult.SENT):
    started, release = asyncio.Event(), asyncio.Event()
    seen = {}

    async def send(
        pcm, expected_format=None, *, should_abort=None, manager=None, owner_key=None
    ):
        seen["pcm"] = pcm
        started.set()
        await release.wait()
        seen["aborted"] = should_abort()
        return TurnSendResult.ABORTED if seen["aborted"] else result

    session.ai_coordinator.send_audio_turn = AsyncMock(side_effect=send)
    return started, release, seen


@pytest.mark.asyncio
async def test_revoke_during_active_wake_recording_discards_it(live_session):
    session = live_session
    a = await start_wake(session, 1)
    write_turn(session.turns.audio_sink, a, SimpleNamespace(pcm=b"A"))

    await session.handle_consent_reaction(1, added=False)

    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session.turns.recording_timer is None
    assert session.turns.audio_sink._vad_monitor_task is None
    assert not session.turns.audio_sink._authority_buffer
    assert not session.turns.tasks
    session.ai_coordinator.send_audio_turn.assert_not_called()


@pytest.mark.asyncio
async def test_other_users_revoke_does_not_touch_active_recording(live_session):
    session = live_session
    await session.bot_state.grant_consent(2)
    a = await start_wake(session, 1)

    await session.handle_consent_reaction(2, added=False)

    assert session.bot_state.current_state == BotStateEnum.RECORDING
    assert session.bot_state.authority_user_id == 1
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"A"


@pytest.mark.asyncio
async def test_revoking_wake_consent_keeps_own_push_to_talk(live_session):
    session = live_session
    await session.bot_state.grant_consent(1)
    await session.handle_pushtotalk_reaction(1, added=True)
    write_turn(
        session.turns.audio_sink, SimpleNamespace(id=1), SimpleNamespace(pcm=b"P")
    )

    await session.handle_consent_reaction(1, added=False)

    assert session.bot_state.current_state == BotStateEnum.RECORDING
    await session.handle_pushtotalk_reaction(1, added=False)
    await drain_turns(session)
    assert session.ai_coordinator.send_audio_turn.await_args.args[0] == b"P"


@pytest.mark.asyncio
async def test_queued_wake_word_from_revoked_grant_is_rejected_after_regrant(
    live_session,
):
    session = live_session
    user = SimpleNamespace(id=1, name="a")
    with patch("src.audio.sinks.Model"):
        await session.handle_consent_reaction(1, added=True)
        old_token = session.bot_state.get_consent_token(1)
        assert session.turns.audio_sink._detector_tokens[1] == old_token
        await session.handle_consent_reaction(1, added=False)
        await session.handle_consent_reaction(1, added=True)
    new_token = session.bot_state.get_consent_token(1)
    assert new_token != old_token
    assert session.turns.audio_sink._detector_tokens[1] == new_token

    await session.on_wake_word_detected(user, old_token)
    assert session.bot_state.current_state == BotStateEnum.STANDBY

    await session.on_wake_word_detected(user, new_token)
    assert session.bot_state.current_state == BotStateEnum.RECORDING


@pytest.mark.parametrize("interruption", ["revoke", "cleanup"])
@pytest.mark.asyncio
async def test_slow_model_load_cannot_install_revoked_grant(live_session, interruption):
    import threading

    session = live_session
    sink = session.turns.audio_sink
    loading, gate = threading.Event(), threading.Event()

    def slow_model(**kwargs):
        loading.set()
        gate.wait(5)
        return MagicMock()

    with patch("src.audio.sinks.Model", side_effect=slow_model):
        grant = asyncio.create_task(session.handle_consent_reaction(1, added=True))
        assert await asyncio.to_thread(loading.wait, 5)
        assert not session.deps.lock.locked()  # model loads outside the lock
        if interruption == "revoke":
            await session.handle_consent_reaction(1, added=False)
        else:
            await session.cleanup()
        gate.set()
        await asyncio.wait_for(grant, 5)

    assert 1 not in sink._detectors and 1 not in sink._detector_tokens


@pytest.mark.asyncio
async def test_revoke_during_conversion_cancels_turn(live_session):
    session = live_session
    started, release = gate_conversion(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)
    ((_, task),) = session.turns.tasks.values()

    await session.handle_consent_reaction(1, added=False)
    # No release: the turn must be cancelled while still converting.
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)
    release.set()

    assert task.done() and not session.turns.tasks
    session.ai_coordinator.send_audio_turn.assert_not_called()
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_revoke_mid_upload_aborts_without_connection_error(live_session):
    session = live_session
    started, release, seen = gate_upload(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)

    await session.handle_consent_reaction(1, added=False)
    assert session.turns.tasks  # uploading turns are not cancelled mid-write
    release.set()
    await drain_turns(session)

    assert seen == {"pcm": b"A", "aborted": True}
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert session.turns.last_sent_turn is None


@pytest.mark.asyncio
async def test_failed_upload_preserves_healthy_connection(live_session):
    session = live_session
    session.ai_coordinator.send_audio_turn = AsyncMock(
        return_value=TurnSendResult.FAILED
    )
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_revoke_after_send_cancels_reply_only_for_that_user(live_session):
    session = live_session
    session.ai_coordinator.send_audio_turn = AsyncMock(return_value=TurnSendResult.SENT)
    await session.bot_state.grant_consent(2)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await drain_turns(session)
    session.ai_coordinator.cancel_for_manager.reset_mock()
    session.voice_connection.stop_playback.reset_mock()

    await session.handle_consent_reaction(2, added=False)
    session.ai_coordinator.cancel_for_manager.assert_not_called()

    await session.handle_consent_reaction(1, added=False)
    session.ai_coordinator.cancel_for_manager.assert_called_once()
    session.voice_connection.stop_playback.assert_called_once()


@pytest.mark.asyncio
async def test_revoke_racing_send_completion_cancels_reply(live_session):
    """Revoke lands after the last wire write but before send returns."""
    session = live_session

    async def send(*args, **kwargs):
        await session.bot_state.revoke_consent(1)
        return TurnSendResult.SENT

    session.ai_coordinator.send_audio_turn = AsyncMock(side_effect=send)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    session.ai_coordinator.cancel_for_manager.reset_mock()
    await drain_turns(session)

    session.ai_coordinator.cancel_for_manager.assert_called_once()
    assert session.turns.last_sent_turn is None


# --- P0-2: latest turn wins ---


@pytest.mark.asyncio
async def test_new_recording_supersedes_converting_turn(live_session):
    session = live_session
    started, release = gate_conversion(session)
    a = await start_wake(session, 1)
    await finish_wake(session, a, b"A")
    await asyncio.wait_for(started.wait(), 1)
    ((_, old_task),) = session.turns.tasks.values()

    await session.handle_pushtotalk_reaction(2, added=True)
    await asyncio.wait_for(asyncio.gather(old_task, return_exceptions=True), 1)
    assert old_task.done() and not session.turns.tasks  # cancelled while converting

    session.turns.audio_processor.convert = AsyncMock(
        side_effect=lambda **kw: kw["audio_data"]
    )
    write_turn(
        session.turns.audio_sink, SimpleNamespace(id=2), SimpleNamespace(pcm=b"B")
    )
    await session.handle_pushtotalk_reaction(2, added=False)
    await drain_turns(session)
    release.set()
    assert [
        c.args[0] for c in session.ai_coordinator.send_audio_turn.await_args_list
    ] == [b"B"]


@pytest.mark.asyncio
async def test_new_recording_aborts_uploading_turn(live_session):
    session = live_session
    started, release, seen = gate_upload(session)
    await session.handle_pushtotalk_reaction(1, added=True)
    write_turn(
        session.turns.audio_sink, SimpleNamespace(id=1), SimpleNamespace(pcm=b"A")
    )
    await session.handle_pushtotalk_reaction(1, added=False)
    await asyncio.wait_for(started.wait(), 1)

    await session.handle_pushtotalk_reaction(2, added=True)
    release.set()
    await drain_turns(session)

    assert seen["aborted"] is True
    assert session.bot_state.current_state == BotStateEnum.RECORDING


# --- P0-3b: raw reaction events through InteractionHandler ---

STATUS_ID = 77
BOT_ID = 999


@pytest_asyncio.fixture
async def ui_session(live_session):
    session = live_session
    session.bot.user = SimpleNamespace(id=BOT_ID)
    message = MagicMock(id=STATUS_ID)
    message.add_reaction = AsyncMock()
    session.ui_manager.standby_message = message
    session.ui_manager.schedule_update = MagicMock()
    with patch("src.audio.sinks.Model"):
        yield session


def raw(user_id, emoji, *, message_id=STATUS_ID, guild_id=55, member=None):
    return SimpleNamespace(
        guild_id=guild_id,
        message_id=message_id,
        user_id=user_id,
        emoji=discord.PartialEmoji(name=emoji),
        member=member,
    )


@pytest.mark.asyncio
async def test_raw_remove_works_for_uncached_member(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    await handler.handle_raw_reaction(raw(1, Config.REACTION_GRANT_CONSENT), True)
    assert session.bot_state.get_consent_token(1) is not None

    await handler.handle_raw_reaction(
        raw(1, Config.REACTION_GRANT_CONSENT, member=None), False
    )
    assert session.bot_state.get_consent_token(1) is None

    # PTT emoji without the variation selector still matches.
    await handler.handle_raw_reaction(raw(1, "🎙"), True)
    assert session.bot_state.current_state == BotStateEnum.RECORDING
    await handler.handle_raw_reaction(raw(1, "🎙", member=None), False)
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_raw_reactions_ignore_bot_other_messages_and_guilds(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    await handler.handle_raw_reaction(raw(BOT_ID, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(
        raw(1, Config.REACTION_GRANT_CONSENT, message_id=1), True
    )
    await handler.handle_raw_reaction(
        raw(1, Config.REACTION_GRANT_CONSENT, guild_id=1), True
    )
    await handler.handle_raw_reaction(raw(1, "👍"), True)
    assert not session.bot_state.get_consented_user_ids()
    assert session.bot_state.current_state == BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_clear_emoji_and_clear_revoke_and_restore_reactions(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    message = session.ui_manager.standby_message
    for uid in (1, 2):
        await handler.handle_raw_reaction(raw(uid, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(raw(1, Config.REACTION_TRIGGER_PTT), True)

    await handler.handle_raw_reaction_clear_emoji(raw(0, Config.REACTION_GRANT_CONSENT))
    assert not session.bot_state.get_consented_user_ids()
    assert not session.turns.audio_sink._detectors
    assert session.bot_state.current_state == BotStateEnum.RECORDING  # PTT untouched
    assert message.add_reaction.await_count == 2

    write_turn(
        session.turns.audio_sink, SimpleNamespace(id=1), SimpleNamespace(pcm=b"P")
    )
    await handler.handle_raw_reaction_clear(
        SimpleNamespace(guild_id=55, message_id=STATUS_ID)
    )
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    await drain_turns(session)
    session.ai_coordinator.send_audio_turn.assert_not_called()
    assert message.add_reaction.await_count == 4


@pytest.mark.asyncio
async def test_status_message_delete_fails_closed_and_ignores_own_cleanup(ui_session):
    session, handler = ui_session, ui_session.interaction_handler
    a = await start_wake(session, 1)
    write_turn(session.turns.audio_sink, a, SimpleNamespace(pcm=b"A"))

    assert not await handler.handle_raw_message_delete(55, {1, 2})
    assert await handler.handle_raw_message_delete(55, {STATUS_ID, 3})
    assert session.bot_state.current_state == BotStateEnum.STANDBY
    assert not session.bot_state.get_consented_user_ids()
    assert session.ui_manager.get_message_id() is None
    session.ai_coordinator.send_audio_turn.assert_not_called()

    session.ui_manager.standby_message = MagicMock(id=STATUS_ID)
    session.flags.closed = True
    assert not await handler.handle_raw_message_delete(55, {STATUS_ID})


def test_status_message_never_shows_an_empty_state():
    state = BotState()
    ui = SessionUIManager(SimpleNamespace(id=1, get_member=lambda _id: None), state)
    assert "`Initializing...`" in ui.get_message_content()
    state._snapshot = state.snapshot.__class__(
        BotStateEnum.RECORDING, 1, 42, "", RecordingMethod.PushToTalk
    )
    assert "Recording 42" in ui.get_message_content()
