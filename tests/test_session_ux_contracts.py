"""Session UX contracts: status cards, notices, connect ordering, and gateway reconcile."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from tests.support.fakes import FakeTurnManager, turn_manager_factory

from src.ai_services.interface import TurnSendResult
from src.ai_services.providers.openai_live import OpenAILiveProvider, OpenAILiveSettings
from src.audio.output import OutputController
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import BusyNotice, LiveHealthNotice, LiveWindowStatus
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.sessions import (
    drain_turns as drain,
    fake_turn_provider as provider,
    flush_background,
    make_guild_and_channel,
    make_turn_session as live,
    wait_until,
)
from tests.support.providers import spec


@pytest.mark.asyncio
async def test_empty_ptt_release_posts_throttled_notice():
    """#16: empty Turn PTT posts throttled notice once per 30 s; empty wake-word stays silent."""
    mgr = provider()
    session = await live(mgr)
    session.turns.audio_sink.stop_and_get_audio = MagicMock(return_value=b"")

    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await flush_background(session)
    assert session.notices.send_notice.await_count == 1
    assert "didn't receive any audio" in session.notices.send_notice.call_args[0][0]

    # Second empty PTT within 30 s is throttled.
    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await flush_background(session)
    assert session.notices.send_notice.await_count == 1

    # Wake-word empty recording stays quiet.
    token = await session.bot_state.grant_consent(2)
    await session.on_wake_word_detected(SimpleNamespace(id=2, name="Bob"), token)
    sid = session.bot_state.current_session_id
    await session.on_vad_speech_end(sid, speech_detected=True)
    await flush_background(session)
    assert session.notices.send_notice.await_count == 1
    await session.cleanup()


@pytest.mark.asyncio
async def test_recording_limit_autosend_posts_notice(monkeypatch):
    """#17: hitting MAX_RECORDING_SECONDS posts a notice with re-add instructions for PTT."""
    monkeypatch.setattr(Config, "MAX_RECORDING_SECONDS", 0.02)
    mgr = provider()
    session = await live(mgr)
    session.turns.audio_processor.convert = AsyncMock(return_value=bytes(9600))

    await session.handle_pushtotalk_reaction(1, True)
    await asyncio.sleep(0.06)
    await drain(session)
    assert any(
        "limit and was sent" in call.args[0]
        for call in session.notices.send_notice.await_args_list
    )
    await session.cleanup()


@pytest.mark.asyncio
async def test_turn_phase_overlay_sending_thinking_then_cleared(monkeypatch):
    """#18: Turn-phase overlay shows sending -> thinking -> cleared on playback, and watcher stays out of the background task registry."""
    monkeypatch.setattr(Config, "TURN_REPLY_WAIT_S", 5.0)
    send_gate = asyncio.Event()
    send_started = asyncio.Event()
    mgr = provider()

    async def slow_send(*_args, **_kwargs):
        send_started.set()
        await send_gate.wait()
        return TurnSendResult.SENT

    mgr.send_audio_turn = AsyncMock(side_effect=slow_send)
    session = await live(mgr)
    session.turns.audio_processor.convert = AsyncMock(return_value=bytes(9600))
    session.voice_connection.is_playing = MagicMock(return_value=False)

    await session.handle_pushtotalk_reaction(1, True)
    await session.handle_pushtotalk_reaction(1, False)
    await asyncio.wait_for(send_started.wait(), 2.0)
    assert session.ui_manager.turn_phase == "sending"
    assert "Sending" in session.ui_manager.get_message_content()

    send_gate.set()
    await drain(session)
    assert session.ui_manager.turn_phase == "thinking"
    assert "Thinking" in session.ui_manager.get_message_content()
    assert session.turns.turn_phase_task is not None
    assert session.turns.turn_phase_task not in session.task_registry.background

    # Playback starting clears the thinking overlay automatically.
    session.voice_connection.is_playing = MagicMock(return_value=True)
    await wait_until(lambda: session.ui_manager.turn_phase is None, limit_s=2.0)
    assert "waiting for 'Alexa'" in session.ui_manager.get_message_content()
    await session.cleanup()


@pytest.mark.asyncio
async def test_turn_error_callback_notifies_with_safe_code_only():
    """#19: on_turn_error formats friendly codes, sanitizes unsafe strings, and throttles."""
    mgr = provider()
    session = await live(mgr)

    session.ai_coordinator.on_turn_error("insufficient_quota")
    session.ai_coordinator.on_turn_error("insufficient_quota")
    await flush_background(session)
    assert session.notices.send_notice.await_count == 1
    assert "out of quota" in session.notices.send_notice.call_args[0][0]

    session.ai_coordinator.on_turn_error("bad code with spaces <@1>")
    await flush_background(session)
    assert session.notices.send_notice.await_count == 2
    last_msg = session.notices.send_notice.call_args[0][0]
    assert "<@1>" not in last_msg
    assert "`error`" in last_msg
    await session.cleanup()


@pytest.mark.asyncio
async def test_set_provider_cancel_reason_is_reported():
    """#20: set_provider actually sends 'Provider switch cancelled: ...' instead of hitting unreachable dead code."""
    mgr1 = provider()
    stage_entered = asyncio.Event()
    stage_release = asyncio.Event()

    class _SlowCandidate(FakeTurnManager):
        processing_audio_format = (24000, 1)
        response_audio_format = (24000, 1)

        def __init__(self, audio_playback_manager, service_config):
            self._connected = False
            self.aclose = AsyncMock()
            self.disconnect = AsyncMock()
            self.suppress_callbacks = MagicMock()

        async def connect(self, on_connect, on_disconnect):
            stage_entered.set()
            await stage_release.wait()
            self._connected = True
            return True

        def is_connected(self):
            return self._connected

    session = await live(mgr1)
    session.ai_coordinator.provider_specs["gemini"] = spec(
        "gemini", factory=_SlowCandidate
    )
    ctx = MagicMock()
    ctx.send = AsyncMock()

    switch_task = asyncio.create_task(session.set_provider(ctx, "gemini"))
    await asyncio.wait_for(stage_entered.wait(), 2.0)
    # Start a Turn recording while candidate connects -> must cancel switch with explicit reason!
    await session.handle_pushtotalk_reaction(1, True)
    stage_release.set()
    await switch_task

    ctx.send.assert_awaited()
    msg = ctx.send.call_args[0][0]
    assert (
        "Provider switch cancelled: a recording or Live window started while connecting"
        in msg
    )
    assert session.ai_coordinator.active_ai_service_manager is mgr1
    await session.cleanup()


@pytest.mark.asyncio
async def test_set_provider_disclosure_change_reply_mentions_reset_and_jump_url(
    monkeypatch,
):
    """#21: Turn -> Live switch reply informs users about consent/history reset and links the new status card."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    orig_send = text_channel.send.side_effect

    async def _send_with_jump(content: str):
        msg = await orig_send(content)
        msg.jump_url = (
            f"https://discord.com/channels/{guild.id}/{text_channel.id}/{msg.id}"
        )
        return msg

    text_channel.send = AsyncMock(side_effect=_send_with_jump)

    async with FakeLiveWSServer() as server:
        live_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.2",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai": spec("openai", factory=turn_manager_factory),
                "openai-live": spec("openai-live", OpenAILiveProvider, live_cfg),
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()
        ctx = MagicMock(
            guild=guild, channel=text_channel, author=member, send=AsyncMock()
        )

        try:
            assert await session.initialize_session(ctx) is True
            await session.set_provider(ctx, "openai-live")
            reply = ctx.send.call_args[0][0]
            assert "OPENAI-LIVE" in reply
            assert "consent" in reply.lower()
            assert "reset" in reply.lower()
            assert "https://discord.com/channels/" in reply
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_bulk_consent_clear_keeps_unrelated_live_ptt_permit():
    """#22: clearing only the 👂 reaction group revokes wake grants without killing unrelated Live PTT permits."""
    mgr = provider()
    session = await live(mgr)
    await session.bot_state.grant_consent(2)
    p1 = session.consent_registry.issue_ptt_permit(1)

    await session.handle_reactions_cleared("consent")
    assert session.consent_registry.snapshot.grants == {}
    assert session.consent_registry.snapshot.permits == {1: p1}
    await session.cleanup()


@pytest.mark.asyncio
async def test_bulk_consent_clear_closes_history_tainted_ptt_window(monkeypatch):
    """#23 (Invariant I2): bulk-clearing 👂 MUST still quarantine-close a Live PTT window tainted by revoked user history."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)
    monkeypatch.setattr(Config, "LIVE_CONTEXT_SCOPE", "channel")

    guild, voice_channel, text_channel, member, vc = make_guild_and_channel()
    bot = MagicMock(user=SimpleNamespace(id=9999))
    bob = SimpleNamespace(
        id=2002,
        display_name="Bob",
        name="Bob",
        bot=False,
        voice=SimpleNamespace(channel=voice_channel),
    )
    voice_channel.voice_states[bob.id] = object()
    orig_get_member = guild.get_member
    guild.get_member = MagicMock(
        side_effect=lambda uid: bob if uid == bob.id else orig_get_member(uid)
    )

    async with FakeLiveWSServer() as server:
        live_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.2",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, live_cfg)
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()
        ctx = MagicMock(
            guild=guild, channel=text_channel, author=member, send=AsyncMock()
        )

        try:
            assert await session.initialize_session(ctx) is True
            # Bob grants wake consent and settles a channel-scoped history turn.
            await session.handle_consent_reaction(bob.id, True)
            import time
            from src.ai_services.events import WindowCloseResult

            mem_key = session.conversation_memory.key_for(
                guild.id, user_id=bob.id, channel_id=voice_channel.id
            )
            now = time.monotonic()
            session.conversation_memory.record_transcript_delta(
                mem_key, "user", "bob's secret context", now=now
            )
            session.conversation_memory.record_transcript_delta(
                mem_key, "assistant", "noted", now=now
            )
            session.conversation_memory.record_window_closed(
                mem_key,
                WindowCloseResult(
                    session_id="s_bob",
                    local_reason="idle",
                    server_reason="client",
                    usage_seconds=1.0,
                    finalized=True,
                    stored=False,
                    quarantined=False,
                ),
                config_fingerprint=session.ai_coordinator.active_ai_service_manager.config_fingerprint,
                grant_token=session.consent_registry.snapshot.grants[bob.id],
                disclosure_epoch=session.consent_registry.snapshot.disclosure_epoch,
                now=now,
                user_id=bob.id,
            )
            # Alice opens a Live window via PTT — because scope="channel", her window carries Bob's history!
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            assert session.live.runtime._ctx is not None
            assert session.live.runtime._ctx.plan.initial_input

            # Clearing the 👂 reaction group revokes Bob's grant -> MUST quarantine-close Alice's PTT window!
            await session.handle_reactions_cleared("consent")
            await wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.STANDBY
                )
            )
            assert session.consent_registry.snapshot.grants == {}
            assert session.conversation_memory.entry(mem_key) is None
            assert session.live.runtime.status.last_close_reason == "consent_revoked"
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_gateway_reconcile_normalizes_variation_selector_and_enumeration_failure():
    """#24 & #25: reconcile normalizes '🎙' (without variation selector) and fails closed on user-enumeration errors."""
    mgr = provider()
    session = await live(mgr)
    await session.handle_pushtotalk_reaction(1, True)
    assert session.bot_state.current_state is BotStateEnum.RECORDING

    async def _users_one():
        yield SimpleNamespace(id=1)

    fake_msg = SimpleNamespace(
        reactions=[SimpleNamespace(emoji="\U0001f399", users=_users_one)]
    )
    session.ui_manager.standby_message = MagicMock()
    session.ui_manager.fetch_status_message = AsyncMock(return_value=fake_msg)

    assert await session.reconcile_after_gateway_reset() is True
    # Recording MUST survive because normalized '🎙' matches '🎙️'.
    assert session.bot_state.current_state is BotStateEnum.RECORDING

    # Now test enumeration error -> fails closed on consent and mentions PTT re-add.
    await session.bot_state.grant_consent(2)

    async def _broken_users():
        raise RuntimeError("discord http 500")
        yield  # pragma: no cover

    broken_msg = SimpleNamespace(
        reactions=[SimpleNamespace(emoji="👂", users=_broken_users)]
    )
    session.ui_manager.fetch_status_message = AsyncMock(return_value=broken_msg)
    assert await session.reconcile_after_gateway_reset() is True
    assert session.bot_state.get_consented_user_ids() == set()
    assert session.consent_registry.snapshot.grants == {}
    assert Config.REACTION_TRIGGER_PTT in session.notices.send_notice.call_args[0][0]
    await session.cleanup()


@pytest.mark.asyncio
async def test_live_busy_health_and_wake_ptt_notices(monkeypatch):
    """#26, #27, #28: self-busy suppressed, other-busy throttled, open_failed/error health safe, wake+PTT explains /hangup."""
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    mgr = provider()
    session = await live(mgr)
    session.ai_coordinator.provider_specs["openai-live"] = spec("openai-live")
    await session.bot_state.set_active_ai_provider_name("openai-live")

    # Self-busy suppressed
    await session.live.on_busy(BusyNotice(1, 1))
    await flush_background(session)
    assert session.notices.send_notice.await_count == 0

    # Other-busy throttled and explains ~8s quiet handoff
    await session.live.on_busy(BusyNotice(2, 1))
    await session.live.on_busy(BusyNotice(2, 1))
    await flush_background(session)
    assert session.notices.send_notice.await_count == 1
    busy_text = session.notices.send_notice.call_args[0][0]
    assert "frees up after" in busy_text
    assert "Please wait or use" not in busy_text

    # open_failed deduped per epoch and names OPENAI_API_KEY + ref
    await session.live.on_health(LiveHealthNotice(3, "open_failed", "auth", user_id=1))
    await session.live.on_health(LiveHealthNotice(3, "open_failed", "auth", user_id=1))
    await flush_background(session)
    assert session.notices.send_notice.await_count == 2
    err_text = session.notices.send_notice.call_args[0][0]
    assert "OPENAI_API_KEY" in err_text
    assert "ref" in err_text

    # Provider error with unsafe detail (spaces) must NOT echo raw text
    session.notices.notice_at.clear()
    await session.live.on_health(
        LiveHealthNotice(4, "error", "raw secret message with spaces")
    )
    await flush_background(session)
    assert session.notices.send_notice.await_count == 3
    assert "raw secret" not in session.notices.send_notice.call_args[0][0]

    # A provider's error code is shown, with the cause when we know it
    for epoch, code, expected in (
        (5, "some_code", "hit an error (`some_code`)"),
        (6, "server_error", "OpenAI had a server problem (`server_error`)"),
        (7, "error", "OpenAI gave no error code"),
    ):
        session.notices.notice_at.clear()
        await session.live.on_health(LiveHealthNotice(epoch, "error", code))
        await flush_background(session)
        assert expected in session.notices.send_notice.call_args[0][0]

    # Wake-opened Live call + PTT add explains /hangup
    fake_rt = MagicMock()
    fake_rt.wait_idle = AsyncMock()
    fake_rt.on_ptt_added = MagicMock(return_value="already_owner")
    fake_rt.status = LiveWindowStatus(
        state=LiveWindowState.ACTIVE,
        owner_user_id=1,
        owner_user_name="Alice",
        consent_source="wake_word",
        session_id="s1",
        usage_seconds=1.0,
        pending_delegations=0,
        stored=False,
        disclosure_version="live.v1",
        stale_ptt_hint=False,
    )
    session.live.runtime = fake_rt
    await session.handle_pushtotalk_reaction(
        1, True, SimpleNamespace(id=1, display_name="Alice")
    )
    await flush_background(session)
    assert "hangup" in session.notices.send_notice.call_args[0][0].lower()
    session.live.runtime = None
    await session.cleanup()


@pytest.mark.asyncio
async def test_initialize_session_permission_preflight_and_create_failure():
    """#29: missing permissions fail before AI connect; ui_manager.create failure posts clear hint."""
    guild, voice_channel, text_channel, member, vc = make_guild_and_channel()
    guild.me = SimpleNamespace(id=9999)
    text_channel.permissions_for = MagicMock(
        return_value=SimpleNamespace(
            send_messages=True, add_reactions=False, read_message_history=True
        )
    )
    voice_channel.permissions_for = MagicMock(
        return_value=SimpleNamespace(connect=True, speak=True)
    )
    bot = MagicMock(user=SimpleNamespace(id=9999))
    session = GuildSession(guild=guild, bot=bot, provider_specs={})
    session.ai_coordinator.ensure_connected = AsyncMock(return_value=True)
    ctx = MagicMock(guild=guild, channel=text_channel, author=member, send=AsyncMock())

    assert await session.initialize_session(ctx) is False
    session.ai_coordinator.ensure_connected.assert_not_awaited()
    assert "Add Reactions" in ctx.send.call_args[0][0]

    # Now permissions pass, but ui_manager.create fails -> posts clear permission hint.
    text_channel.permissions_for = MagicMock(
        return_value=SimpleNamespace(
            send_messages=True, add_reactions=True, read_message_history=True
        )
    )
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.start_listening = MagicMock(return_value=True)
    session.ui_manager.create = AsyncMock(return_value=False)

    assert await session.initialize_session(ctx) is False
    assert "Add Reactions" in ctx.send.call_args[0][0]
    await session.cleanup()


@pytest.mark.asyncio
async def test_live_connect_creates_card_after_capture_and_ready_cue_and_card_copy(
    monkeypatch,
):
    """#30, #31, #32: capture starts before card create; ready cue plays once on ACTIVE if idle; card shows trigger & truthful close reason."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)
    monkeypatch.setattr(Config, "LIVE_READY_CUE", True)

    guild, voice_channel, text_channel, member, vc = make_guild_and_channel()
    bot = MagicMock(user=SimpleNamespace(id=9999))

    async with FakeLiveWSServer() as server:
        live_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.2",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, live_cfg)
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        create_observed: dict[str, object] = {}
        orig_create = session.ui_manager.create

        async def _wrapped_create(ch):
            create_observed["wake_pool"] = session.live.wake_pool
            create_observed["state"] = session.bot_state.current_state
            return await orig_create(ch)

        session.ui_manager.create = _wrapped_create  # type: ignore[method-assign]
        assert isinstance(session.audio_playback_manager, OutputController)
        session.audio_playback_manager._cue_cache["live_start"] = (
            np.ones(48000 * 2 * 40 // 1000, dtype=np.int16) * 1000
        ).tobytes()

        ctx = MagicMock(
            guild=guild, channel=text_channel, author=member, send=AsyncMock()
        )
        try:
            assert await session.initialize_session(ctx) is True
            assert create_observed["wake_pool"] is not None
            assert create_observed["state"] is BotStateEnum.STANDBY

            # Early consent loads detector cleanly.
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.budget.resident
            assert session.live.wake_pool.has_user(member.id)

            # PTT open plays cached ready cue once and renders PTT Live trigger copy.
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            await wait_until(
                lambda: session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE
            )
            assert session.live.cued_epoch == 1
            assert session.audio_playback_manager.is_playing_cue() is True
            active_card = session.ui_manager.get_message_content()
            assert f"**AI**: `🟢 Live ({Config.REACTION_TRIGGER_PTT})" in active_card
            assert f"remove {Config.REACTION_TRIGGER_PTT}" in active_card

            # Verify wake-opened card copy and STANDBY truthful stale tip.
            session.ui_manager.live_status = LiveWindowStatus(
                state=LiveWindowState.ACTIVE,
                owner_user_id=member.id,
                owner_user_name="Alice",
                consent_source="wake_word",
                session_id="s1",
                usage_seconds=5.0,
                pending_delegations=0,
                stored=False,
                disclosure_version="live.v1",
                stale_ptt_hint=True,
                stale_ptt_user_id=member.id,
                last_close_reason="idle",
                last_close_opened=True,
            )
            wake_card = session.ui_manager.get_message_content()
            assert "Live (Alexa)" in wake_card
            assert "/hangup to end" in wake_card
            assert "Tip" not in wake_card  # Never shown while ACTIVE!

            # In STANDBY, truthful idle stale tip appears.
            await session.hangup_live_window(ctx)
            session.ui_manager.live_status = LiveWindowStatus(
                state=LiveWindowState.STANDBY,
                owner_user_id=None,
                owner_user_name=None,
                consent_source=None,
                session_id=None,
                usage_seconds=None,
                pending_delegations=0,
                stored=False,
                disclosure_version="live.v1",
                stale_ptt_hint=True,
                stale_ptt_user_id=member.id,
                last_close_reason="idle",
                last_close_opened=True,
            )
            standby_card = session.ui_manager.get_message_content()
            # Being in the channel is not being connected to the provider.
            assert "**Voice**: `🟢 In channel, waiting" in standby_card
            assert "**AI**: `⚪ Not connected" in standby_card
            assert "ended after" in standby_card and "of silence" in standby_card

            # Verify CONNECTION_ERROR card mentions auto-reconnect + /set + provider line.
            await session.bot_state.set_state(BotStateEnum.CONNECTION_ERROR)
            err_card = session.ui_manager.get_message_content()
            assert "Reconnecting automatically" in err_card
            assert "set openai-live" in err_card
            assert "OPENAI-LIVE" in err_card
        finally:
            await session.cleanup()
