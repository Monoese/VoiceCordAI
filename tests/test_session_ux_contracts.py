"""Session UX contracts: status cards, notices, connect ordering, and gateway reconcile."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.audio.output import OutputController
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import BusyNotice, LiveHealthNotice, LiveWindowStatus
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.live_sessions import live_session, open_call, session_on_fakes
from tests.support.sessions import make_guild_and_channel, make_session, wait_until
from tests.support.providers import spec


@pytest.mark.asyncio
async def test_set_provider_disclosure_change_reply_mentions_reset_and_jump_url(
    monkeypatch,
):
    """#21: a cross-vendor switch reply informs users about consent/history reset and links the new status card."""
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

    session = session_on_fakes(guild, bot, "openai", "gemini-live")
    session.voice_connection._owned_client = vc
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.disconnect = AsyncMock()
    ctx = MagicMock(guild=guild, channel=text_channel, author=member, send=AsyncMock())

    try:
        assert await session.initialize_session(ctx) is True
        await session.set_provider(ctx, "gemini-live")
        reply = ctx.send.call_args[0][0]
        assert "GEMINI-LIVE" in reply
        assert "consent" in reply.lower()
        assert "reset" in reply.lower()
        assert "https://discord.com/channels/" in reply
    finally:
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
    session, provider = await live_session()
    await open_call(session, provider)

    async def _users_one():
        yield SimpleNamespace(id=1)

    fake_msg = SimpleNamespace(
        reactions=[SimpleNamespace(emoji="\U0001f399", users=_users_one)]
    )
    session.ui_manager.standby_message = MagicMock()
    session.ui_manager.fetch_status_message = AsyncMock(return_value=fake_msg)

    assert await session.reconcile_after_gateway_reset() is True
    # The call MUST survive because normalized '🎙' matches '🎙️'.
    assert session.live.runtime.state is LiveWindowState.ACTIVE
    assert set(session.consent_registry.snapshot.permits) == {1}

    # Now test enumeration error -> fails closed on consent and mentions PTT re-add.
    session.consent_registry.grant(2)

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
    """#26, #27, #28: self-busy explained, other-busy throttled, open_failed/error health safe, wake+PTT explains /hangup."""
    monkeypatch.setattr(Config, "LOG_PROVIDER_CONTENT", False)
    session = await make_session()
    session.ai_coordinator.provider_specs["openai-live"] = spec("openai-live")
    await session.bot_state.set_active_ai_provider_name("openai-live")

    # Self-busy: nobody else holds the call; the last one is still ending.
    await session.live.on_busy(BusyNotice(1, 1, "ending"))
    await session.wait_quiescent()
    assert session.notices.send_notice.await_count == 1
    assert "still ending" in session.notices.send_notice.call_args[0][0]
    session.notices.send_notice.reset_mock()

    # Other-busy throttled and explains ~8s quiet handoff
    await session.live.on_busy(BusyNotice(2, 1))
    await session.live.on_busy(BusyNotice(2, 1))
    await session.wait_quiescent()
    assert session.notices.send_notice.await_count == 1
    busy_text = session.notices.send_notice.call_args[0][0]
    assert "there is no queue" in busy_text
    assert "Please wait or use" not in busy_text

    # open_failed deduped per epoch and names OPENAI_API_KEY + ref
    await session.live.on_health(LiveHealthNotice(3, "open_failed", "auth", user_id=1))
    await session.live.on_health(LiveHealthNotice(3, "open_failed", "auth", user_id=1))
    await session.wait_quiescent()
    assert session.notices.send_notice.await_count == 2
    err_text = session.notices.send_notice.call_args[0][0]
    assert "OPENAI_API_KEY" in err_text
    assert "ref" in err_text

    # Provider error with unsafe detail (spaces) must NOT echo raw text
    session.notices.notice_at.clear()
    await session.live.on_health(
        LiveHealthNotice(4, "error", "raw secret message with spaces")
    )
    await session.wait_quiescent()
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
        await session.wait_quiescent()
        assert expected in session.notices.send_notice.call_args[0][0]

    for kind, expected in (
        ("eof_without_closed", "dropped unexpectedly"),
        ("no_answer", "did not answer in time"),
        ("delegation_timeout", "web search took too long"),
    ):
        epoch += 1
        session.notices.notice_at.clear()
        await session.live.on_health(LiveHealthNotice(epoch, kind))
        await session.wait_quiescent()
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
    await session.wait_quiescent()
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
    session.ai_coordinator.ensure_ready = AsyncMock(return_value=True)
    ctx = MagicMock(guild=guild, channel=text_channel, author=member, send=AsyncMock())

    assert await session.initialize_session(ctx) is False
    session.ai_coordinator.ensure_ready.assert_not_awaited()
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
            assert (
                f"**AI**: `🟢 In a call ({Config.REACTION_TRIGGER_PTT})" in active_card
            )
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
            assert "In a call (Alexa)" in wake_card
            assert "/hangup to end" in wake_card
            assert "Tip" not in wake_card  # Never shown while ACTIVE!

            # In STANDBY, truthful idle stale tip appears.
            await session.live.hangup_live_window(ctx)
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

            # Verify CONNECTION_ERROR card mentions auto-reconnect + provider line.
            await session.bot_state.set_state(BotStateEnum.CONNECTION_ERROR)
            err_card = session.ui_manager.get_message_content()
            assert "Reconnecting automatically" in err_card
            assert "OPENAI-LIVE" in err_card
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_clearing_all_reactions_beats_a_call_that_is_still_closing(monkeypatch):
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", True)
    session = await make_session()
    provider = session.ai_coordinator.active_ai_service_manager
    session.consent_registry.advance_disclosure_epoch("live_stored.v1")
    await session.live.start_live_mode(provider)
    await open_call(session, provider)
    provider.may_close.clear()
    await session.handle_pushtotalk_reaction(1, False)
    await asyncio.sleep(0)
    await session.handle_reactions_cleared(None)
    provider.may_close.set()
    await session.live.runtime.wait_idle()
    await open_call(session, provider)
    assert provider.calls[-1]["continuity"].mode == "fresh"
    await session.cleanup()


@pytest.mark.asyncio
async def test_clear_covers_a_shared_history_the_caller_has_not_joined(monkeypatch):
    monkeypatch.setattr(Config, "LIVE_CONTEXT_SCOPE", "channel")
    session, provider = await live_session()
    session.voice_connection.current_channel().voice_states[2] = None
    await open_call(session, provider)
    session.conversation_memory.record_transcript_delta((1, 7), "user", "private")
    await session.handle_pushtotalk_reaction(1, False)
    await session.live.runtime.wait_idle()
    ctx = SimpleNamespace(author=SimpleNamespace(id=2), send=AsyncMock())
    await session.live.clear_history(ctx)
    assert "Done." in ctx.send.await_args.args[0]
    await open_call(session, provider, 2)
    assert provider.calls[-1]["continuity"].mode == "fresh"
    await session.cleanup()
