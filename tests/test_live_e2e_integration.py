"""End-to-end offline integration tests for the full OpenAI Live pipeline.

Exercises the REAL GuildSession, OutputController (PcmOutputSource),
ConsentRegistry, VoiceIngress, OwnerStreamPump, ConversationMemory,
LiveWindowRuntime, OpenAILiveProvider/Session (real OpenAI Live SDK),
SessionUIManager, and VoiceCog (/hangup) against the local FakeLiveWSServer.
"""

from __future__ import annotations

import asyncio
import base64
import struct
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support.live_sessions import session_on_fakes
from tests.support.fake_runner import FakeRunner
from src.bot.session import live_controller
import sys

from src.ai_services.providers.gemini_live.config import GeminiLiveSettings
from src.ai_services.providers.gemini_live.provider import GeminiLiveProvider
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from src.ai_services.providers.openai_live.provider import OpenAILiveProvider
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_policy import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.sessions import (
    make_guild_and_channel as _make_guild_and_channel,
    wait_until as _wait_until,
)
from tests.support.providers import spec


def _make_discord_pcm_frame(sample_value: int = 3000) -> bytes:
    """One 20 ms 48 kHz stereo s16le Discord frame (3840 bytes)."""
    return struct.pack("<h", sample_value) * 1920


def _make_live_24k_pcm(samples: int = 960, value: int = 4000) -> bytes:
    """40 ms of 24 kHz mono s16le PCM."""
    return struct.pack("<h", value) * samples


def _make_fake_packet(seq: int, rtp_ts: int, ssrc: int = 777) -> SimpleNamespace:
    return SimpleNamespace(
        pcm=_make_discord_pcm_frame(),
        packet=SimpleNamespace(ssrc=ssrc, timestamp=rtp_ts, sequence=seq),
    )


@pytest.mark.asyncio
async def test_local_task_connect_and_detach_during_settle(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "DELEGATION_MODE", "local")
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset({42}))
    monkeypatch.setattr(Config, "PI_COMMAND", sys.executable)
    monkeypatch.setattr(Config, "PI_WORKDIR", tmp_path)
    runner = FakeRunner()
    monkeypatch.setattr(live_controller, "PiSupervisor", lambda launch: runner)
    guild, voice, channel, member, _ = _make_guild_and_channel()
    member.roles = []
    async with FakeLiveWSServer() as server:

        def config(prefs):
            return replace(
                OpenAILiveSettings.from_config(prefs),
                api_key="local-only",
                websocket_base_url=server.base_url,
                websocket_connection_options={"proxy": None},
            )

        session = GuildSession(
            guild,
            MagicMock(),
            {"openai-live": spec("openai-live", build_config=config)},
        )
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = lambda: voice
        session.voice_connection.is_connected = lambda: True
        session.voice_connection.start_listening = MagicMock(return_value=True)
        session.voice_connection.disconnect = AsyncMock()
        ctx = SimpleNamespace(
            guild=guild, channel=channel, author=member, send=AsyncMock()
        )
        try:
            assert await session.initialize_session(ctx)
            assert "Pi" in session.ui_manager.get_message_content()
            card = SimpleNamespace(id=201, edit=AsyncMock(), delete=AsyncMock())
            channel.send = AsyncMock(return_value=card)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: session.live.runtime.state is LiveWindowState.ACTIVE
            )
            assert server.frames[0]["session"]["delegation"]["type"] == "client"
            await server.delegate("d1", "查天气", 100, late=True)
            await server.send(
                {"type": "session.usage.updated", "usage": {"seconds": 2}}
            )
            await _wait_until(lambda: session.live.runtime.status.usage_seconds == 2)
            assert not runner.jobs and session.live.has_pending_tasks
            await session.handle_pushtotalk_reaction(member.id, False, member)
            job = await runner.started()
            assert job.request.text == "查天气" and not job.abort
            job.finish()
            await session.live.gateway.wait_settled()
            await session.wait_quiescent()
            card.edit.assert_awaited_once()
            assert not any(
                f["type"] == "session.commentary.append" for f in server.frames
            )
        finally:
            await session.cleanup()
            assert runner.closed


@pytest.mark.asyncio
async def test_voice_cog_hangup_command_routes_to_session():
    bot = MagicMock()
    cog = VoiceCog(bot=bot, provider_specs={})
    ctx = MagicMock()
    ctx.guild = SimpleNamespace(id=1234)
    ctx.send = AsyncMock()

    # No active session
    await cog.hangup_command.callback(cog, ctx)
    assert "not currently in a session" in ctx.send.call_args[0][0]

    # Active session
    fake_session = MagicMock()
    fake_session.is_closed = False
    fake_session.live.hangup_live_window = AsyncMock()
    cog._sessions[1234] = fake_session
    await cog.hangup_command.callback(cog, ctx)
    fake_session.live.hangup_live_window.assert_awaited_once_with(ctx)


@pytest.mark.asyncio
async def test_b1_a_switch_and_back_stops_the_existing_voice_reader(monkeypatch):
    """B1 regression: a switch uses real VoiceConnectionManager.stop_listening + start_listening."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    session = session_on_fakes(guild, bot, "openai", "gemini-live")
    session.voice_connection._owned_client = vc
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.disconnect = AsyncMock()

    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = text_channel
    ctx.author = member
    ctx.send = AsyncMock()

    try:
        assert await session.initialize_session(ctx) is True
        assert vc.is_listening() is True

        # Must stop the old reader before attaching the next VoiceIngress.
        await session.set_provider(ctx, "gemini-live")
        assert session.live.runtime is not None
        assert session.live.ingress is not None
        assert session.reader_ok is True
        assert vc.is_listening() is True
        assert session.bot_state.current_state is BotStateEnum.STANDBY

        await session.set_provider(ctx, "openai")
        assert session.live.runtime is not None
        assert session.reader_ok is True
        assert vc.is_listening() is True
        assert session.bot_state.current_state is BotStateEnum.STANDBY
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_b3_consent_reaction_during_disclosure_switch_gap_rejected(monkeypatch):
    """B3 regression: consent reaction during unlocked set_provider teardown cannot become a live.v1 grant."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    session = session_on_fakes(guild, bot, "openai", "gemini-live")
    session.voice_connection._owned_client = vc
    session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
    session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
    session.voice_connection.disconnect = AsyncMock()

    ctx = MagicMock()
    ctx.guild = guild
    ctx.channel = text_channel
    ctx.author = member
    ctx.send = AsyncMock()

    entered_gap = asyncio.Event()
    release_gap = asyncio.Event()
    orig_finish = session.ui_manager.finish_disclosure_rebuild

    async def slow_finish(*args):
        entered_gap.set()
        await release_gap.wait()
        return await orig_finish(*args)

    session.ui_manager.finish_disclosure_rebuild = slow_finish  # type: ignore[method-assign]

    try:
        assert await session.initialize_session(ctx) is True
        old_msg_id = session.ui_manager.get_message_id()
        switch_task = asyncio.create_task(session.set_provider(ctx, "gemini-live"))
        await entered_gap.wait()
        # Old message is already detached synchronously under _action_lock!
        assert session.ui_manager.get_message_id() is None
        assert session.ui_manager.get_message_id() != old_msg_id
        # Even if a reaction callback arrives in the gap, it must be rejected.
        await session.handle_consent_reaction(member.id, True)
        assert session.consent_registry.snapshot.grants == {}
        assert session.bot_state.get_consented_user_ids() == set()
        release_gap.set()
        await switch_task
        assert session.consent_registry.snapshot.grants == {}
    finally:
        await session.cleanup()


@pytest.mark.asyncio
async def test_b4_and_nb1_handoff_state_sync_and_duplicate_ptt_add(monkeypatch):
    """B4 + NB1 regressions: LIVE_CLOSING -> LIVE_OPENING -> LIVE_ACTIVE succeeds and duplicate PTT add does not close own window."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeLiveWSServer() as server:
        live_config = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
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
                "openai-live": spec("openai-live", OpenAILiveProvider, live_config)
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            # Open via PTT, then replay duplicate PTT add: must stay ACTIVE!
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            await _wait_until(
                lambda: session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE
            )
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await asyncio.sleep(0.05)
            assert session.live.runtime.state is LiveWindowState.ACTIVE
            assert session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE

            # Verify LIVE_CLOSING -> LIVE_OPENING -> LIVE_ACTIVE (soft handoff) updates BotState cleanly!
            await session.bot_state.set_live_state(
                BotStateEnum.LIVE_CLOSING, user_id=member.id, user_name="Alice"
            )
            await session.bot_state.set_live_state(
                BotStateEnum.LIVE_OPENING, user_id=99, user_name="Bob"
            )
            assert session.bot_state.current_state is BotStateEnum.LIVE_OPENING
            assert session.bot_state.authority_user_id == 99
            await session.bot_state.set_live_state(
                BotStateEnum.LIVE_ACTIVE, user_id=99, user_name="Bob"
            )
            assert session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE
            assert session.bot_state.get_authority_user_name() == "Bob"

            # Same-state owner replacement updates authority_user_id cleanly (c39bda2 polish).
            updated = await session.bot_state.set_live_state(
                BotStateEnum.LIVE_ACTIVE, user_id=101, user_name="Carol"
            )
            assert updated is True
            assert session.bot_state.authority_user_id == 101
            assert session.bot_state.get_authority_user_name() == "Carol"
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_codex_b1_b2_b4_b5_regressions_with_real_sdk():
    """Regressions for Codex cross-model findings B1 (revoked history/descendant), B2 (foreign-thread signal), B4 (4s/10s pre-roll), B5 (hangup cancels handoff), NB1 (fresh output snapshot at admission)."""
    import threading

    from src.bot.session.live_policy import LiveWindowSettings
    from tests.support.live_harness import (
        ALICE,
        BOB,
        CHANNEL,
        GUILD,
        S,
        chunk,
        make_harness,
    )
    from tests.support.live_windows import Window as LiveTestWindow

    async def _seed_alice(h, server):
        g = h.consent.grant(ALICE)
        assert h.rt.on_wake_word_detected(ALICE, g.token) == "opened"
        await _wait_until(lambda: h.rt.state is S.ACTIVE)
        await server.send(
            {"type": "session.input_transcript.delta", "delta": "alice-secret"}
        )
        key = h.memory.key_for(GUILD, user_id=ALICE, channel_id=CHANNEL)
        await _wait_until(lambda: key in h.memory)
        h.rt.hangup()
        await h.rt.wait_idle()
        assert h.rt.state is S.STANDBY
        return key

    # 1. B1 (user_ptt): PTT open inheriting Alice's wake history + wake revoke before I/O must NOT replay history.
    async with FakeLiveWSServer() as server:
        h = await make_harness(disclosure="live.v1", store=False, scope="user")
        h.rt._provider = OpenAILiveProvider(LiveTestWindow(server).config)
        try:
            key = await _seed_alice(h, server)
            h.consent.issue_ptt_permit(ALICE)
            assert h.rt.on_ptt_added(ALICE) == "opened"
            h.consent.revoke_sync(ALICE)
            assert key not in h.memory
            await h.rt.wait_idle()
            await _wait_until(lambda: h.rt.state is S.STANDBY)
            assert len(server.paths) == 1  # No second socket sent Alice's history!
        finally:
            await h.rt.shutdown()
            await h.rt.provider.aclose()

    # 2. B1 (channel_revoke + descendant fork): Alice revoking during Bob's forked window must quarantine and block descendant fork.
    async with FakeLiveWSServer() as server:
        h = await make_harness(disclosure="live_stored.v1", store=True, scope="channel")
        h.rt._provider = OpenAILiveProvider(LiveTestWindow(server).config)
        try:
            key = await _seed_alice(h, server)
            g_bob = h.consent.grant(BOB)
            assert h.rt.on_wake_word_detected(BOB, g_bob.token) == "opened"
            await _wait_until(lambda: h.rt.state is S.ACTIVE)
            assert server.paths[-1].endswith("/sess_1/fork")
            # Alice revokes while Bob's descendant window is ACTIVE: Bob's window MUST quarantine!
            h.consent.revoke_sync(ALICE)
            assert key not in h.memory
            await h.rt.wait_idle()
            assert h.rt.state is S.STANDBY
            assert h.rt.last_result is not None and h.rt.last_result.quarantined is True
            # Next window for Bob MUST open fresh (NOT /sess_2/fork) and contain no alice-secret.
            assert h.rt.on_wake_word_detected(BOB, g_bob.token) == "opened"
            await _wait_until(lambda: h.rt.state is S.ACTIVE)
            assert server.paths[-1] == "/v1/live/sessions"
            last_start = [f for f in server.frames if f.get("type") == "session.start"][
                -1
            ]
            assert "input" not in last_start["session"]
        finally:
            await h.rt.shutdown()
            await h.rt.provider.aclose()

    # 3. B2: Foreign-thread revoke immediately sets signal.cancelled & signal.quarantine synchronously.
    async with FakeLiveWSServer() as server:
        h = await make_harness(disclosure="live.v1", store=False, scope="user")
        h.rt._provider = OpenAILiveProvider(LiveTestWindow(server).config)
        server.allow_started.clear()
        try:
            g = h.consent.grant(ALICE)
            assert h.rt.on_wake_word_detected(ALICE, g.token) == "opened"
            sig = h.rt._ctx.signal
            t = threading.Thread(target=h.consent.revoke_sync, args=(ALICE,))
            t.start()
            t.join(2)
            assert not t.is_alive()
            assert sig.cancelled is True
            assert sig.quarantine is True
            server.allow_started.set()
            await h.rt.wait_idle()
            await _wait_until(lambda: h.rt.state is S.STANDBY)
        finally:
            server.allow_started.set()
            await h.rt.shutdown()
            await h.rt.provider.aclose()

    # 4. B4: 4,000 ms (100 chunks) and 10,000 ms (250 chunks) pre-roll + live chunk arrive contiguously with 0 drops.
    for preroll_ms, count in ((4000, 100), (10000, 250)):
        async with FakeLiveWSServer() as server:
            cfg = replace(LiveTestWindow(server).config, preroll_max_ms=preroll_ms)
            h = await make_harness(
                disclosure="live.v1",
                store=False,
                scope="user",
                settings=LiveWindowSettings(preroll_max_ms=preroll_ms),
            )
            h.rt._provider = OpenAILiveProvider(cfg)
            server.allow_started.clear()
            try:
                g = h.consent.grant(ALICE)
                assert h.rt.on_wake_word_detected(ALICE, g.token) == "opened"
                await asyncio.wait_for(server.start_received.wait(), 3)
                for i in range(count):
                    assert h.pump.feed(chunk(i % 251))
                await _wait_until(
                    lambda h=h, count=count: (
                        h.rt._ctx is not None and len(h.rt._ctx.preroll.chunks) == count
                    )
                )
                server.allow_started.set()
                await _wait_until(
                    lambda h=h, s=server, count=count: (
                        h.rt.state is S.ACTIVE
                        and h.rt.session is not None
                        and sum("audio" in frame for frame in s.frames) == count
                    )
                )
                live_marker = bytes([254]) * len(chunk(0))
                assert h.pump.feed(live_marker)
                await _wait_until(
                    lambda s=server, marker=live_marker: any(
                        "audio" in f and base64.b64decode(f["audio"]) == marker
                        for f in s.frames
                    )
                )
                sent = [
                    base64.b64decode(f["audio"])[0]
                    for f in server.frames
                    if "audio" in f
                ]
                assert sent == [*(i % 251 for i in range(count)), 254]
            finally:
                server.allow_started.set()
                await h.rt.shutdown()
                await h.rt.provider.aclose()

    # 5. B5 & NB1: Hangup during soft handoff cancels pending handoff (1 socket, STANDBY); active output between ticks rejects handoff.
    async with FakeLiveWSServer() as server:
        h = await make_harness(disclosure="live.v1", store=False, scope="user")
        h.clock.now = time.monotonic()
        h.rt._provider = OpenAILiveProvider(LiveTestWindow(server).config)
        try:
            g_a = h.consent.grant(ALICE)
            assert h.rt.on_wake_word_detected(ALICE, g_a.token) == "opened"
            await _wait_until(lambda: h.rt.state is S.ACTIVE)
            h.clock.advance(9)
            h.rt.tick()
            # NB1: output begins playing AFTER idle tick -> Bob's admission must see busy, NOT handoff!
            h.output.state = "playing"
            g_b = h.consent.grant(BOB)
            assert h.rt.on_wake_word_detected(BOB, g_b.token) == "busy"
            # Once idle again, Bob triggers soft handoff; hangup while close ack is held cancels Bob!
            h.output.state = "idle"
            h.rt.tick()  # Sample the busy → idle edge before advancing the quiet clock.
            assert h.rt.on_wake_word_detected(BOB, g_b.token) == "busy"
            h.clock.advance(9)
            h.rt.tick()
            server.allow_closed.clear()
            assert h.rt.on_wake_word_detected(BOB, g_b.token) == "handoff"
            await asyncio.wait_for(server.close_received.wait(), 2)
            assert h.rt.hangup() is True
            server.allow_closed.set()
            await h.rt.wait_idle()
            await asyncio.sleep(0.05)
            assert h.rt.state is S.STANDBY
            assert len(server.paths) == 1
        finally:
            server.allow_closed.set()
            await h.rt.shutdown()
            await h.rt.provider.aclose()


@pytest.mark.asyncio
async def test_cross_vendor_live_switch_revokes_consent_wipes_memory_and_retargets_pump(
    monkeypatch,
):
    """Switching openai-live <-> gemini-live wipes memory (even with 0 active grants), revokes consent, rebuilds UI, and retargets OwnerStreamPump."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with (
        FakeLiveWSServer() as openai_server,
        FakeGeminiLiveServer() as gemini_server,
    ):
        openai_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            websocket_base_url=openai_server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        gemini_cfg = GeminiLiveSettings(
            api_key="local-only",
            model="gemini-live-duplex-1",
            voice="Kore",
            enable_google_search=True,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            base_url=gemini_server.base_url,
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, openai_cfg),
                "gemini-live": spec("gemini-live", GeminiLiveProvider, gemini_cfg),
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            assert session.live.pump is not None
            assert session.live.pump._target.sample_rate == 24000
            assert "OpenAI" in session.ui_manager.get_message_content()
            msg1 = session.ui_manager.standby_message
            assert msg1 is not None
            epoch1 = session.consent_registry.disclosure_epoch

            # Seed local memory via PTT on openai-live, then hangup and release PTT (zero active grants/permits!).
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            await openai_server.send(
                {
                    "type": "session.input_transcript.delta",
                    "delta": "OpenAI private note",
                }
            )
            key = session.conversation_memory.key_for(
                guild.id, user_id=member.id, channel_id=voice_channel.id
            )
            await _wait_until(lambda: key in session.conversation_memory)
            await session.live.hangup_live_window(ctx)
            await session.handle_pushtotalk_reaction(member.id, False, member)
            assert session.consent_registry.snapshot.grants == {}
            assert session.consent_registry.snapshot.permits == {}

            # Switch openai-live -> gemini-live!
            await session.set_provider(ctx, "gemini-live")
            assert session.consent_registry.disclosure_epoch == epoch1 + 1
            assert key not in session.conversation_memory
            assert session.live.pump is not None
            assert session.live.pump._target.sample_rate == 16000
            msg1.delete.assert_awaited_once()
            msg2 = session.ui_manager.standby_message
            assert msg2 is not None and msg2.id != msg1.id
            assert "Google Gemini" in session.ui_manager.get_message_content()

            # Opening PTT on gemini-live must NOT leak OpenAI's private note.
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            assert "input" not in gemini_server.creates[0]
            await session.live.hangup_live_window(ctx)
            await session.handle_pushtotalk_reaction(member.id, False, member)

            # Grant wake consent under gemini-live, then switch back to openai-live -> consent revoked & pump back to 24 kHz.
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.consent_registry.snapshot.grants
            await session.set_provider(ctx, "openai-live")
            assert session.consent_registry.snapshot.grants == {}
            assert session.bot_state.get_consented_user_ids() == set()
            assert session.live.pump is not None
            assert session.live.pump._target.sample_rate == 24000
            assert "OpenAI" in session.ui_manager.get_message_content()
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_degraded_live_vendor_switch_still_revokes_consent_and_advances_epoch(
    monkeypatch,
):
    """N1 regression: switching openai-live -> gemini-live when _live_runtime is None still revokes prior consent."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with (
        FakeLiveWSServer() as openai_server,
        FakeGeminiLiveServer() as gemini_server,
    ):
        openai_cfg = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=openai_server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
        )
        gemini_cfg = GeminiLiveSettings(
            api_key="local-only",
            model="gemini-live-duplex-1",
            voice="Kore",
            enable_google_search=True,
            base_url=gemini_server.base_url,
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, openai_cfg),
                "gemini-live": spec("gemini-live", GeminiLiveProvider, gemini_cfg),
            },
        )
        session.voice_connection._owned_client = vc
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.consent_registry.snapshot.grants
            epoch_before = session.consent_registry.disclosure_epoch

            # Simulate degraded Live state where capture failed and _live_runtime was torn down.
            await session.live.teardown_live_mode()
            assert session.live.runtime is None

            await session.set_provider(ctx, "gemini-live")
            assert session.consent_registry.disclosure_epoch == epoch_before + 1
            assert session.consent_registry.snapshot.grants == {}
            assert session.bot_state.get_consented_user_ids() == set()
            assert "Google Gemini" in session.ui_manager.get_message_content()
        finally:
            await session.cleanup()
