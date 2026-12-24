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

from tests.support.fakes import turn_manager_factory
from tests.support.fake_runner import FakeRunner
from src.bot.session import live_controller
import sys

from src.ai_services.providers.gemini_live import GeminiLiveProvider, GeminiLiveSettings
from src.ai_services.providers.openai_live import OpenAILiveProvider, OpenAILiveSettings
from src.audio.output import OutputController
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_gemini_live_server import FakeGeminiLiveServer
from tests.ai_services.fake_live_server import FakeLiveWSServer
from tests.support.sessions import (
    make_guild_and_channel as _make_guild_and_channel,
    wait_until as _wait_until,
)
from tests.support.providers import openai_live_settings, spec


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
async def test_live_e2e_ptt_audio_output_hangup_and_local_continuity(monkeypatch):
    """Full pipeline: GuildSession + VoiceIngress + OwnerStreamPump + LiveWindowRuntime + OpenAILiveProvider + OutputController."""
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
            enable_web_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            instructions="Be concise.",
            log_provider_content=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
            safety_hmac_key=b"e2e-hmac-secret",
        )
        factories = {
            "openai-live": spec("openai-live", OpenAILiveProvider, live_config)
        }
        session = GuildSession(guild=guild, bot=bot, provider_specs=factories)
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.voice_connection.start_listening = MagicMock(return_value=True)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            assert session.ai_coordinator.is_live_mode is True
            assert isinstance(session.audio_playback_manager, OutputController)
            assert session.live.runtime is not None
            assert session.live.ingress is not None
            assert session.ui_manager.disclosure_version == "live.v1"
            assert "live.v1" in session.ui_manager.get_message_content()

            # 1. Start PTT Live window.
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

            # 2. Feed Discord voice packets through VoiceIngress -> OwnerStreamPump -> OpenAILiveWindowSession.
            for idx in range(6):
                pkt = _make_fake_packet(idx + 1, (idx + 1) * 960)
                session.live.ingress.arrivals.record(
                    pkt.packet, member.id, time.monotonic()
                )
                session.live.ingress.write(member, pkt)
            await _wait_until(
                lambda: any(
                    f.get("type") == "session.input_audio.append" for f in server.frames
                )
            )

            # 3. Server streams back transcripts + 24 kHz PCM output -> OutputController / PcmOutputSource.
            await server.send(
                {
                    "type": "session.input_transcript.delta",
                    "delta": "Hello from Discord",
                }
            )
            await server.send(
                {"type": "session.output_transcript.delta", "delta": "Hi Alice!"}
            )
            await server.send(
                {
                    "type": "session.output_audio.delta",
                    "delta": base64.b64encode(_make_live_24k_pcm(1920, 5000)).decode(),
                }
            )
            await _wait_until(
                lambda: (
                    vc.source is not None
                    and (h := session.audio_playback_manager.snapshot().active_handle)
                    is not None
                    and not h.stream_id.startswith("cue_")
                )
            )
            # Read 48 kHz stereo frames directly from PcmOutputSource and confirm non-silent audio!
            rendered = b"".join(vc.source.read() for _ in range(4))
            assert len(rendered) == 3840 * 4
            assert any(b != 0 for b in rendered)

            # 4. Hang up via /hangup: sends session.close -> session.closed, stays in STANDBY, keeps memory.
            hangup_ctx = MagicMock()
            hangup_ctx.send = AsyncMock()
            await session.hangup_live_window(hangup_ctx)
            assert session.live.runtime.state is LiveWindowState.STANDBY
            await _wait_until(
                lambda: session.bot_state.current_state is BotStateEnum.STANDBY
            )
            assert any(f.get("type") == "session.close" for f in server.frames)
            assert "ended" in hangup_ctx.send.call_args[0][0].lower()

            # Remove stale PTT reaction cleanly, then re-add PTT to verify local continuity injection!
            frame_offset = len(server.frames)
            await session.handle_pushtotalk_reaction(member.id, False, member)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(lambda: len(server.connections) >= 2)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            start_frame = next(
                f
                for f in server.frames[frame_offset:]
                if f.get("type") == "session.start"
            )
            injected_input = start_frame["session"].get("input", [])
            assert len(injected_input) == 2
            assert injected_input[0]["role"] == "user"
            assert injected_input[0]["content"][0]["text"] == "Hello from Discord"
            assert injected_input[1]["role"] == "assistant"
            assert injected_input[1]["content"][0]["text"] == "Hi Alice!"
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_live_e2e_consent_revoke_fences_and_wipes_memory(monkeypatch):
    """Revoking 👂 mid-window fences synchronously, wipes ConversationMemory, and forces a fresh next window."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, _vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeLiveWSServer() as server:
        live_config = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
            safety_hmac_key=b"e2e-hmac-secret",
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai-live": spec("openai-live", OpenAILiveProvider, live_config)
            },
        )
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.voice_connection.start_listening = MagicMock(return_value=True)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            # Grant wake consent and trigger a wake-word Live window.
            await session.handle_consent_reaction(member.id, True)
            grant = session.consent_registry.snapshot.grants[member.id]
            session.live.on_wake_detected(
                member.id,
                grant.token,
                grant.disclosure_epoch,
                0.0,
                0,
            )
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            await server.send(
                {"type": "session.input_transcript.delta", "delta": "Secret message"}
            )
            await asyncio.sleep(0.05)

            # Revoke 👂: must synchronously fence, close window with quarantine, and wipe memory!
            await session.handle_consent_reaction(member.id, False)
            await session.live.runtime.wait_idle()
            assert session.live.runtime.state is LiveWindowState.STANDBY
            assert session.live.runtime.last_result is not None
            assert session.live.runtime.last_result.quarantined is True

            # Re-grant and open again: MUST NOT carry "Secret message" into the new window!
            frame_offset = len(server.frames)
            await session.handle_consent_reaction(member.id, True)
            grant2 = session.consent_registry.snapshot.grants[member.id]
            session.live.on_wake_detected(
                member.id,
                grant2.token,
                grant2.disclosure_epoch,
                0.0,
                0,
            )
            await _wait_until(lambda: len(server.connections) >= 2)
            await _wait_until(
                lambda: any(
                    f.get("type") == "session.start"
                    for f in server.frames[frame_offset:]
                )
            )
            start2 = next(
                f
                for f in server.frames[frame_offset:]
                if f.get("type") == "session.start"
            )
            assert "input" not in start2["session"]
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_turn_to_live_switch_rebuilds_status_message_and_revokes_prior_consent(
    monkeypatch,
):
    """Switching /set openai-live from Turn mode advances disclosure epoch, revokes consent, and rebuilds status message."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, _vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeLiveWSServer() as server:
        live_config = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
            safety_hmac_key=b"e2e-hmac-secret",
        )
        factories = {
            "openai": spec("openai", factory=turn_manager_factory),
            "openai-live": spec("openai-live", OpenAILiveProvider, live_config),
        }
        session = GuildSession(guild=guild, bot=bot, provider_specs=factories)
        session.voice_connection.connect_to_channel = AsyncMock(return_value=True)
        session.voice_connection.current_channel = MagicMock(return_value=voice_channel)
        session.voice_connection.is_connected = MagicMock(return_value=True)
        session.voice_connection.start_listening = MagicMock(return_value=True)
        session.voice_connection.disconnect = AsyncMock()

        ctx = MagicMock()
        ctx.guild = guild
        ctx.channel = text_channel
        ctx.author = member
        ctx.send = AsyncMock()

        try:
            assert await session.initialize_session(ctx) is True
            assert session.ui_manager.disclosure_version == "turn.v1"
            first_msg = session.ui_manager.standby_message
            assert first_msg is not None
            first_msg_id = first_msg.id
            await session.handle_consent_reaction(member.id, True)
            assert member.id in session.bot_state.get_consented_user_ids()

            # Switch to openai-live -> disclosure tier changes turn.v1 -> live.v1!
            await session.set_provider(ctx, "openai-live")
            assert session.ai_coordinator.is_live_mode is True
            assert isinstance(session.audio_playback_manager, OutputController)
            assert session.ui_manager.disclosure_version == "live.v1"
            assert session.ui_manager.standby_message is not None
            assert session.ui_manager.standby_message.id != first_msg_id
            first_msg.delete.assert_awaited_once()
            # Prior Turn consent must NOT silently carry over to Live mode!
            assert session.bot_state.get_consented_user_ids() == set()
            assert session.consent_registry.snapshot.grants == {}
        finally:
            await session.cleanup()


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
    fake_session.hangup_live_window = AsyncMock()
    cog._sessions[1234] = fake_session
    await cog.hangup_command.callback(cog, ctx)
    fake_session.hangup_live_window.assert_awaited_once_with(ctx)


@pytest.mark.asyncio
async def test_b1_turn_to_live_and_back_stops_existing_voice_reader(monkeypatch):
    """B1 regression: Turn <-> Live switch uses real VoiceConnectionManager.stop_listening + start_listening."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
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
            enable_web_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
            safety_hmac_key=b"e2e-hmac-secret",
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai": spec("openai", factory=turn_manager_factory),
                "openai-live": spec("openai-live", OpenAILiveProvider, live_config),
            },
        )
        # Use REAL VoiceConnectionManager.start_listening / stop_listening with vc enforcing Already receiving audio.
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
            assert session.turns.audio_sink is not None

            # Turn -> Live: must stop old reader before attaching VoiceIngress.
            await session.set_provider(ctx, "openai-live")
            assert session.live.runtime is not None
            assert session.live.ingress is not None
            assert session.reader_ok is True
            assert vc.is_listening() is True
            assert session.bot_state.current_state is BotStateEnum.STANDBY

            # Live -> Turn: must stop VoiceIngress reader before attaching ManualControlSink.
            await session.set_provider(ctx, "openai")
            assert session.live.runtime is None
            assert session.turns.audio_sink is not None
            assert session.reader_ok is True
            assert vc.is_listening() is True
            assert session.bot_state.current_state is BotStateEnum.STANDBY
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_b2_voice_reconnect_a_none_a_restores_live_capture_and_memory(
    monkeypatch,
):
    """B2 regression: A -> None -> A preserves ConversationMemory and re-attaches capture."""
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
            enable_web_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            instructions="",
            log_provider_content=False,
            websocket_base_url=server.base_url,
            websocket_connection_options={"proxy": None, "close_timeout": 1},
            safety_hmac_key=b"e2e-hmac-secret",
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
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            await server.send(
                {"type": "session.input_transcript.delta", "delta": "Before drop"}
            )
            await asyncio.sleep(0.05)

            # A -> None (reader_ok stays True as in a transient voice-gateway drop)
            ended = await session.handle_voice_connection_update(voice_channel.id, None)
            assert ended is False
            await session.live.runtime.wait_idle()
            assert session.live.runtime.has_capture is False

            # None -> A (back to origin channel): capture MUST be re-attached!
            ended = await session.handle_voice_connection_update(None, voice_channel.id)
            assert ended is False
            assert session.live.runtime.has_capture is True

            # Release stale PTT and open again: must succeed and carry "Before drop"!
            frame_offset = len(server.frames)
            await session.handle_pushtotalk_reaction(member.id, False, member)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(lambda: len(server.connections) >= 2)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            start_frame = next(
                f
                for f in server.frames[frame_offset:]
                if f.get("type") == "session.start"
            )
            injected = start_frame["session"].get("input", [])
            assert any(m["content"][0]["text"] == "Before drop" for m in injected)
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

    async with FakeLiveWSServer() as server:
        live_config = OpenAILiveSettings(
            api_key="local-only",
            model="gpt-live-1.1",
            voice="marin",
            backend_model="gpt-6-luna",
            backend_reasoning_effort="low",
            enable_web_search=False,
            websocket_base_url=server.base_url,
        )
        session = GuildSession(
            guild=guild,
            bot=bot,
            provider_specs={
                "openai": spec("openai", factory=turn_manager_factory),
                "openai-live": spec("openai-live", OpenAILiveProvider, live_config),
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

        entered_gap = asyncio.Event()
        release_gap = asyncio.Event()
        orig_finish = session.ui_manager.finish_disclosure_rebuild

        async def slow_finish(old_msg, ch, on_posted):
            entered_gap.set()
            await release_gap.wait()
            return await orig_finish(old_msg, ch, on_posted)

        session.ui_manager.finish_disclosure_rebuild = slow_finish  # type: ignore[method-assign]

        try:
            assert await session.initialize_session(ctx) is True
            old_msg_id = session.ui_manager.get_message_id()
            switch_task = asyncio.create_task(session.set_provider(ctx, "openai-live"))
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

    from src.bot.session.live_window import LiveWindowSettings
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
        h.rt._provider = OpenAILiveProvider(h.output, LiveTestWindow(server).config)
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
        h.rt._provider = OpenAILiveProvider(h.output, LiveTestWindow(server).config)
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
        h.rt._provider = OpenAILiveProvider(h.output, LiveTestWindow(server).config)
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
            h.rt._provider = OpenAILiveProvider(h.output, cfg)
            server.allow_started.clear()
            try:
                g = h.consent.grant(ALICE)
                assert h.rt.on_wake_word_detected(ALICE, g.token) == "opened"
                await asyncio.wait_for(server.start_received.wait(), 3)
                for i in range(count):
                    assert h.pump.feed(chunk(i % 251))
                await _wait_until(
                    lambda h=h, count=count: (
                        h.rt._ctx is not None and len(h.rt._ctx.preroll) == count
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
        h.rt._provider = OpenAILiveProvider(h.output, LiveTestWindow(server).config)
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
async def test_gemini_live_e2e_ptt_16k_audio_interrupted_hangup_and_continuity(
    monkeypatch,
):
    """Full Gemini Live Duplex pipeline: GuildSession + 16 kHz OwnerStreamPump + GeminiLiveProvider (real google-genai SDK) + OutputController."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "gemini-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeGeminiLiveServer() as server:
        gemini_live_config = GeminiLiveSettings(
            api_key="local-only",
            model="gemini-live-duplex-1",
            voice="Kore",
            enable_google_search=True,
            store_sessions=False,
            fork_timeout_ms=1500,
            preroll_max_ms=4000,
            instructions="Be concise.",
            log_provider_content=False,
            base_url=server.base_url,
        )
        factories = {
            "gemini-live": spec("gemini-live", GeminiLiveProvider, gemini_live_config)
        }
        session = GuildSession(guild=guild, bot=bot, provider_specs=factories)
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
            assert session.ai_coordinator.is_live_mode is True
            assert isinstance(session.audio_playback_manager, OutputController)
            assert session.live.runtime is not None
            assert session.live.ingress is not None
            assert session.live.pump is not None
            assert session.live.pump._target.sample_rate == 16000
            assert session.ui_manager.disclosure_version == "live.v1"
            msg_text = session.ui_manager.get_message_content()
            assert "live.v1" in msg_text
            assert "Google Gemini" in msg_text

            # 1. Start PTT Live window -> HTTP POST /v1beta/interactions + WS connect.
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
            assert len(server.creates) == 1
            assert server.creates[0]["model"] == "gemini-live-duplex-1"
            assert server.creates[0]["store"] is False
            assert server.creates[0]["tools"] == [{"type": "google_search"}]

            # 2. Feed 48 kHz Discord voice packets -> OwnerStreamPump resamples to 16 kHz mono PCM -> input.audio.append.
            for idx in range(6):
                pkt = _make_fake_packet(idx + 1, (idx + 1) * 960)
                session.live.ingress.arrivals.record(
                    pkt.packet, member.id, time.monotonic()
                )
                session.live.ingress.write(member, pkt)
            audio_frame = await server.wait_for("input.audio.append")
            sent_pcm = base64.b64decode(audio_frame["data"])
            # 40 ms @ 16 kHz mono s16le = 1280 bytes (or multiples of 20 ms = 640 bytes)
            assert len(sent_pcm) > 0 and len(sent_pcm) % 640 == 0

            # 3. Server streams back transcripts + 24 kHz PCM output -> PcmOutputSource renders 48 kHz stereo PCM.
            await server.send(
                {
                    "event_type": "output.transcript.start",
                    "transcript_id": "t_u1",
                    "source": "user",
                }
            )
            await server.send(
                {
                    "event_type": "output.transcript.delta",
                    "transcript_id": "t_u1",
                    "transcription_type": "final",
                    "text": "What is the weather in Tokyo?",
                }
            )
            await server.send(
                {"event_type": "output.transcript.stop", "transcript_id": "t_u1"}
            )
            await server.send(
                {
                    "event_type": "output.transcript.start",
                    "transcript_id": "t_m1",
                    "source": "model",
                }
            )
            await server.send(
                {
                    "event_type": "output.transcript.delta",
                    "transcript_id": "t_m1",
                    "transcription_type": "final",
                    "text": "It is sunny in Tokyo.",
                }
            )
            await server.send(
                {"event_type": "output.transcript.stop", "transcript_id": "t_m1"}
            )
            await server.send({"event_type": "output.audio.start", "stream_id": "s1"})
            await server.send(
                {
                    "event_type": "output.audio.append",
                    "stream_id": "s1",
                    "data": base64.b64encode(_make_live_24k_pcm(1920, 5000)).decode(),
                }
            )
            await _wait_until(
                lambda: (
                    vc.source is not None
                    and (h := session.audio_playback_manager.snapshot().active_handle)
                    is not None
                    and not h.stream_id.startswith("cue_")
                )
            )
            rendered = b"".join(vc.source.read() for _ in range(2))
            assert len(rendered) == 3840 * 2
            assert any(b != 0 for b in rendered)

            # 4. Owner VAD updates policy activity but must NOT arm local ducking (Gemini uses server_event interruption).
            from src.audio.contracts import CaptureIdentity, OwnerVadChanged

            ctx_live = session.live.runtime._ctx
            assert ctx_live is not None
            vad_identity = CaptureIdentity(
                guild_session_id=ctx_live.capture.guild_session_id,
                voice_epoch=ctx_live.capture.voice_epoch,
                reader_epoch=ctx_live.capture.reader_epoch,
                user_id=ctx_live.owner.user_id,
                consent_source=ctx_live.owner.consent_source,
                grant_token=ctx_live.owner.grant_token,
                disclosure_epoch=ctx_live.owner.disclosure_epoch,
                captured_at=time.monotonic(),
                seq=1,
            )
            session.live.runtime._on_owner_vad(
                ctx_live.capture,
                OwnerVadChanged(vad_identity, True, time.monotonic()),
            )
            assert session.live.runtime.policy.owner_speaking is True
            assert session.audio_playback_manager._ducked is False
            assert session.audio_playback_manager._owner_speaking is False

            # 5. Server sends output.interrupted -> OutputController flushes active stream!
            await server.send({"event_type": "output.interrupted"})
            await _wait_until(
                lambda: session.audio_playback_manager.snapshot().active_handle is None
            )

            # 6. /hangup sends interaction.complete -> settles to STANDBY, keeps local memory.
            hangup_ctx = MagicMock()
            hangup_ctx.send = AsyncMock()
            await session.hangup_live_window(hangup_ctx)
            assert session.live.runtime.state is LiveWindowState.STANDBY
            await _wait_until(
                lambda: session.bot_state.current_state is BotStateEnum.STANDBY
            )
            assert server.of_type("interaction.complete")

            # 7. Release stale PTT and re-open -> create #2 injects local transcript continuity!
            await session.handle_pushtotalk_reaction(member.id, False, member)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(lambda: len(server.creates) >= 2)
            await _wait_until(
                lambda: (
                    session.live.runtime is not None
                    and session.live.runtime.state is LiveWindowState.ACTIVE
                )
            )
            injected_input = server.creates[1].get("input", [])
            assert len(injected_input) == 2
            assert injected_input[0]["type"] == "user_input"
            assert (
                injected_input[0]["content"][0]["text"]
                == "What is the weather in Tokyo?"
            )
            assert injected_input[1]["type"] == "model_output"
            assert injected_input[1]["content"][0]["text"] == "It is sunny in Tokyo."
        finally:
            await session.cleanup()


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
            store_sessions=False,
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
            store_sessions=False,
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
            await session.hangup_live_window(ctx)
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
            await session.hangup_live_window(ctx)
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


def test_main_registers_gemini_live_and_validates_lazily(monkeypatch):
    """main.provider_specs includes gemini-live; OpenAI-only startup does not fail when GEMINI_API_KEY is unset."""
    import main as main_module
    from src.exceptions import ConfigurationError

    assert "gemini-live" in main_module.provider_specs
    gemini_live = main_module.provider_specs["gemini-live"]
    assert gemini_live.factory is GeminiLiveProvider
    assert gemini_live.build_config().model == Config.GEMINI_LIVE_MODEL

    monkeypatch.setattr(Config, "GEMINI_API_KEY", None)
    provider = GeminiLiveProvider(MagicMock(), gemini_live.build_config())
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        provider.validate_ready()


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
            assert session.ai_coordinator.is_live_mode is True

            await session.set_provider(ctx, "gemini-live")
            assert session.consent_registry.disclosure_epoch == epoch_before + 1
            assert session.consent_registry.snapshot.grants == {}
            assert session.bot_state.get_consented_user_ids() == set()
            assert "Google Gemini" in session.ui_manager.get_message_content()
        finally:
            await session.cleanup()


def test_live_default_provider_initializes_pcm_output_directly_and_shows_live_ptt_copy(
    monkeypatch,
):
    """Starting with a Live default provider constructs OutputController directly (no throwaway FFmpeg manager) and renders Live PTT wording."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "AUDIO_OUTPUT_BACKEND", "ffmpeg")

    guild, _voice_channel, _text_channel, _member, _vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    session = GuildSession(
        guild=guild,
        bot=bot,
        provider_specs={
            "openai-live": spec(
                "openai-live", OpenAILiveProvider, openai_live_settings(api_key="x")
            )
        },
    )
    assert isinstance(session.audio_playback_manager, OutputController)

    # Turn disclosure shows Turn PTT copy; Live disclosure shows Live call copy.
    session.ui_manager.disclosure_version = "turn.v1"
    assert "start/stop recording" in session.ui_manager.get_message_content()
    session.ui_manager.disclosure_version = "live.v1"
    live_copy = session.ui_manager.get_message_content()
    assert "open a Live call" in live_copy
    assert "keep it on through the reply" in live_copy
