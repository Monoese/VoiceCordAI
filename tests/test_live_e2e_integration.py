"""End-to-end offline integration tests for the full OpenAI Live pipeline.

Exercises the REAL GuildSession, OutputController (PcmOutputSource),
ConsentRegistry, VoiceIngress, OwnerStreamPump, ConversationMemory,
LiveWindowRuntime, OpenAILiveProvider/Session (real openai==3.65.0 SDK),
SessionUIManager, and VoiceCog (/hangup) against the local FakeLiveWSServer.
"""

from __future__ import annotations

import asyncio
import base64
import struct
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.providers.openai_live import OpenAILiveProvider
from src.audio.output import OutputController
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.guild_session import GuildSession
from src.bot.session.live_window import LiveWindowState
from src.bot.state import BotStateEnum
from src.config.config import Config
from tests.ai_services.fake_live_server import FakeLiveWSServer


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


def _make_guild_and_channel(guild_id: int = 5001, channel_id: int = 7001, user_id: int = 42):
    guild = MagicMock()
    guild.id = guild_id
    guild.name = "LiveTestGuild"
    member = MagicMock()
    member.id = user_id
    member.display_name = "Alice"
    member.name = "Alice"
    voice_channel = MagicMock()
    voice_channel.id = channel_id
    voice_channel.voice_states = {user_id: MagicMock()}
    member.voice = SimpleNamespace(channel=voice_channel)
    guild.get_member = MagicMock(side_effect=lambda uid: member if uid == user_id else None)

    vc = MagicMock()
    vc.is_connected.return_value = True
    vc.channel = voice_channel
    vc.is_playing.return_value = False
    vc.is_paused.return_value = False
    vc.source = None

    def _play(source, after=None):
        vc.source = source
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False
        vc._after = after

    def _pause():
        vc.is_playing.return_value = False
        vc.is_paused.return_value = True

    def _resume():
        vc.is_playing.return_value = True
        vc.is_paused.return_value = False

    def _stop():
        vc.is_playing.return_value = False
        vc.is_paused.return_value = False
        vc.source = None

    listening = {"on": False}

    def _listen(sink, after=None):
        if listening["on"]:
            import discord as _discord

            raise _discord.ClientException("Already receiving audio.")
        listening["on"] = True

    def _stop_listening():
        listening["on"] = False

    vc.play = MagicMock(side_effect=_play)
    vc.pause = MagicMock(side_effect=_pause)
    vc.resume = MagicMock(side_effect=_resume)
    vc.stop = MagicMock(side_effect=_stop)
    vc.is_listening = MagicMock(side_effect=lambda: listening["on"])
    vc.stop_listening = MagicMock(side_effect=_stop_listening)
    vc.listen = MagicMock(side_effect=_listen)
    guild.voice_client = vc

    text_channel = MagicMock()
    text_channel.id = 8001
    text_channel.parent_id = None
    msg_counter = [100]

    async def _send(content: str):
        msg_counter[0] += 1
        msg = MagicMock()
        msg.id = msg_counter[0]
        msg.content = content
        msg.channel = text_channel
        msg.add_reaction = AsyncMock()
        msg.edit = AsyncMock()
        msg.delete = AsyncMock()
        return msg

    text_channel.send = AsyncMock(side_effect=_send)
    return guild, voice_channel, text_channel, member, vc


async def _wait_until(predicate, *, limit_s: float = 4.0) -> None:
    deadline = asyncio.get_running_loop().time() + limit_s
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("Timed out waiting for condition")
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
async def test_live_e2e_ptt_audio_output_hangup_and_local_continuity(monkeypatch):
    """Full pipeline: GuildSession + VoiceIngress + OwnerStreamPump + LiveWindowRuntime + OpenAILiveProvider + OutputController."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeLiveWSServer() as server:
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": True,
            "store_sessions": False,
            "fork_timeout_ms": 1500,
            "instructions": "Be concise.",
            "log_provider_content": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
            "safety_hmac_key": b"e2e-hmac-secret",
        }
        factories = {"openai-live": (OpenAILiveProvider, live_config)}
        session = GuildSession(guild=guild, bot=bot, ai_service_factories=factories)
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
            assert session._live_runtime is not None
            assert session._live_ingress is not None
            assert session.ui_manager.disclosure_version == "live.v1"
            assert "live.v1" in session.ui_manager.get_message_content()

            # 1. Start PTT Live window.
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            await _wait_until(lambda: session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE)

            # 2. Feed Discord voice packets through VoiceIngress -> OwnerStreamPump -> OpenAILiveWindowSession.
            for idx in range(6):
                pkt = _make_fake_packet(idx + 1, (idx + 1) * 960)
                session._live_ingress.arrivals.record(
                    pkt.packet, member.id, time.monotonic()
                )
                session._live_ingress.write(member, pkt)
            await _wait_until(
                lambda: any(
                    f.get("type") == "session.input_audio.append"
                    for f in server.frames
                )
            )

            # 3. Server streams back transcripts + 24 kHz PCM output -> OutputController / PcmOutputSource.
            await server.send(
                {"type": "session.input_transcript.delta", "delta": "Hello from Discord"}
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
            await _wait_until(lambda: vc.source is not None)
            # Read 48 kHz stereo frames directly from PcmOutputSource and confirm non-silent audio!
            rendered = b"".join(vc.source.read() for _ in range(4))
            assert len(rendered) == 3840 * 4
            assert any(b != 0 for b in rendered)

            # 4. Hang up via /hangup: sends session.close -> session.closed, stays in STANDBY, keeps memory.
            hangup_ctx = MagicMock()
            hangup_ctx.send = AsyncMock()
            await session.hangup_live_window(hangup_ctx)
            assert session._live_runtime.state is LiveWindowState.STANDBY
            await _wait_until(lambda: session.bot_state.current_state is BotStateEnum.STANDBY)
            assert any(f.get("type") == "session.close" for f in server.frames)
            assert "ended" in hangup_ctx.send.call_args[0][0].lower()

            # Remove stale PTT reaction cleanly, then re-add PTT to verify local continuity injection!
            frame_offset = len(server.frames)
            await session.handle_pushtotalk_reaction(member.id, False, member)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(lambda: len(server.connections) >= 2)
            await _wait_until(
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            start_frame = next(
                f for f in server.frames[frame_offset:] if f.get("type") == "session.start"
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
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": True,
            "store_sessions": False,
            "fork_timeout_ms": 1500,
            "instructions": "",
            "log_provider_content": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
            "safety_hmac_key": b"e2e-hmac-secret",
        }
        session = GuildSession(
            guild=guild,
            bot=bot,
            ai_service_factories={"openai-live": (OpenAILiveProvider, live_config)},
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
            grant = session._consent_registry.snapshot.grants[member.id]
            session._on_live_wake_detected(
                member.id,
                grant.token,
                grant.disclosure_epoch,
                0.0,
                0,
            )
            await _wait_until(
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            await server.send(
                {"type": "session.input_transcript.delta", "delta": "Secret message"}
            )
            await asyncio.sleep(0.05)

            # Revoke 👂: must synchronously fence, close window with quarantine, and wipe memory!
            await session.handle_consent_reaction(member.id, False)
            await session._live_runtime.wait_idle()
            assert session._live_runtime.state is LiveWindowState.STANDBY
            assert session._live_runtime.last_result is not None
            assert session._live_runtime.last_result.quarantined is True

            # Re-grant and open again: MUST NOT carry "Secret message" into the new window!
            frame_offset = len(server.frames)
            await session.handle_consent_reaction(member.id, True)
            grant2 = session._consent_registry.snapshot.grants[member.id]
            session._on_live_wake_detected(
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
                f for f in server.frames[frame_offset:] if f.get("type") == "session.start"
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

    class _StubTurnManager:
        processing_audio_format = (24000, 1)
        response_audio_format = (24000, 1)

        def __init__(self, audio_playback_manager, service_config):
            self._connected = False

        async def connect(self, on_connect, on_disconnect):
            self._connected = True
            return True

        async def disconnect(self):
            self._connected = False

        def is_connected(self):
            return self._connected

        def suppress_callbacks(self):
            pass

        async def aclose(self):
            pass

    async with FakeLiveWSServer() as server:
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": True,
            "store_sessions": False,
            "fork_timeout_ms": 1500,
            "instructions": "",
            "log_provider_content": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
            "safety_hmac_key": b"e2e-hmac-secret",
        }
        factories = {
            "openai": (_StubTurnManager, {}),
            "openai-live": (OpenAILiveProvider, live_config),
        }
        session = GuildSession(guild=guild, bot=bot, ai_service_factories=factories)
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
            assert session._consent_registry.snapshot.grants == {}
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_voice_cog_hangup_command_routes_to_session():
    bot = MagicMock()
    cog = VoiceCog(bot=bot, ai_service_factories={})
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

    class _StubTurnManager:
        processing_audio_format = (24000, 1)
        response_audio_format = (24000, 1)

        def __init__(self, audio_playback_manager, service_config):
            self._connected = False

        async def connect(self, on_connect, on_disconnect):
            self._connected = True
            return True

        async def disconnect(self):
            self._connected = False

        def is_connected(self):
            return self._connected

        def suppress_callbacks(self):
            pass

        async def aclose(self):
            pass

    async with FakeLiveWSServer() as server:
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": True,
            "store_sessions": False,
            "fork_timeout_ms": 1500,
            "instructions": "",
            "log_provider_content": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
            "safety_hmac_key": b"e2e-hmac-secret",
        }
        session = GuildSession(
            guild=guild,
            bot=bot,
            ai_service_factories={
                "openai": (_StubTurnManager, {}),
                "openai-live": (OpenAILiveProvider, live_config),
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
            assert session._audio_sink is not None

            # Turn -> Live: must stop old reader before attaching VoiceIngress.
            await session.set_provider(ctx, "openai-live")
            assert session._live_runtime is not None
            assert session._live_ingress is not None
            assert session.reader_ok is True
            assert vc.is_listening() is True
            assert session.bot_state.current_state is BotStateEnum.STANDBY

            # Live -> Turn: must stop VoiceIngress reader before attaching ManualControlSink.
            await session.set_provider(ctx, "openai")
            assert session._live_runtime is None
            assert session._audio_sink is not None
            assert session.reader_ok is True
            assert vc.is_listening() is True
            assert session.bot_state.current_state is BotStateEnum.STANDBY
        finally:
            await session.cleanup()


@pytest.mark.asyncio
async def test_b2_voice_reconnect_a_none_a_restores_live_capture_and_memory(monkeypatch):
    """B2 regression: A -> None -> A preserves ConversationMemory and re-attaches capture."""
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai-live")
    monkeypatch.setattr(Config, "LIVE_STORE_SESSIONS", False)

    guild, voice_channel, text_channel, member, vc = _make_guild_and_channel()
    bot = MagicMock()
    bot.user = SimpleNamespace(id=9999)

    async with FakeLiveWSServer() as server:
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": True,
            "store_sessions": False,
            "fork_timeout_ms": 1500,
            "instructions": "",
            "log_provider_content": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
            "safety_hmac_key": b"e2e-hmac-secret",
        }
        session = GuildSession(
            guild=guild,
            bot=bot,
            ai_service_factories={"openai-live": (OpenAILiveProvider, live_config)},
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
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            await server.send(
                {"type": "session.input_transcript.delta", "delta": "Before drop"}
            )
            await asyncio.sleep(0.05)

            # A -> None (reader_ok stays True as in a transient voice-gateway drop)
            ended = await session.handle_voice_connection_update(voice_channel.id, None)
            assert ended is False
            await session._live_runtime.wait_idle()
            assert session._live_runtime.has_capture is False

            # None -> A (back to origin channel): capture MUST be re-attached!
            ended = await session.handle_voice_connection_update(None, voice_channel.id)
            assert ended is False
            assert session._live_runtime.has_capture is True

            # Release stale PTT and open again: must succeed and carry "Before drop"!
            frame_offset = len(server.frames)
            await session.handle_pushtotalk_reaction(member.id, False, member)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await _wait_until(lambda: len(server.connections) >= 2)
            await _wait_until(
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            start_frame = next(
                f for f in server.frames[frame_offset:] if f.get("type") == "session.start"
            )
            injected = start_frame["session"].get("input", [])
            assert any(
                m["content"][0]["text"] == "Before drop" for m in injected
            )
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

    class _StubTurnManager:
        processing_audio_format = (24000, 1)
        response_audio_format = (24000, 1)

        def __init__(self, audio_playback_manager, service_config):
            self._connected = False

        async def connect(self, on_connect, on_disconnect):
            self._connected = True
            return True

        async def disconnect(self):
            self._connected = False

        def is_connected(self):
            return self._connected

        def suppress_callbacks(self):
            pass

        async def aclose(self):
            pass

    async with FakeLiveWSServer() as server:
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": False,
            "websocket_base_url": server.base_url,
        }
        session = GuildSession(
            guild=guild,
            bot=bot,
            ai_service_factories={
                "openai": (_StubTurnManager, {}),
                "openai-live": (OpenAILiveProvider, live_config),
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

        async def slow_finish(old_msg, ch):
            entered_gap.set()
            await release_gap.wait()
            return await orig_finish(old_msg, ch)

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
            assert session._consent_registry.snapshot.grants == {}
            assert session.bot_state.get_consented_user_ids() == set()
            release_gap.set()
            await switch_task
            assert session._consent_registry.snapshot.grants == {}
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
        live_config = {
            "api_key": "local-only",
            "model": "gpt-live-1.1",
            "voice": "marin",
            "backend_model": "gpt-6-luna",
            "backend_reasoning_effort": "low",
            "enable_web_search": False,
            "websocket_base_url": server.base_url,
            "websocket_connection_options": {"proxy": None, "close_timeout": 1},
        }
        session = GuildSession(
            guild=guild,
            bot=bot,
            ai_service_factories={"openai-live": (OpenAILiveProvider, live_config)},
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
                lambda: session._live_runtime is not None
                and session._live_runtime.state is LiveWindowState.ACTIVE
            )
            await _wait_until(lambda: session.bot_state.current_state is BotStateEnum.LIVE_ACTIVE)
            await session.handle_pushtotalk_reaction(member.id, True, member)
            await asyncio.sleep(0.05)
            assert session._live_runtime.state is LiveWindowState.ACTIVE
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
        finally:
            await session.cleanup()
