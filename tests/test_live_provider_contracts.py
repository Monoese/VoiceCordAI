"""LiveProvider interface contracts, Live BotStates, and coordinator support."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    ControlEventSink,
    ProviderCapabilities,
    WindowCloseResult,
    WindowOwner,
)
from src.ai_services.interface import (
    LiveProvider,
    LiveProviderBase,
    LiveWindowSession,
    TurnSendResult,
    is_live_provider,
)
from src.audio.contracts import OutputPort
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.guild_session import GuildSession
from src.bot.state import BotState, BotStateEnum
from src.config.config import Config
from src.exceptions import ConfigurationError
from src.ai_services.providers.openai_live.config import OpenAILiveSettings
from tests.support.providers import openai_live_settings, spec


LIVE_CAPABILITIES = ProviderCapabilities(
    modes=frozenset({"live_window"}),
    input_format=(24000, 1),
    output_format=(24000, 1),
    billing="per_session_second",
    turn_boundaries=False,
    interruption_signal="none",
    output_pacing="server_paced",
    continuity="fork",
    continuity_locks_config=True,
    abort_semantics="close",
)


class FakeLiveProvider(LiveProviderBase):
    capabilities = LIVE_CAPABILITIES

    def __init__(
        self,
        audio_playback_manager: OutputPort,
        service_config: object,
        *,
        ready_error: Exception | None = None,
    ) -> None:
        self._audio_playback_manager = audio_playback_manager
        self._service_config = service_config
        self._ready_error = ready_error
        self.suppressed = False
        self.closed = False
        self.validated = False

    @property
    def processing_audio_format(self) -> tuple[int, int]:
        return (24000, 1)

    @property
    def response_audio_format(self) -> tuple[int, int]:
        return (24000, 1)

    def config_fingerprint(self) -> str:
        return "fake-fp-v1"

    def validate_ready(self) -> None:
        self.validated = True
        if self._ready_error is not None:
            raise self._ready_error

    async def open_window(
        self,
        *,
        window_epoch: int,
        continuity: ContinuityPlan,
        output: OutputPort,
        events: ControlEventSink,
        owner: WindowOwner,
        cancel_signal: AttemptCancelSignal,
        on_ready_check=None,
    ) -> LiveWindowSession:
        raise NotImplementedError

    def suppress_callbacks(self) -> None:
        self.suppressed = True

    async def aclose(self) -> None:
        self.closed = True


def test_is_live_provider_distinguishes_live_and_turn_managers():
    live = FakeLiveProvider(MagicMock(), {})
    assert isinstance(live, LiveProvider)
    assert is_live_provider(live) is True
    assert is_live_provider(None) is False
    assert is_live_provider(MagicMock()) is False


def test_attempt_cancel_signal_preserves_first_reason_and_quarantine():
    sig = AttemptCancelSignal()
    assert sig.cancelled is False
    sig.cancel("consent_revoked", quarantine=True)
    assert sig.cancelled is True
    assert sig.reason == "consent_revoked"
    assert sig.quarantine is True
    sig.cancel("idle", quarantine=False)
    assert sig.reason == "consent_revoked"
    assert sig.quarantine is True


@pytest.mark.asyncio
async def test_bot_state_live_transitions():
    state = BotState()
    assert await state.set_state(BotStateEnum.STANDBY) is True

    assert (
        await state.set_live_state(
            BotStateEnum.LIVE_OPENING,
            user_id=10,
            user_name="Alice",
        )
        is True
    )
    assert state.current_state is BotStateEnum.LIVE_OPENING
    assert state.authority_user_id == 10
    assert state.get_authority_user_name() == "Alice"

    assert (
        await state.set_live_state(
            BotStateEnum.LIVE_ACTIVE,
            user_id=10,
            user_name="Alice",
        )
        is True
    )
    assert state.current_state is BotStateEnum.LIVE_ACTIVE

    assert await state.set_live_state(BotStateEnum.LIVE_CLOSING) is True
    assert state.current_state is BotStateEnum.LIVE_CLOSING

    assert await state.set_state(BotStateEnum.STANDBY) is True
    assert state.authority_user_id == "anyone"
    assert state.get_authority_user_name() == "anyone"


@pytest.mark.asyncio
async def test_bot_state_live_opening_can_abort_directly_to_standby():
    state = BotState()
    await state.set_state(BotStateEnum.STANDBY)
    assert (
        await state.set_live_state(
            BotStateEnum.LIVE_OPENING, user_id=7, user_name="Bob"
        )
        is True
    )
    assert await state.set_state(BotStateEnum.STANDBY) is True
    assert state.current_state is BotStateEnum.STANDBY


@pytest.mark.asyncio
async def test_coordinator_supports_non_persistent_live_provider():
    state = BotState()
    output = MagicMock()
    created: list[FakeLiveProvider] = []

    def factory(audio_playback_manager, service_config):
        p = FakeLiveProvider(audio_playback_manager, service_config)
        created.append(p)
        return p

    coord = AIServiceCoordinator(
        bot_state=state,
        audio_playback_manager=output,
        provider_specs={
            "openai-live": spec(
                "openai-live", factory, openai_live_settings(model="gpt-live-1.1")
            )
        },
        guild_id=123,
    )
    ctx = MagicMock()
    ctx.send = AsyncMock()
    on_connect = AsyncMock()
    on_disconnect = AsyncMock()

    candidate = await coord.prepare_candidate_provider(
        "openai-live", ctx, True, on_connect, on_disconnect
    )
    assert isinstance(candidate, FakeLiveProvider)
    assert candidate.validated is True

    old = await coord.promote_candidate_provider("openai-live", candidate)
    await coord.dispose_manager(old)
    assert coord.is_live_mode is True
    assert coord.is_connected() is True
    assert coord.is_healthy() is True
    assert state.active_ai_provider_name == "openai-live"
    assert coord.cancel_for_manager(coord.active_ai_service_manager) is None
    assert await coord.send_audio_turn(b"\x00\x00") is TurnSendResult.FAILED

    active = coord.active_ai_service_manager
    assert isinstance(active, FakeLiveProvider)
    await coord.shutdown()
    assert active.suppressed is True
    assert active.closed is True
    assert coord.active_ai_service_manager is None


@pytest.mark.asyncio
async def test_coordinator_live_provider_validation_failure_cleans_up():
    state = BotState()
    output = MagicMock()
    created: list[FakeLiveProvider] = []

    def bad_factory(audio_playback_manager, service_config):
        p = FakeLiveProvider(
            audio_playback_manager,
            service_config,
            ready_error=ConfigurationError("missing backend model"),
        )
        created.append(p)
        return p

    coord = AIServiceCoordinator(
        bot_state=state,
        audio_playback_manager=output,
        provider_specs={"openai-live": spec("openai-live", factory=bad_factory)},
        guild_id=123,
    )
    ctx = MagicMock()
    ctx.send = AsyncMock()

    candidate = await coord.prepare_candidate_provider(
        "openai-live", ctx, True, AsyncMock(), AsyncMock()
    )
    assert candidate is None
    assert len(created) == 1
    assert created[0].closed is True
    ctx.send.assert_awaited()


@pytest.mark.asyncio
async def test_guild_session_set_provider_blocks_live_busy_and_promotes_live_provider():
    guild = MagicMock()
    guild.id = 999
    guild.voice_client = None
    bot = MagicMock()

    def live_factory(audio_playback_manager, service_config):
        return FakeLiveProvider(audio_playback_manager, service_config)

    session = GuildSession(
        guild=guild,
        bot=bot,
        provider_specs={"openai-live": spec("openai-live", factory=live_factory)},
    )
    session.flags.voice_ok = True
    session.voice_connection.is_connected = MagicMock(return_value=True)
    session.ui_manager.update_status_message = AsyncMock()

    ctx = MagicMock()
    ctx.send = AsyncMock()

    await session.bot_state.set_state(BotStateEnum.STANDBY)
    await session.bot_state.set_live_state(
        BotStateEnum.LIVE_OPENING, user_id=1, user_name="Alice"
    )
    await session.bot_state.set_live_state(
        BotStateEnum.LIVE_ACTIVE, user_id=1, user_name="Alice"
    )
    await session.set_provider(ctx, "openai-live")
    assert "Finish the current recording or Live window" in ctx.send.call_args[0][0]

    await session.bot_state.set_live_state(BotStateEnum.LIVE_CLOSING)
    await session.bot_state.set_state(BotStateEnum.STANDBY)
    ctx.send.reset_mock()
    await session.set_provider(ctx, "openai-live")
    assert session.ai_coordinator.is_live_mode is True
    assert session.bot_state.active_ai_provider_name == "openai-live"
    assert "OPENAI-LIVE" in ctx.send.call_args[0][0]


def test_validate_live_provider_lazy_rules(monkeypatch):
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(Config, "LIVE_ENABLE_WEB_SEARCH", True)
    monkeypatch.setattr(Config, "LIVE_BACKEND_MODEL", "gpt-6-luna")
    OpenAILiveSettings.from_config().validate()

    monkeypatch.setattr(Config, "LIVE_BACKEND_MODEL", "")
    with pytest.raises(ConfigurationError, match="LIVE_BACKEND_MODEL"):
        OpenAILiveSettings.from_config().validate()

    monkeypatch.setattr(Config, "LIVE_ENABLE_WEB_SEARCH", False)
    OpenAILiveSettings.from_config().validate()

    monkeypatch.setattr(Config, "OPENAI_API_KEY", "")
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        OpenAILiveSettings.from_config().validate()


def test_window_close_result_dataclass_frozen():
    res = WindowCloseResult(
        session_id="sess_1",
        local_reason="idle",
        server_reason="close_requested",
        finalized=True,
        stored=False,
        quarantined=False,
        usage_seconds=12.5,
    )
    assert res.finalized is True
    assert res.usage_seconds == 12.5
