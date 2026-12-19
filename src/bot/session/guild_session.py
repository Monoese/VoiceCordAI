"""
Guild Session module for managing per-guild bot state and interactions.

This module defines the GuildSession class, which encapsulates all the logic,
state, and resources for the bot's operation within a single Discord guild. This
ensures that the bot can operate in multiple guilds simultaneously without any
state conflicts.
"""

import asyncio
import inspect
import logging
import re
import secrets
from collections import deque
from dataclasses import dataclass
from typing import ClassVar
from collections.abc import Callable, Mapping

import discord
from discord.ext import commands

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
    LiveProvider,
    TurnSendResult,
    is_live_provider,
)
from src.ai_services.registry import ProviderSpec
from src.audio.ingress import VoiceIngress
from src.audio.output import OutputController, create_output_port
from src.audio.owner_pump import OwnerStreamPump
from src.audio.playback import AudioPlaybackManager
from src.audio.processing import (
    UnifiedAudioProcessor,
    AudioFormat,
    ProcessingStrategy,
    DISCORD_FORMAT,
)
from src.audio.sinks import ManualControlSink
from src.audio.wakeword import WakeWordPool
from src.bot.session.ai_service_coordinator import AIServiceCoordinator
from src.bot.session.consent import ConsentRegistry
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.interaction_handler import InteractionHandler, reaction_kind
from src.bot.session.live_window import (
    BusyNotice,
    LiveHealthNotice,
    LiveWindowRuntime,
    LiveWindowState,
    LiveWindowStatus,
)
from src.bot.session.session_ui_manager import (
    SessionUIManager,
    escape_user_text,
    wake_word_name,
)
from src.bot.session.voice_connection_manager import VoiceConnectionManager
from src.bot.state import BotState, BotStateEnum, RecordingMethod
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

_SAFE_CODE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_EMPTY_PTT_TEXT = (
    "I didn't receive any audio from you. Check that you're unmuted "
    "(and holding your Discord push-to-talk key, if you use one)."
)


@dataclass(frozen=True)
class TurnSubmission:
    """Everything a finished turn is bound to, frozen before any await.

    A background turn task may only reach the AI provider while all of these
    still hold: the session was not superseded by a newer recording, the same
    provider manager is active, and (for wake-word turns) the exact consent
    grant that started the recording is still live.
    """

    session_id: int
    user_id: object
    method: RecordingMethod | None
    grant_token: int | None
    manager: IRealtimeAIServiceManager | None
    processing_format: tuple[int, int] | None
    provider_epoch: int
    voice_epoch: int
    channel_id: int | None
    owner_key: object
    provider_name: str | None = None
    min_turn_ms: int | None = None


def _sink_has_detector(sink: object, user_id: int) -> bool:
    for method_name in ("has_user", "has_detector"):
        check = getattr(sink, method_name, None)
        if callable(check):
            result = check(user_id)
            if isinstance(result, bool):
                return result
    detectors = getattr(sink, "_detectors", None)
    return user_id in detectors if isinstance(detectors, dict) else True


class GuildSession:
    """
    Manages all state and logic for the bot's interaction within a single guild.

    This class encapsulates all components required for a voice session, including
    state management, audio playback, voice connection, and AI service interaction.
    Each guild will have its own instance of this class, ensuring complete isolation.

    Every state mutation runs under ``_action_lock``. Recordings are ended only
    through ``_finish_recording_locked``; finished turns are frozen into a
    ``TurnSubmission`` before their background task starts.
    """

    # (guild_id, user_id) pairs holding (or loading) a wake-word detector.
    _global_detectors: ClassVar[set[tuple[int, int]]] = set()

    def __init__(
        self,
        guild: discord.Guild,
        bot: commands.Bot,
        provider_specs: Mapping[str, ProviderSpec],
    ):
        """
        Initializes a new session for a specific guild.

        Args:
            guild: The Discord guild this session belongs to.
            bot: The Discord bot instance.
            provider_specs: Registered providers by name (see src.ai_services.registry).
        """
        self.guild = guild
        self.bot = bot
        self._action_lock = asyncio.Lock()
        self._closed = False
        self._control_lost = False
        self._switching_provider = False
        # Reserved for the whole of one `/set` (staging through Phase 2), so a
        # concurrent `/set` is refused instead of racing the first one.
        self._switch_ticket: object | None = None
        self._pending_grants: dict[int, object] = {}
        self._control_tasks: set[asyncio.Task] = set()
        self.provider_epoch = 0
        self.voice_epoch = 0
        self._reader_epoch = 0
        self.voice_ok = True
        self.reader_ok = True
        self.ai_ok = True
        self._active_grant_token: int | None = None
        self._background_tasks: set[asyncio.Task] = set()
        self._audio_sink: ManualControlSink | None = None
        self._consent_registry = ConsentRegistry(disclosure_version="turn.v1")
        self._conversation_memory = ConversationMemory(scope=Config.LIVE_CONTEXT_SCOPE)
        self._live_ingress: VoiceIngress | None = None
        self._live_pump: OwnerStreamPump | None = None
        self._live_wake_pool: WakeWordPool | None = None
        self._live_runtime: LiveWindowRuntime | None = None
        self._recording_timer: asyncio.Task | None = None
        self._cleanup_task: asyncio.Task | None = None
        self.origin_channel_id: int | None = None
        # Set by the cog: asks it to end this session (fail-closed paths).
        self.on_session_lost: Callable[[str], object] | None = None
        self._resident_detectors: set[int] = set()
        self._detector_loads = asyncio.Semaphore(2)
        self._detector_notice_sent = False

        # Turn bookkeeping: latest-turn-wins and per-grant consent revocation.
        self._turn_tasks: dict[int, tuple[TurnSubmission, asyncio.Task]] = {}
        self._uploading_sessions: set[int] = set()
        self._aborted_sessions: set[int] = set()
        self._last_sent_turn: TurnSubmission | None = None
        self._notice_at: dict[tuple, float] = {}
        self._health_noticed_epochs: deque[int] = deque(maxlen=32)
        self._live_cued_epoch: int = 0
        self._turn_phase_sid: int | None = None
        self._turn_phase_task: asyncio.Task | None = None

        # Cached audio processor instance for efficient reuse
        self._audio_processor = UnifiedAudioProcessor()

        self.bot_state = BotState()
        self.ui_manager = SessionUIManager(
            self.guild, self.bot_state, spec_lookup=lambda: self.ai_coordinator.active_spec,
            provider_names=lambda: self.ai_coordinator.provider_specs.keys(),
        )
        self.ui_manager.on_control_lost = self._on_ui_control_lost
        default_spec = provider_specs.get(Config.AI_SERVICE_PROVIDER)
        default_is_live = default_spec is not None and default_spec.mode == "live"
        if Config.AUDIO_OUTPUT_BACKEND == "pcm" or default_is_live:
            self.audio_playback_manager = create_output_port(self.guild, backend="pcm")
        else:
            self.audio_playback_manager = AudioPlaybackManager(self.guild)
        self.voice_connection = VoiceConnectionManager(
            self.guild, self.audio_playback_manager
        )
        self.ai_coordinator = AIServiceCoordinator(
            bot_state=self.bot_state,
            audio_playback_manager=self.audio_playback_manager,
            provider_specs=provider_specs,
            guild_id=self.guild.id,
        )
        self.ai_coordinator.on_turn_error = self._on_turn_error
        # InteractionHandler must be created last, as it requires a reference to the fully initialized GuildSession
        self.interaction_handler = InteractionHandler(
            guild_id=self.guild.id,
            bot=self.bot,
            ui_manager=self.ui_manager,
            guild_session=self,
        )

    @property
    def is_closed(self) -> bool:
        return self._closed

    async def start_background_tasks(self) -> None:
        """Starts all persistent background tasks for the session."""
        self.ui_manager.start()
        logger.info("Background tasks started for guild %s.", self.guild.id)

    @property
    def cleanup_task(self) -> asyncio.Task | None:
        """The single owned teardown task, once teardown has started."""
        return self._cleanup_task

    @property
    def is_cleaned_up(self) -> bool:
        return self._cleanup_task is not None and self._cleanup_task.done()

    def start_cleanup(self) -> asyncio.Task:
        """Start (or return) the one teardown task every caller joins.

        `_closed` is set and consent revoked synchronously so in-flight operations
        stop promoting new state and audio threads are fenced before any `await`.
        """
        if self._cleanup_task is None:
            self._closed = True
            self._consent_registry.revoke_all_sync()
            self._release_detector_slots()
            self._cleanup_task = asyncio.create_task(self._run_cleanup())
        return self._cleanup_task

    async def cleanup(self) -> None:
        """Join the owned teardown. Cancelling the caller never interrupts it."""
        await asyncio.shield(self.start_cleanup())

    async def wait_quiescent(self) -> None:
        """Wait (to a fixpoint) until no notice/turn/control/Live-callback task is pending.

        Excludes the recording timer (sleeps MAX_RECORDING_SECONDS) and the turn-phase
        watcher (a poller), so it never waits on a live recording or an idle reply.
        """
        live_idle = False
        while True:
            pending = {
                *self._background_tasks,
                *(task for _sub, task in self._turn_tasks.values()),
                *self._control_tasks,
            }
            pending.discard(self._recording_timer)
            if pending := {t for t in pending if not t.done()}:
                live_idle = False
                await asyncio.gather(*pending, return_exceptions=True)
            elif live_idle or self._live_runtime is None:
                return
            else:  # Live callbacks may spawn session tasks while we wait; re-check after.
                await self._live_runtime.wait_idle()
                live_idle = True

    async def _run_cleanup(self) -> None:
        logger.info("Cleaning up session for guild %s", self.guild.id)
        tasks: tuple[asyncio.Task, ...] = ()
        try:
            async with self._action_lock:
                self._abort_turns_locked(lambda _sub: True, cancel_uploads=True)
                tasks = tuple(self._background_tasks)
                for task in tasks:
                    task.cancel()
                for step in (
                    lambda: self._finish_recording_locked(
                        self.bot_state.current_session_id,
                        send_audio=False,
                        target_state=BotStateEnum.IDLE,
                    ),
                    self.bot_state.reset_to_idle,
                ):
                    try:
                        await step()
                    except Exception as exc:
                        log_unexpected(logger, "Session state reset failed for guild %s", self.guild.id, exc=exc, level=logging.ERROR)
                if self._audio_sink:
                    self._audio_sink.cleanup()
                    self._audio_sink = None
        finally:
            # Always release external resources, even if the locked part failed.
            phase_task, self._turn_phase_task = self._turn_phase_task, None
            if phase_task is not None and not phase_task.done():
                phase_task.cancel()
                await asyncio.gather(phase_task, return_exceptions=True)
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for teardown in (
                self._teardown_live_mode,
                self.ui_manager.cleanup,
                self.interaction_handler.cleanup,
                self.ai_coordinator.shutdown,
                self.voice_connection.disconnect,
                self.audio_playback_manager.stop,
            ):
                try:
                    await teardown()
                except Exception as exc:
                    log_unexpected(logger, "Session cleanup failed for guild %s", self.guild.id, exc=exc, level=logging.ERROR)
            self._consent_registry.revoke_all_sync()
        logger.info("Session for guild %s cleaned up.", self.guild.id)

    async def send_notice(self, text: str) -> None:
        """Posts a message next to the session's status message."""
        await self.ui_manager.send_notice(text)

    def _member_name(self, user_id: int | None) -> str:
        if user_id is None:
            return "another user"
        get_member = getattr(self.guild, "get_member", None)
        member = get_member(user_id) if callable(get_member) else None
        raw = getattr(member, "display_name", None) or getattr(member, "name", None)
        if not raw:
            return f"User {user_id}"
        return escape_user_text(str(raw))

    def _spawn_notice(self, text: str) -> None:
        """Schedule a channel notice without awaiting Discord I/O under locks."""
        if self._closed or self._control_lost:
            return
        task = asyncio.create_task(self.send_notice(text))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _throttled_notice(self, key: tuple, text: str, interval_s: float) -> bool:
        now = asyncio.get_running_loop().time()
        last = self._notice_at.get(key)
        if last is not None and now - last < interval_s:
            return False
        self._notice_at[key] = now
        self._spawn_notice(text)
        return True

    async def _safe_ctx_send(self, ctx: commands.Context, text: str) -> None:
        try:
            await ctx.send(text)
        except Exception:
            logger.warning("Failed to send reply in guild %s", self.guild.id)

    # --- AI / voice connection lifecycle ---

    async def _reconcile_locked(self) -> None:
        """Preserve recordings while all three transports remain healthy."""
        if self._closed or self._control_lost:
            return
        voice_up = (
            self.voice_ok and self.reader_ok and self.voice_connection.is_connected()
        )
        ai_up = self.ai_ok and self.ai_coordinator.is_healthy()
        if voice_up and ai_up:
            self.ui_manager.connection_issue = None
            await self.bot_state.recover_to_standby()
        else:
            self.ui_manager.connection_issue = (
                "voice_and_ai"
                if not (voice_up or ai_up)
                else ("voice" if not voice_up else "ai")
            )
            await self._connection_lost_locked()

    def _is_current_manager(self, manager: IRealtimeAIServiceManager | None) -> bool:
        return (
            manager is None or manager is self.ai_coordinator.active_ai_service_manager
        )

    async def _on_ai_connect(
        self, manager: IRealtimeAIServiceManager | None = None
    ) -> None:
        """Provider (re)connected. Re-verified against the active manager under the lock."""
        async with self._action_lock:
            if self._closed or not self._is_current_manager(manager):
                return
            logger.info("AI service connected for guild %s.", self.guild.id)
            self.ai_ok = True
            await self._reconcile_locked()

    async def _on_ai_disconnect(
        self, manager: IRealtimeAIServiceManager | None = None
    ) -> None:
        """Provider socket lost. Stale managers replaced by `/set` are ignored."""
        async with self._action_lock:
            if self._closed or not self._is_current_manager(manager):
                return
            logger.warning("AI service disconnected for guild %s.", self.guild.id)
            self.ai_ok = False
            await self._reconcile_locked()

    async def _connection_lost_locked(self) -> None:
        if self.bot_state.current_state == BotStateEnum.RECORDING:
            await self._finish_recording_locked(
                self.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.CONNECTION_ERROR,
            )
        else:
            await self.bot_state.enter_connection_error_state()

    async def handle_voice_connection_update(
        self,
        before_channel_id: int | None,
        after_channel_id: int | None,
    ) -> bool:
        """Bot's own voice channel changed. Returns True if the session must end.

        The session is bound to the channel it connected to. Landing in any
        other channel (directly, or after a disconnect) fails closed: grants,
        turns and responses are fenced synchronously and the caller ends the
        session. Only a return to the origin channel is preserved.
        """
        origin = self.origin_channel_id
        if (
            after_channel_id is not None
            and origin is not None
            and after_channel_id != origin
            and not self._closed
        ):
            logger.warning(
                "Bot moved out of its session channel in guild %s; ending the session.", self.guild.id
            )
            if self._live_runtime is not None:
                self._live_runtime.on_channel_moved()
            self._fence_session_sync()
            async with self._action_lock:
                self.voice_epoch += 1
                self.voice_ok = False
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            return True
        restarted_reader = False
        async with self._action_lock:
            if self._closed or before_channel_id == after_channel_id:
                return False
            self.voice_epoch += 1
            self.voice_ok = after_channel_id is not None
            if after_channel_id is None:
                logger.warning("Voice connection lost for guild %s.", self.guild.id)
                if self._live_runtime is not None:
                    self._live_runtime.on_voice_lost()
            elif not self.reader_ok:
                if self._live_runtime is not None:
                    restarted_reader = self._start_live_capture_locked()
                else:
                    restarted_reader = self._restart_reader_locked()
            elif self._live_runtime is not None and (
                self._live_pump is None or not self._live_runtime.has_capture
            ):
                if self._live_pump is not None and self.reader_ok:
                    channel = self.voice_connection.current_channel()
                    self._live_runtime.attach_capture(
                        self._live_pump,
                        guild_session_id=self.guild.id,
                        voice_epoch=self.voice_epoch,
                        reader_epoch=self._reader_epoch,
                        channel_id=getattr(channel, "id", None),
                    )
                else:
                    restarted_reader = self._start_live_capture_locked()
            await self._reconcile_locked()
        if restarted_reader and not self._closed:
            await asyncio.gather(
                *(
                    self._ensure_detector(user_id)
                    for user_id in self.bot_state.get_consented_user_ids()
                )
            )
        return False

    def _fence_session_sync(self) -> None:
        """Synchronously mute and invalidate everything before the session ends."""
        if self._closed or self._control_lost:
            return
        self._control_lost = True
        self._consent_registry.revoke_all_sync()
        if self._live_runtime is not None:
            self._live_runtime.on_disconnect()
        self._revoke_sync(all_turns=True)
        self._track_control(
            self.ai_coordinator.cancel_for_manager(
                self.ai_coordinator.active_ai_service_manager
            )
        )
        try:
            self.voice_connection.stop_playback()
        except Exception as exc:
            log_unexpected(logger, "Failed to stop playback in guild %s", self.guild.id, exc=exc, level=logging.ERROR)

    def _request_end(self, reason: str) -> None:
        callback = self.on_session_lost
        if callback is not None and not self._closed:
            callback(reason)

    def _on_ui_control_lost(self) -> None:
        """The status message can no longer be edited: fail closed."""
        if self._closed or self._control_lost:
            return
        logger.warning("Lost the status message in guild %s.", self.guild.id)
        self._fence_session_sync()
        self._request_end("status message unavailable")

    def fence_control_lost(self) -> None:
        """Control plane (channel, thread or guild) disappeared."""
        self._fence_session_sync()

    # --- Voice reader supervision ---

    def _on_reader_stopped(self) -> None:
        """Called on the loop thread when the owned voice reader exits."""
        if self._closed or self._control_lost:
            return
        task = asyncio.create_task(self._handle_reader_lost())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _handle_reader_lost(self) -> None:
        async with self._action_lock:
            if self._closed or self._control_lost or not self.reader_ok:
                return
            logger.error("Voice reader stopped unexpectedly in guild %s.", self.guild.id)
            self.reader_ok = False
            await self._reconcile_locked()
        await self.send_notice(
            "I stopped receiving voice audio. "
            f"Use `{Config.COMMAND_PREFIX}disconnect` and "
            f"`{Config.COMMAND_PREFIX}connect` if it does not recover."
        )

    def _restart_reader_locked(self) -> bool:
        """Replace a stopped/cleaned sink with a fresh ManualControlSink and re-attach."""
        old_sink = self._audio_sink
        if old_sink is None:
            return False
        try:
            if not getattr(old_sink, "_closed", False):
                old_sink.cleanup()
        except Exception as exc:
            log_unexpected(logger, "Error cleaning up previous audio sink in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
        self._release_detector_slots()
        new_sink = ManualControlSink(
            bot_state=self.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=self.on_wake_word_detected,
            on_vad_speech_end=self.on_vad_speech_end,
        )
        self._audio_sink = new_sink
        try:
            self.reader_ok = bool(
                self.voice_connection.start_listening(new_sink, self._on_reader_stopped)
            )
        except Exception as exc:
            log_unexpected(logger, "Failed to restart voice reader in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
            self.reader_ok = False
        if not self.reader_ok:
            new_sink.cleanup()
            return False
        return True

    # --- Live conversation window mode ---

    @staticmethod
    def _target_disclosure_version(provider: object) -> str:
        if not is_live_provider(provider):
            return "turn.v1"
        return "live_stored.v1" if Config.LIVE_STORE_SESSIONS else "live.v1"

    async def _ensure_pcm_output_for_live(self) -> None:
        """OpenAI Live requires the in-process PCM OutputController."""
        if isinstance(self.audio_playback_manager, OutputController):
            self.audio_playback_manager.start()
            return
        old = self.audio_playback_manager
        new_output = create_output_port(self.guild, backend="pcm")
        self.audio_playback_manager = new_output
        self.voice_connection.audio_playback_manager = new_output
        self.ai_coordinator.audio_playback_manager = new_output
        new_output.start()
        try:
            await old.stop()
        except Exception:
            logger.warning(
                "Error stopping legacy playback manager during Live switch in guild %s",
                self.guild.id,
            )

    async def _on_live_status_change(self, status: LiveWindowStatus) -> None:
        """Mirror LiveWindowRuntime state onto BotState and UI."""
        self.ui_manager.live_status = status
        async with self._action_lock:
            if self._closed or self._control_lost:
                return
            current = self.bot_state.current_state
            if current in (BotStateEnum.IDLE, BotStateEnum.CONNECTION_ERROR):
                self.ui_manager.schedule_update()
                return
            target_map = {
                LiveWindowState.STANDBY: BotStateEnum.STANDBY,
                LiveWindowState.OPENING: BotStateEnum.LIVE_OPENING,
                LiveWindowState.ACTIVE: BotStateEnum.LIVE_ACTIVE,
                LiveWindowState.CLOSING: BotStateEnum.LIVE_CLOSING,
                LiveWindowState.QUARANTINE_CLOSE: BotStateEnum.LIVE_CLOSING,
            }
            target = target_map[status.state]
            try:
                if target is BotStateEnum.STANDBY:
                    if current is not BotStateEnum.STANDBY:
                        await self.bot_state.set_state(BotStateEnum.STANDBY)
                elif current is not target or (
                    status.owner_user_id is not None
                    and self.bot_state.authority_user_id != status.owner_user_id
                ):
                    if current is BotStateEnum.STANDBY and target in (
                        BotStateEnum.LIVE_ACTIVE,
                        BotStateEnum.LIVE_CLOSING,
                    ):
                        await self.bot_state.set_live_state(
                            BotStateEnum.LIVE_OPENING,
                            user_id=status.owner_user_id,
                            user_name=status.owner_user_name,
                        )
                    elif current is BotStateEnum.LIVE_CLOSING and target is BotStateEnum.LIVE_ACTIVE:
                        await self.bot_state.set_live_state(
                            BotStateEnum.LIVE_OPENING,
                            user_id=status.owner_user_id,
                            user_name=status.owner_user_name,
                        )
                    await self.bot_state.set_live_state(
                        target,
                        user_id=status.owner_user_id,
                        user_name=status.owner_user_name,
                    )
            except Exception as exc:
                logger.warning(
                    "Failed Live BotState sync %s -> %s in guild %s (%s)",
                    current,
                    target,
                    self.guild.id,
                    type(exc).__name__,
                )
        if (
            Config.LIVE_READY_CUE
            and status.state is LiveWindowState.ACTIVE
            and status.window_epoch != self._live_cued_epoch
            and not self._closed
            and not self._control_lost
        ):
            self._live_cued_epoch = status.window_epoch
            play = getattr(self.audio_playback_manager, "try_play_cue_if_idle", None)
            if callable(play):
                try:
                    play("start_recording")
                except Exception:
                    logger.warning("Live ready cue failed in guild %s", self.guild.id)
        self.ui_manager.schedule_update()

    async def _on_live_health(self, notice: LiveHealthNotice) -> None:
        if self._closed or self._control_lost:
            return
        if notice.kind in ("output_overrun", "unknown_event", "preroll_dropped"):
            return
        if notice.window_epoch in self._health_noticed_epochs:
            return
        now = asyncio.get_running_loop().time()
        last = self._notice_at.get(("live_health",))
        if last is not None and now - last < 10.0:
            return

        spec = self.ai_coordinator.active_spec
        vendor = spec.vendor_label if spec else "the AI provider"
        key_env = f"`{spec.key_env}`" if spec else "the provider API key"
        model_env = f"`{spec.model_env}`" if spec else "the model setting"

        text: str | None = None
        if notice.kind == "open_failed":
            ref = secrets.token_hex(4)
            logger.warning(
                "Guild %s: Live open failed epoch=%s category=%s ref=%s",
                self.guild.id,
                notice.window_epoch,
                notice.detail,
                ref,
            )
            reasons = {
                "auth": f"{vendor} rejected the API key; check {key_env}",
                "not_found": f"the Live model wasn't found; check {model_env}",
                "rate_limited": f"{vendor} is rate-limiting or the account is out of quota",
                "timeout": f"connecting to {vendor} timed out",
                "config": "Live settings are incomplete; check the bot log",
                "connection": f"couldn't reach {vendor}",
            }
            reason = reasons.get(notice.detail, f"couldn't reach {vendor}")
            who = self._member_name(notice.user_id)
            text = f"Couldn't start the Live call for {who}: {reason}. (ref `{ref}`)"
        elif notice.kind == "error":
            if notice.detail == "requires_reconnection":
                return
            code = (
                notice.detail
                if not Config.LOG_PROVIDER_CONTENT
                and isinstance(notice.detail, str)
                and _SAFE_CODE.fullmatch(notice.detail)
                else None
            )
            suffix = f" (`{code}`)" if code else ""
            text = f"The Live call hit a provider error{suffix}."
        elif notice.kind == "eof_without_closed":
            text = "The Live connection dropped unexpectedly."
        elif notice.kind == "delegation_timeout":
            text = "A web search took too long and was dropped."

        if text is None:
            return
        self._health_noticed_epochs.append(notice.window_epoch)
        self._notice_at[("live_health",)] = now
        self._spawn_notice(text)

    async def _on_live_busy(self, notice: BusyNotice) -> None:
        if (
            notice.active_owner_user_id is not None
            and notice.user_id == notice.active_owner_user_id
        ):
            return
        requester = self._member_name(notice.user_id)
        owner = self._member_name(notice.active_owner_user_id)
        idle_s = int(Config.LIVE_HANDOFF_IDLE_S)
        wake = wake_word_name()
        self._throttled_notice(
            ("busy", notice.user_id, notice.active_owner_user_id),
            f"{requester}: {owner} is in a Live call. It frees up after ~{idle_s}s of quiet; "
            f"then say '{wake}' again or remove and re-add {Config.REACTION_TRIGGER_PTT}. "
            f"({owner} can end it with `{Config.COMMAND_PREFIX}hangup`.)",
            20.0,
        )

    def _on_live_wake_detected(
        self,
        user_id: int,
        grant_token: int,
        disclosure_epoch: int,
        detected_at: float,
        serial: int,
    ) -> None:
        """Loop-thread callback from WakeWordPool for Live mode."""
        if (
            self._closed
            or self._control_lost
            or self._live_runtime is None
            or disclosure_epoch != self._consent_registry.disclosure_epoch
            or not self._in_voice_channel(user_id, None)
        ):
            return
        member = self.guild.get_member(user_id)
        name = getattr(member, "display_name", f"User {user_id}")
        self._live_runtime.on_wake_word_detected(
            user_id, grant_token, user_name=name, after_seq=serial
        )

    def _stop_live_capture_sync(self) -> None:
        pump, self._live_pump = self._live_pump, None
        pool, self._live_wake_pool = self._live_wake_pool, None
        ingress, self._live_ingress = self._live_ingress, None
        if pump is not None:
            try:
                pump.close()
            except Exception as exc:
                log_unexpected(logger, "Error closing OwnerStreamPump in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
        if pool is not None:
            try:
                pool.close()
            except Exception as exc:
                log_unexpected(logger, "Error closing WakeWordPool in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
        if ingress is not None:
            try:
                ingress.cleanup()
            except Exception as exc:
                log_unexpected(logger, "Error cleaning up VoiceIngress in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
        self._release_detector_slots()

    def _start_live_capture_locked(self) -> bool:
        """Create and attach VoiceIngress + WakeWordPool + OwnerStreamPump."""
        rt = self._live_runtime
        if rt is None:
            return False
        self._stop_live_capture_sync()
        self.voice_connection.stop_listening()
        self._reader_epoch += 1
        ingress = VoiceIngress(
            self._consent_registry,
            reader_epoch=self._reader_epoch,
        )
        wake_pool = WakeWordPool(ingress, on_detected=self._on_live_wake_detected)
        target_rate = rt.provider.processing_audio_format[0]
        pump = OwnerStreamPump(ingress, target_rate=target_rate)
        pump.start()
        try:
            started = bool(
                self.voice_connection.start_listening(ingress, self._on_reader_stopped)
            )
        except Exception as exc:
            log_unexpected(logger, "Failed to start Live voice ingress in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
            started = False
        if not started:
            pump.close()
            wake_pool.close()
            ingress.cleanup()
            self.reader_ok = False
            return False
        self._live_ingress = ingress
        self._live_wake_pool = wake_pool
        self._live_pump = pump
        self.reader_ok = True
        channel = self.voice_connection.current_channel()
        rt.attach_capture(
            pump,
            guild_session_id=self.guild.id,
            voice_epoch=self.voice_epoch,
            reader_epoch=self._reader_epoch,
            channel_id=getattr(channel, "id", None),
        )
        return True

    async def _start_live_mode_locked(self, provider: LiveProvider) -> bool:
        """Activate LiveWindowRuntime and decoupled Live audio capture."""
        if self._closed:
            return False
        if self._audio_sink is not None:
            try:
                self._audio_sink.cleanup()
            except Exception as exc:
                log_unexpected(logger, "Error cleaning up Turn sink in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
            self._audio_sink = None
        await self._ensure_pcm_output_for_live()
        if self._closed:
            return False
        rt = LiveWindowRuntime(
            guild_id=self.guild.id,
            provider=provider,
            output=self.audio_playback_manager,
            consent=self._consent_registry,
            memory=self._conversation_memory,
            on_status_change=self._on_live_status_change,
            on_busy=self._on_live_busy,
            on_health=self._on_live_health,
        )
        self._live_runtime = rt
        if not self._start_live_capture_locked():
            await self._teardown_live_mode()
            return False
        return True

    async def _teardown_live_mode(self) -> None:
        rt, self._live_runtime = self._live_runtime, None
        self._stop_live_capture_sync()
        self.ui_manager.live_status = None
        if rt is not None:
            await rt.shutdown()

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        """End an active/opening Live conversation window while remaining in STANDBY."""
        rt = self._live_runtime
        if rt is None:
            await ctx.send("Live mode is not active in this session.")
            return
        if rt.state is LiveWindowState.STANDBY:
            await ctx.send("No active Live conversation window to hang up.")
            return
        rt.hangup("user_hangup")
        await rt.wait_idle()
        if rt.state is LiveWindowState.STANDBY:
            await ctx.send(
                f"Live call ended. Still listening; say '{wake_word_name()}' or add "
                f"{Config.REACTION_TRIGGER_PTT} to start another."
            )
        else:
            await ctx.send("Closing the Live conversation window...")

    # --- Consent ---

    def _track_control(self, task: asyncio.Task | None) -> None:
        if task is not None:
            self._control_tasks.add(task)
            task.add_done_callback(self._control_tasks.discard)

    def _stop_response_playback(self) -> None:
        cue = getattr(self.audio_playback_manager, "is_playing_cue", None)
        if not (callable(cue) and cue() is True):
            self.voice_connection.stop_playback()

    def _suppress_submission(self, sub: TurnSubmission) -> None:
        task = self.ai_coordinator.cancel_for_manager(sub.manager, sub.owner_key)
        self._track_control(task)
        if (
            task is not None
            and sub.manager is self.ai_coordinator.active_ai_service_manager
            and sub.session_id == self.bot_state.current_session_id
        ):
            self._stop_response_playback()

    def _revoke_sync(
        self,
        user_id: int | None = None,
        *,
        all_turns: bool = False,
        wake_only: bool = False,
    ) -> set[int]:
        """Fence grants and responses before waiting behind any session action."""
        if user_id is None:
            users = self.bot_state.get_consented_user_ids()
            self._pending_grants.clear()
            self.bot_state.revoke_all_consent_sync()
            if wake_only:
                self._consent_registry.revoke_all_grants_sync()
            else:
                self._consent_registry.revoke_all_sync()
        else:
            users = {user_id}
            self._pending_grants.pop(user_id, None)
            self.bot_state.revoke_consent_sync(user_id)
            self._consent_registry.revoke_sync(user_id)

        def matches(sub: TurnSubmission) -> bool:
            return all_turns or (
                sub.method == RecordingMethod.WakeWord
                and (user_id is None or sub.user_id == user_id)
            )

        self._abort_turns_locked(matches)
        last = self._last_sent_turn
        if last and matches(last):
            self._last_sent_turn = None
            self._suppress_submission(last)
        for sub, _task in self._turn_tasks.values():
            if (
                sub is not last
                and matches(sub)
                and sub.session_id in self._uploading_sessions
            ):
                self._suppress_submission(sub)
        return users

    async def _abort_wake_recording_locked(self, user_id: int) -> None:
        if (
            self.bot_state.current_state == BotStateEnum.RECORDING
            and self.bot_state.recording_method == RecordingMethod.WakeWord
            and self.bot_state.authority_user_id == user_id
        ):
            await self._finish_recording_locked(
                self.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.STANDBY,
            )

    async def handle_consent_reaction(self, user_id: int, added: bool) -> None:
        """A queued grant cannot revive consent after a later remove or clear."""
        if self._closed or self._control_lost or (added and self._switching_provider):
            return
        msg_epoch = getattr(self.ui_manager, "message_epoch", 0)
        ticket = object()
        if added:
            self._pending_grants[user_id] = ticket
        else:
            self._revoke_sync(user_id)
        async with self._action_lock:
            if self._closed or self._control_lost:
                return
            if added:
                if (
                    self._switching_provider
                    or getattr(self.ui_manager, "message_epoch", 0) != msg_epoch
                    or self._pending_grants.get(user_id) is not ticket
                ):
                    return
                del self._pending_grants[user_id]
                await self.bot_state.grant_consent(user_id)
                self._consent_registry.grant(user_id)
            else:
                await self._abort_wake_recording_locked(user_id)
            self.ui_manager.schedule_update()
        if added:
            await self._ensure_detector(user_id)
        else:
            await self._evict_detector(user_id)

    async def handle_reactions_cleared(self, kind: str | None) -> None:
        if self._closed or self._control_lost:
            return
        users = (
            self._revoke_sync(wake_only=(kind == "consent"))
            if kind in (None, "consent")
            else set()
        )
        async with self._action_lock:
            if self._closed or self._control_lost:
                return
            for user_id in users:
                await self._abort_wake_recording_locked(user_id)
            if (
                kind in (None, "ptt")
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            if kind in (None, "ptt") and self._live_runtime is not None:
                for uid in tuple(self._consent_registry.snapshot.permits):
                    self._live_runtime.on_ptt_removed(uid)
                    self._consent_registry.revoke_ptt_permit_sync(uid)
            self.ui_manager.schedule_update()
        for user_id in users:
            await self._evict_detector(user_id)
        await self.ui_manager.restore_reactions()

    async def handle_status_message_deleted(self) -> bool:
        """Fail closed immediately, including PTT and any stalled terminal write."""
        if self._closed or self._control_lost:
            return False
        self._fence_session_sync()
        self.ui_manager.forget_message()
        async with self._action_lock:
            await self._finish_recording_locked(
                self.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.STANDBY,
            )
        return True

    async def _fail_closed_after_uncertain_reset(self) -> bool:
        """Reactions could not be re-verified: drop every consent-bearing capture.

        Wake grants, Live PTT permits and an in-flight Turn PTT recording are
        all discarded (never sent), because none can be re-verified.
        """
        # Read before the fence: `_revoke_sync()` empties the snapshot.
        permit_uids = tuple(self._consent_registry.snapshot.permits)
        revoked = self._revoke_sync()
        ptt_cancelled = False
        async with self._action_lock:
            if self._closed or self._control_lost:
                return False
            for uid in revoked:
                await self._abort_wake_recording_locked(uid)
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
                ptt_cancelled = True
            if self._live_runtime is not None:
                for uid in permit_uids:
                    self._live_runtime.on_ptt_removed(uid)
            if revoked or ptt_cancelled or permit_uids:
                self.ui_manager.schedule_update()
        for uid in revoked:
            await self._evict_detector(uid)
        if revoked or ptt_cancelled or permit_uids:
            parts = ["Connection to Discord was briefly interrupted."]
            if revoked:
                parts.append(
                    f"Re-add {Config.REACTION_GRANT_CONSENT} if you want wake-word listening."
                )
            if ptt_cancelled:
                parts.append("Your push-to-talk recording was discarded, not sent.")
            parts.append(
                f"If {Config.REACTION_TRIGGER_PTT} is still highlighted, remove and re-add it."
            )
            await self.send_notice(" ".join(parts))
        return True

    async def reconcile_after_gateway_reset(self) -> bool:
        """Re-fetch status message and reconcile consent/PTT after Gateway READY/RESUME.

        Returns True if the session remains live, False if the control message
        was deleted or became inaccessible (fail closed).
        """
        if self._closed or self._control_lost:
            return False
        if self.ui_manager.standby_message is None:
            return True
        msg_epoch = getattr(self.ui_manager, "message_epoch", 0)
        try:
            message = await self.ui_manager.fetch_status_message()
        except (discord.NotFound, discord.Forbidden):
            if self.ui_manager.message_epoch != msg_epoch:
                return True
            await self.handle_status_message_deleted()
            return False
        except Exception:
            logger.warning(
                "Could not fetch status message during gateway reconcile in guild %s; "
                "failing closed on wake-word consent.",
                self.guild.id,
            )
            return await self._fail_closed_after_uncertain_reset()

        if message is None:
            return True

        bot_user_id = getattr(getattr(self.bot, "user", None), "id", None)
        live_consent: set[int] = set()
        live_ptt: set[int] = set()
        try:
            for reaction in getattr(message, "reactions", ()):
                kind = reaction_kind(reaction.emoji)
                if kind is None:
                    continue
                target = live_consent if kind == "consent" else live_ptt
                async for user in reaction.users():
                    if bot_user_id is None or user.id != bot_user_id:
                        target.add(user.id)
        except Exception:
            logger.warning(
                "Could not enumerate status reactions during gateway reconcile in guild %s; "
                "failing closed.",
                self.guild.id,
            )
            return await self._fail_closed_after_uncertain_reset()

        revoked = self.bot_state.get_consented_user_ids() - live_consent
        for uid in revoked:
            self._revoke_sync(uid)

        async with self._action_lock:
            if self._closed or self._control_lost:
                return False
            for uid in revoked:
                await self._abort_wake_recording_locked(uid)
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
                and self.bot_state.authority_user_id not in live_ptt
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            if self._live_runtime is not None:
                for uid in tuple(self._consent_registry.snapshot.permits):
                    if uid not in live_ptt:
                        self._live_runtime.on_ptt_removed(uid)
                        self._consent_registry.revoke_ptt_permit_sync(uid)
            if revoked:
                self.ui_manager.schedule_update()

        for uid in revoked:
            await self._evict_detector(uid)
        return True

    # --- Wake-word detector residency ---

    def _detector_caps(self) -> tuple[int, int]:
        return (
            Config.MAX_WAKE_WORD_DETECTORS_PER_GUILD,
            Config.MAX_WAKE_WORD_DETECTORS_GLOBAL,
        )

    def _release_detector_slot(self, user_id: int) -> None:
        self._resident_detectors.discard(user_id)
        GuildSession._global_detectors.discard((self.guild.id, user_id))

    def _release_detector_slots(self) -> None:
        for user_id in tuple(self._resident_detectors):
            self._release_detector_slot(user_id)

    async def _ensure_detector(self, user_id: int) -> None:
        """Load a detector only for a consented user who is in the bot's channel.

        Consent itself is cheap; detector residency is bounded per guild and
        globally, and models load off the event loop with bounded concurrency.
        """
        if self._live_wake_pool is not None:
            pool = self._live_wake_pool
            grant = self._consent_registry.snapshot.grants.get(user_id)
            if (
                self._closed
                or self._control_lost
                or grant is None
                or user_id in self._resident_detectors
                or not self._in_voice_channel(user_id, None)
            ):
                return
            per_guild, global_cap = self._detector_caps()
            if (
                len(self._resident_detectors) >= per_guild
                or len(GuildSession._global_detectors) >= global_cap
            ):
                logger.warning(
                    "Wake-word detector budget reached in guild %s; user %s can still use push-to-talk.", self.guild.id, user_id
                )
                return
            self._resident_detectors.add(user_id)
            GuildSession._global_detectors.add((self.guild.id, user_id))
            if not pool.add_user(user_id, grant.token):
                self._release_detector_slot(user_id)
            return

        sink = self._audio_sink
        token = self.bot_state.get_consent_token(user_id)
        if (
            sink is None
            or self._closed
            or self._control_lost
            or token is None
            or user_id in self._resident_detectors
            or not self._in_voice_channel(user_id, None)
        ):
            return
        per_guild, global_cap = self._detector_caps()
        if (
            len(self._resident_detectors) >= per_guild
            or len(GuildSession._global_detectors) >= global_cap
        ):
            logger.warning(
                "Wake-word detector budget reached in guild %s; user %s can still use push-to-talk.", self.guild.id, user_id
            )
            return
        self._resident_detectors.add(user_id)
        GuildSession._global_detectors.add((self.guild.id, user_id))
        loaded = False
        try:
            async with self._detector_loads:
                if self._audio_sink is sink and self.bot_state.is_consent_token_valid(
                    user_id, token
                ):
                    await asyncio.to_thread(sink.add_user, user_id, token)
                    loaded = _sink_has_detector(sink, user_id)
        except Exception as exc:
            log_unexpected(logger, "Wake-word detector load failed in guild %s", self.guild.id, exc=exc, level=logging.ERROR)
        finally:
            if not loaded:
                self._release_detector_slot(user_id)
        if not loaded:
            if self.bot_state.is_consent_token_valid(user_id, token):
                await self._detector_failed_notice()
            return
        if (
            self._audio_sink is not sink
            or self._closed
            or user_id not in self._resident_detectors
            or not self.bot_state.is_consent_token_valid(user_id, token)
            or not self._in_voice_channel(user_id, None)
        ):
            # Revoked, left or torn down while loading: never keep it resident.
            await self._evict_detector(user_id, sink)

    async def _detector_failed_notice(self) -> None:
        if self._detector_notice_sent or self._closed:
            return
        self._detector_notice_sent = True
        await self.send_notice(
            "Wake word detection could not start for a user. Push-to-talk still works."
        )

    async def _evict_detector(self, user_id: int, sink: object = None) -> None:
        if sink is None and self._live_wake_pool is not None:
            try:
                self._live_wake_pool.remove_user(user_id)
            finally:
                self._release_detector_slot(user_id)
            return
        sink = sink or self._audio_sink
        try:
            if sink is not None:
                await asyncio.to_thread(sink.remove_user, user_id)
        finally:
            self._release_detector_slot(user_id)

    # --- Recording start ---

    def _interrupt_ongoing_playback(self) -> None:
        """Interrupt playback and the active response without awaiting the network.

        Runs under `_action_lock`. The provider suppresses its response and
        snapshots `played_ms` synchronously; the remote cancel/truncate runs in
        a provider-owned control task ordered ahead of the next turn's first
        write on the same socket.
        """
        self._track_control(
            self.ai_coordinator.cancel_for_manager(
                self.ai_coordinator.active_ai_service_manager
            )
        )
        self.voice_connection.stop_playback()

    def _in_voice_channel(self, user_id: int, member: discord.Member | None) -> bool:
        """True if `user_id` is in the bot's current voice channel."""
        channel = self.voice_connection.current_channel()
        if channel is None:
            return False
        states = getattr(channel, "voice_states", None)
        if isinstance(states, dict):
            return user_id in states
        voice = getattr(member, "voice", None)
        return voice is not None and getattr(voice, "channel", None) == channel

    async def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | None = None,
    ) -> None:
        if added and self._switching_provider:
            return
        if self._live_runtime is not None:
            if self._closed or self._control_lost:
                return
            rt = self._live_runtime
            if added:
                if not self._in_voice_channel(user_id, member):
                    return
                if self._consent_registry.snapshot.permits.get(user_id) is None:
                    self._consent_registry.issue_ptt_permit(user_id)
                name = getattr(
                    member or self.guild.get_member(user_id),
                    "display_name",
                    f"User {user_id}",
                )
                admission = rt.on_ptt_added(user_id, user_name=name)
                if (
                    admission == "already_owner"
                    and rt.status.consent_source == "wake_word"
                ):
                    self._throttled_notice(
                        ("wake_ptt", user_id),
                        f"{escape_user_text(str(name))}: this call was started with the wake word, "
                        f"so {Config.REACTION_TRIGGER_PTT} won't end it. "
                        f"Use `{Config.COMMAND_PREFIX}hangup` when you're done.",
                        60.0,
                    )
            else:
                rt.on_ptt_removed(user_id)
                self._consent_registry.revoke_ptt_permit_sync(user_id)
            return

        async with self._action_lock:
            if self._closed:
                return
            if added:
                if self._switching_provider or self.ai_coordinator.is_live_mode is True:
                    return
                await self._start_recording_locked(
                    user_id, member, RecordingMethod.PushToTalk
                )
            elif (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.recording_method == RecordingMethod.PushToTalk
                and self.bot_state.authority_user_id == user_id
            ):
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=True,
                    target_state=BotStateEnum.STANDBY,
                )

    async def on_wake_word_detected(
        self, user: discord.Member, grant_token: int | None = None
    ) -> None:
        """Sink callback. Starts a wake-word recording only under the live grant."""
        logger.info("Wake word event for user %s in guild %s", user.id, self.guild.id)
        async with self._action_lock:
            if self._closed or not self.bot_state.is_consent_token_valid(
                user.id, grant_token
            ):
                return
            await self._start_recording_locked(
                user.id, user, RecordingMethod.WakeWord, grant_token
            )

    async def _start_recording_locked(
        self,
        user_id: int,
        member: discord.Member | None,
        method: RecordingMethod,
        grant_token: int | None = None,
    ) -> None:
        if (
            self._control_lost
            or self.bot_state.current_state != BotStateEnum.STANDBY
            or not self._in_voice_channel(user_id, member)
        ):
            return
        self._interrupt_ongoing_playback()
        if (
            self._closed
            or self.bot_state.current_state != BotStateEnum.STANDBY
            or not self._in_voice_channel(user_id, member)
            or (
                method == RecordingMethod.WakeWord
                and not self.bot_state.is_consent_token_valid(user_id, grant_token)
            )
        ):
            return
        # Latest turn wins: anything still converting/uploading is superseded.
        self._abort_turns_locked(lambda _sub: True)
        self._clear_turn_phase()
        self._last_sent_turn = None
        self._active_grant_token = grant_token
        await self.bot_state.start_recording(
            method=method,
            user_id=user_id,
            user_name=getattr(member, "name", None),
        )
        if self._audio_sink:
            self._audio_sink.enable_vad(method == RecordingMethod.WakeWord)
        self._start_recording_timer()
        if method == RecordingMethod.WakeWord:
            await self.audio_playback_manager.play_cue("start_recording")

    # --- Recording end ---

    async def on_vad_speech_end(
        self, session_id: int, speech_detected: bool = True
    ) -> None:
        """Sink callback: VAD ended `session_id`. Drains only that exact session.

        A wake-word recording in which VAD never heard speech is discarded.
        """
        async with self._action_lock:
            if (
                self._closed
                or self.bot_state.current_state != BotStateEnum.RECORDING
                or self.bot_state.recording_method != RecordingMethod.WakeWord
                or self.bot_state.current_session_id != session_id
            ):
                return
            logger.info("VAD detected end of speech. Transitioning to STANDBY.")
            await self._finish_recording_locked(
                session_id,
                send_audio=speech_detected,
                target_state=BotStateEnum.STANDBY,
            )

    def _freeze_submission(self) -> TurnSubmission:
        state = self.bot_state
        spec = self.ai_coordinator.active_spec
        return TurnSubmission(
            session_id=state.current_session_id,
            user_id=state.authority_user_id,
            method=state.recording_method,
            grant_token=self._active_grant_token,
            manager=self.ai_coordinator.active_ai_service_manager,
            processing_format=self.ai_coordinator.get_processing_audio_format(),
            provider_epoch=self.provider_epoch,
            voice_epoch=self.voice_epoch,
            channel_id=getattr(self.voice_connection.current_channel(), "id", None),
            owner_key=object(),
            provider_name=state.active_ai_provider_name,
            min_turn_ms=spec.min_turn_ms if spec is not None else None,
        )

    async def _finish_recording_locked(
        self,
        expected_session_id: int,
        *,
        send_audio: bool,
        target_state: BotStateEnum,
    ) -> None:
        """The sole owner of recording drain, discard, and timer cancellation.

        Every way a recording can end (PTT release, VAD, time limit, speaker
        leaving, consent revoke, AI/voice loss, channel move, cleanup) goes
        through here. Caller holds `_action_lock`.
        """
        state = self.bot_state
        if (
            state.current_state != BotStateEnum.RECORDING
            or state.current_session_id != expected_session_id
        ):
            return
        self._cancel_recording_timer()
        if state.recording_method == RecordingMethod.WakeWord:
            send_audio = send_audio and state.is_consent_token_valid(
                state.authority_user_id, self._active_grant_token
            )
        send_audio = send_audio and not self._closed and not self._control_lost
        submission = self._freeze_submission() if send_audio else None
        if self._audio_sink:
            if send_audio:
                method = state.recording_method
                uid = state.authority_user_id
                audio = self._audio_sink.stop_and_get_audio(expected_session_id)
                if audio:
                    self._handle_finished_recording(audio, submission)
                elif method == RecordingMethod.PushToTalk:
                    self._throttled_notice(("empty_ptt", uid), _EMPTY_PTT_TEXT, 30.0)
            else:
                self._audio_sink.abort_recording(expected_session_id)
        self._active_grant_token = None
        if target_state == BotStateEnum.STANDBY:
            await state.stop_recording()
        else:
            await state.set_state(target_state)

    def _start_recording_timer(self) -> None:
        """Ends the recording automatically once it reaches MAX_RECORDING_SECONDS."""
        self._cancel_recording_timer()
        task = asyncio.create_task(
            self._enforce_recording_limit(self.bot_state.current_session_id)
        )
        self._recording_timer = task
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _cancel_recording_timer(self) -> None:
        task = self._recording_timer
        self._recording_timer = None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _enforce_recording_limit(self, session_id: int) -> None:
        await asyncio.sleep(Config.MAX_RECORDING_SECONDS)
        async with self._action_lock:
            if (
                self.bot_state.current_state != BotStateEnum.RECORDING
                or self.bot_state.current_session_id != session_id
            ):
                return
            method = self.bot_state.recording_method
            logger.warning(
                "Recording in guild %s reached the %gs limit; sending what was captured.", self.guild.id, Config.MAX_RECORDING_SECONDS
            )
            await self._finish_recording_locked(
                session_id, send_audio=True, target_state=BotStateEnum.STANDBY
            )
            limit_s = int(Config.MAX_RECORDING_SECONDS)
            if method == RecordingMethod.PushToTalk:
                self._spawn_notice(
                    f"Recording hit the {limit_s}s limit and was sent. "
                    f"Remove and re-add {Config.REACTION_TRIGGER_PTT} to record again."
                )
            else:
                self._spawn_notice(f"Recording hit the {limit_s}s limit and was sent.")

    async def handle_member_voice_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        """Keeps detector residency and the active recording in step with voice.

        A consented user joining the bot's channel gets a detector; leaving it
        evicts the detector and discards their recording.
        """
        bot_channel = self.voice_connection.current_channel()
        if bot_channel is None or before.channel == after.channel:
            return
        if after.channel == bot_channel:
            await self._ensure_detector(member.id)
            return
        if before.channel != bot_channel:
            return
        async with self._action_lock:
            if (
                self.bot_state.current_state == BotStateEnum.RECORDING
                and self.bot_state.authority_user_id == member.id
            ):
                logger.info(
                    "User %s left the voice channel while recording; discarding the recording.", member.id
                )
                await self._finish_recording_locked(
                    self.bot_state.current_session_id,
                    send_audio=False,
                    target_state=BotStateEnum.STANDBY,
                )
            elif (
                self._live_runtime is not None
                and self._live_runtime.status.owner_user_id == member.id
            ):
                logger.info(
                    "User %s left the voice channel during Live window; ending window.", member.id
                )
                self._live_runtime.hangup("voice_lost")
        if member.id in self._resident_detectors:
            await self._evict_detector(member.id)

    # --- Turn submission ---

    def _turn_aborted(self, submission: TurnSubmission) -> bool:
        """True once `submission` must not (or no longer) reach the provider."""
        if (
            self._closed
            or self._control_lost
            or submission.session_id in self._aborted_sessions
            or submission.session_id != self.bot_state.current_session_id
            or submission.provider_epoch != self.provider_epoch
            or submission.voice_epoch != self.voice_epoch
            or submission.channel_id
            != getattr(self.voice_connection.current_channel(), "id", None)
        ):
            return True
        if self.ai_coordinator.active_ai_service_manager is not submission.manager:
            return True
        return (
            submission.method == RecordingMethod.WakeWord
            and not self.bot_state.is_consent_token_valid(
                submission.user_id, submission.grant_token
            )
        )

    def _abort_turns_locked(
        self,
        predicate: Callable[[TurnSubmission], bool],
        *,
        cancel_uploads: bool = False,
    ) -> None:
        """Marks matching pending turns aborted.

        Turns still converting are cancelled outright; turns already uploading
        observe the abort through `should_abort` so the provider can stop
        between wire writes and quarantine a partially written socket.
        """
        for session_id, (submission, task) in list(self._turn_tasks.items()):
            if not predicate(submission):
                continue
            self._aborted_sessions.add(session_id)
            if cancel_uploads or session_id not in self._uploading_sessions:
                task.cancel()

    def _set_turn_phase(self, sid: int, phase: str) -> None:
        self._turn_phase_sid = sid
        self.ui_manager.turn_phase = phase
        self.ui_manager.schedule_update()

    def _clear_turn_phase(self, sid: int | None = None) -> None:
        if sid is not None and sid != self._turn_phase_sid:
            return
        self._turn_phase_sid = None
        if self.ui_manager.turn_phase is not None:
            self.ui_manager.turn_phase = None
            self.ui_manager.schedule_update()
        task = self._turn_phase_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            self._turn_phase_task = None

    async def _watch_first_audio(self, sid: int) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + Config.TURN_REPLY_WAIT_S
        try:
            while self._turn_phase_sid == sid and not self._closed:
                try:
                    playing = bool(self.voice_connection.is_playing())
                except Exception:
                    playing = False
                if playing or loop.time() >= deadline:
                    break
                await asyncio.sleep(0.25)
        finally:
            if self._turn_phase_sid == sid:
                self._clear_turn_phase(sid)
            if self._turn_phase_task is asyncio.current_task():
                self._turn_phase_task = None

    def _on_turn_error(self, code: str) -> None:
        if self._closed or self._control_lost or self.ai_coordinator.is_live_mode:
            return
        safe_code = code if isinstance(code, str) and _SAFE_CODE.fullmatch(code) else "error"
        self._clear_turn_phase()
        if safe_code == "insufficient_quota":
            spec = self.ai_coordinator.active_spec
            detail = f"the {spec.vendor_label if spec else 'provider'} account is out of quota"
        elif safe_code == "rate_limit_exceeded":
            detail = "the provider is rate-limiting requests; wait a moment"
        else:
            detail = f"the AI returned an error (`{safe_code}`)"
        self._throttled_notice(
            ("turn_error", safe_code),
            f"I couldn't get a reply: {detail}. Please try again.",
            15.0,
        )

    def _handle_finished_recording(
        self, audio_data: bytes, submission: TurnSubmission | None = None
    ) -> None:
        """
        Creates a background task to process finished recording audio.

        The submission is frozen here, before the task is created, so nothing
        that happens while it waits to run can change what it is bound to.
        """
        if not audio_data:
            return
        if submission is None:
            submission = self._freeze_submission()
        self._set_turn_phase(submission.session_id, "sending")
        logger.info("Creating audio processing task for %s bytes.", len(audio_data))
        task = asyncio.create_task(
            self._process_manual_audio_task(audio_data, submission)
        )
        session_id = submission.session_id
        self._turn_tasks[session_id] = (submission, task)
        self._background_tasks.add(task)

        def done(finished: asyncio.Task) -> None:
            self._background_tasks.discard(finished)
            entry = self._turn_tasks.get(session_id)
            if entry is not None and entry[1] is finished:
                del self._turn_tasks[session_id]
                self._uploading_sessions.discard(session_id)
                self._aborted_sessions.discard(session_id)

        task.add_done_callback(done)

    async def _process_manual_audio_task(
        self, audio_data: bytes, submission: TurnSubmission | None = None
    ) -> None:
        """Convert and send off-lock, then validate the frozen owner on every outcome."""
        sub = submission or self._freeze_submission()
        result = TurnSendResult.FAILED
        # True only once the "thinking" watcher owns the phase; every other exit
        # (abort, cancel, failure) clears it in `finally`. The clear is
        # sid-guarded, so it never clobbers a newer turn's phase.
        phase_handed_off = False
        try:
            try:
                if self._turn_aborted(sub):
                    return
                if sub.processing_format is None:
                    raise ValueError("Missing audio format")
                sample_rate, channels = sub.processing_format
                processed_audio = await self._audio_processor.convert(
                    source_format=DISCORD_FORMAT,
                    target_format=AudioFormat(
                        sample_rate=sample_rate,
                        channels=channels,
                        sample_width=Config.SAMPLE_WIDTH,
                    ),
                    audio_data=audio_data,
                    strategy=ProcessingStrategy.QUALITY,
                )
                if (
                    self._turn_aborted(sub)
                    or self.ai_coordinator.get_processing_audio_format()
                    != sub.processing_format
                ):
                    return
                if self._too_short_for_provider(sub, processed_audio):
                    logger.info("Turn %s too short; dropped locally.", sub.session_id)
                    self._clear_turn_phase(sub.session_id)
                    await self.send_notice("That was too short to send. Please try again.")
                    return
                self._uploading_sessions.add(sub.session_id)
                result = await self.ai_coordinator.send_audio_turn(
                    processed_audio,
                    expected_format=sub.processing_format,
                    should_abort=lambda: self._turn_aborted(sub),
                    manager=sub.manager,
                    owner_key=sub.owner_key,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Turn %s failed (%s)", sub.session_id, type(exc).__name__)

            async with self._action_lock:
                if self._turn_aborted(sub):
                    self._clear_turn_phase(sub.session_id)
                    if result is TurnSendResult.SENT:
                        self._suppress_submission(sub)
                    return
                if result is TurnSendResult.SENT:
                    self._last_sent_turn = sub
                    self._set_turn_phase(sub.session_id, "thinking")
                    if self._turn_phase_task is not None and not self._turn_phase_task.done():
                        self._turn_phase_task.cancel()
                    self._turn_phase_task = asyncio.create_task(
                        self._watch_first_audio(sub.session_id)
                    )
                    phase_handed_off = True
                else:
                    self._clear_turn_phase(sub.session_id)
                await self._reconcile_locked()
            if result is TurnSendResult.FAILED:
                await self.send_notice(
                    "I couldn't process that recording. Please try again."
                )
        finally:
            if not phase_handed_off:
                self._clear_turn_phase(sub.session_id)

    @staticmethod
    def _too_short_for_provider(sub: TurnSubmission, audio: bytes) -> bool:
        """Turn providers reject or mis-handle very short activities; drop locally."""
        if sub.min_turn_ms is None or sub.processing_format is None:
            return False
        sample_rate, channels = sub.processing_format
        return len(audio) < sample_rate * channels * Config.SAMPLE_WIDTH * sub.min_turn_ms // 1000

    # --- Session setup ---

    async def _initialize_sink(self) -> bool:
        """Creates and starts the audio sink for voice processing."""
        # Detectors are never loaded in the constructor (that would block the
        # event loop); residency is granted per in-channel consented user.
        if self._closed:
            return False
        sink = ManualControlSink(
            bot_state=self.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=self.on_wake_word_detected,
            on_vad_speech_end=self.on_vad_speech_end,
        )
        self._audio_sink = sink
        try:
            listening = self.voice_connection.start_listening(
                sink, self._on_reader_stopped
            )
        except Exception as exc:
            logger.error(
                "Voice reader raised on start in guild %s (%s).",
                self.guild.id,
                type(exc).__name__,
            )
            listening = False
        if not listening:
            logger.error("Failed to start listening in guild %s.", self.guild.id)
            if self._audio_sink is sink:
                self._audio_sink = None
            sink.cleanup()
            return False
        self.reader_ok = True
        logger.info("Initialized ManualControlSink for voice processing")
        await asyncio.gather(
            *(
                self._ensure_detector(user_id)
                for user_id in self.bot_state.get_consented_user_ids()
            )
        )
        return True

    def _prewarm_cue(self) -> None:
        prewarm = getattr(self.audio_playback_manager, "prewarm_cue", None)
        if not callable(prewarm):
            return
        try:
            result = prewarm("start_recording")
        except Exception:
            logger.warning("Cue prewarm failed in guild %s", self.guild.id)
            return
        if inspect.isawaitable(result):

            async def run() -> None:
                try:
                    await result
                except Exception:
                    logger.warning("Cue prewarm failed in guild %s", self.guild.id)

            task = asyncio.create_task(run())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    @staticmethod
    def _missing_permissions(
        ctx: commands.Context, voice_channel: object
    ) -> tuple[list[str], list[str]]:
        """Check text & voice permissions; only flags explicit False booleans."""
        me = getattr(getattr(ctx, "guild", None), "me", None)
        if me is None:
            return [], []
        missing_text: list[str] = []
        missing_voice: list[str] = []
        try:
            text_perms_fn = getattr(ctx.channel, "permissions_for", None)
            if callable(text_perms_fn):
                perms = text_perms_fn(me)
                for attr, label in (
                    ("send_messages", "Send Messages"),
                    ("add_reactions", "Add Reactions"),
                    ("read_message_history", "Read Message History"),
                ):
                    if getattr(perms, attr, True) is False:
                        missing_text.append(label)
            voice_perms_fn = getattr(voice_channel, "permissions_for", None)
            if callable(voice_perms_fn):
                vperms = voice_perms_fn(me)
                for attr, label in (("connect", "Connect"), ("speak", "Speak")):
                    if getattr(vperms, attr, True) is False:
                        missing_voice.append(label)
        except Exception:
            return [], []
        return missing_text, missing_voice

    async def initialize_session(self, ctx: commands.Context) -> bool:
        """
        Handles the full connection logic when a user issues a connect command.

        The target channel is captured before the (slow) AI connect and
        re-checked afterwards. Any False return leaves partial resources for
        the caller's cleanup().
        """
        voice_channel = getattr(ctx.author.voice, "channel", None)
        if voice_channel is None:
            await ctx.send("You are not connected to a voice channel.")
            return False

        missing_text, missing_voice = self._missing_permissions(ctx, voice_channel)
        if missing_text or missing_voice:
            parts = []
            if missing_text:
                parts.append(f"{', '.join(missing_text)} (in this text channel)")
            if missing_voice:
                parts.append(f"{', '.join(missing_voice)} (in the voice channel)")
            await self._safe_ctx_send(
                ctx, f"I'm missing required permissions: {'; '.join(parts)}."
            )
            return False

        if not await self.ai_coordinator.ensure_connected(
            ctx, on_connect=self._on_ai_connect, on_disconnect=self._on_ai_disconnect
        ):
            return False

        if self._closed:
            return False
        if getattr(ctx.author.voice, "channel", None) != voice_channel:
            await ctx.send("You left the voice channel before I could join.")
            return False
        # Bind the session to this channel before joining, so the join's own
        # voice-state update already compares against it.
        self.origin_channel_id = voice_channel.id
        if not await self.voice_connection.connect_to_channel(voice_channel):
            await ctx.send("Failed to connect to the voice channel.")
            return False

        version = self._target_disclosure_version(
            self.ai_coordinator.active_ai_service_manager
        )
        self.ui_manager.disclosure_version = version
        if version != self._consent_registry.disclosure_version:
            self._consent_registry.advance_disclosure_epoch(version)

        self._prewarm_cue()
        if self.ai_coordinator.is_live_mode:
            provider = self.ai_coordinator.active_ai_service_manager
            if self._closed or not await self._start_live_mode_locked(provider):  # type: ignore[arg-type]
                await ctx.send("Failed to start Live listening in the voice channel.")
                return False
            await asyncio.gather(
                *(
                    self._ensure_detector(uid)
                    for uid in self.bot_state.get_consented_user_ids()
                )
            )
        elif self._closed or not await self._initialize_sink():
            await ctx.send("Failed to start listening in the voice channel.")
            return False
        await self.bot_state.set_state(BotStateEnum.STANDBY)

        if not await self.ui_manager.create(ctx.channel):
            await self._safe_ctx_send(
                ctx,
                "I couldn't set up the control message here. "
                "I need Send Messages, Add Reactions and Read Message History in this channel.",
            )
            return False

        await self.start_background_tasks()
        logger.info(
            "Connect command successful for guild %s. Bot is in STANDBY.", self.guild.id
        )
        return True

    async def set_provider(self, ctx: commands.Context, provider_name: str) -> None:
        """Stage a candidate off-lock and promote only into the same idle voice session."""
        provider_name = provider_name.lower()
        coord = self.ai_coordinator
        if provider_name not in coord.provider_specs:
            valid = ", ".join(coord.provider_specs)
            await ctx.send(f"Invalid provider name '{provider_name}'. Valid options are: {valid}.")
            return

        ticket = object()
        async with self._action_lock:
            if self._closed or self._control_lost:
                return
            in_progress = self._switch_ticket is not None or self._switching_provider
            busy = False
            if not in_progress:
                busy = self.bot_state.current_state in (
                    BotStateEnum.RECORDING,
                    BotStateEnum.LIVE_OPENING,
                    BotStateEnum.LIVE_ACTIVE,
                    BotStateEnum.LIVE_CLOSING,
                )
                if not busy:
                    self._switch_ticket = ticket
            epochs = self.provider_epoch, self.voice_epoch
            voice_connected = self.voice_ok and self.voice_connection.is_connected()
        if in_progress:
            await ctx.send("A provider switch is already in progress. Try again in a moment.")
            return
        if busy:
            await ctx.send(
                "Finish the current recording or Live window before switching providers."
            )
            return
        try:
            candidate = await coord.prepare_candidate_provider(
                provider_name,
                ctx,
                voice_connected,
                self._on_ai_connect,
                self._on_ai_disconnect,
            )
            if candidate is None:
                return
            dispose = candidate
            cancel_reason: str | None = None
            new_version = self._target_disclosure_version(candidate)
            disclosure_changed = False
            was_live = False
            had_capture = False
            old_status_msg: discord.Message | None = None
            rebuild_channel: object = None
            promoted = False
            try:
                async with self._action_lock:
                    if self._closed or self._control_lost:
                        return
                    if self.bot_state.current_state in (
                        BotStateEnum.RECORDING,
                        BotStateEnum.LIVE_OPENING,
                        BotStateEnum.LIVE_ACTIVE,
                        BotStateEnum.LIVE_CLOSING,
                    ):
                        cancel_reason = "a recording or Live window started while connecting"
                    elif not self.voice_ok or not self.voice_connection.is_connected():
                        cancel_reason = "the voice connection dropped"
                    elif not is_live_provider(candidate) and not candidate.is_connected():
                        cancel_reason = "the new provider connection closed before activation"
                    elif epochs != (self.provider_epoch, self.voice_epoch):
                        cancel_reason = "the session changed while connecting"
                    else:
                        was_live = self._live_runtime is not None
                        had_capture = was_live or self._audio_sink is not None
                        vendor_changed = (
                            is_live_provider(coord.active_ai_service_manager)
                            and is_live_provider(candidate)
                            and self.bot_state.active_ai_provider_name != provider_name
                        )
                        disclosure_changed = (
                            new_version != self._consent_registry.disclosure_version
                            or vendor_changed
                        )
                        self.provider_epoch += 1
                        self._abort_turns_locked(lambda _: True)
                        self._clear_turn_phase()
                        self._last_sent_turn = None
                        if disclosure_changed:
                            self._revoke_sync(all_turns=True)
                            self._conversation_memory.clear_guild(self.guild.id)
                            self._consent_registry.advance_disclosure_epoch(new_version)
                            old_status_msg, rebuild_channel = (
                                self.ui_manager.detach_for_disclosure(new_version)
                            )
                        dispose = await coord.promote_candidate_provider(provider_name, candidate)
                        self.ai_ok = True
                        promoted = True
                        self._switching_provider = True
                        await self._reconcile_locked()
            finally:
                if dispose is not None:
                    await coord.dispose_manager(dispose)
            if not promoted:
                if cancel_reason is not None and not self._closed:
                    await ctx.send(
                        f"Provider switch cancelled: {cancel_reason}. "
                        f"Try `{Config.COMMAND_PREFIX}set {provider_name}` again."
                    )
                return
            capture_ok = True
            rebuild_ok = True
            try:
                # Teardown may start during any await below: `start_cleanup()`
                # sets `_closed` synchronously, so every object is built only
                # right after a `_closed` checkpoint and cleanup tears it down.
                if was_live:
                    await self._teardown_live_mode()
                if self._closed:
                    return
                if is_live_provider(candidate) and had_capture:
                    capture_ok = await self._start_live_mode_locked(candidate)  # type: ignore[arg-type]
                    if self._closed:
                        # Idempotent; cleanup may already have passed its teardown.
                        await self._teardown_live_mode()
                        return
                    if capture_ok and not disclosure_changed:
                        await asyncio.gather(
                            *(
                                self._ensure_detector(uid)
                                for uid in self.bot_state.get_consented_user_ids()
                            )
                        )
                elif was_live and not is_live_provider(candidate):
                    self.voice_connection.stop_listening()
                    capture_ok = await self._initialize_sink()
                    if self._closed:
                        sink, self._audio_sink = self._audio_sink, None
                        if sink is not None:
                            sink.cleanup()
                        return
                if disclosure_changed:
                    rebuild_ok = await self.ui_manager.finish_disclosure_rebuild(
                        old_status_msg, rebuild_channel
                    )
                if self._closed:
                    return
                async with self._action_lock:
                    if not capture_ok:
                        self.reader_ok = False
                    await self._reconcile_locked()
            finally:
                self._switching_provider = False
            if not rebuild_ok:
                self._on_ui_control_lost()
                await ctx.send(
                    "Failed to update the status message for the new provider. Ending session."
                )
                return
            if not capture_ok:
                await ctx.send(
                    f"Switched to '{provider_name.upper()}', but voice listening failed to restart. "
                    f"Try `{Config.COMMAND_PREFIX}disconnect` and `{Config.COMMAND_PREFIX}connect`."
                )
                return
            if disclosure_changed:
                url = self.ui_manager.status_jump_url()
                where = f": {url}" if url else "."
                await ctx.send(
                    f"Switched to '{provider_name.upper()}'. Privacy terms changed, so wake-word "
                    f"consent and conversation history were reset; re-add {Config.REACTION_GRANT_CONSENT} "
                    f"on the new status message{where}"
                )
            else:
                await ctx.send(f"AI provider switched to '{provider_name.upper()}'.")
        finally:
            if self._switch_ticket is ticket:  # Also covers cancellation during dispose.
                self._switch_ticket = None
                self._switching_provider = False
