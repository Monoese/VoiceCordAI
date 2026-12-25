"""Turn capture, recording ownership and consent-fenced submission."""

import asyncio
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import discord

from src.ai_services.interface import (
    IRealtimeAIServiceManager,
    LiveProviderBase,
    TurnSendResult,
)
from src.audio.processing import (
    DISCORD_FORMAT,
    AudioFormat,
    ProcessingStrategy,
    UnifiedAudioProcessor,
)
from src.audio.sinks import ManualControlSink
from src.bot.session.context import (
    DetectorBudget,
    SessionDeps,
    SessionFlags,
    in_voice_channel,
)
from src.bot.session.notices import SAFE_CODE, member_display_name
from src.bot.state import BotStateEnum, RecordingMethod
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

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
    user_id: int | Literal["anyone"]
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


@dataclass(eq=False)
class _DetectorReservation:
    sink: ManualControlSink
    token: int
    retired: threading.Event = field(default_factory=threading.Event)
    removal: asyncio.Task[None] | None = None


class TurnController:
    """Own the legacy reader, active recording and in-flight turns."""

    def __init__(
        self, deps: SessionDeps, flags: SessionFlags, budget: DetectorBudget
    ) -> None:
        self._deps = deps
        self._flags = flags
        self.budget = budget
        self.active_grant_token: int | None = None
        self.audio_sink: ManualControlSink | None = None
        self.recording_timer: asyncio.Task | None = None
        self._detector_loads = asyncio.Semaphore(2)
        self._reservations: dict[int, _DetectorReservation] = {}
        # Turn bookkeeping: latest-turn-wins and per-grant consent revocation.
        self.tasks: dict[int, tuple[TurnSubmission, asyncio.Task]] = {}
        self.uploading: set[int] = set()
        self.aborted: set[int] = set()
        self.last_sent_turn: TurnSubmission | None = None
        self.turn_phase_sid: int | None = None
        self.turn_phase_task: asyncio.Task | None = None

        # Cached audio processor instance for efficient reuse
        self.audio_processor = UnifiedAudioProcessor()

    async def initialize_sink(self) -> bool:
        """Creates and starts the audio sink for voice processing."""
        # Detectors are never loaded in the constructor (that would block the
        # event loop); residency is granted per in-channel consented user.
        if self._flags.closed:
            return False
        self._flags.reader_epoch += 1
        sink = ManualControlSink(
            reader_epoch=self._flags.reader_epoch,
            bot_state=self._deps.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=self.on_wake_word_detected,
            on_vad_speech_end=self.on_vad_speech_end,
        )
        self.audio_sink = sink
        try:
            listening = self._deps.voice.start_listening(
                sink, self._deps.on_reader_stopped
            )
        except Exception as exc:
            logger.error(
                "Voice reader raised on start in guild %s (%s).",
                self._deps.guild.id,
                type(exc).__name__,
            )
            listening = False
        if not listening:
            logger.error("Failed to start listening in guild %s.", self._deps.guild.id)
            if self.audio_sink is sink:
                self.audio_sink = None
            sink.cleanup()
            return False
        self._flags.reader_ok = True
        logger.info("Initialized ManualControlSink for voice processing")
        await self._deps.restore_detectors()
        return True

    def restart_reader_locked(self) -> bool:
        """Replace a stopped/cleaned sink with a fresh ManualControlSink and re-attach."""
        assert self._deps.lock.locked(), "restart_reader_locked requires _action_lock"
        old_sink = self.audio_sink
        try:
            if old_sink is not None:  # A `/set` during a reconnect leaves none.
                old_sink.cleanup()
        except Exception as exc:
            log_unexpected(
                logger,
                "Error cleaning up previous audio sink in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
        self.release_detector_reservations()
        self._flags.reader_epoch += 1
        new_sink = ManualControlSink(
            reader_epoch=self._flags.reader_epoch,
            bot_state=self._deps.bot_state,
            initial_consented_users=set(),
            on_wake_word_detected=self.on_wake_word_detected,
            on_vad_speech_end=self.on_vad_speech_end,
        )
        self.audio_sink = new_sink
        try:
            self._flags.reader_ok = bool(
                self._deps.voice.start_listening(new_sink, self._deps.on_reader_stopped)
            )
        except Exception as exc:
            log_unexpected(
                logger,
                "Failed to restart voice reader in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
            self._flags.reader_ok = False
        if not self._flags.reader_ok:
            new_sink.cleanup()
            return False
        return True

    def release_detector_reservations(self) -> None:
        """Invalidate pending installs before retiring a reader or disclosure."""
        for reservation in self._reservations.values():
            reservation.retired.set()
        self._reservations.clear()
        self.budget.release_all(self._deps.guild.id)

    def _release_detector(
        self, user_id: int, reservation: _DetectorReservation
    ) -> None:
        if self._reservations.get(user_id) is reservation:
            reservation.retired.set()
            del self._reservations[user_id]
            self.budget.release(self._deps.guild.id, user_id)

    async def ensure_detector(self, user_id: int) -> None:
        previous = self._reservations.get(user_id)
        if previous is not None and previous.removal is not None:
            # A rapid re-grant must not miss its load while removal finishes.
            await asyncio.shield(previous.removal)
        sink = self.audio_sink
        token = self._deps.bot_state.get_consent_token(user_id)
        if (
            sink is None
            or self._flags.closed
            or self._flags.control_lost
            or token is None
            or user_id in self.budget.resident
            or not in_voice_channel(self._deps.voice, user_id, None)
        ):
            return
        if not self.budget.reserve(self._deps.guild.id, user_id):
            logger.warning(
                "Wake-word detector budget reached in guild %s; user %s can still use push-to-talk.",
                self._deps.guild.id,
                user_id,
            )
            return
        reservation = _DetectorReservation(sink, token)
        self._reservations[user_id] = reservation
        loaded = False
        try:
            async with self._detector_loads:
                if (
                    not reservation.retired.is_set()
                    and self._deps.bot_state.is_consent_token_valid(user_id, token)
                ):
                    await asyncio.to_thread(
                        sink.add_user, user_id, token, retired=reservation.retired
                    )
                    loaded = sink.has_user(user_id, expected_token=token)
        except asyncio.CancelledError:
            # to_thread can still publish. Retire first, then schedule a
            # token-checked removal in case publication won the race.
            if self._reservations.get(user_id) is reservation:
                self.evict_detector(user_id)
            raise
        except Exception as exc:
            log_unexpected(
                logger,
                "Wake-word detector load failed in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
        if (
            self._reservations.get(user_id) is not reservation
            or reservation.retired.is_set()
        ):
            return
        if not loaded:
            self._release_detector(user_id, reservation)
            if self._deps.bot_state.is_consent_token_valid(user_id, token):
                await self._deps.notices.detector_failed_notice()
            return
        if (
            self.audio_sink is not sink
            or self._flags.closed
            or user_id not in self.budget.resident
            or not self._deps.bot_state.is_consent_token_valid(user_id, token)
            or not in_voice_channel(self._deps.voice, user_id, None)
        ):
            await self.evict_detector(user_id)

    def resume_wake(self) -> None:
        if self.audio_sink is not None:
            self.audio_sink.resume_wake()

    async def evict_all_detectors(self) -> None:
        """A disclosure change keeps the reader, never its old detectors."""
        self.release_detector_reservations()
        if self.audio_sink is not None:
            await asyncio.to_thread(self.audio_sink.clear_all_users)

    def evict_detector(self, user_id: int) -> asyncio.Future:
        """Capture the exact reservation synchronously, before any lock wait."""
        reservation = self._reservations.get(user_id)
        if reservation is None:
            return asyncio.gather()
        if reservation.removal is None:
            reservation.retired.set()
            reservation.removal = self._deps.tasks.spawn(
                self._remove_detector(user_id, reservation)
            )
        return asyncio.shield(reservation.removal)

    async def _remove_detector(
        self, user_id: int, reservation: _DetectorReservation
    ) -> None:
        try:
            await asyncio.to_thread(
                reservation.sink.remove_user, user_id, expected_token=reservation.token
            )
        except Exception as exc:
            log_unexpected(
                logger,
                "Detector eviction failed in guild %s",
                self._deps.guild.id,
                exc=exc,
            )
            if self._reservations.get(user_id) is reservation:
                self._deps.on_ui_control_lost()
        finally:
            self._release_detector(user_id, reservation)

    async def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | discord.User | None = None,
    ) -> None:
        async with self._deps.lock:
            if self._flags.closed:
                return
            if added:
                if (
                    self._flags.switching_provider
                    or self._deps.coordinator.is_live_mode is True
                ):
                    return
                state = self._deps.bot_state
                if (
                    state.current_state == BotStateEnum.RECORDING
                    and state.authority_user_id != user_id
                    and in_voice_channel(self._deps.voice, user_id, member)
                ):
                    self._deps.notices.turn_busy(user_id)
                    return
                await self._start_recording_locked(
                    user_id, member, RecordingMethod.PushToTalk
                )
            elif (
                self._deps.bot_state.current_state == BotStateEnum.RECORDING
                and self._deps.bot_state.recording_method == RecordingMethod.PushToTalk
                and self._deps.bot_state.authority_user_id == user_id
            ):
                await self._finish_recording_locked(
                    self._deps.bot_state.current_session_id,
                    send_audio=True,
                    target_state=BotStateEnum.STANDBY,
                )

    async def on_wake_word_detected(
        self, user: discord.Member | discord.User, grant_token: int | None = None
    ) -> None:
        """Sink callback. Starts a wake-word recording only under the live grant."""
        logger.info(
            "Wake word event for user %s in guild %s", user.id, self._deps.guild.id
        )
        async with self._deps.lock:
            if self._flags.closed or not self._deps.bot_state.is_consent_token_valid(
                user.id, grant_token
            ):
                return
            await self._start_recording_locked(
                user.id, user, RecordingMethod.WakeWord, grant_token
            )

    async def on_vad_speech_end(
        self, session_id: int, speech_detected: bool = True
    ) -> None:
        """Sink callback: VAD ended `session_id`. Drains only that exact session.

        A wake-word recording in which VAD never heard speech is discarded.
        """
        async with self._deps.lock:
            if (
                self._flags.closed
                or self._deps.bot_state.current_state != BotStateEnum.RECORDING
                or self._deps.bot_state.recording_method != RecordingMethod.WakeWord
                or self._deps.bot_state.current_session_id != session_id
            ):
                return
            logger.info("VAD detected end of speech. Transitioning to STANDBY.")
            await self._finish_recording_locked(
                session_id,
                send_audio=speech_detected,
                target_state=BotStateEnum.STANDBY,
            )

    def interrupt_ongoing_playback(self) -> None:
        """Interrupt playback and the active response without awaiting the network.

        Runs under `_action_lock`. The provider suppresses its response and snapshots
        `played_ms` synchronously; the remote cancel/truncate runs in a provider-owned
        control task ordered ahead of the next turn's first write on the same socket.
        """
        coordinator = self._deps.coordinator
        self._deps.tasks.track_control(
            coordinator.cancel_for_manager(coordinator.active_ai_service_manager)
        )
        self._deps.voice.stop_playback()

    async def _start_recording_locked(
        self,
        user_id: int,
        member: discord.Member | discord.User | None,
        method: RecordingMethod,
        grant_token: int | None = None,
    ) -> None:
        assert self._deps.lock.locked(), "_start_recording_locked requires _action_lock"
        if (
            self._flags.control_lost
            or self._flags.control_link_down
            or self._deps.bot_state.current_state != BotStateEnum.STANDBY
            or not in_voice_channel(self._deps.voice, user_id, member)
        ):
            return
        self.interrupt_ongoing_playback()
        if (
            self._flags.closed
            or self._deps.bot_state.current_state != BotStateEnum.STANDBY
            or not in_voice_channel(self._deps.voice, user_id, member)
            or (
                method == RecordingMethod.WakeWord
                and not self._deps.bot_state.is_consent_token_valid(
                    user_id, grant_token
                )
            )
        ):
            return
        # Latest turn wins: anything still converting/uploading is superseded.
        self.abort_turns(lambda _sub: True)
        self.clear_turn_phase()
        self.last_sent_turn = None
        self.active_grant_token = grant_token
        await self._deps.bot_state.start_recording(
            method=method,
            user_id=user_id,
            user_name=member_display_name(self._deps.guild, user_id, member),
        )
        if self.audio_sink:
            self.audio_sink.start_recording(self._deps.bot_state.current_session_id)
            self.audio_sink.enable_vad(method == RecordingMethod.WakeWord)
        self._start_recording_timer()
        if method == RecordingMethod.WakeWord:
            await self._deps.voice.audio_playback_manager.play_cue("start_recording")

    async def abort_wake_recording_locked(self, user_id: int) -> None:
        assert self._deps.lock.locked(), (
            "abort_wake_recording_locked requires _action_lock"
        )
        if (
            self._deps.bot_state.current_state == BotStateEnum.RECORDING
            and self._deps.bot_state.recording_method == RecordingMethod.WakeWord
            and self._deps.bot_state.authority_user_id == user_id
        ):
            await self._finish_recording_locked(
                self._deps.bot_state.current_session_id,
                send_audio=False,
                target_state=BotStateEnum.STANDBY,
            )

    def freeze_submission(self) -> TurnSubmission:
        state = self._deps.bot_state
        spec = self._deps.coordinator.active_spec
        manager = self._deps.coordinator.active_ai_service_manager
        return TurnSubmission(
            session_id=state.current_session_id,
            user_id=state.authority_user_id,
            method=state.recording_method,
            grant_token=self.active_grant_token,
            manager=None if isinstance(manager, LiveProviderBase) else manager,
            processing_format=self._deps.coordinator.get_processing_audio_format(),
            provider_epoch=self._flags.provider_epoch,
            voice_epoch=self._flags.voice_epoch,
            channel_id=getattr(self._deps.voice.current_channel(), "id", None),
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

        Every way a recording can end (PTT release, VAD, time limit, speaker leaving,
        consent revoke, AI/voice loss, channel move, cleanup) goes through here.
        """
        assert self._deps.lock.locked(), (
            "_finish_recording_locked requires _action_lock"
        )
        state = self._deps.bot_state
        if (
            state.current_state != BotStateEnum.RECORDING
            or state.current_session_id != expected_session_id
        ):
            return
        self._cancel_recording_timer()
        if state.recording_method == RecordingMethod.WakeWord:
            uid = state.authority_user_id
            send_audio = (
                send_audio
                and isinstance(uid, int)
                and state.is_consent_token_valid(uid, self.active_grant_token)
            )
        send_audio = (
            send_audio
            and not self._flags.closed
            and not self._flags.control_lost
            and not self._flags.control_link_down
        )
        submission = self.freeze_submission() if send_audio else None
        if self.audio_sink:
            if send_audio:
                method = state.recording_method
                uid = state.authority_user_id
                audio = self.audio_sink.stop_and_get_audio(expected_session_id)
                if audio:
                    self.handle_finished_recording(audio, submission)
                elif method == RecordingMethod.PushToTalk:
                    self._deps.notices.throttled_notice(
                        ("empty_ptt", uid), _EMPTY_PTT_TEXT, 30.0
                    )
            else:
                self.audio_sink.abort_recording(expected_session_id)
        self.active_grant_token = None
        if target_state == BotStateEnum.STANDBY:
            await state.stop_recording()
        else:
            await state.set_state(target_state)

    async def discard_recording_locked(self, target_state: BotStateEnum) -> None:
        assert self._deps.lock.locked(), (
            "discard_recording_locked requires _action_lock"
        )
        await self._finish_recording_locked(
            self._deps.bot_state.current_session_id,
            send_audio=False,
            target_state=target_state,
        )

    def _start_recording_timer(self) -> None:
        """Ends the recording automatically once it reaches MAX_RECORDING_SECONDS."""
        self._cancel_recording_timer()
        self.recording_timer = self._deps.tasks.spawn(
            self._enforce_recording_limit(self._deps.bot_state.current_session_id)
        )

    def _cancel_recording_timer(self) -> None:
        task = self.recording_timer
        self.recording_timer = None
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()

    async def _enforce_recording_limit(self, session_id: int) -> None:
        await asyncio.sleep(Config.MAX_RECORDING_SECONDS)
        async with self._deps.lock:
            if (
                self._deps.bot_state.current_state != BotStateEnum.RECORDING
                or self._deps.bot_state.current_session_id != session_id
            ):
                return
            method = self._deps.bot_state.recording_method
            logger.warning(
                "Recording in guild %s reached the %gs limit; sending what was captured.",
                self._deps.guild.id,
                Config.MAX_RECORDING_SECONDS,
            )
            await self._finish_recording_locked(
                session_id, send_audio=True, target_state=BotStateEnum.STANDBY
            )
            limit_s = int(Config.MAX_RECORDING_SECONDS)
            if method == RecordingMethod.PushToTalk:
                self._deps.notices.spawn_notice(
                    f"Recording hit the {limit_s}s limit and was sent. "
                    f"Remove and re-add {Config.REACTION_TRIGGER_PTT} to record again."
                )
            else:
                self._deps.notices.spawn_notice(
                    f"Recording hit the {limit_s}s limit and was sent."
                )

    def _turn_aborted(self, submission: TurnSubmission) -> bool:
        """True once `submission` must not (or no longer) reach the provider."""
        if (
            self._flags.closed
            or self._flags.control_lost
            or self._flags.control_link_down
            or submission.session_id in self.aborted
            or submission.session_id != self._deps.bot_state.current_session_id
            or submission.provider_epoch != self._flags.provider_epoch
            or submission.voice_epoch != self._flags.voice_epoch
            or submission.channel_id is None  # Two unknown channels are not equal.
            or submission.channel_id
            != getattr(self._deps.voice.current_channel(), "id", None)
        ):
            return True
        if self._deps.coordinator.active_ai_service_manager is not submission.manager:
            return True
        return submission.method == RecordingMethod.WakeWord and (
            not isinstance(submission.user_id, int)
            or not self._deps.bot_state.is_consent_token_valid(
                submission.user_id, submission.grant_token
            )
        )

    def abort_turns(
        self,
        predicate: Callable[[TurnSubmission], bool],
        *,
        cancel_uploads: bool = False,
    ) -> None:
        """Marks matching pending turns aborted; sync and lock-free (`_revoke_sync` runs it
        before waiting for `_action_lock`).

        Turns still converting are cancelled outright; turns already uploading
        observe the abort through `should_abort` so the provider can stop
        between wire writes and quarantine a partially written socket.
        """
        for session_id, (submission, task) in list(self.tasks.items()):
            if not predicate(submission):
                continue
            self.aborted.add(session_id)
            if cancel_uploads or session_id not in self.uploading:
                task.cancel()

    def stop_response_playback(self) -> None:
        if not self._deps.voice.audio_playback_manager.is_playing_cue():
            self._deps.voice.stop_playback()

    def suppress_submission(self, sub: TurnSubmission) -> None:
        task = self._deps.coordinator.cancel_for_manager(sub.manager, sub.owner_key)
        self._deps.tasks.track_control(task)
        if (
            task is not None
            and sub.manager is self._deps.coordinator.active_ai_service_manager
            and sub.session_id == self._deps.bot_state.current_session_id
        ):
            self.stop_response_playback()

    def _set_turn_phase(self, sid: int, phase: str) -> None:
        self.turn_phase_sid = sid
        self._deps.ui.turn_phase = phase
        self._deps.ui.schedule_update()

    def clear_turn_phase(self, sid: int | None = None) -> None:
        if sid is not None and sid != self.turn_phase_sid:
            return
        self.turn_phase_sid = None
        if self._deps.ui.turn_phase is not None:
            self._deps.ui.turn_phase = None
            self._deps.ui.schedule_update()
        task = self.turn_phase_task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            self.turn_phase_task = None

    async def _watch_first_audio(self, sid: int) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + Config.TURN_REPLY_WAIT_S
        try:
            while self.turn_phase_sid == sid and not self._flags.closed:
                try:
                    playing = bool(self._deps.voice.is_playing())
                except Exception:
                    playing = False
                if playing or loop.time() >= deadline:
                    break
                await asyncio.sleep(0.25)
        finally:
            if self.turn_phase_sid == sid:
                self.clear_turn_phase(sid)
            if self.turn_phase_task is asyncio.current_task():
                self.turn_phase_task = None

    def on_turn_error(self, code: str) -> None:
        if (
            self._flags.closed
            or self._flags.control_lost
            or self._deps.coordinator.is_live_mode
        ):
            return
        safe_code = (
            code if isinstance(code, str) and SAFE_CODE.fullmatch(code) else "error"
        )
        self.clear_turn_phase()
        if safe_code == "insufficient_quota":
            spec = self._deps.coordinator.active_spec
            detail = f"the {spec.vendor_label if spec else 'provider'} account is out of quota"
        elif safe_code == "rate_limit_exceeded":
            detail = "the provider is rate-limiting requests; wait a moment"
        else:
            detail = f"the AI returned an error (`{safe_code}`)"
        self._deps.notices.throttled_notice(
            ("turn_error", safe_code),
            f"I couldn't get a reply: {detail}. Please try again.",
            15.0,
        )

    def handle_finished_recording(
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
            submission = self.freeze_submission()
        self._set_turn_phase(submission.session_id, "sending")
        logger.info("Creating audio processing task for %s bytes.", len(audio_data))
        task = self._deps.tasks.spawn(
            self.process_manual_audio_task(audio_data, submission)
        )
        session_id = submission.session_id
        self.tasks[session_id] = (submission, task)

        def done(finished: asyncio.Task) -> None:
            entry = self.tasks.get(session_id)
            if entry is not None and entry[1] is finished:
                del self.tasks[session_id]
                self.uploading.discard(session_id)
                self.aborted.discard(session_id)

        task.add_done_callback(done)

    async def process_manual_audio_task(
        self, audio_data: bytes, submission: TurnSubmission | None = None
    ) -> None:
        """Convert and send off-lock, then validate the frozen owner on every outcome."""
        sub = submission or self.freeze_submission()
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
                processed_audio = await self.audio_processor.convert(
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
                    or self._deps.coordinator.get_processing_audio_format()
                    != sub.processing_format
                ):
                    return
                if self._too_short_for_provider(sub, processed_audio):
                    logger.info("Turn %s too short; dropped locally.", sub.session_id)
                    self.clear_turn_phase(sub.session_id)
                    await self._deps.notices.send_notice(
                        "That was too short to send. Please try again."
                    )
                    return
                self.uploading.add(sub.session_id)
                result = await self._deps.coordinator.send_audio_turn(
                    processed_audio,
                    expected_format=sub.processing_format,
                    should_abort=lambda: self._turn_aborted(sub),
                    manager=sub.manager,
                    owner_key=sub.owner_key,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Turn %s failed (%s)", sub.session_id, type(exc).__name__
                )

            async with self._deps.lock:
                if self._turn_aborted(sub):
                    self.clear_turn_phase(sub.session_id)
                    if result is TurnSendResult.SENT:
                        self.suppress_submission(sub)
                    return
                if result is TurnSendResult.SENT:
                    self.last_sent_turn = sub
                    self._set_turn_phase(sub.session_id, "thinking")
                    if (
                        self.turn_phase_task is not None
                        and not self.turn_phase_task.done()
                    ):
                        self.turn_phase_task.cancel()
                    self.turn_phase_task = asyncio.create_task(
                        self._watch_first_audio(sub.session_id)
                    )
                    phase_handed_off = True
                else:
                    self.clear_turn_phase(sub.session_id)
                await self._deps.reconcile_under_lock()
            if result is TurnSendResult.FAILED:
                await self._deps.notices.send_notice(
                    "I couldn't process that recording. Please try again."
                )
        finally:
            if not phase_handed_off:
                self.clear_turn_phase(sub.session_id)

    @staticmethod
    def _too_short_for_provider(sub: TurnSubmission, audio: bytes) -> bool:
        """Turn providers reject or mis-handle very short activities; drop locally."""
        if sub.min_turn_ms is None or sub.processing_format is None:
            return False
        sample_rate, channels = sub.processing_format
        return (
            len(audio)
            < sample_rate * channels * Config.SAMPLE_WIDTH * sub.min_turn_ms // 1000
        )

    def revoke_sync(self, user_id: int | None, *, all_turns: bool) -> None:
        """Abort matching uploads and suppress replies before the next await."""

        def matches(sub: TurnSubmission) -> bool:
            return all_turns or (
                sub.method == RecordingMethod.WakeWord
                and (user_id is None or sub.user_id == user_id)
            )

        self.abort_turns(matches)
        last = self.last_sent_turn
        if last and matches(last):
            self.last_sent_turn = None
            self.suppress_submission(last)
        for sub, _task in self.tasks.values():
            if sub is not last and matches(sub) and sub.session_id in self.uploading:
                self.suppress_submission(sub)

    async def reset_locked(self) -> None:
        assert self._deps.lock.locked(), "reset_locked requires _action_lock"
        self.release_detector_reservations()
        for step in (
            lambda: self.discard_recording_locked(BotStateEnum.IDLE),
            self._deps.bot_state.reset_to_idle,
        ):
            try:
                await step()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Session state reset failed for guild %s",
                    self._deps.guild.id,
                    exc=exc,
                    level=logging.ERROR,
                )
        if self.audio_sink:
            self.audio_sink.cleanup()
            self.audio_sink = None

    async def stop_phase_watcher(self) -> None:
        phase_task, self.turn_phase_task = self.turn_phase_task, None
        if phase_task is not None and not phase_task.done():
            phase_task.cancel()
            await asyncio.gather(phase_task, return_exceptions=True)
