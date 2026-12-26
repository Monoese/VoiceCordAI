"""Live capture, window lifecycle and Discord status callbacks."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections import deque
from typing import Literal

import discord
from discord.ext import commands

from src.ai_services.harness import PiSupervisor
from src.ai_services.interface import (
    LocalTaskRunner,
    LiveProvider,
)
from src.audio.call_mixer import CallMixer
from src.audio.ingress import VoiceIngress
from src.audio.owner_pump import OwnerStreamPump
from src.audio.wakeword import WakeWordPool
from src.bot.session.call_desk import CallButtons, CallDesk, cannot_join, deliver
from src.bot.session.call_errors import call_error, open_error
from src.bot.session.context import (
    DetectorBudget,
    SessionDeps,
    SessionFlags,
    connection_issue,
    in_voice_channel,
)
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.live_window import (
    BusyNotice,
    LiveHealthNotice,
    LiveWindowRuntime,
    LiveWindowStatus,
)
from src.bot.session.notices import (
    IgnoredReason,
    escape_inline,
    member_display_name,
    retry,
    wake_word_name,
)
from src.bot.session.runtime import CallRuntime
from src.bot.session.task_gateway import TaskGateway
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import is_local_disclosure
from src.core.tasks import CancelCause
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class LiveModeController:
    """Own the capture and whatever answers it.

    A model with manual turns answers one person at a time (`turns`). Any other holds
    one call that everybody shares (`desk`), which has no local tasks (`gateway`).
    """

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        budget: DetectorBudget,
    ) -> None:
        self._deps = deps
        self._flags = flags
        self.budget = budget
        self.ingress: VoiceIngress | None = None
        self.pump: OwnerStreamPump | None = None
        self.mixer: CallMixer | None = None
        self.wake_pool: WakeWordPool | None = None
        self.turns: LiveWindowRuntime | None = None
        self.desk: CallDesk | None = None
        self.gateway: TaskGateway | None = None
        self._health_noticed_epochs: deque[int] = deque(maxlen=32)
        self.cued_epoch: int = 0
        self._open_cue_epoch: int = 0  # The call whose end cue is still due.

    @property
    def runtime(self) -> CallRuntime | None:
        return self.desk.call if self.desk is not None else self.turns

    async def on_status_change(self, status: LiveWindowStatus) -> None:
        """Mirror LiveWindowRuntime state onto BotState and UI."""
        self._deps.ui.live_status = status
        async with self._deps.lock:
            if self._flags.closed or self._flags.control_lost:
                return
            current = self._deps.bot_state.current_state
            if current in (BotStateEnum.IDLE, BotStateEnum.CONNECTION_ERROR):
                self._open_cue_epoch = 0  # Too late for an end cue once recovered.
                self._deps.ui.schedule_update()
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
                        await self._deps.bot_state.set_state(BotStateEnum.STANDBY)
                elif current is not target or (
                    status.owner_user_id is not None
                    and self._deps.bot_state.authority_user_id != status.owner_user_id
                ):
                    owner_id = (
                        status.owner_user_id
                        if status.owner_user_id is not None
                        else "anyone"
                    )
                    owner_name = status.owner_user_name or "anyone"
                    if current is BotStateEnum.STANDBY and target in (
                        BotStateEnum.LIVE_ACTIVE,
                        BotStateEnum.LIVE_CLOSING,
                    ):
                        await self._deps.bot_state.set_live_state(
                            BotStateEnum.LIVE_OPENING,
                            user_id=owner_id,
                            user_name=owner_name,
                        )
                    elif (
                        current is BotStateEnum.LIVE_CLOSING
                        and target is BotStateEnum.LIVE_ACTIVE
                    ):
                        await self._deps.bot_state.set_live_state(
                            BotStateEnum.LIVE_OPENING,
                            user_id=owner_id,
                            user_name=owner_name,
                        )
                    await self._deps.bot_state.set_live_state(
                        target,
                        user_id=owner_id,
                        user_name=owner_name,
                    )
            except Exception as exc:
                logger.warning(
                    "Failed Live BotState sync %s -> %s in guild %s (%s)",
                    current,
                    target,
                    self._deps.guild.id,
                    type(exc).__name__,
                )
        self._play_status_cue(status)
        self._deps.ui.schedule_update()

    def _play_status_cue(self, status: LiveWindowStatus) -> None:
        """One cue when a call is ready, one when that same call ends."""
        if not Config.LIVE_READY_CUE or self._flags.closed or self._flags.control_lost:
            return
        if status.state is LiveWindowState.ACTIVE:
            if status.window_epoch == self.cued_epoch:
                return
            self.cued_epoch = self._open_cue_epoch = status.window_epoch
            cue = "live_start"
        elif self._open_cue_epoch:
            self._open_cue_epoch = 0
            if status.state is LiveWindowState.OPENING:
                return  # The next call is already starting.
            cue = "live_end"
        else:
            return
        try:
            self._deps.voice.audio_playback_manager.overlay_cue(cue)
        except Exception as exc:
            log_unexpected(
                logger,
                "Live %s cue failed in guild %s",
                cue,
                self._deps.guild.id,
                exc=exc,
            )

    async def on_health(self, notice: LiveHealthNotice) -> None:
        if self._flags.closed or self._flags.control_lost:
            return
        if notice.kind == "incomplete":
            who = self._deps.notices.member_name(notice.user_id)
            self._deps.notices.spawn_notice(
                f"{who}: I missed part of your question. Please ask again."
            )
            return
        if notice.kind in ("unknown_event", "preroll_dropped"):
            return
        if notice.window_epoch in self._health_noticed_epochs:
            return
        now = asyncio.get_running_loop().time()
        last = self._deps.notices.notice_at.get(("live_health",))
        if last is not None and now - last < 10.0:
            return

        spec = self._deps.coordinator.active_spec
        text: str | None = None
        if notice.kind == "open_failed":
            ref = secrets.token_hex(4)
            logger.warning(
                "Guild %s: Live open failed epoch=%s category=%s ref=%s",
                self._deps.guild.id,
                notice.window_epoch,
                notice.detail,
                ref,
            )
            reason = open_error(notice.detail, spec)
            who = self._deps.notices.member_name(notice.user_id)
            text = f"Couldn't start the call for {who}: {reason}. (ref `{ref}`)"
        elif notice.kind == "error":
            if notice.detail == "requires_reconnection":
                return
            advice = (
                "If you asked for a task, check its card before asking again."
                if is_local_disclosure(self._deps.consent.disclosure_version)
                else "If you didn't get an answer, please ask again."
            )
            text = f"The call hit an error{call_error(notice.detail, spec)}. {advice}"
        elif notice.kind == "eof_without_closed":
            text = "The call's connection dropped unexpectedly."
        elif notice.kind == "no_speech":
            who = self._deps.notices.member_name(notice.user_id)
            text = f"{who}: I didn't hear anything, so nothing was asked."
        elif notice.kind == "no_answer":
            text = "The model did not answer in time."
        elif notice.kind == "delegation_timeout":
            text = "A web search took too long and was dropped."

        if text is None:
            return
        self._health_noticed_epochs.append(notice.window_epoch)
        self._deps.notices.notice_at[("live_health",)] = now
        self._deps.notices.spawn_notice(text)

    async def on_busy(self, notice: BusyNotice) -> None:
        requester = self._deps.notices.member_name(notice.user_id)
        holder = self._deps.notices.member_name(notice.active_owner_user_id)
        again = retry("word" if notice.source == "wake_word" else "ptt")
        end = f"({holder} can end it with `{Config.COMMAND_PREFIX}hangup`.)"
        text = {
            "call": f"{holder} is in a call, and there is no queue. After the answer and "
            f"~{int(Config.LIVE_HANDOFF_IDLE_S)}s of quiet, {again}. {end}",
            "question": f"{holder} is asking a question, and there is no queue. "
            f"When its answer is over, {again}. {end}",
            "queued": f"{holder} is next, and there is no longer queue. "
            f"When they are done, {again}.",
            "ending": f"the last call is still ending. In a moment, {again}.",
        }[notice.reason]
        self._deps.notices.throttled_notice(
            ("busy", notice.user_id, notice.active_owner_user_id),
            f"{requester}: {text}",
            20.0,
        )

    def on_wake_detected(
        self,
        user_id: int,
        grant_token: int,
        disclosure_epoch: int,
        serial: int,
    ) -> None:
        """Loop-thread callback from WakeWordPool for Live mode."""
        if (
            self._flags.closed
            or self._flags.control_lost
            or self._flags.control_link_down
            or self.runtime is None
            or disclosure_epoch != self._deps.consent.disclosure_epoch
            or not in_voice_channel(self._deps.voice, user_id)
        ):
            return
        if self._flags.switching_provider:
            self._deps.notices.ignored(user_id, "word", "switching")
            return
        if self._flags.deafened:  # They said it before a moderator deafened me.
            self._deps.notices.ignored(user_id, "word", "deaf")
            return
        if self.desk is not None:
            self.desk.said_wake_word(user_id, grant_token, serial)
        elif self.turns is not None:
            self._start_turn_by_word(self.turns, user_id, grant_token, serial)

    def _start_turn_by_word(
        self, turns: LiveWindowRuntime, user_id: int, grant_token: int, serial: int
    ) -> None:
        name = member_display_name(self._deps.guild, user_id)
        admission = turns.on_wake_word_detected(
            user_id, grant_token, user_name=name, after_seq=serial
        )
        if admission == "already_owner" and turns.answers(user_id):
            self._deps.notices.throttled_notice(
                ("wake_answer", user_id),
                f"{escape_inline(name)}: I'm still on your last question. "
                f"Add {Config.REACTION_TRIGGER_PTT} to ask something else.",
                20.0,
            )

    def suspend_wake(self) -> None:
        if self.ingress is not None:
            self.ingress.suspend_wake()

    def resume_wake(self) -> None:
        if self.ingress is not None:
            self.ingress.resume_wake()

    def _stop_live_capture_sync(self) -> None:
        clock, self.pump, self.mixer = self.pump or self.mixer, None, None
        pool, self.wake_pool = self.wake_pool, None
        ingress, self.ingress = self.ingress, None
        if clock is not None:
            try:
                clock.close()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Error closing the capture clock in guild %s",
                    self._deps.guild.id,
                    exc=exc,
                    level=logging.ERROR,
                )
        if pool is not None:
            try:
                pool.close()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Error closing WakeWordPool in guild %s",
                    self._deps.guild.id,
                    exc=exc,
                    level=logging.ERROR,
                )
        if ingress is not None:
            try:
                ingress.cleanup()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Error cleaning up VoiceIngress in guild %s",
                    self._deps.guild.id,
                    exc=exc,
                    level=logging.ERROR,
                )
        self.budget.release_all(self._deps.guild.id)

    def _start_live_capture(self) -> bool:
        """Attach VoiceIngress, WakeWordPool and a pump or mixer; sync (no `await`), so
        atomic on the loop and safe with or without `_action_lock`."""
        rt = self.runtime
        if rt is None:
            return False
        self._stop_live_capture_sync()
        self._deps.voice.stop_listening()
        self._flags.reader_epoch += 1
        ingress = VoiceIngress(
            self._deps.consent,
            reader_epoch=self._flags.reader_epoch,
        )

        def on_failed(user_id: int, token: int) -> None:
            grant = self._deps.consent.snapshot.grants.get(user_id)
            if (
                self.wake_pool is not wake_pool
                or grant is None
                or grant.token != token
                or user_id not in self.budget.resident
                or wake_pool.has_user(user_id)
            ):
                return
            self.budget.release(self._deps.guild.id, user_id)
            self._deps.notices.no_detector(user_id, shared=self.desk is not None)

        if self._flags.control_link_down:
            ingress.suspend_wake()  # A replacement reader inherits the suspension.
        wake_pool = WakeWordPool(
            ingress, on_detected=self.on_wake_detected, on_detector_failed=on_failed
        )
        target_rate = rt.provider.processing_audio_format[0]
        pump = mixer = None
        if self.desk is not None:
            clock = mixer = CallMixer(ingress, target_rate=target_rate)
        else:
            clock = pump = OwnerStreamPump(ingress, target_rate=target_rate)
        clock.start()
        try:
            started = bool(
                self._deps.voice.start_listening(ingress, self._deps.on_reader_stopped)
            )
        except Exception as exc:
            log_unexpected(
                logger,
                "Failed to start Live voice ingress in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
            started = False
        if not started:
            clock.close()
            wake_pool.close()
            ingress.cleanup()
            self._flags.reader_ok = False
            return False
        self.ingress = ingress
        self.wake_pool = wake_pool
        self.pump, self.mixer = pump, mixer
        self._flags.reader_ok = True
        self._attach_capture()
        return True

    def _attach_capture(self) -> None:
        if self.desk is not None and self.mixer is not None:
            self.desk.call.attach_capture(
                self.mixer,
                guild_session_id=self._deps.guild.id,
                voice_epoch=self._flags.voice_epoch,
                reader_epoch=self._flags.reader_epoch,
            )
        elif self.turns is not None and self.pump is not None:
            channel = self._deps.voice.current_channel()
            self.turns.attach_capture(
                self.pump,
                guild_session_id=self._deps.guild.id,
                voice_epoch=self._flags.voice_epoch,
                reader_epoch=self._flags.reader_epoch,
                channel_id=getattr(channel, "id", None),
            )

    @property
    def has_pending_tasks(self) -> bool:
        return bool(self.gateway and self.gateway.jobs)

    def revoke_tasks_sync(
        self, user_id: int | None = None, cause: CancelCause = "consent_revoked"
    ) -> None:
        if self.gateway:
            self.gateway.revoke_tasks_sync(user_id, cause)

    def cancel_task(self, user_id: int) -> bool:
        return self.gateway is not None and self.gateway.cancel_task(user_id)

    async def start_live_mode(
        self, provider: LiveProvider, runner: LocalTaskRunner | None = None
    ) -> bool:
        """Activate Live capture without `_action_lock`: only from connect (no status card
        yet) or switch phase 2 (`flags.switching_provider` blocks grants and PTT)."""
        if self._flags.closed:
            return False
        self._deps.voice.audio_playback_manager.start()
        for cue in ("live_start", "live_end"):
            self._deps.voice.audio_playback_manager.prewarm_cue(cue)
        if provider.capabilities.manual_turns:
            self._start_turns(provider, runner)
        else:
            self.desk = CallDesk(
                self._deps, self._flags, provider, self._on_capture_lost
            )
        self._deps.ui.make_buttons = self._make_buttons if self.desk else None
        if not self._start_live_capture():
            self._deps.memory.forget()  # Without a runtime it would never expire.
            await self.teardown_live_mode()
            return False
        return True

    def _start_turns(
        self, provider: LiveProvider, runner: LocalTaskRunner | None
    ) -> None:
        launch = self._deps.coordinator.active_pi_launch
        if launch is not None and runner is None:
            runner = PiSupervisor(launch)
        self.gateway = TaskGateway(self._deps, self._flags, runner)
        self.turns = LiveWindowRuntime(
            on_task_start=self.gateway.on_task_start,
            on_task_event=self.gateway.on_task_event,
            on_task_end=self.gateway.on_task_end,
            guild_id=self._deps.guild.id,
            provider=provider,
            output=self._deps.voice.audio_playback_manager,
            consent=self._deps.consent,
            memory=self._deps.memory,
            on_status_change=self.on_status_change,
            on_busy=self.on_busy,
            on_health=self.on_health,
            is_member_present=lambda uid: in_voice_channel(self._deps.voice, uid),
            on_capture_lost=self._on_capture_lost,
        )
        # Window epochs restart with every runtime, so neither the dedup keys nor
        # the throttle of the previous one may silence this one.
        self.cued_epoch = 0
        self._open_cue_epoch = 0
        self._health_noticed_epochs.clear()
        self._deps.notices.notice_at.pop(("live_health",), None)

    def _make_buttons(self) -> CallButtons:
        """For a new card. They reach whatever call there is when they are pressed."""
        ui = self._deps.ui
        card = ui.message_epoch

        async def press(
            interaction: discord.Interaction, what: Literal["join", "leave"]
        ) -> None:
            desk = self.desk
            if what == "leave" and desk is not None:
                await desk.leave_clicked(interaction)  # From an old card as well.
                return
            if what == "leave":
                text = "You are not in the call, so nothing you say is sent."
            elif card != ui.message_epoch:
                text = "This card is out of date. Press **Join** on the newest one."
            elif desk is not None:
                await desk.join_clicked(interaction)
                return
            else:
                why = cannot_join(self._deps, self._flags, interaction.user)
                text = self._deps.notices.why("join", why or "voice")
            await deliver(interaction.response.send_message(text, ephemeral=True))

        return CallButtons(press)

    def _on_capture_lost(self, reader_epoch: int) -> None:
        """The capture clock stopped by itself. Discord's reader may not know."""
        ours = (self.pump or self.mixer) is not None
        if ours and reader_epoch == self._flags.reader_epoch:
            self._deps.on_reader_stopped()

    async def teardown_live_mode(self) -> None:
        rt, self.turns, self.desk = self.runtime, None, None
        self._stop_live_capture_sync()
        self._deps.ui.live_status = self._deps.ui.call_card = None
        gateway, self.gateway = self.gateway, None
        if gateway:
            await gateway.aclose()
        if rt is not None:
            await rt.shutdown()
            self._deps.ui.call_card = None  # Its last word is not about the next one.

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        """End one's own part. The bot stays in the channel and in STANDBY."""
        if self.desk is not None:
            await self.desk.hangup(ctx)
            return
        rt = self.turns
        if rt is None or rt.state is LiveWindowState.STANDBY:
            await ctx.send("There is no call to end.")
            return
        rt.hangup("user_hangup")
        pending = (
            f" Tasks continue on their cards; use {Config.COMMAND_PREFIX}cancel to stop yours."
            if self.has_pending_tasks
            else ""
        )
        await rt.wait_idle()
        if rt.state is LiveWindowState.STANDBY:
            await ctx.send(
                f"Call ended. Still listening; say '{wake_word_name()}' or add "
                f"{Config.REACTION_TRIGGER_PTT} to start another.{pending}"
            )
        else:
            await ctx.send("Ending the call...")

    async def clear_history(self, ctx: commands.Context) -> None:
        """Start over, for everybody. A connection that knows it all ends.

        People in a shared call stay in it and get a new connection.
        """
        runtime, memory = self.runtime, self._deps.memory
        if self.ingress is not None:
            self.ingress.forget_wake()  # A word said before must not call again.
        known, ended = (memory.forget(), False) if runtime is None else runtime.forget()
        if not (known or ended):
            await ctx.send("There is no earlier conversation to forget.")
            return
        text = "Done. The next call starts without the earlier conversation."
        if ended:
            text = (
                "Done. I forgot the conversation. Everybody stays in the call, and I'm "
                "connecting again."
                if self.desk is not None
                else "Done. I ended the call and forgot the conversation."
            )
        text += " Posted cards stay, and so does any copy a provider stored."
        if self.has_pending_tasks:
            text += " A running task goes on."
        await ctx.send(text)

    def on_capture_lost(self) -> None:
        """The voice reader died: a call nobody can be heard in must not stay open."""
        if self.runtime is not None:
            self.revoke_tasks_sync(cause="voice_lost")
            self.runtime.on_voice_lost()

    def on_member_left(self, user_id: int) -> None:
        self.revoke_tasks_sync(user_id, "member_left")
        if self.runtime is not None:
            self.runtime.on_member_left(user_id)

    def ensure_detector(self, user_id: int) -> None:
        if self.wake_pool is None:
            return

        pool = self.wake_pool
        grant = self._deps.consent.snapshot.grants.get(user_id)
        if (
            self._flags.closed
            or self._flags.control_lost
            or grant is None
            or user_id in self.budget.resident
            or not in_voice_channel(self._deps.voice, user_id)
        ):
            return
        if not self.budget.reserve(self._deps.guild.id, user_id):
            logger.warning(
                "Wake-word detector budget reached in guild %s; user %s can still use push-to-talk.",
                self._deps.guild.id,
                user_id,
            )
            self._deps.notices.no_detector(user_id, shared=self.desk is not None)
            return
        if not pool.add_user(user_id, grant.token):
            self.budget.release(self._deps.guild.id, user_id)

    def evict_detector(self, user_id: int) -> None:
        if self.wake_pool is not None:
            try:
                self.wake_pool.remove_user(user_id)
            finally:
                self.budget.release(self._deps.guild.id, user_id)

    def handle_pushtotalk_reaction(
        self,
        user_id: int,
        added: bool,
        member: discord.Member | discord.User | None = None,
    ) -> None:
        if self.desk is not None:
            if added:
                self._deps.notices.ignored(user_id, "ptt", "shared", member)
            return
        rt = self.turns
        if not added:
            # Counts during a handoff too, when there is no runtime to tell.
            if rt is None or not rt.on_ptt_released(user_id):
                self.abort_push_to_talk(user_id)
            return
        if self._flags.closed or self._flags.control_lost:
            return
        if why := self._cannot_hear(user_id):
            self._deps.notices.ignored(user_id, "ptt", why, member)
            return
        assert rt is not None  # Checked by _cannot_hear().
        if rt.answers(user_id):
            # A new press replaces the answer to the last one.
            self._deps.consent.revoke_ptt_permit_sync(user_id)
        if self._deps.consent.snapshot.permits.get(user_id) is None:
            self._deps.consent.issue_ptt_permit(user_id)
        name = member_display_name(self._deps.guild, user_id, member)
        admission = rt.on_ptt_added(user_id, user_name=name)
        if admission == "already_owner" and rt.status.consent_source == "wake_word":
            self._deps.notices.throttled_notice(
                ("wake_ptt", user_id),
                f"{escape_inline(name)}: this call was started with the wake word, "
                f"so {Config.REACTION_TRIGGER_PTT} won't end it. "
                f"Use `{Config.COMMAND_PREFIX}hangup` when you're done.",
                60.0,
            )

    def _cannot_hear(self, user_id: int) -> IgnoredReason | None:
        """Why push-to-talk cannot start a call for this person now."""
        if issue := connection_issue(self._flags, self._deps.voice):
            return issue
        if self.turns is None or not self.turns.has_capture:
            return "voice"  # It is back, but not attached yet.
        if self._flags.deafened:
            return "deaf"
        return None if in_voice_channel(self._deps.voice, user_id) else "absent"

    def answers(self, user_id: int) -> bool:
        return self.turns is not None and self.turns.answers(user_id)

    def abort_push_to_talk(self, user_id: int) -> None:
        """Take the permission away: unlike a release, nothing may be answered."""
        if self.turns is not None:
            self.turns.on_ptt_removed(user_id)
        self._deps.consent.revoke_ptt_permit_sync(user_id)

    def revoke_access(self, user_id: int) -> None:
        """This person may not use the bot any more. Their 👂 is not handled here."""
        self.abort_push_to_talk(user_id)
        if self.desk is not None:
            self.desk.call.leave(user_id, "consent_revoked")

    def restore_capture_locked(self) -> bool:
        """Reattach a surviving clock or restart the reader after reconnect."""
        assert self._deps.lock.locked(), "restore_capture_locked requires _action_lock"
        rt = self.runtime
        if rt is None:
            return False
        if not self._flags.reader_ok or (self.pump or self.mixer) is None:
            return self._start_live_capture()
        if not rt.has_capture:
            self._attach_capture()
        return False
