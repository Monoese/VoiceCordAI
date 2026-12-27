"""Live capture, window lifecycle and Discord status callbacks."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections import deque
from collections.abc import Iterable
from typing import Literal

import discord
from discord.ext import commands

from src.ai_services.events import CloseReason, ToolCall
from src.ai_services.harness import PiSupervisor
from src.ai_services.interface import LiveProvider
from src.ai_services.local_tools import NOT_AVAILABLE
from src.audio.call_mixer import CallMixer
from src.audio.ingress import VoiceIngress
from src.audio.owner_pump import OwnerStreamPump
from src.audio.wakeword import WakeWordPool
from src.bot.session.call_desk import CallButtons, CallDesk, cannot_join, deliver
from src.bot.session.call_errors import call_error, open_error
from src.bot.session.context import (
    SessionDeps,
    SessionFlags,
    connection_issue,
    in_voice_channel,
    may_interact,
)
from src.bot.session.live_policy import BusyNotice, LiveWindowState
from src.bot.session.live_window import (
    LiveHealthNotice,
    LiveWindowRuntime,
    LiveWindowStatus,
)
from src.bot.session.notices import (
    IgnoredReason,
    escape_inline,
    member_display_name,
    retry,
)
from src.bot.session.runtime import CallRuntime
from src.bot.session.show_text import TextChannel
from src.bot.session.task_board import ResultCallback, TaskBoard
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class LiveModeController:
    """Own the capture and whatever answers it.

    A model with manual turns answers one person at a time (`turns`). Any other holds
    one call that everybody shares (`desk`).
    """

    def __init__(
        self, deps: SessionDeps, flags: SessionFlags, board: TaskBoard
    ) -> None:
        self._deps = deps
        self._flags = flags
        self.ingress: VoiceIngress | None = None
        self.pump: OwnerStreamPump | None = None
        self.mixer: CallMixer | None = None
        self.wake_pool: WakeWordPool | None = None
        self.turns: LiveWindowRuntime | None = None
        self.desk: CallDesk | None = None
        # Whose 🎙️ is on the card. Adding it is one press, so only taking it off makes
        # the next one possible, whatever became of the first. Loop only.
        self.lit_mics: set[int] = set()
        deps.ui.idle_mics = self._idle_mics
        self._board = board
        self._text_channel = TextChannel(deps)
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
            if status.owner_user_id is not None:
                return  # Somebody is speaking already.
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
        if notice.kind == "replaced":
            who = self._deps.notices.member_name(notice.user_id)
            self._deps.notices.spawn_notice(
                f"{who}: someone else took over before your answer. "
                "Please ask again if you still need it."
            )
            return
        if notice.kind == "incomplete":
            who = self._deps.notices.member_name(notice.user_id)
            self._deps.notices.spawn_notice(
                f"{who}: I missed part of your question. Please ask again."
            )
            return
        if notice.kind == "expired":
            self._deps.notices.spawn_notice(
                "The call reached the provider's time limit. Start a new turn to continue."
            )
            return
        if notice.kind == "unknown_event":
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
                if self._deps.coordinator.active_pi_launch is not None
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

        if text is None:
            return
        self._health_noticed_epochs.append(notice.window_epoch)
        self._deps.notices.notice_at[("live_health",)] = now
        self._deps.notices.spawn_notice(text)

    async def on_busy(self, notice: BusyNotice) -> None:
        requester = self._deps.notices.member_name(notice.user_id)
        holder = self._deps.notices.member_name(notice.active_owner_user_id)
        again = retry("word" if notice.source == "wake_word" else "ptt")
        text = f"{holder} is speaking. When they finish, {again}."
        self._deps.notices.throttled_notice(
            ("busy", notice.user_id, notice.active_owner_user_id),
            f"{requester}: {text}",
            20.0,
        )

    def on_wake_detected(
        self,
        user_id: int,
        grant_token: int,
        serial: int,
    ) -> None:
        """Loop-thread callback from WakeWordPool for Live mode."""
        if (
            self._flags.closed
            or self._flags.control_lost
            or self._flags.control_link_down
            or self.runtime is None
            or not in_voice_channel(self._deps.voice, user_id)
        ):
            return
        if self._flags.switching_provider:
            self._deps.notices.ignored(user_id, "word", "switching")
            return
        if self._flags.deafened:  # They said it before a moderator deafened me.
            self._deps.notices.ignored(user_id, "word", "deaf")
            return
        if not may_interact(self._deps.guild, user_id):
            self._deps.notices.ignored(user_id, "word", "access")
            return
        if self.desk is not None:
            self.desk.said_wake_word(user_id, grant_token, serial)
        elif self.turns is not None:
            self.turns.on_wake_word_detected(
                user_id,
                grant_token,
                user_name=member_display_name(self._deps.guild, user_id),
                after_seq=serial,
            )

    def forget_wake(self) -> None:
        """No "Alexa" said before now, by anybody, may start anything any more."""
        if self.ingress is not None:
            self.ingress.forget_wake()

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
                or not in_voice_channel(self._deps.voice, user_id)
                or wake_pool.has_user(user_id)
            ):
                return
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
                reader_epoch=self._flags.reader_epoch,
            )
        elif self.turns is not None and self.pump is not None:
            self.turns.attach_capture(
                self.pump,
                voice_epoch=self._flags.voice_epoch,
                reader_epoch=self._flags.reader_epoch,
            )

    def change_provider(self, provider: LiveProvider) -> bool:
        """Fence the old model synchronously. Only a shared call can carry on.

        Wake words are refused until the switch is over, which then forgets them.
        """
        if (
            self.desk is not None
            and not provider.capabilities.manual_turns
            and self._flags.reader_ok
            and self.desk.call.has_capture
        ):
            launch = self._deps.coordinator.active_pi_launch
            self._board.runner = PiSupervisor(launch) if launch else None
            self.desk.call.change_provider(
                provider, self._shared_tool if launch else None
            )
            return True
        if self.desk is not None:
            self.desk.end_for_switch()
        elif self.turns is not None:
            self.turns.hangup("handoff")
        # A press ends with this turn. Neither Join nor a new press is implied.
        self.abort_all_push_to_talk()
        return False

    async def start_live_mode(self, provider: LiveProvider) -> bool:
        """Activate Live capture without `_action_lock`: only from connect (no status card
        yet) or switch phase 2 (`flags.switching_provider` blocks new calls)."""
        if self._flags.closed:
            return False
        self._deps.voice.audio_playback_manager.start()
        for cue in ("live_start", "live_end"):
            self._deps.voice.audio_playback_manager.prewarm_cue(cue)
        launch = self._deps.coordinator.active_pi_launch
        self._board.runner = PiSupervisor(launch) if launch else None
        if provider.capabilities.manual_turns:
            self._start_turns(provider)
        else:
            self.desk = CallDesk(
                self._deps,
                self._flags,
                provider,
                self._on_capture_lost,
                self.stop_user_sync,
                submit_tool=self._shared_tool if launch else None,
                text_channel=self._text_channel,
            )
        self._deps.ui.make_buttons = self._make_buttons if self.desk else None
        if not self._start_live_capture():
            await self.teardown_live_mode()
            return False
        return True

    def _shared_tool(
        self, call: ToolCall, *, fresh_speech: bool, on_result: ResultCallback
    ) -> tuple[bool, str]:
        # A mixed voice cannot tell us which participant made the request.
        if not all(
            may_interact(self._deps.guild, uid)
            for uid in self._deps.consent.snapshot.calls
        ):
            return False, NOT_AVAILABLE
        return self._board.submit_tool(
            call, fresh_speech=fresh_speech, on_result=on_result
        )

    def _start_turns(self, provider: LiveProvider) -> None:
        self.turns = LiveWindowRuntime(
            board=self._board,
            text_channel=self._text_channel,
            guild_id=self._deps.guild.id,
            provider=provider,
            output=self._deps.voice.audio_playback_manager,
            consent=self._deps.consent,
            memory=self._deps.memory,
            on_status_change=self.on_status_change,
            on_busy=self.on_busy,
            on_health=self.on_health,
            is_member_present=lambda uid: (
                in_voice_channel(self._deps.voice, uid)
                and may_interact(self._deps.guild, uid)
            ),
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

        async def press(
            interaction: discord.Interaction, what: Literal["join", "leave"]
        ) -> None:
            desk = self.desk
            if what == "leave" and desk is not None:
                await desk.leave_clicked(interaction)  # From an old card as well.
                return
            if what == "leave":
                self.stop_user_sync(interaction.user.id)
                text = "You are not in the call, so nothing you say is sent."
            elif buttons.is_finished():
                text = "This card is out of date. Press **Join** on the newest one."
            elif desk is not None:
                await desk.join_clicked(interaction)
                return
            else:
                why = cannot_join(self._deps, self._flags, interaction.user)
                text = self._deps.notices.why("join", why or "voice")
            await deliver(interaction.response.send_message(text, ephemeral=True))

        buttons = CallButtons(press)
        return buttons

    def _on_capture_lost(self, reader_epoch: int) -> None:
        """The capture clock stopped by itself. Discord's reader may not know."""
        ours = (self.pump or self.mixer) is not None
        if ours and reader_epoch == self._flags.reader_epoch:
            self._deps.on_reader_stopped()

    async def teardown_live_mode(self) -> None:
        rt, self.turns, self.desk = self.runtime, None, None
        self._stop_live_capture_sync()
        self._deps.ui.live_status = self._deps.ui.call_card = None
        if rt is not None:
            await rt.shutdown()
            self._deps.ui.call_card = None  # Its last word is not about the next one.

    def stop_user_sync(self, user_id: int, reason: CloseReason = "user_hangup") -> bool:
        """The one stop for one person. False if they had no call and no turn.

        It covers everything they said or pressed before, also a wake word that is
        still being recognized. Call it on the loop, before any await.
        """
        if self.ingress is not None:
            self.ingress.forget_wake(user_id)
        return self.runtime is not None and self.runtime.stop_user(user_id, reason)

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        """End one's own part. The bot stays in the channel and in STANDBY."""
        ended = self.stop_user_sync(ctx.author.id)
        if self.desk is not None:
            await self.desk.answer_hangup(ctx, ended)
            return
        rt = self.turns
        if rt is None or not ended:
            if rt is not None and rt.status.owner_user_id is not None:
                await ctx.send("It's someone else's turn. You can only end your own.")
            else:
                await ctx.send("You have no turn to end.")
            return
        await ctx.defer(ephemeral=True)  # Stop first; closing can take seconds.
        pending = (
            f" Tasks continue on their cards; use {Config.COMMAND_PREFIX}cancel to stop them."
            if self._board.jobs()
            else ""
        )
        await rt.wait_idle()
        await ctx.send(f"Your turn ended.{pending}")

    async def clear_history(self, ctx: commands.Context) -> None:
        """Start over, for everybody. A connection that knows it all ends.

        People in a shared call stay in it and get a new connection.
        """
        runtime, memory = self.runtime, self._deps.memory
        self.forget_wake()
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
        text += " Posted cards stay."
        if self._board.jobs():
            text += " A running task goes on."
        await ctx.send(text)

    def on_capture_lost(self) -> None:
        """Voice or its reader is gone: a call nobody can be heard in must not stay open."""
        self.forget_wake()
        if self.runtime is not None:
            self.runtime.on_voice_lost()

    def on_member_left(self, user_id: int) -> None:
        self.stop_user_sync(user_id, "member_left")
        if self.wake_pool is not None:
            self.wake_pool.remove_user(user_id)

    def ensure_detector(self, user_id: int) -> None:
        grant = self._deps.consent.snapshot.grants.get(user_id)
        if (
            self.wake_pool is not None
            and not self._flags.closed
            and not self._flags.control_lost
            and grant is not None
            and in_voice_channel(self._deps.voice, user_id)
        ):
            self.wake_pool.add_user(user_id, grant.token)

    def mic_lit(self, user_id: int) -> bool:
        """Record an add, before anything can refuse it. False if it is a repeat."""
        if user_id in self.lit_mics:
            return False
        self.lit_mics.add(user_id)
        self._deps.ui.schedule_update()
        return True

    def mics_off(self, user_ids: Iterable[int]) -> None:
        self.lit_mics.difference_update(user_ids)
        self._deps.ui.schedule_update()

    def _idle_mics(self) -> list[int]:
        """Whose 🎙️ is on for nothing, while nobody has a turn."""
        return [
            uid for uid in sorted(self.lit_mics) if may_interact(self._deps.guild, uid)
        ]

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
        # Ends the permit of the last press too, and so the answer to it.
        permit = self._deps.consent.issue_ptt_permit(user_id)
        name = member_display_name(self._deps.guild, user_id, member)
        admission = rt.on_ptt_added(user_id, user_name=name)
        if admission not in ("opened", "handoff"):
            self._deps.consent.retire_permit(permit.token)  # It started nothing.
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

    def abort_all_push_to_talk(self) -> None:
        for user_id in tuple(self._deps.consent.snapshot.permits):
            self.abort_push_to_talk(user_id)

    def abort_push_to_talk(self, user_id: int) -> None:
        """Take the permission away: unlike a release, nothing may be answered."""
        self._deps.consent.revoke_ptt_permit_sync(user_id)
        if self.turns is not None:
            self.turns.on_ptt_removed(user_id)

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
