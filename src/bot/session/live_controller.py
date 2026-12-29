"""Live capture, window lifecycle and Discord status callbacks."""

from __future__ import annotations

import logging
from typing import Literal

import discord
from discord.ext import commands

from src.ai_services.events import CloseReason
from src.ai_services.interface import LiveProvider
from src.audio.call_mixer import CallMixer
from src.audio.ingress import VoiceIngress
from src.audio.wakeword import WakeWordPool
from src.bot.session.call_desk import (
    CallButtons,
    CallDesk,
    cannot_join,
    deliver,
    EARLIER_CLICK,
    stop_text,
)
from src.bot.session.context import (
    SessionDeps,
    SessionFlags,
    in_voice_channel,
)
from src.bot.session.live_call import LiveCall
from src.bot.session.notices import (
    RECEIPT_S,
    RECONNECTING,
    receipt,
)
from src.bot.session.show_text import TextChannel
from src.bot.tasks.task_board import TaskBoard
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class LiveModeController:
    """Own the shared call and its Discord capture."""

    def __init__(
        self, deps: SessionDeps, flags: SessionFlags, board: TaskBoard
    ) -> None:
        self._deps = deps
        self._flags = flags
        self.ingress: VoiceIngress | None = None
        self.mixer: CallMixer | None = None
        self.wake_pool: WakeWordPool | None = None
        self.desk: CallDesk | None = None
        self._board = board
        self._text_channel = TextChannel(deps)

    @property
    def runtime(self) -> LiveCall | None:
        return self.desk.call if self.desk is not None else None

    def on_wake_detected(
        self,
        user_id: int,
        grant_token: int,
        serial: int,
        arrival_at: float | None = None,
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
        if not self._deps.coordinator.board.settings.allows(user_id):
            self._deps.notices.ignored(user_id, "word", "access")
            return
        source = self._deps.consent.snapshot.scanner(user_id)
        if source is None or source.token != grant_token:
            return
        if self.desk is not None:
            if source.source == "call":
                self.desk.call.wake_in_call(user_id, grant_token, arrival_at)
            else:
                self.desk.said_wake_word(user_id, grant_token, serial, arrival_at)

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
        clock, self.mixer = self.mixer, None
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
        """Attach VoiceIngress, WakeWordPool and a mixer; sync (no `await`), so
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
            grant = self._deps.consent.snapshot.scanner(user_id)
            if (
                self.wake_pool is not wake_pool
                or grant is None
                or grant.token != token
                or not in_voice_channel(self._deps.voice, user_id)
                or wake_pool.has_user(user_id)
            ):
                return
            self._deps.notices.no_detector(user_id)

        if self._flags.control_link_down:
            ingress.suspend_wake()  # A replacement reader inherits the suspension.
        wake_pool = WakeWordPool(
            ingress, on_detected=self.on_wake_detected, on_detector_failed=on_failed
        )
        target_rate = rt.provider.processing_audio_format[0]
        clock = CallMixer(ingress, target_rate=target_rate)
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
        self.mixer = clock
        self._flags.reader_ok = True
        self._attach_capture()
        return True

    def _attach_capture(self) -> None:
        if self.desk is not None and self.mixer is not None:
            self.desk.call.attach_capture(
                self.mixer,
                reader_epoch=self._flags.reader_epoch,
            )

    def change_provider(self, provider: LiveProvider) -> bool:
        """Fence the old model synchronously. Only a shared call can carry on.

        Wake words are refused until the switch is over, which then forgets them.
        """
        if (
            self.desk is not None
            and self._flags.reader_ok
            and self.desk.call.has_capture
        ):
            self.desk.call.change_provider(provider)
            return True
        if self.desk is not None:
            self.desk.end_for_switch()
        return False

    async def start_live_mode(self, provider: LiveProvider) -> bool:
        """Activate Live capture without `_action_lock`: only from connect (no status card
        yet) or switch phase 2 (`flags.switching_provider` blocks new calls)."""
        if self._flags.closed:
            return False
        self._deps.voice.audio_playback_manager.start()
        for cue in ("live_start", "live_end", "live_fail", "task_ask"):
            self._deps.voice.audio_playback_manager.prewarm_cue(cue)
        self.desk = CallDesk(
            self._deps,
            self._flags,
            provider,
            self._on_capture_lost,
            self.stop_user_sync,
            board=self._board,
            text_channel=self._text_channel,
        )
        self._deps.ui.make_buttons = self._make_buttons
        if not self._start_live_capture():
            await self.teardown_live_mode()
            return False
        return True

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
                _, opted_out = self.stop_user_sync(interaction.user.id)
                text = stop_text(self._deps, interaction.user.id, False, opted_out)
            elif buttons.is_finished():
                text = EARLIER_CLICK
            elif desk is not None:
                await desk.join_clicked(interaction)
                return
            else:
                why = cannot_join(self._deps, self._flags, interaction.user)
                text = self._deps.notices.why("join", why or "voice")
            await deliver(
                interaction.response.send_message(
                    text, ephemeral=True, delete_after=RECEIPT_S
                )
            )

        buttons = CallButtons(press)
        return buttons

    def _on_capture_lost(self, reader_epoch: int) -> None:
        """The capture clock stopped by itself. Discord's reader may not know."""
        ours = self.mixer is not None
        if ours and reader_epoch == self._flags.reader_epoch:
            self._deps.on_reader_stopped()

    async def teardown_live_mode(self) -> None:
        rt, self.desk = self.runtime, None
        self._stop_live_capture_sync()
        self._deps.ui.call_card = None
        if rt is not None:
            await rt.shutdown()
            self._deps.ui.call_card = None  # Its last word is not about the next one.

    def recheck_access(self) -> None:
        if self.runtime:
            self.runtime.recheck_access()
        # An ear without a mic may have a wake word still being recognized.
        for uid in self._deps.consent.snapshot.grants:
            if self.ingress and not self._deps.coordinator.board.settings.allows(uid):
                self.ingress.forget_wake(uid)

    def stop_user_sync(
        self, user_id: int, reason: CloseReason = "user_hangup"
    ) -> tuple[bool, bool]:
        """Return whether they ended a call, and whether they opted out.

        It covers everything they said or pressed before, also a wake word that is
        still being recognized. Call it on the loop, before any await.
        """
        opted_out = reason == "user_hangup" and self._deps.news.opt_out(user_id)
        if self.ingress is not None:
            self.ingress.forget_wake(user_id)
        ended = self.runtime is not None and self.runtime.stop_user(user_id, reason)
        return ended, opted_out

    async def hangup_live_window(self, ctx: commands.Context) -> None:
        """End one's own part. The bot stays in the channel and in STANDBY."""
        ended, opted_out = self.stop_user_sync(ctx.author.id)
        if self.desk is not None:
            await self.desk.answer_hangup(ctx, ended, opted_out)
            return
        await receipt(ctx, stop_text(self._deps, ctx.author.id, ended, opted_out))

    async def clear_history(self, ctx: commands.Context) -> None:
        """Start over, for everybody. A connection that knows it all ends.

        People in a shared call stay in it and get a new connection.
        """
        runtime, memory = self.runtime, self._deps.memory
        self.forget_wake()
        if self.desk is None:
            self._deps.news.forget()
        known, ended = (memory.forget(), False) if runtime is None else runtime.forget()
        if runtime is None:
            self._board.refresh(self._deps.news, keep_audience=True)
        if not (known or ended):
            await receipt(ctx, "Nothing to forget.")
            return
        text = "Shared conversation cleared. Discord posts and tasks stay."
        if ended:
            text += " " + RECONNECTING
        await receipt(ctx, text)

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
        grant = self._deps.consent.snapshot.scanner(user_id)
        if (
            self.wake_pool is not None
            and not self._flags.closed
            and not self._flags.control_lost
            and grant is not None
            and in_voice_channel(self._deps.voice, user_id)
        ):
            self.wake_pool.add_user(user_id, grant.token)

    def restore_capture_locked(self) -> bool:
        """Reattach a surviving clock or restart the reader after reconnect."""
        assert self._deps.lock.locked(), "restore_capture_locked requires _action_lock"
        rt = self.runtime
        if rt is None:
            return False
        if not self._flags.reader_ok or self.mixer is None:
            return self._start_live_capture()
        if not rt.has_capture:
            self._attach_capture()
        return False
