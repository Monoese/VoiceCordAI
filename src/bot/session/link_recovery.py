"""Stop capture while a Discord link is down and restore it once verified.

Discord uses two independent links. The gateway carries reactions and commands,
the voice link carries audio. Either can drop while the other keeps working.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import discord

from src.bot.state import BotStateEnum, RecordingMethod
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

if TYPE_CHECKING:
    from src.bot.session.context import SessionDeps, SessionFlags
    from src.bot.session.fence import SessionFence
    from src.bot.session.live_controller import LiveModeController
    from src.bot.session.turn_controller import TurnController
    from src.core.consent import ConsentSnapshot

logger = get_logger(__name__)

# Discord routinely asks a healthy bot to reconnect. Most resumes take under a second.
GATEWAY_GRACE_S = 5.0
VOICE_POLL_S = 0.1


class LinkRecovery:
    """Own the gateway grace timer, the voice-ready waiter and reaction re-reads."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        turns: TurnController,
        live: LiveModeController,
        fence: SessionFence,
        *,
        revoke_sync: Callable[[int], set[int]],
        evict_detectors: Callable[[set[int]], tuple[asyncio.Future, ...]],
        read_reactions: Callable[
            [discord.Message], Awaitable[tuple[set[int], set[int]]]
        ],
        on_status_deleted: Callable[[], Awaitable[bool]],
        on_voice_restored: Callable[[], None],
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._turns = turns
        self._live = live
        self._fence = fence
        self._revoke_sync = revoke_sync
        self._evict_detectors = evict_detectors
        self._read_reactions = read_reactions
        self._on_status_deleted = on_status_deleted
        self._on_voice_restored = on_voice_restored
        self._generation = 0  # Counts gateway losses, so an old re-read cannot win.
        self._grace: asyncio.TimerHandle | None = None
        self._readded: set[int] = set()  # 👂 seen since the current re-read began.
        self._interrupted = False
        self._ptt_discarded = False
        self._expired_recording: int | None = None
        self._waiter: asyncio.Task[None] | None = None
        self._waiter_epoch = -1

    @property
    def _ended(self) -> bool:
        return self._flags.closed or self._flags.control_lost

    def close(self) -> None:
        """Drop both timers. The session is ending."""
        if self._grace is not None:
            self._grace.cancel()
            self._grace = None
        if self._waiter is not None:
            self._waiter.cancel()
            self._waiter = None

    # ------------------------------------------------------------- gateway
    @property
    def generation(self) -> int:
        """Identifies the newest gateway loss. Take it before awaiting a re-read."""
        return self._generation

    def gateway_lost(self) -> None:
        """Reaction removals cannot reach us now. Allow a short reconnect first."""
        if self._ended:
            return
        self._generation += 1
        # Every failed retry reports another loss. The first one sets the deadline.
        if self._grace is None and not self._flags.control_link_down:
            self._grace = asyncio.get_running_loop().call_later(
                GATEWAY_GRACE_S, self._suspend
            )

    def _suspend(self) -> None:
        """Stop publishing before the next await; grants stay for the re-read."""
        self._grace = None
        if self._ended:
            return
        logger.warning(
            "Gateway still unverified after %gs in guild %s; capture is suspended.",
            GATEWAY_GRACE_S,
            self._deps.guild.id,
        )
        self._flags.control_link_down = True
        state = self._deps.bot_state
        recording = state.current_state == BotStateEnum.RECORDING
        # Named now, so it is dropped even if the link is verified before we get the lock.
        self._expired_recording = state.current_session_id if recording else None
        self._interrupted = recording or bool(self._turns.tasks)
        self._ptt_discarded = self._ptt_recording() is not None
        self._fence.require(
            self._live.suspend_wake,
            lambda: self._live.revoke_tasks_sync(cause="voice_lost"),
            self._hang_up,
            lambda: self._turns.revoke_sync(None, all_turns=True),
        )
        self._deps.tasks.spawn(self._settle_suspension())

    def _hang_up(self) -> None:
        if self._live.runtime is not None:
            # Not on_voice_lost(): the reader is healthy, so capture stays attached.
            self._interrupted |= self._live.runtime.hangup("voice_lost")

    async def _settle_suspension(self) -> None:
        async with self._deps.lock:
            if self._ended or not self._flags.control_link_down:
                return
            await self._drop_expired_recording_locked()
            await self._deps.reconcile_under_lock()

    async def _drop_expired_recording_locked(self) -> None:
        assert self._deps.lock.locked(), "requires _action_lock"
        expired, self._expired_recording = self._expired_recording, None
        state = self._deps.bot_state
        if (
            expired is not None
            and state.current_state == BotStateEnum.RECORDING
            and state.current_session_id == expired
        ):
            await self._turns.discard_recording_locked(BotStateEnum.CONNECTION_ERROR)

    async def _gateway_verified(self, generation: int) -> None:
        if generation != self._generation:
            return  # Lost again meanwhile. That loss needs its own re-read.
        if self._grace is not None:
            self._grace.cancel()
            self._grace = None
        if not self._flags.control_link_down:
            return
        async with self._deps.lock:
            if self._ended or generation != self._generation:
                return
            await self._drop_expired_recording_locked()
            self._flags.control_link_down = False
            self._live.resume_wake()
            self._turns.resume_wake()
            await self._deps.reconcile_under_lock()
            interrupted, self._interrupted = self._interrupted, False
            discarded, self._ptt_discarded = self._ptt_discarded, False
        logger.info("Gateway verified in guild %s.", self._deps.guild.id)
        if interrupted:
            await self._deps.notices.gateway_reset(False, discarded)

    def _ptt_recording(self) -> int | None:
        """The running push-to-talk recording's session id, if there is one."""
        state = self._deps.bot_state
        if (
            state.current_state == BotStateEnum.RECORDING
            and state.recording_method == RecordingMethod.PushToTalk
        ):
            return state.current_session_id
        return None

    async def reconcile(self, generation: int | None = None) -> bool:
        """Re-read the card's reactions after READY/RESUME. False if control was lost.

        `generation` is the loss this event recovered from, if the caller waited.
        """
        if generation is None:
            generation = self._generation
        while not self._ended:
            alive = await self._reread_card()
            if alive is None:
                continue  # `/set` replaced the card while we were reading it.
            if alive:
                await self._gateway_verified(generation)
            return alive
        return False

    def consent_seen(self, user_id: int) -> None:
        """A repeated add keeps its old grant, but proves the reaction is lit now."""
        self._readded.add(user_id)

    async def _reread_card(self) -> bool | None:
        """Act only on grants and recordings that existed before the read began.

        Reactions keep arriving while the REST calls run, so anything newer than
        the read is already known to be right. None if the card was replaced.
        """
        ui = self._deps.ui
        if ui.standby_message is None:
            return True
        card = ui.message_epoch
        self._readded.clear()
        before = self._deps.consent.snapshot
        recording = self._ptt_recording()
        try:
            message = await ui.fetch_status_message()
        except (discord.NotFound, discord.Forbidden):
            if ui.message_epoch != card:
                return None
            await self._on_status_deleted()
            return False
        except Exception:
            if ui.message_epoch != card:
                return None
            logger.warning(
                "Could not fetch the status message in guild %s; failing closed.",
                self._deps.guild.id,
            )
            return await self._fail_closed(before, recording)
        if ui.message_epoch != card:
            return None
        if message is None:
            return True
        try:
            consenting, holding = await self._read_reactions(message)
        except Exception:
            if ui.message_epoch != card:
                return None
            logger.warning(
                "Could not read status reactions in guild %s; failing closed.",
                self._deps.guild.id,
            )
            return await self._fail_closed(before, recording)
        if ui.message_epoch != card:
            return None
        outcome = await self._withdraw(
            before,
            recording,
            grants=before.grants.keys() - consenting,
            holding=holding,
        )
        return outcome is not None

    async def _fail_closed(
        self, before: ConsentSnapshot, recording: int | None
    ) -> bool:
        """Discard every grant, permit and recording we could not verify."""
        outcome = await self._withdraw(
            before, recording, grants=set(before.grants), holding=set()
        )
        if outcome is None:
            return False
        revoked, discarded = outcome
        discarded |= self._ptt_discarded
        if revoked or discarded or before.permits:
            self._interrupted = self._ptt_discarded = False
            await self._deps.notices.gateway_reset(revoked, discarded)
        return True

    async def _withdraw(
        self,
        before: ConsentSnapshot,
        recording: int | None,
        *,
        grants: set[int],
        holding: set[int],
    ) -> tuple[bool, bool] | None:
        """Revoke unchanged entries of `before`. None if the session has ended."""
        now = self._deps.consent.snapshot
        revoked = {
            uid
            for uid in grants - self._readded
            if now.grants.get(uid) == before.grants[uid]
        }
        released = {
            uid
            for uid, permit in before.permits.items()
            if uid not in holding
            and now.permits.get(uid) == permit
            and not self._live.answers(uid)  # Released on purpose.
        }
        wake_sid = self._deps.bot_state.current_session_id
        for uid in revoked:
            self._revoke_sync(uid)
        for uid in released:
            self._live.abort_push_to_talk(uid)
        evictions = self._evict_detectors(revoked)
        discarded = False
        async with self._deps.lock:
            if self._ended:
                return None
            state = self._deps.bot_state
            if state.current_session_id == wake_sid:
                for uid in revoked:
                    await self._turns.abort_wake_recording_locked(uid)
            if (
                recording is not None
                and self._ptt_recording() == recording
                and state.authority_user_id not in holding
            ):
                await self._turns.discard_recording_locked(BotStateEnum.STANDBY)
                discarded = True
            if revoked or released or discarded:
                self._deps.ui.schedule_update()
        await asyncio.gather(*evictions)
        return bool(revoked), discarded

    # --------------------------------------------------------------- voice
    def restore_capture_locked(self) -> bool:
        """Reattach or restart capture on a connected client. True if restarted."""
        assert self._deps.lock.locked(), "restore_capture_locked requires _action_lock"
        restarted = self._restore_capture()
        logger.info(
            "Voice connected again in guild %s; capture restarted=%s.",
            self._deps.guild.id,
            restarted,
        )
        return restarted

    def _restore_capture(self) -> bool:
        if self._live.runtime is not None:
            return self._live.restore_capture_locked()
        if self._deps.coordinator.is_live_mode:
            return False  # Live capture failed to start; never open a Turn reader.
        return not self._flags.reader_ok and self._turns.restart_reader_locked()

    def watch_voice(self) -> None:
        """Discord reports the join before the voice handshake is complete.

        Without this, a reconcile during the handshake would leave the session in
        its error state for good, because no later event reports the connection.
        """
        if (
            self._ended
            or not self._flags.voice_ok
            or self._deps.bot_state.current_state == BotStateEnum.IDLE
            or self._deps.voice.is_connected()
        ):
            return
        epoch = self._flags.voice_epoch
        if self._waiter is not None and not self._waiter.done():
            if self._waiter_epoch == epoch:
                return
            self._waiter.cancel()
        self._waiter_epoch = epoch
        self._waiter = asyncio.create_task(self._await_voice(epoch))

    async def _await_voice(self, epoch: int) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + Config.EMPTY_CHANNEL_TIMEOUT_SECONDS

        def pending() -> bool:
            # A handoff installs its own capture; let it finish first.
            return self._flags.switching_provider or not self._deps.voice.is_connected()

        try:
            while loop.time() < deadline:
                await asyncio.sleep(VOICE_POLL_S)
                if self._ended or epoch != self._flags.voice_epoch:
                    return
                if pending():
                    continue
                async with self._deps.lock:
                    if self._ended or epoch != self._flags.voice_epoch:
                        return
                    if pending():
                        continue
                    self.restore_capture_locked()
                    await self._deps.reconcile_under_lock()
                    self._on_voice_restored()
                await self._deps.restore_detectors()
                return
            logger.warning(
                "Voice did not reconnect within %gs in guild %s.",
                Config.EMPTY_CHANNEL_TIMEOUT_SECONDS,
                self._deps.guild.id,
            )
        except Exception as exc:
            log_unexpected(
                logger,
                "Restoring voice failed in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
