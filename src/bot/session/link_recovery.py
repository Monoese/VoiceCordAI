"""Stop capture while a Discord link is down and restore it once verified.

Discord uses two independent links. The gateway carries reactions and commands,
the voice link carries audio. Either can drop while the other keeps working.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from itertools import count
from typing import TYPE_CHECKING, Literal

import discord

from src.bot.session.context import in_voice_channel, may_interact
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

if TYPE_CHECKING:
    from src.bot.session.context import SessionDeps, SessionFlags
    from src.bot.session.fence import SessionFence
    from src.bot.session.live_controller import LiveModeController
    from src.core.consent import ConsentSnapshot, Source

logger = get_logger(__name__)

# Discord routinely asks a healthy bot to reconnect. Most resumes take under a second.
GATEWAY_GRACE_S = 5.0
VOICE_POLL_S = 0.1


@dataclass(eq=False, slots=True)
class _Read:
    """One running re-read of the card, and what people did since it began."""

    number: int
    ears: set[int] = field(default_factory=set)
    mics: set[int] = field(default_factory=set)
    mics_off: set[int] = field(default_factory=set)
    mics_cleared: bool = False


class LinkRecovery:
    """Own the gateway grace timer, the voice-ready waiter and reaction re-reads."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        live: LiveModeController,
        fence: SessionFence,
        *,
        revoke_sync: Callable[[int], None],
        read_reactions: Callable[
            [discord.Message], Awaitable[tuple[set[int], set[int]]]
        ],
        on_status_deleted: Callable[[], Awaitable[bool]],
        on_voice_restored: Callable[[], None],
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._live = live
        self._fence = fence
        self._revoke_sync = revoke_sync
        self._read_reactions = read_reactions
        self._on_status_deleted = on_status_deleted
        self._on_voice_restored = on_voice_restored
        self._generation = 0  # Counts gateway losses, so an old re-read cannot win.
        self._grace: asyncio.TimerHandle | None = None
        self._reads: set[_Read] = set()  # Two losses can make two reads overlap.
        self._read_numbers = count(1)
        self._newest_read = 0  # The latest one that has been acted on.
        self._interrupted = False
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
        self._flags.gateway_unverified = True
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
        self._fence.require(
            self._live.suspend_wake,
            self._hang_up,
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
            await self._deps.reconcile_under_lock()

    async def _gateway_verified(self, generation: int) -> None:
        if generation != self._generation:
            return  # Lost again meanwhile. That loss needs its own re-read.
        self._flags.gateway_unverified = False
        if self._grace is not None:
            self._grace.cancel()
            self._grace = None
        if not self._flags.control_link_down:
            return
        async with self._deps.lock:
            if self._ended or generation != self._generation:
                return
            self._flags.control_link_down = False
            self._live.resume_wake()
            await self._deps.reconcile_under_lock()
        logger.info("Gateway verified in guild %s.", self._deps.guild.id)
        await self._report_interruption()

    async def _report_interruption(self) -> None:
        if self._interrupted and not self._ended and not self._flags.control_link_down:
            self._interrupted = False
            await self._deps.notices.gateway_reset(False, call=self._call(True))

    async def reconcile(self, generation: int | None = None) -> bool:
        """Re-read the card's reactions after READY/RESUME. False if control was lost.

        `generation` is the loss this event recovered from, if the caller waited.
        """
        if generation is None:
            generation = self._generation
        if self._ended:
            return False
        alive = await self._reread_card(generation)
        if alive:
            await self._gateway_verified(generation)
        return alive

    def reaction_seen(self, user_id: int, source: Source) -> None:
        """A repeated add keeps its old grant, but proves the reaction is lit now."""
        for read in self._reads:
            (read.ears if source == "wake_word" else read.mics).add(user_id)

    def mic_removed(self, user_id: int) -> None:
        for read in self._reads:
            read.mics_off.add(user_id)

    def mics_cleared(self) -> None:
        for read in self._reads:
            read.mics_cleared = True

    async def _reread_card(self, generation: int) -> bool:
        """Act only on grants and presses that existed before the read began.

        Reactions keep arriving while the REST calls run, so anything newer than
        the read is already known to be right.
        """
        if self._deps.ui.standby_message is None:
            return True
        read = _Read(next(self._read_numbers))
        self._reads.add(read)
        try:
            return await self._compare_card(read, generation)
        finally:
            self._reads.discard(read)

    async def _compare_card(self, read: _Read, generation: int) -> bool:
        ui = self._deps.ui
        before = self._deps.consent.snapshot
        lit = frozenset(self._live.lit_mics)
        try:
            message = await ui.fetch_status_message()
        except (discord.NotFound, discord.Forbidden):
            if read.number < self._newest_read:
                return True
            await self._on_status_deleted()
            return False
        except Exception:
            logger.warning(
                "Could not fetch the status message in guild %s; failing closed.",
                self._deps.guild.id,
            )
            return await self._fail_closed(before, read)
        if message is None:
            return True
        try:
            consenting, holding = await self._read_reactions(message)
        except Exception:
            logger.warning(
                "Could not read status reactions in guild %s; failing closed.",
                self._deps.guild.id,
            )
            return await self._fail_closed(before, read)
        outcome = self._withdraw(
            before,
            read,
            grants=before.grants.keys() - consenting,
            holding=holding,
        )
        if outcome is None:
            return False
        mics: set[int] = set()  # Put on unseen. Also used up: the next add is no press.
        if read.number == self._newest_read and generation == self._generation:
            # Taken off unseen, so the next add is a new press.
            self._live.mics_off(lit - holding - read.mics)
            if not read.mics_cleared:
                mics = holding - lit - read.mics - read.mics_off
            self._live.lit_mics |= mics
        # Added while nobody told us. REST cannot say when, so it grants nothing.
        ears = consenting - read.ears - before.grants.keys()
        ears -= self._deps.consent.snapshot.grants.keys()
        for uid in ears:
            self._missed(uid, "ear")
        if self._live.desk is None:
            for uid in mics:
                self._missed(uid, "ptt")
        return True

    def _missed(self, user_id: int, trigger: Literal["ear", "ptt"]) -> None:
        if in_voice_channel(self._deps.voice, user_id) and may_interact(
            self._deps.guild, user_id
        ):
            self._deps.notices.ignored(user_id, trigger, "missed")

    async def _fail_closed(self, before: ConsentSnapshot, read: _Read) -> bool:
        """Discard every grant and permit we could not verify."""
        if read.number < self._newest_read:
            return True
        desk = self._live.desk  # Whoever joined by the wake word is out with their 👂.
        in_call = desk is not None and bool(desk.call.status.people)
        revoked = self._withdraw(before, read, grants=set(before.grants), holding=set())
        if revoked is None:
            return False
        if revoked or before.permits:
            interrupted, self._interrupted = self._interrupted, False
            await self._deps.notices.gateway_reset(
                revoked, call=self._call(interrupted or in_call)
            )
        return True

    def _call(self, was_on: bool) -> Literal["ended", "on", "none"] | None:
        """What became of the shared call. None if this model has none."""
        if self._live.desk is None:
            return None
        if self._live.desk.call.status.people:
            return "on"
        return "ended" if was_on else "none"

    def _withdraw(
        self,
        before: ConsentSnapshot,
        read: _Read,
        *,
        grants: set[int],
        holding: set[int],
    ) -> bool | None:
        """Revoke unchanged entries of `before`. None if the session has ended."""
        if read.number < self._newest_read:
            return False  # A read that began later has already been acted on.
        self._newest_read = read.number
        now = self._deps.consent.snapshot
        revoked = {
            uid
            for uid in grants - read.ears
            if now.grants.get(uid) == before.grants[uid]
        }
        released = {
            uid
            for uid, permit in before.permits.items()
            if uid not in holding | read.mics
            and now.permits.get(uid) == permit
            and not self._live.answers(uid)  # Released on purpose.
        }
        for uid in revoked:
            self._revoke_sync(uid)
        for uid in released:
            self._live.abort_push_to_talk(uid)
        if self._ended:
            return None
        if revoked or released:
            self._deps.ui.schedule_update()
        return bool(revoked)

    # --------------------------------------------------------------- voice
    def voice_lost(self) -> None:
        self._interrupted |= bool(self._deps.consent.snapshot.calls)
        self._live.on_capture_lost()

    def restore_capture_locked(self) -> bool:
        """Reattach or restart capture on a connected client. True if restarted."""
        assert self._deps.lock.locked(), "restore_capture_locked requires _action_lock"
        restarted = self._live.restore_capture_locked()
        if self._live.desk is not None:
            self._live.desk.voice_restored()
            if self._interrupted:
                self._deps.tasks.spawn(self._report_interruption())
        logger.info(
            "Voice connected again in guild %s; capture restarted=%s.",
            self._deps.guild.id,
            restarted,
        )
        return restarted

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
                self._deps.restore_detectors()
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
