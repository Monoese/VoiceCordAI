"""Provider selection, staged promotion and capture handoff."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from src.core.preferences import SessionPreferences
from collections.abc import Awaitable, Callable

from discord.ext import commands

from src.ai_services.interface import LiveProvider
from src.bot.tasks.task_board import PI_UNAVAILABLE, SUPERSEDED, TaskBoard
from src.bot.session.context import SessionDeps, SessionFlags
from src.bot.session.live_controller import LiveModeController
from src.bot.session.notices import RECONNECTING, reader_notice, receipt
from src.bot.session.ai_service_coordinator import VOICE_UNCHANGED, model_line
from src.config.config import Config
from src.ai_services.registry import (
    resolve_preferences,
    usable_provider_names,
)
from src.exceptions import ConfigurationError
from src.bot.session.call_settings import LiveWindowState
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

IN_PROGRESS = "A switch is in progress. Try again when the card updates."
SWITCH_CLOSE_S = 5.0  # Allow final transcripts through the adapters’ 3 s close.


class ProviderSwitcher:
    """Serialize staged switches and finish committed handoffs despite cancellation."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        live: LiveModeController,
        board: TaskBoard,
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._live = live
        self._board = board
        # Reserved for the whole of one `/set` (staging through Phase 2), so a
        # concurrent `/set` is refused instead of racing the first one.
        self._switch_ticket: object | None = None
        self._newest_request: object | None = None  # Older ones do nothing.
        self._handoff: asyncio.Task[bool | None] | None = None

    async def wait_for_handoff(self) -> None:
        """Cleanup joins any committed switch before tearing down capture."""
        if self._handoff is not None:
            await asyncio.gather(asyncio.shield(self._handoff), return_exceptions=True)

    @property
    def _busy(self) -> bool:
        return self._switch_ticket is not None or self._flags.switching_provider

    @staticmethod
    def _cancelled(why: str, provider_name: str, mode: str | None) -> str:
        wanted = f"{provider_name} {mode}" if mode else provider_name
        return (
            f"Switch cancelled: {why}. Try `{Config.COMMAND_PREFIX}set {wanted}` again."
        )

    @property
    def switch_ticket(self) -> object | None:
        return self._switch_ticket

    async def initialize_capture(self, ctx: commands.Context) -> bool:
        """Activate capture after voice connects."""
        provider = self._deps.coordinator.active_ai_service_manager
        if provider is None:
            return False
        if self._flags.closed or not await self._live.start_live_mode(provider):
            await receipt(ctx, "I couldn’t start listening.")
            return False
        if self._flags.closed:
            return False
        self._deps.restore_detectors()
        return True

    async def set_brain(
        self,
        ctx: commands.Context,
        mode: str,
        *,
        acknowledge: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        name = self._deps.bot_state.active_ai_provider_name
        await self.set_provider(
            ctx, name, mode, acknowledge=acknowledge, save_model=False
        )

    async def set_provider(
        self,
        ctx: commands.Context,
        provider_name: str,
        mode: str | None = None,
        *,
        save_model: bool = True,
        acknowledge: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Stage a candidate off-lock and promote only into the same voice session.

        The newest valid request wins. Its place is taken before the first await:
        `acknowledge` tells Discord that a menu command arrived and can take seconds.
        """
        provider_name = provider_name.lower()
        coord = self._deps.coordinator
        if provider_name not in coord.provider_specs:
            valid = ", ".join(usable_provider_names(coord.provider_specs))
            await receipt(ctx, f"Choose a model: {valid or 'none available'}.")
            return
        spec = coord.provider_specs[provider_name]
        try:
            preferences = resolve_preferences(spec, coord.preferences, mode)
        except ConfigurationError:
            asked = mode or coord.preferences.delegation_mode
            if asked.strip().lower() != "local":
                text = "Choose `cloud` (Pi off) or `local` (Pi on)."
            else:
                text = PI_UNAVAILABLE
            await receipt(ctx, text)
            return
        if self._busy and mode is None:
            await receipt(ctx, IN_PROGRESS)
            return
        self._newest_request = request = object()
        voice_epoch = self._flags.voice_epoch
        admission = self._board.admission
        if error := await self._board.configure(
            ctx.author.id,
            preferences.delegation_mode if mode is not None else None,
            provider_name if save_model and spec.is_usable() else None,
            acknowledge,
            lambda: self._newest_request is request,
        ):
            await receipt(ctx, error)
            return
        if mode is not None:
            admission = self._board.admission
        # Approval and voice can change during preflight.
        preferences = resolve_preferences(spec, coord.preferences, None)
        await self._promote(
            ctx,
            ctx.author.id,
            preferences,
            mode,
            admission,
            voice_epoch,
            lambda: self._newest_request is request,
        )

    async def refresh(
        self, actor: int, valid: Callable[[], bool], *, voice: bool
    ) -> bool:
        """Refresh the current provider without persisting a second /set request."""
        coord = self._deps.coordinator
        preferences = coord.preferences
        if voice:
            preferences = replace(preferences, settings=self._board.settings.current)
        if not valid() or self._busy:
            return False
        return bool(
            await self._promote(
                None,
                actor,
                preferences,
                None,
                self._board.admission,
                self._flags.voice_epoch,
                valid,
            )
        )

    async def _promote(
        self,
        ctx: commands.Context | None,
        actor: int,
        preferences: SessionPreferences,
        mode: str | None,
        admission: object,
        voice_epoch: int,
        valid: Callable[[], bool],
    ) -> bool | None:
        coord = self._deps.coordinator
        provider_name = preferences.provider_name
        spec = coord.provider_specs[provider_name]
        ticket = object()
        refused = None
        voice_connected = False
        async with self._deps.lock:
            if self._flags.closed or self._flags.control_lost:
                return
            if not valid() or admission is not self._board.admission:
                refused = SUPERSEDED if coord.voice_current else VOICE_UNCHANGED
            elif self._busy:
                refused = IN_PROGRESS if coord.voice_current else VOICE_UNCHANGED
            elif voice_epoch != self._flags.voice_epoch:
                refused = (
                    self._cancelled(
                        "the session changed meanwhile", provider_name, mode
                    )
                    if coord.voice_current
                    else VOICE_UNCHANGED
                )
            else:
                voice_connected = (
                    self._flags.voice_ok and self._deps.voice.is_connected()
                )
                self._switch_ticket = ticket
        if refused is not None:
            if ctx is not None:
                await receipt(ctx, refused)
            return
        try:
            candidate = await coord.prepare_candidate_provider(
                provider_name,
                ctx,
                voice_connected,
                preferences,
            )
            if candidate is None:
                return
            dispose = candidate
            cancel_reason: str | None = None
            promoted = continued = in_call = False
            try:
                async with self._deps.lock:
                    if self._flags.closed or self._flags.control_lost:
                        return
                    if not self._board.settings.allows(actor) or (
                        ctx is None and not valid()
                    ):
                        cancel_reason = "access changed"
                    elif admission is not self._board.admission:
                        cancel_reason = "the Pi setting changed"
                    elif (
                        not self._flags.voice_ok or not self._deps.voice.is_connected()
                    ):
                        cancel_reason = "the voice connection dropped"
                    elif voice_epoch != self._flags.voice_epoch:
                        cancel_reason = "the session changed meanwhile"
                    else:
                        in_call = bool(self._deps.consent.snapshot.calls)
                        self._flags.switching_provider = True
                        coord.voice_settings = preferences.settings
                        dispose = coord.promote_candidate_provider(candidate)
                        continued = self._live.change_provider(candidate)
                        promoted = True
                        await self._deps.bot_state.set_active_ai_provider_name(
                            provider_name
                        )
                        await self._deps.reconcile_under_lock()
            finally:
                if promoted:
                    # Transfer ticket and disposal ownership before the first off-lock
                    # await. Cancelling /set must not interrupt a committed handoff.
                    handoff = asyncio.create_task(
                        self._finish_handoff(candidate, dispose, continued)
                    )
                    self._handoff = handoff
                    self._deps.tasks.track_control(handoff)
                else:
                    if self._flags.switching_provider:
                        # The candidate may already be visible.
                        self._flags.switching_provider = False
                        self._deps.on_ui_control_lost()
                    if dispose is not None:
                        await coord.dispose_manager(dispose)
            if not promoted:
                logger.info(
                    "Provider switch to %s cancelled in guild %s: %s.",
                    provider_name,
                    self._deps.guild.id,
                    cancel_reason or "session ended",
                )
                if (
                    ctx is not None
                    and cancel_reason is not None
                    and not self._flags.closed
                ):
                    await receipt(
                        ctx,
                        self._cancelled(cancel_reason, provider_name, mode)
                        if coord.voice_current
                        else VOICE_UNCHANGED,
                    )
                return
            result = await asyncio.shield(handoff)
            if result is None or self._flags.closed or self._flags.control_lost:
                return
            if ctx is None:
                return result and coord.voice_current
            text = (
                model_line(spec, coord.preferences)
                if coord.voice_current
                else VOICE_UNCHANGED
            )
            if not result:
                text += " " + reader_notice()
            elif continued and self._deps.consent.snapshot.calls:
                text += " " + RECONNECTING
            elif in_call and not continued:
                text += " Previous call ended. Press **Join** to talk."
            if self._deps.ui.has_work():
                text += " Existing tasks continue."
            await receipt(ctx, text)
        finally:
            if self._switch_ticket is ticket and self._handoff is None:
                self._switch_ticket = None

    async def _finish_handoff(
        self,
        candidate: LiveProvider,
        dispose: LiveProvider | None,
        continued: bool,
    ) -> bool | None:
        try:
            # The old connection is gated, but its last transcript can still arrive.
            # Time out only this waiter; disposal and the connection slot still
            # prevent another opening while the old one could be in use.
            runtime = self._live.runtime
            if runtime is not None and runtime.state is LiveWindowState.CLOSING:
                try:
                    async with asyncio.timeout(SWITCH_CLOSE_S):
                        await runtime.wait_idle()
                except TimeoutError:
                    logger.warning(
                        "Provider switch: final transcript wait timed out in guild %s",
                        self._deps.guild.id,
                    )
            await self._deps.coordinator.dispose_manager(dispose)
            if self._flags.closed:
                return None
            if continued:
                assert self._live.desk is not None
                self._live.desk.call.provider_ready()
                capture_ok = self._live.desk.call.has_capture
            else:
                await self._live.teardown_live_mode()
                if self._flags.closed:
                    return None
                capture_ok = await self._live.start_live_mode(candidate)
                if self._flags.closed:
                    await self._live.teardown_live_mode()
                    return None
                if capture_ok:
                    self._deps.restore_detectors()
            async with self._deps.lock:
                if not capture_ok:
                    self._flags.reader_ok = False
                await self._deps.reconcile_under_lock()
            await self._deps.ui.refresh_controls()
            logger.info(
                "Provider switched to %s in guild %s: capture_ok=%s.",
                self._deps.bot_state.active_ai_provider_name,
                self._deps.guild.id,
                capture_ok,
            )
            return capture_ok and self._flags.reader_ok
        except asyncio.CancelledError:
            # Cancellation from inside a dependency, not the shielded command.
            self._deps.on_ui_control_lost()
            raise
        except Exception as exc:
            log_unexpected(
                logger,
                "Provider handoff failed in guild %s",
                self._deps.guild.id,
                exc=exc,
            )
            self._deps.on_ui_control_lost()
            return None
        finally:
            # Detectors go on during a switch between shared models. What they still
            # recognize was said to the old one.
            self._live.forget_wake()
            self._flags.switching_provider = False
            self._switch_ticket = None
            self._handoff = None
            self._deps.ui.schedule_update()
