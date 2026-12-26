"""Provider selection, staged promotion and capture handoff."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable

import discord
from discord.ext import commands

from src.ai_services.interface import LiveProvider
from src.bot.session.context import SessionDeps, SessionFlags
from src.bot.session.live_controller import LiveModeController
from src.bot.state import BotStateEnum
from src.config.config import Config
from src.core.consent import live_disclosure, shared_disclosure
from src.core.preferences import SessionPreferences
from src.core.tasks import DELEGATION_MODES
from src.ai_services.registry import NO_LOCAL_TASKS, resolve_preferences
from src.exceptions import ConfigurationError
from src.bot.session.live_policy import LiveWindowState
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class ProviderSwitcher:
    """Serialize staged switches and preserve the disclosure and cleanup fences."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        live: LiveModeController,
        *,
        revoke_sync: Callable[[], object],
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._live = live
        self._revoke_sync = revoke_sync
        # Reserved for the whole of one `/set` (staging through Phase 2), so a
        # concurrent `/set` is refused instead of racing the first one.
        self._switch_ticket: object | None = None
        self._handoff: asyncio.Task[tuple[bool, bool] | None] | None = None

    async def wait_for_handoff(self) -> None:
        """Cleanup joins any committed switch before tearing down capture."""
        if self._handoff is not None:
            await asyncio.gather(asyncio.shield(self._handoff), return_exceptions=True)

    @property
    def switch_ticket(self) -> object | None:
        return self._switch_ticket

    @staticmethod
    def _target_disclosure_version(
        provider: LiveProvider, preferences: SessionPreferences
    ) -> str:
        # Without server-side continuity there is nothing to ask the vendor to keep.
        stored = (
            Config.LIVE_STORE_SESSIONS and provider.capabilities.continuity != "none"
        )
        if not provider.capabilities.manual_turns:
            return shared_disclosure(stored=stored)
        return live_disclosure(
            stored=stored, local=preferences.delegation_mode == "local"
        )

    async def initialize_capture(self, ctx: commands.Context) -> bool:
        """Apply the initial disclosure and activate capture after voice connects."""
        provider = self._deps.coordinator.active_ai_service_manager
        if provider is None:
            return False
        version = self._target_disclosure_version(
            provider, self._deps.coordinator.preferences
        )
        self._deps.ui.disclosure_version = version
        if version != self._deps.consent.disclosure_version:
            self._deps.consent.advance_disclosure_epoch(version)
        if self._flags.closed or not await self._live.start_live_mode(provider):
            await ctx.send("Failed to start listening in the voice channel.")
            return False
        self._deps.restore_detectors()
        return True

    async def set_brain(self, ctx: commands.Context, mode: str) -> None:
        await self.set_provider(ctx, self._deps.bot_state.active_ai_provider_name, mode)

    def _busy(self) -> bool:
        rt = self._live.runtime
        return (
            self._live.has_pending_tasks
            or (rt is not None and rt.state is not LiveWindowState.STANDBY)
            or self._deps.bot_state.current_state
            in (
                BotStateEnum.LIVE_OPENING,
                BotStateEnum.LIVE_ACTIVE,
                BotStateEnum.LIVE_CLOSING,
            )
        )

    async def set_provider(
        self, ctx: commands.Context, provider_name: str, mode: str | None = None
    ) -> None:
        """Stage a candidate off-lock and promote only into the same idle voice session."""
        provider_name = provider_name.lower()
        coord = self._deps.coordinator
        if provider_name not in coord.provider_specs:
            valid = ", ".join(coord.provider_specs)
            label = (
                provider_name
                if re.fullmatch("[a-z0-9-]{1,32}", provider_name)
                else "unknown"
            )
            await ctx.send(
                f"Invalid provider name '{label}'. Valid options are: {valid}."
            )
            return

        spec = coord.provider_specs[provider_name]
        ticket = object()
        async with self._deps.lock:
            if self._flags.closed or self._flags.control_lost:
                return
            in_progress = (
                self._switch_ticket is not None or self._flags.switching_provider
            )
            busy = False
            if not in_progress:
                busy = self._busy()
                if not busy:
                    self._switch_ticket = ticket
            epochs = (
                self._flags.provider_epoch,
                self._flags.voice_epoch,
                self._deps.consent.disclosure_epoch,
            )
            voice_connected = self._flags.voice_ok and self._deps.voice.is_connected()
        if in_progress:
            await ctx.send(
                "A provider switch is already in progress. Try again in a moment."
            )
            return
        if busy:
            await ctx.send(
                "Finish the current call and finish or cancel any background tasks before switching providers."
            )
            return
        try:
            try:
                preferences = resolve_preferences(spec, coord.preferences, mode)
            except ConfigurationError:
                asked = mode or coord.preferences.delegation_mode
                if asked.strip().lower() != "local":
                    text = f"Background tasks run in one of: {', '.join(DELEGATION_MODES)}."
                elif not spec.manual_turns:
                    text = NO_LOCAL_TASKS
                else:
                    text = "Local tasks unavailable. Check ALLOWED_USER_IDS and Pi configuration on the host."
                await ctx.send(text)
                return
            mode_before = coord.preferences.delegation_mode
            try:
                launch = await coord.preflight(preferences)
            except ConfigurationError:
                await ctx.send(
                    "Local tasks unavailable. Check Pi configuration on the host."
                )
                return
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
            new_version = self._target_disclosure_version(candidate, preferences)
            disclosure_changed = False
            old_status_msg: discord.Message | None = None
            rebuild_channel: discord.abc.MessageableChannel | None = None
            promoted = False
            try:
                async with self._deps.lock:
                    if self._flags.closed or self._flags.control_lost:
                        return
                    if self._busy():
                        cancel_reason = "a call started meanwhile"
                    elif (
                        not self._flags.voice_ok or not self._deps.voice.is_connected()
                    ):
                        cancel_reason = "the voice connection dropped"
                    elif epochs != (
                        self._flags.provider_epoch,
                        self._flags.voice_epoch,
                        self._deps.consent.disclosure_epoch,
                    ):
                        cancel_reason = "the session changed meanwhile"
                    else:
                        previous = coord.active_spec
                        vendor_changed = (
                            previous is None
                            or previous.vendor_label
                            != coord.provider_specs[provider_name].vendor_label
                        )
                        disclosure_changed = (
                            new_version != self._deps.consent.disclosure_version
                            or vendor_changed
                        )
                        self._flags.provider_epoch += 1
                        # From here a grant would be for the provider being replaced.
                        self._flags.switching_provider = True
                        if disclosure_changed:
                            self._revoke_sync()
                            self._deps.consent.advance_disclosure_epoch(new_version)
                            old_status_msg, rebuild_channel = (
                                self._deps.ui.detach_for_disclosure(new_version)
                            )
                        dispose = await coord.promote_candidate_provider(
                            provider_name, candidate, preferences, launch
                        )
                        promoted = True
                        await self._deps.reconcile_under_lock()
            finally:
                if promoted:
                    # Transfer ticket and disposal ownership before the first off-lock
                    # await. Cancelling /set must not interrupt a committed handoff.
                    handoff = asyncio.create_task(
                        self._finish_handoff(
                            candidate,
                            dispose,
                            disclosure_changed=disclosure_changed,
                            old_status_msg=old_status_msg,
                            rebuild_channel=rebuild_channel,
                        )
                    )
                    self._handoff = handoff
                    self._deps.tasks.track_control(handoff)
                else:
                    if self._flags.switching_provider:
                        # Consent and the card are already gone; there is no way back.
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
                if cancel_reason is not None and not self._flags.closed:
                    await ctx.send(
                        f"Provider switch cancelled: {cancel_reason}. "
                        f"Try `{Config.COMMAND_PREFIX}set {provider_name}` again."
                    )
                return
            result = await asyncio.shield(handoff)
            if result is None:
                return
            capture_ok, rebuild_ok = result
            if not rebuild_ok:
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
            notice = (
                f" Background tasks: {preferences.delegation_mode}."
                if mode or preferences.delegation_mode != mode_before
                else ""
            )
            agree = (
                Config.REACTION_TRIGGER_PTT if spec.manual_turns else "press **Join**"
            )
            if disclosure_changed:
                url = self._deps.ui.status_jump_url()
                again = f"add {Config.REACTION_GRANT_CONSENT}"
                if not spec.manual_turns:
                    again += " or press **Join**"
                where = f": {url}\n" if url else ". "
                await ctx.send(
                    f"Switched to '{provider_name.upper()}'. Privacy terms changed, so all "
                    f"earlier permissions were cleared. If you haven't yet, {again} on the new status message"
                    f"{where}What was said before goes to the new provider only after "
                    f"the people who said it add {Config.REACTION_GRANT_CONSENT} or "
                    f"{agree} there.{notice}"
                )
            else:
                await ctx.send(
                    f"AI provider switched to '{provider_name.upper()}'.{notice}"
                )
        finally:
            if self._switch_ticket is ticket and self._handoff is None:
                self._switch_ticket = None

    def _open_gate(self) -> None:
        """Accept reactions again. The ticket still blocks another `/set`."""
        if not self._flags.closed and not self._flags.control_lost:
            self._flags.switching_provider = False

    async def _finish_handoff(
        self,
        candidate: LiveProvider,
        dispose: LiveProvider | None,
        *,
        disclosure_changed: bool,
        old_status_msg: discord.Message | None,
        rebuild_channel: discord.abc.MessageableChannel | None,
    ) -> tuple[bool, bool] | None:
        capture_ok = rebuild_ok = True
        try:
            await self._deps.coordinator.dispose_manager(dispose)
            # Teardown may start during any await below: `start_cleanup()`
            # sets `flags.closed` synchronously, so every object is built only
            # right after a `flags.closed` checkpoint and cleanup tears it down.
            await self._live.teardown_live_mode()
            if self._flags.closed:
                return None
            capture_ok = await self._live.start_live_mode(candidate)
            if self._flags.closed:
                # Idempotent; cleanup may already have passed its teardown.
                await self._live.teardown_live_mode()
                return None
            if capture_ok and not disclosure_changed:
                self._deps.restore_detectors()
            async with self._deps.lock:
                if not capture_ok:
                    self._flags.reader_ok = False
                await self._deps.reconcile_under_lock()
            if disclosure_changed:
                # Everything is ready, so a click on the new card counts at once.
                rebuild_ok = await self._deps.ui.finish_disclosure_rebuild(
                    old_status_msg,
                    rebuild_channel,
                    self._open_gate,
                    lambda: not self._flags.closed,
                )
            if self._flags.closed:
                return None
            if not rebuild_ok:
                self._deps.on_ui_control_lost()
            logger.info(
                "Provider switched to %s in guild %s: disclosure_changed=%s "
                "capture_ok=%s card_ok=%s.",
                self._deps.bot_state.active_ai_provider_name,
                self._deps.guild.id,
                disclosure_changed,
                capture_ok,
                rebuild_ok,
            )
            # The reader may have stopped again while the card was being posted.
            return capture_ok and self._flags.reader_ok, rebuild_ok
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
            self._flags.switching_provider = False
            self._switch_ticket = None
            self._handoff = None
