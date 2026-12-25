"""Fail closed: mute and invalidate a whole session without awaiting anything."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from src.utils.logger import get_logger
from src.utils.safe_log import attempt_all, log_unexpected

if TYPE_CHECKING:
    from src.bot.session.context import SessionDeps, SessionFlags
    from src.bot.session.live_controller import LiveModeController

logger = get_logger(__name__)


class SessionFence:
    """Every step runs even if another one raises."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        live: LiveModeController,
        *,
        revoke_all_sync: Callable[[], object],
        request_end: Callable[[str], None],
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._live = live
        self._revoke_all_sync = revoke_all_sync
        self._request_end = request_end
        deps.consent.on_listener_error = self._on_revocation_failed

    def run(self, *steps: Callable[[], object]) -> bool:
        return attempt_all(
            logger, "A fence failed in guild %s", self._deps.guild.id, steps=steps
        )

    def require(self, *steps: Callable[[], object]) -> None:
        """Run every step. End the session if one failed: audio may still flow."""
        if not self.run(*steps):
            self._fail()

    def close_sync(self) -> None:
        """Synchronously mute and invalidate everything before the session ends."""
        if self._flags.closed or self._flags.control_lost:
            return
        self._close_sync()

    def _close_sync(self) -> None:
        self._flags.control_lost = True  # First: refuses new grants, stops recursion.
        deps, runtime = self._deps, self._live.runtime
        ai = deps.coordinator
        self.run(
            lambda: self._live.revoke_tasks_sync(cause="control_lost"),
            deps.consent.revoke_all_sync,
            runtime.on_disconnect if runtime is not None else lambda: None,
            self._revoke_all_sync,
            lambda: deps.tasks.track_control(
                ai.cancel_for_manager(ai.active_ai_service_manager)
            ),
            deps.voice.stop_playback,
        )

    def _on_revocation_failed(self, errors: Sequence[Exception]) -> None:
        """A consent listener raised."""
        for exc in errors:
            log_unexpected(
                logger,
                "Revocation failed in guild %s",
                self._deps.guild.id,
                exc=exc,
                level=logging.ERROR,
            )
        self._fail()

    def _fail(self) -> None:
        if not self._flags.control_lost:  # Also when the session is already ending.
            self._close_sync()
            self._request_end("consent withdrawal did not complete")
