"""The session's state as the status card and `/set` see it."""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from src.config.config import Config
from src.core.consent import ConsentRegistry
from src.exceptions import StateTransitionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class BotStateEnum(Enum):
    IDLE = "idle"
    STANDBY = "standby"
    LIVE_OPENING = "live_opening"
    LIVE_ACTIVE = "live_active"
    LIVE_CLOSING = "live_closing"
    CONNECTION_ERROR = "connection_error"


_VALID_TRANSITIONS = {
    BotStateEnum.IDLE: {
        BotStateEnum.STANDBY,  # Connect to voice channel
    },
    BotStateEnum.STANDBY: {
        BotStateEnum.LIVE_OPENING,  # PTT/wake word opening Live window
        BotStateEnum.IDLE,  # Disconnect
        BotStateEnum.CONNECTION_ERROR,  # Connection issues
    },
    BotStateEnum.LIVE_OPENING: {
        BotStateEnum.LIVE_ACTIVE,  # Live session started
        BotStateEnum.LIVE_CLOSING,  # Cancelled/aborted during open
        BotStateEnum.STANDBY,  # Open failed or aborted cleanly
        BotStateEnum.IDLE,  # Disconnect mid-open
        BotStateEnum.CONNECTION_ERROR,  # Voice/reader loss
    },
    BotStateEnum.LIVE_ACTIVE: {
        BotStateEnum.LIVE_CLOSING,  # Idle/hangup/revoke closing window
        BotStateEnum.STANDBY,  # Window closed cleanly
        BotStateEnum.IDLE,  # Disconnect mid-window
        BotStateEnum.CONNECTION_ERROR,  # Voice/reader loss
    },
    BotStateEnum.LIVE_CLOSING: {
        BotStateEnum.STANDBY,  # Window finalized
        BotStateEnum.LIVE_OPENING,  # Soft handoff directly into next owner
        BotStateEnum.IDLE,  # Disconnect during close
        BotStateEnum.CONNECTION_ERROR,  # Voice/reader loss
    },
    BotStateEnum.CONNECTION_ERROR: {
        BotStateEnum.STANDBY,  # Recovery
        BotStateEnum.IDLE,  # Disconnect/give up
    },
}


@dataclass(frozen=True)
class StateSnapshot:
    state: BotStateEnum
    authority_user_id: int | Literal["anyone"] = "anyone"
    authority_user_name: str = "anyone"


class BotState:
    """GuildSession serializes mutations.

    Consent lives only in the shared `ConsentRegistry`.
    """

    def __init__(self, consent: ConsentRegistry | None = None) -> None:
        self._consent = consent if consent is not None else ConsentRegistry()
        self._snapshot = StateSnapshot(BotStateEnum.IDLE)
        self._active_ai_provider_name = Config.AI_SERVICE_PROVIDER
        self._listeners: list[Callable[[], Coroutine[Any, Any, None]]] = []
        self._listener_tasks: set[asyncio.Task] = set()

    @property
    def snapshot(self) -> StateSnapshot:
        return self._snapshot

    @property
    def current_state(self) -> BotStateEnum:
        return self._snapshot.state

    @property
    def authority_user_id(self) -> int | Literal["anyone"]:
        return self._snapshot.authority_user_id

    def get_authority_user_name(self) -> str:
        return self._snapshot.authority_user_name

    def get_consented_user_ids(self) -> set[int]:
        return set(self._consent.snapshot.grants)

    def subscribe_to_state_changes(
        self, callback: Callable[[], Coroutine[Any, Any, None]]
    ) -> None:
        self._listeners.append(callback)

    def _listener_done(self, task: asyncio.Task) -> None:
        self._listener_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            log_unexpected(
                logger, "State listener failed", exc=error, level=logging.ERROR
            )

    async def _notify_listeners(self) -> None:
        for listener in self._listeners:
            task = asyncio.create_task(listener())
            self._listener_tasks.add(task)
            task.add_done_callback(self._listener_done)

    @property
    def active_ai_provider_name(self) -> str:
        return self._active_ai_provider_name

    async def set_active_ai_provider_name(self, provider_name: str) -> None:
        if self._active_ai_provider_name != provider_name:
            self._active_ai_provider_name = provider_name
            await self._notify_listeners()

    async def _publish(self, snapshot: StateSnapshot) -> bool:
        old = self.current_state
        if snapshot.state is not old and snapshot.state not in _VALID_TRANSITIONS[old]:
            raise StateTransitionError(
                f"Invalid state transition from {old.value} to {snapshot.state.value}."
            )
        if (
            old == snapshot.state
            and self._snapshot.authority_user_id == snapshot.authority_user_id
            and self._snapshot.authority_user_name == snapshot.authority_user_name
        ):
            return False
        self._snapshot = snapshot
        await self._notify_listeners()
        return True

    async def set_state(self, new_state: BotStateEnum) -> bool:
        if new_state == BotStateEnum.IDLE:
            self._consent.revoke_all_grants_sync()
        return await self._publish(StateSnapshot(new_state))

    async def set_live_state(
        self,
        new_state: BotStateEnum,
        *,
        user_id: int | Literal["anyone"] = "anyone",
        user_name: str = "anyone",
    ) -> bool:
        """Transition into or between Live conversation window states."""
        if new_state not in (
            BotStateEnum.LIVE_OPENING,
            BotStateEnum.LIVE_ACTIVE,
            BotStateEnum.LIVE_CLOSING,
            BotStateEnum.STANDBY,
        ):
            raise StateTransitionError(
                f"set_live_state cannot transition to {new_state.value}"
            )
        if new_state == BotStateEnum.STANDBY:
            return await self._publish(StateSnapshot(BotStateEnum.STANDBY))
        return await self._publish(StateSnapshot(new_state, user_id, user_name))

    async def reset_to_idle(self) -> None:
        await self.set_state(BotStateEnum.IDLE)

    async def enter_connection_error_state(self) -> bool:
        if self.current_state == BotStateEnum.IDLE:
            return False
        return await self.set_state(BotStateEnum.CONNECTION_ERROR)

    async def recover_to_standby(self) -> bool:
        if self.current_state != BotStateEnum.CONNECTION_ERROR:
            return False
        return await self.set_state(BotStateEnum.STANDBY)
