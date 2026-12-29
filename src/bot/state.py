"""Whether the session is connected. Who is speaking is the runtime's to say."""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from enum import Enum
from typing import Any

from src.ai_services.registry import default_provider
from src.core.consent import ConsentRegistry
from src.exceptions import StateTransitionError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)


class BotStateEnum(Enum):
    IDLE = "idle"
    STANDBY = "standby"
    CONNECTION_ERROR = "connection_error"


_VALID_TRANSITIONS = {
    BotStateEnum.IDLE: {
        BotStateEnum.STANDBY,  # Connect to voice channel
    },
    BotStateEnum.STANDBY: {
        BotStateEnum.IDLE,  # Disconnect
        BotStateEnum.CONNECTION_ERROR,  # Connection issues
    },
    BotStateEnum.CONNECTION_ERROR: {
        BotStateEnum.STANDBY,  # Recovery
        BotStateEnum.IDLE,  # Disconnect/give up
    },
}


class BotState:
    """GuildSession serializes mutations.

    Consent lives only in the shared `ConsentRegistry`.
    """

    def __init__(
        self, consent: ConsentRegistry | None = None, *, provider: str | None = None
    ) -> None:
        self._consent = consent if consent is not None else ConsentRegistry()
        self._state = BotStateEnum.IDLE
        self._active_ai_provider_name = provider or default_provider()
        self._listeners: list[Callable[[], Coroutine[Any, Any, None]]] = []
        self._listener_tasks: set[asyncio.Task] = set()

    @property
    def current_state(self) -> BotStateEnum:
        return self._state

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

    async def set_state(self, new_state: BotStateEnum) -> bool:
        if new_state == BotStateEnum.IDLE:
            self._consent.revoke_all_grants_sync()
        old = self._state
        if new_state is old:
            return False
        if new_state not in _VALID_TRANSITIONS[old]:
            raise StateTransitionError(
                f"Invalid state transition from {old.value} to {new_state.value}."
            )
        self._state = new_state
        await self._notify_listeners()
        return True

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
