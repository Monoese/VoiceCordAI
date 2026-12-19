"""
Bot state management module for tracking and controlling the Discord bot's state.

This module provides:
- A state enumeration (BotStateEnum) defining the possible states of the bot
- A state manager (BotState) that handles state transitions and permissions
- Methods for initializing, updating, and resetting the bot's state
- User authority tracking to control who can interact with the bot

The state system ensures the bot operates in a predictable manner and
prevents conflicting operations from occurring simultaneously.
"""

import asyncio
import logging
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal

import discord

from src.config.config import Config
from src.core.consent import ConsentRegistry
from src.core.recording import BotStateEnum, RecordingMethod, RecordingSnapshot
from src.exceptions import StateTransitionError, ValidationError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

__all__ = [
    "BotState",
    "BotStateEnum",
    "ProviderChangedEvent",
    "RecordingMethod",
    "RecordingSnapshot",
    "StateChangedEvent",
    "StateEvent",
]

logger = get_logger(__name__)


@dataclass
class StateChangedEvent:
    """Event fired when the bot's state changes."""

    old_state: "BotStateEnum"
    new_state: "BotStateEnum"


@dataclass
class ProviderChangedEvent:
    """Event fired when the AI provider changes."""

    new_provider_name: str


StateEvent = StateChangedEvent | ProviderChangedEvent


class BotState:
    """GuildSession serializes mutations. Audio threads read one immutable snapshot.

    Consent lives only in the shared `ConsentRegistry`; the consent methods here
    are a read/write view over its wake-word grants, not a second ledger.
    """

    def __init__(self, consent: ConsentRegistry | None = None) -> None:
        self._consent = consent if consent is not None else ConsentRegistry()
        self._snapshot = RecordingSnapshot(BotStateEnum.IDLE, 0)
        self._active_ai_provider_name = Config.AI_SERVICE_PROVIDER
        self._listeners: list[Callable[[StateEvent], Coroutine[Any, Any, None]]] = []
        self._listener_tasks: set[asyncio.Task] = set()

    @property
    def snapshot(self) -> RecordingSnapshot:
        return self._snapshot

    @property
    def current_state(self) -> BotStateEnum:
        return self._snapshot.state

    @property
    def current_session_id(self) -> int:
        return self._snapshot.session_id

    @property
    def authority_user_id(self) -> int | Literal["anyone"]:
        return self._snapshot.authority_user_id

    def get_authority_user_name(self) -> str:
        return self._snapshot.authority_user_name

    @property
    def recording_method(self) -> RecordingMethod | None:
        return self._snapshot.recording_method

    def get_consented_user_ids(self) -> set[int]:
        return set(self._consent.snapshot.grants)

    async def grant_consent(self, user_id: int) -> int:
        """Grant (idempotently) and return the registry token for `user_id`."""
        return self._consent.grant(user_id).token

    async def revoke_consent(self, user_id: int) -> int | None:
        return self.revoke_consent_sync(user_id)

    def revoke_consent_sync(self, user_id: int) -> int | None:
        """Invalidate a grant in the gateway callback before any lock wait."""
        grant = self._consent.revoke_sync(user_id)
        return grant.token if grant is not None else None

    def revoke_all_consent_sync(self) -> None:
        self._consent.revoke_all_grants_sync()

    def get_consent_token(self, user_id: int) -> int | None:
        grant = self._consent.snapshot.grants.get(user_id)
        return grant.token if grant is not None else None

    def is_consent_token_valid(self, user_id: int, token: int | None) -> bool:
        return token is not None and self.get_consent_token(user_id) == token

    def subscribe_to_state_changes(
        self, callback: Callable[[StateEvent], Coroutine[Any, Any, None]]
    ) -> None:
        self._listeners.append(callback)

    def _listener_done(self, task: asyncio.Task) -> None:
        self._listener_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            log_unexpected(
                logger, "State listener failed", exc=error, level=logging.ERROR
            )

    async def _notify_listeners(self, event: StateEvent) -> None:
        for listener in self._listeners:
            task = asyncio.create_task(listener(event))
            self._listener_tasks.add(task)
            task.add_done_callback(self._listener_done)

    @property
    def active_ai_provider_name(self) -> str:
        return self._active_ai_provider_name

    async def set_active_ai_provider_name(self, provider_name: str) -> None:
        if self._active_ai_provider_name != provider_name:
            self._active_ai_provider_name = provider_name
            await self._notify_listeners(ProviderChangedEvent(provider_name))

    async def _publish(self, snapshot: RecordingSnapshot) -> bool:
        from .state_validator import StateTransitionValidator

        old = self.current_state
        StateTransitionValidator.validate(old, snapshot.state)
        if (
            old == snapshot.state
            and self._snapshot.authority_user_id == snapshot.authority_user_id
            and self._snapshot.authority_user_name == snapshot.authority_user_name
        ):
            return False
        self._snapshot = snapshot
        await self._notify_listeners(StateChangedEvent(old, snapshot.state))
        return True

    async def set_state(self, new_state: BotStateEnum) -> bool:
        if new_state == BotStateEnum.RECORDING:
            raise StateTransitionError("Use start_recording to bind the speaker")
        if new_state == BotStateEnum.IDLE:
            self._consent.revoke_all_grants_sync()
        return await self._publish(
            RecordingSnapshot(new_state, self.current_session_id)
        )

    async def start_recording(
        self,
        user: discord.User | None = None,
        method: RecordingMethod | None = None,
        *,
        user_id: int | None = None,
        user_name: str | None = None,
    ) -> None:
        if self.current_state != BotStateEnum.STANDBY:
            return
        user_id = getattr(user, "id", user_id)
        if not isinstance(user_id, int) or not isinstance(method, RecordingMethod):
            raise ValidationError("Recording requires a user ID and recording method")
        name = getattr(user, "name", None) or user_name or str(user_id)
        await self._publish(
            RecordingSnapshot(
                BotStateEnum.RECORDING,
                self.current_session_id + 1,
                user_id,
                name,
                method,
            )
        )

    async def set_live_state(
        self,
        new_state: BotStateEnum,
        *,
        user_id: int | Literal["anyone"] = "anyone",
        user_name: str = "anyone",
        method: RecordingMethod | None = None,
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
        next_sid = (
            self.current_session_id + 1
            if new_state == BotStateEnum.LIVE_OPENING
            else self.current_session_id
        )
        if new_state == BotStateEnum.STANDBY:
            return await self._publish(
                RecordingSnapshot(BotStateEnum.STANDBY, next_sid)
            )
        return await self._publish(
            RecordingSnapshot(
                new_state,
                next_sid,
                user_id,
                user_name,
                method,
            )
        )

    async def stop_recording(self) -> None:
        if self.current_state == BotStateEnum.RECORDING:
            await self.set_state(BotStateEnum.STANDBY)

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
