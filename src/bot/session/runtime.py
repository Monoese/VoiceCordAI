"""What the session needs from a call, whether one person asks or everybody shares it."""

from __future__ import annotations

from typing import Protocol

from src.ai_services.events import CloseReason
from src.ai_services.interface import LiveProvider
from src.bot.session.live_policy import LiveWindowState


class CallRuntime(Protocol):
    """`LiveWindowRuntime` for models that answer questions, else `LiveCall`."""

    @property
    def provider(self) -> LiveProvider: ...

    @property
    def state(self) -> LiveWindowState: ...

    @property
    def has_capture(self) -> bool: ...

    def forget(self) -> tuple[bool, bool]:
        """`/clear`. Whether there was a conversation, and whether a call knew it."""
        ...

    def hangup(self, reason: CloseReason = "user_hangup") -> bool:
        """End it for everybody. False if there was nothing to end."""
        ...

    def stop_user(self, user_id: int, reason: CloseReason) -> bool:
        """End one person's part only. False if they had none."""
        ...

    def on_voice_lost(self) -> None: ...

    def on_channel_moved(self) -> None: ...

    def on_disconnect(self) -> None: ...

    async def wait_idle(self) -> None: ...

    async def shutdown(self) -> None: ...
