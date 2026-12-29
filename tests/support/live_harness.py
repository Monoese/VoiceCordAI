"""Shared call test doubles with controllable opening and closing."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

from src.ai_services.events import (
    AttemptCancelSignal,
    SharedCall,
    WindowCloseResult,
)
from src.ai_services.interface import LiveProvider
from src.ai_services.providers.openai_live.config import (
    OPENAI_LIVE_CAPABILITIES as LIVE_CAPS,
)
from src.audio.contracts import (
    OutputStateSnapshot,
    OwnerVadChanged,
    PlaybackStreamHandle,
)
from src.core.consent import ConsentRegistry


class FakeClock:
    """Starts at the real time, which packets and a vendor's expiry are compared with.

    `time.monotonic()` is small on a computer that has just started, as in CI.
    """

    def __init__(self, start: float | None = None) -> None:
        # Whole seconds, so that adding to it stays exact.
        self.now = float(int(time.monotonic())) if start is None else start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class FakeOutput:
    def __init__(self) -> None:
        self.state = "idle"
        self.cue = False
        self.audible: bool | None = None
        self.flushes = 0
        self.active_handle: PlaybackStreamHandle | None = None
        self.flushed: list[PlaybackStreamHandle | None] = []
        self.vad: list[OwnerVadChanged] = []

    def begin(self, stream_id, response_format):  # pragma: no cover
        raise NotImplementedError

    def enqueue(self, handle, pcm) -> None:  # pragma: no cover
        pass

    def end_stream(self, handle) -> None:  # pragma: no cover
        pass

    def reset_owner_vad(self) -> None:
        pass

    def flush(self, handle=None) -> None:
        self.flushes += 1
        self.flushed.append(handle)

    def silence(self) -> None:
        self.cue = False
        self.flush()

    def overlay_cue(self, cue_name: str) -> bool:
        return False

    def is_playing_cue(self) -> bool:
        return self.cue

    def prewarm_cue(self, cue_name: str) -> None:  # pragma: no cover
        pass

    def on_owner_vad(self, event: OwnerVadChanged) -> None:
        self.vad.append(event)

    def snapshot(self) -> OutputStateSnapshot:
        return OutputStateSnapshot(
            self.state, self.active_handle, 0.0, None, 0, self.audible
        )  # type: ignore[arg-type]

    def start(self) -> None:  # pragma: no cover
        pass

    async def stop(self) -> None:  # pragma: no cover
        pass


class FakeSession:
    def __init__(
        self,
        provider: FakeProvider,
        *,
        window_epoch: int,
        session_id: str,
        owner: SharedCall,
    ) -> None:
        self.provider = provider
        self.window_epoch = window_epoch
        self.socket_epoch = 1
        self.session_id: str | None = session_id
        self.owner = owner
        self.pushes: list = []
        self.tool_outputs: list[tuple] = []
        self.gated = False
        self.gate_calls: list[bool] = []
        self.push_after_gate = 0
        self.close_calls: list[tuple[str, bool]] = []

    def push(self, pcm) -> bool:
        tokens = {p.token for p in self.provider.consent.snapshot.calls.values()}
        if any(token not in tokens for token, _ in pcm.voices):
            self.provider.violations.append(f"push after revoke on {self.session_id}")
        if self.gated:
            self.push_after_gate += 1
            return False
        self.pushes.append(pcm)
        return True

    def drop_voice_sync(self, token):
        self.pushes = [chunk.without(token) for chunk in self.pushes]

    def end(self, reason, *, quarantine=False):
        self.gate_close_sync(quarantine=quarantine)
        return asyncio.create_task(self.close(reason, quarantine=quarantine))

    async def submit_tool_outputs(self, batch_id, outputs, *, can_publish) -> bool:
        if can_publish():
            self.tool_outputs.append((batch_id, outputs))
            return True
        return False

    def finish_delegation(self, delegation_id: str) -> None:
        pass

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        self.gated = True
        self.gate_calls.append(quarantine)

    async def close(self, reason, *, quarantine: bool = False) -> WindowCloseResult:
        self.close_calls.append((reason, quarantine))
        self.gated = True
        await asyncio.sleep(0)
        await self.provider.may_close.wait()
        return WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason="close_requested",
            finalized=True,
            quarantined=quarantine,
            usage_seconds=5.0,
        )


class OpenCancelled(Exception):
    pass


@dataclass
class _PendingOpen:
    future: asyncio.Future[Any]
    kwargs: dict[str, Any]


class FakeProvider(LiveProvider):
    capabilities = LIVE_CAPS

    def __init__(self, consent: ConsentRegistry) -> None:
        self.consent = consent
        self.calls: list[dict[str, Any]] = []
        self.pending: list[_PendingOpen] = []
        self.sessions: list[FakeSession] = []
        self.return_despite_cancel = False
        self.may_close = asyncio.Event()  # Cleared by tests of a slow close.
        self.may_close.set()
        self.violations: list[str] = []
        self._ids = 0

    @property
    def processing_audio_format(self) -> tuple[int, int]:
        return self.capabilities.input_format

    @property
    def response_audio_format(self) -> tuple[int, int]:
        return self.capabilities.output_format

    def validate_ready(self) -> None:
        pass

    async def open_window(self, **kwargs: Any) -> FakeSession:
        self.calls.append(kwargs)
        signal: AttemptCancelSignal = kwargs["cancel_signal"]
        future = asyncio.get_running_loop().create_future()
        self.pending.append(_PendingOpen(future, kwargs))
        waiter = asyncio.ensure_future(signal.wait())
        try:
            await asyncio.wait({future, waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
            if self.pending and future in [p.future for p in self.pending]:
                self.pending = [p for p in self.pending if p.future is not future]
        if signal.cancelled and not self.return_despite_cancel:
            raise OpenCancelled(signal.reason)
        if future.done() and future.exception() is not None:
            raise future.exception()  # type: ignore[misc]
        self._ids += 1
        session = FakeSession(
            self,
            window_epoch=kwargs["window_epoch"],
            session_id=f"sess_{self._ids}",
            owner=kwargs["owner"],
        )
        self.sessions.append(session)
        return session

    def resolve_all(self) -> int:
        count = 0
        for pending in list(self.pending):
            if not pending.future.done():
                pending.future.set_result(None)
                count += 1
        return count

    def fail_all(self, exc: Exception | None = None) -> None:
        for pending in list(self.pending):
            if not pending.future.done():
                pending.future.set_exception(exc or RuntimeError("socket refused"))

    def sink(self, index: int = -1):
        return self.calls[index]["events"]

    def suppress_callbacks(self) -> None:  # pragma: no cover
        pass

    async def aclose(self) -> None:  # pragma: no cover
        pass


def closed_result(reason="user_hangup", **kw) -> WindowCloseResult:
    base = dict(
        session_id="s",
        local_reason=reason,
        server_reason="close_requested",
        finalized=True,
        quarantined=False,
        usage_seconds=1.0,
    )
    base.update(kw)
    return WindowCloseResult(**base)
