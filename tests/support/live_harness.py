"""Shared fakes and harness for deterministic LiveWindowRuntime tests."""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from src.ai_services.interface import LiveProviderBase
from src.ai_services.events import (
    AttemptCancelSignal,
    ContinuityPlan,
    ProviderCapabilities,
    WindowCloseResult,
    WindowOwner,
    WindowStartedEvent,
)
from src.audio.contracts import (
    PlaybackStreamHandle,
    CaptureIdentity,
    OutputStateSnapshot,
    OwnerVadChanged,
    UtteranceEnd,
)
from src.audio.owner_pump import CoalescedAsyncQueue, OwnerChunk
from src.core.consent import ConsentRegistry
from src.bot.session.conversation_memory import ConversationMemory
from src.bot.session.live_policy import (
    LiveWindowPolicy,
    LiveWindowSettings,
    LiveWindowState,
)
from src.bot.session.live_window import (
    BusyNotice,
    LiveHealthNotice,
    LiveWindowRuntime,
    LiveWindowStatus,
)

GUILD = 42
CHANNEL = 4200
ALICE = 1
BOB = 2
CHUNK_BYTES = 1920  # 40 ms of 24 kHz mono s16.

SETTINGS = LiveWindowSettings(
    idle_timeout_s=30.0,
    max_window_s=900.0,
    delegation_max_wait_s=120.0,
    handoff_idle_s=8.0,
    preroll_max_ms=4000,
    expiry_margin_s=15.0,
    open_timeout_s=30.0,
    close_timeout_s=5.0,
    context_ttl_s=1800.0,
)

S = LiveWindowState


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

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

    def begin(self, stream_id, response_format, *, profile=None):  # pragma: no cover
        raise NotImplementedError

    def enqueue(self, handle, pcm) -> None:  # pragma: no cover
        pass

    def end_stream(self, handle) -> None:  # pragma: no cover
        pass

    def reset_owner_vad(self) -> None:
        pass

    def flush(self, handle=None) -> int | None:
        self.flushes += 1
        self.flushed.append(handle)
        return None

    def get_played_ms(self, stream_id) -> int | None:  # pragma: no cover
        return None

    def stream_overflowed(self, stream_id) -> bool:  # pragma: no cover
        return False

    def overlay_cue(self, cue_name: str) -> bool:
        return False

    def is_playing_cue(self) -> bool:
        return self.cue

    def prewarm_cue(
        self, cue_name: str = "start_recording"
    ) -> None:  # pragma: no cover
        pass

    async def play_cue(self, cue_name: str) -> None:  # pragma: no cover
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


class FakePump:
    """OwnerStreamPump stand-in backed by the real CoalescedAsyncQueue."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.chunks = CoalescedAsyncQueue[OwnerChunk | UtteranceEnd](loop, 4096)
        self.vad_events = CoalescedAsyncQueue[OwnerVadChanged](loop, 256)
        self.identity: CaptureIdentity | None = None
        self.activations: list[tuple[CaptureIdentity, int | None]] = []
        self.gates = 0
        self.finished = 0
        self.seq = 0
        self.reject_after_seq = False

    def activate(
        self, identity: CaptureIdentity, *, after_seq: int | None = None
    ) -> None:
        if after_seq is not None and self.reject_after_seq:
            raise ValueError("Invalid wake boundary")
        if self.identity is not None:
            self.gate_close_sync()
        self.identity = identity
        self.activations.append((identity, after_seq))

    def gate_close_sync(self) -> None:
        self.identity = None
        self.gates += 1
        self.chunks.clear()
        self.vad_events.clear()

    def finish_sync(self) -> None:
        self.finished += 1

    def end(self, *, speech: bool = True) -> bool:
        """What the real pump does shortly after `finish_sync()`."""
        if self.identity is None:
            return False
        identity, self.identity = self.identity, None
        return self.chunks.push(UtteranceEnd(identity, speech))

    def feed(self, pcm: bytes) -> bool:
        if self.identity is None:
            return False
        identity = dataclasses.replace(self.identity, seq=self.seq)
        self.seq += 1
        return self.chunks.push(OwnerChunk(identity, pcm))

    def vad(self, speaking: bool, at: float) -> bool:
        if self.identity is None:
            return False
        return self.vad_events.push(OwnerVadChanged(self.identity, speaking, at))


class FakeSession:
    def __init__(
        self,
        provider: FakeProvider,
        *,
        window_epoch: int,
        session_id: str,
        owner: WindowOwner,
        stored: bool,
    ) -> None:
        self.provider = provider
        self.window_epoch = window_epoch
        self.socket_epoch = 1
        self.session_id: str | None = session_id
        self.owner = owner
        self.stored = stored
        self.pushes: list[bytes] = []
        self.ended_after: int | None = None  # Pushes before the end was requested.
        self.gated = False
        self.gate_calls: list[bool] = []
        self.push_after_gate = 0
        self.close_calls: list[tuple[str, bool]] = []

    def push(self, pcm: bytes) -> bool:
        snap = self.provider.consent.snapshot
        grant = snap.get(self.owner.user_id, self.owner.consent_source)
        if grant is None or grant.token != self.owner.grant_token:
            self.provider.violations.append(f"push after revoke on {self.session_id}")
        if self.gated:
            self.push_after_gate += 1
            return False
        if self.ended_after is not None:
            self.provider.violations.append(f"push after end on {self.session_id}")
        self.pushes.append(pcm)
        return True

    def end_utterance(self) -> bool:
        grant = self.provider.consent.snapshot.get(
            self.owner.user_id, self.owner.consent_source
        )
        if grant is None or grant.token != self.owner.grant_token:
            self.provider.violations.append(f"end after revoke on {self.session_id}")
        if self.ended_after is not None:
            self.provider.violations.append(f"second end on {self.session_id}")
        if self.gated:
            return False
        self.ended_after = len(self.pushes)
        return True

    def gate_close_sync(self, *, quarantine: bool = False) -> None:
        self.gated = True
        self.gate_calls.append(quarantine)
        if quarantine:
            self.provider.tainted.add(self.session_id)

    async def inject_context(self, text: str) -> None:  # pragma: no cover
        pass

    async def submit_tool_output(
        self, call_id: str, output: str
    ) -> None:  # pragma: no cover
        pass

    async def close(self, reason, *, quarantine: bool = False) -> WindowCloseResult:
        self.close_calls.append((reason, quarantine))
        self.gated = True
        await asyncio.sleep(0)
        await self.provider.may_close.wait()
        if quarantine:
            self.provider.tainted.add(self.session_id)
        return WindowCloseResult(
            session_id=self.session_id,
            local_reason=reason,
            server_reason="close_requested",
            finalized=True,
            stored=self.stored,
            quarantined=quarantine,
            usage_seconds=5.0,
        )


class OpenCancelled(Exception):
    pass


@dataclass
class _PendingOpen:
    future: asyncio.Future[Any]
    kwargs: dict[str, Any]


def capabilities(
    *, manual_turns: bool = False, continuity: Literal["fork", "none"] = "fork"
) -> ProviderCapabilities:
    return ProviderCapabilities(
        modes=frozenset({"live_window"}),
        input_format=(24000, 1),
        output_format=(24000, 1),
        billing="per_session_second",
        turn_boundaries=False,
        interruption_signal="none",
        output_pacing="server_paced",
        continuity=continuity,
        continuity_locks_config=True,
        abort_semantics="close",
        manual_turns=manual_turns,
    )


LIVE_CAPS = capabilities()
MANUAL_CAPS = capabilities(manual_turns=True)


class FakeProvider(LiveProviderBase):
    capabilities = LIVE_CAPS

    def __init__(self, consent: ConsentRegistry) -> None:
        self.consent = consent
        self.calls: list[dict[str, Any]] = []
        self.pending: list[_PendingOpen] = []
        self.sessions: list[FakeSession] = []
        self.return_despite_cancel = False
        self.fp = "fp-v1"
        self.may_close = asyncio.Event()  # Cleared by tests of a slow close.
        self.may_close.set()
        self.violations: list[str] = []
        self.tainted: set[str | None] = set()
        self._ids = 0

    @property
    def processing_audio_format(self) -> tuple[int, int]:
        return (24000, 1)

    @property
    def response_audio_format(self) -> tuple[int, int]:
        return (24000, 1)

    def config_fingerprint(self) -> str:
        return self.fp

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
        plan: ContinuityPlan = kwargs["continuity"]
        session = FakeSession(
            self,
            window_epoch=kwargs["window_epoch"],
            session_id=f"sess_{self._ids}",
            owner=kwargs["owner"],
            stored=plan.store,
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


@dataclass
class Harness:
    rt: LiveWindowRuntime
    consent: ConsentRegistry
    memory: ConversationMemory
    clock: FakeClock
    output: FakeOutput
    provider: FakeProvider
    pump: FakePump
    statuses: list[LiveWindowStatus] = field(default_factory=list)
    busy: list[BusyNotice] = field(default_factory=list)
    health: list[LiveHealthNotice] = field(default_factory=list)

    async def settle(self) -> None:
        for _ in range(4):
            for _ in range(6):
                await asyncio.sleep(0)
            await self.rt.wait_idle()

    def emit(self, event) -> None:
        self.provider.sink()(event)

    async def open_active(
        self, user_id: int = ALICE, *, via: str = "wake"
    ) -> FakeSession:
        if via == "wake":
            grant = self.consent.snapshot.grants.get(user_id) or self.consent.grant(
                user_id
            )
            assert (
                self.rt.on_wake_word_detected(
                    user_id, grant.token, user_name=f"u{user_id}"
                )
                == "opened"
            )
        else:
            self.consent.issue_ptt_permit(user_id)
            assert self.rt.on_ptt_added(user_id, user_name=f"u{user_id}") == "opened"
        await self.settle()
        assert self.rt.state is S.OPENING
        self.provider.resolve_all()
        await self.settle()
        assert self.rt.state is S.ACTIVE
        session = self.provider.sessions[-1]
        self.emit(
            WindowStartedEvent(
                window_epoch=self.rt.window_epoch,
                socket_epoch=1,
                session_id=session.session_id or "",
                expires_at_mono=None,
                stored=session.stored,
                model="gpt-live",
            )
        )
        return session


async def make_harness(
    *,
    disclosure: str = "live.v1",
    store: bool = False,
    scope: str = "user",
    settings: LiveWindowSettings = SETTINGS,
    status_hook: Callable[[LiveWindowStatus], Awaitable[None]] | None = None,
    health_hook: Callable[[LiveHealthNotice], Awaitable[None]] | None = None,
    is_member_present: Callable[[int], bool] | None = None,
    manual: bool = False,
) -> Harness:
    loop = asyncio.get_running_loop()
    consent = ConsentRegistry(disclosure)
    memory = ConversationMemory(scope)  # type: ignore[arg-type]
    clock = FakeClock()
    output = FakeOutput()
    provider = FakeProvider(consent)
    provider.capabilities = MANUAL_CAPS if manual else LIVE_CAPS
    pump = FakePump(loop)
    h = Harness(
        rt=None,  # type: ignore[arg-type]
        consent=consent,
        memory=memory,
        clock=clock,
        output=output,
        provider=provider,
        pump=pump,
    )

    async def on_status(status: LiveWindowStatus) -> None:
        h.statuses.append(status)
        if status_hook is not None:
            await status_hook(status)

    async def on_busy(notice: BusyNotice) -> None:
        h.busy.append(notice)

    async def on_health(notice: LiveHealthNotice) -> None:
        h.health.append(notice)
        if health_hook is not None:
            await health_hook(notice)

    h.rt = LiveWindowRuntime(
        guild_id=GUILD,
        provider=provider,  # type: ignore[arg-type]
        output=output,  # type: ignore[arg-type]
        consent=consent,
        memory=memory,
        settings=settings,
        store_sessions=store,
        clock=clock,
        tick_interval_s=None,
        on_status_change=on_status,
        on_busy=on_busy,
        on_health=on_health,
        is_member_present=is_member_present,
    )
    h.rt.attach_capture(
        pump, guild_session_id=7, voice_epoch=1, reader_epoch=1, channel_id=CHANNEL
    )
    return h


def chunk(i: int) -> bytes:
    return bytes([i % 256]) * CHUNK_BYTES


def owner(
    user_id: int = ALICE, *, source: str = "wake_word", token: int = 11, epoch: int = 0
):
    return WindowOwner(
        guild_id=GUILD,
        user_id=user_id,
        user_name=f"u{user_id}",
        consent_source=source,  # type: ignore[arg-type]
        grant_token=token,
        disclosure_epoch=epoch,
        disclosure_version="live.v1",
    )


def identity_for(o: WindowOwner) -> CaptureIdentity:
    return CaptureIdentity(
        7, 1, 1, o.user_id, o.consent_source, o.grant_token, o.disclosure_epoch, 0.0, 0
    )


def closed_result(reason="user_hangup", **kw) -> WindowCloseResult:
    base = dict(
        session_id="s",
        local_reason=reason,
        server_reason="close_requested",
        finalized=True,
        stored=False,
        quarantined=False,
        usage_seconds=1.0,
    )
    base.update(kw)
    return WindowCloseResult(**base)


def active_policy(now: float = 0.0, o: WindowOwner | None = None) -> LiveWindowPolicy:
    p = LiveWindowPolicy(SETTINGS)
    p.request_open(o or owner(), now)
    assert p.on_open_succeeded(p.window_epoch, now) == (True, ())
    return p
