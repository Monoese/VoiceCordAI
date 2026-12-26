"""Runtime for one guild's on-demand Live window.

`LiveWindowRuntime` owns one `LiveWindowPolicy` and executes its decisions
against `LiveProvider`, `OutputPort`, an `OwnerStreamPump`-like capture,
`ConsentRegistry` and `ConversationMemory`. It exposes synchronous hooks for
`GuildSession`: wake word, PTT add/remove, hangup, voice lost, channel move,
disconnect, disclosure change and shutdown. It also exposes a
`LiveWindowStatus` snapshot for the UI.

Privacy invariants the runtime maintains:

* No owner PCM reaches ``session.push`` before ``open_window`` resolves, the
  policy is ``ACTIVE``, and the owner's exact grant is still live in the
  registry snapshot. Capture starts on admission, even when the previous
  connection is still closing. Its audio is discarded if the attempt is aborted.
* Revoking the owner's grant (or advancing the disclosure epoch) fences
  synchronously inside the registry's revoke callback, with zero awaits. That
  fence cancels the opening attempt, or closes the session's ingress gate, gates
  the pump and flushes output. No chunk is pushed afterwards. What was said until
  then stays in the conversation.
* Control events from any other window epoch are discarded.

Lock order: ``ConsentRegistry.publication_lock`` comes before the runtime's
policy lock. The runtime never calls into the pump or registry while holding
the policy lock.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    ContinuityPlan,
    ControlEvent,
    DelegationFinishedEvent,
    DelegationStartedEvent,
    ToolBatchRequestedEvent,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowHealthEvent,
    WindowOwner,
)
from src.ai_services.interface import (
    LiveProvider,
    LiveWindowSession,
    ManualTurnSession,
    TaskWindowSession,
)
from src.audio.contracts import (
    CaptureIdentity,
    OutputPort,
    OwnerVadChanged,
    PlaybackStreamHandle,
    UtteranceEnd,
)
from src.bot.session.conversation_memory import Conversation, ConversationMemory
from src.bot.session.live_policy import (
    Actions,
    Admission,
    CloseWindowAction,
    DelegationExpiredAction,
    LiveWindowPolicy,
    LiveWindowSettings,
    LiveWindowState,
    OpenWindowAction,
    OwnerSpeech,
    BusyNotice,
)
from src.bot.session.open_errors import classify_open_error
from src.config.config import Config
from src.core.consent import (
    ConsentGrant,
    ConsentRegistry,
    ConsentSnapshot,
    is_stored_disclosure,
)
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected, safe_code

if TYPE_CHECKING:
    from src.audio.owner_pump import OwnerChunk

logger = get_logger(__name__)

type ConsentSource = Literal["wake_word", "ptt"]


@dataclass(frozen=True, slots=True)
class LiveWindowStatus:
    """Read-only UI snapshot of the guild's Live window."""

    state: LiveWindowState
    owner_user_id: int | None
    owner_user_name: str | None
    consent_source: ConsentSource | None
    session_id: str | None
    usage_seconds: float | None
    pending_delegations: int
    stored: bool
    disclosure_version: str
    stale_ptt_hint: bool
    window_epoch: int = 0
    close_reason: CloseReason | None = None
    last_close_reason: CloseReason | None = None
    last_close_opened: bool = False
    # Set only when `stale_ptt_hint` is True: whose 🎙️ is lit but inert.
    stale_ptt_user_id: int | None = None
    answering: bool = False  # A push-to-talk request was sent off.


@dataclass(frozen=True, slots=True)
class LiveHealthNotice:
    window_epoch: int
    kind: str
    detail: str = ""
    user_id: int | None = None


class _ChunkSource(Protocol):
    async def get(self) -> Any: ...


class OwnerPumpPort(Protocol):
    """Subset of `OwnerStreamPump` the runtime drives."""

    @property
    def chunks(self) -> _ChunkSource: ...

    @property
    def vad_events(self) -> _ChunkSource: ...

    def activate(
        self, identity: CaptureIdentity, *, after_seq: int | None = None
    ) -> None: ...

    def gate_close_sync(self) -> None: ...

    def finish_sync(self) -> None: ...


type StatusCallback = Callable[[LiveWindowStatus], Awaitable[None]]
type BusyCallback = Callable[[BusyNotice], Coroutine[Any, Any, None]]
type HealthCallback = Callable[[LiveHealthNotice], Coroutine[Any, Any, None]]


@dataclass(slots=True)
class _CaptureBinding:
    pump: OwnerPumpPort
    guild_session_id: int
    voice_epoch: int
    reader_epoch: int
    channel_id: int | None
    tasks: list[asyncio.Task[None]] = field(default_factory=list)


@dataclass(slots=True, eq=False, weakref_slot=True)
class TaskAdmission:
    """One owner's revocable task generation, including the opening buffer."""

    owner: WindowOwner
    revoked: bool = False
    early: list[ControlEvent] = field(default_factory=list)


@dataclass(frozen=True, slots=True, eq=False)
class TaskWindow:
    admission: TaskAdmission
    session: TaskWindowSession
    channel_id: int
    window_epoch: int
    socket_epoch: int
    current: Callable[[], bool]
    apply: Callable[[ControlEvent], None]
    one_question: bool = False  # A manual press: no user input follows.
    speech: Callable[[], OwnerSpeech] = lambda: OwnerSpeech(0, False)
    knows_others: bool = False  # The model was told what other people said.

    @property
    def owner(self) -> WindowOwner:
        return self.admission.owner


_TASK_EVENTS = (
    TranscriptDeltaEvent,
    DelegationStartedEvent,
    DelegationFinishedEvent,
    ToolBatchRequestedEvent,
)


@dataclass(frozen=True, slots=True)
class _Tail:
    """A reply still playing after the server closed its call."""

    owner: WindowOwner
    handle: PlaybackStreamHandle


@dataclass(slots=True)
class _Recording:
    """The one speaker, whether or not their connection is ready."""

    owner: WindowOwner
    capture: _CaptureBinding
    admission: TaskAdmission
    preroll: deque[bytes] = field(default_factory=deque)
    released: bool = False
    end: UtteranceEnd | None = None


@dataclass(slots=True)
class _WindowContext:
    epoch: int
    recording: _Recording
    conversation: Conversation
    plan: ContinuityPlan
    signal: AttemptCancelSignal
    session: LiveWindowSession | None = None
    fenced: bool = False
    closing: bool = False
    active_at: float | None = None
    gated_at: float | None = None
    close_task: asyncio.Task[None] | None = None
    pushed_chunks: int = 0
    pushed_bytes: int = 0
    health_errors: int = 0
    gate_level: bool | None = None  # None: not gated; else quarantine flag applied.
    session_gate_level: bool | None = None
    tasks: TaskWindow | None = None
    early_size: int = 0

    @property
    def owner(self) -> WindowOwner:
        return self.recording.owner


def _covers(applied: bool | None, quarantine: bool) -> bool:
    """True if a gate already applied at `applied` subsumes a `quarantine` request."""
    return applied is not None and (applied or not quarantine)


def _loggable_reason(reason: str | None) -> str:
    """The provider's close reason, unless it is not shaped like an identifier."""
    if reason is None:
        return "none"
    return safe_code(reason, "other")


class LiveWindowRuntime:
    """Per-guild coordinator executing `LiveWindowPolicy` decisions.

    Construct on the event loop thread. All hooks are synchronous and safe to
    call under `GuildSession`'s action lock. Network work runs in tracked
    tasks, awaitable with `wait_idle()`.
    """

    def __init__(
        self,
        *,
        guild_id: int,
        provider: LiveProvider,
        output: OutputPort,
        consent: ConsentRegistry,
        memory: ConversationMemory,
        settings: LiveWindowSettings | None = None,
        store_sessions: bool | None = None,
        clock: Callable[[], float] = time.monotonic,
        loop: asyncio.AbstractEventLoop | None = None,
        tick_interval_s: float | None = 0.5,
        on_status_change: StatusCallback | None = None,
        on_busy: BusyCallback | None = None,
        on_health: HealthCallback | None = None,
        on_task_start: Callable[[TaskAdmission], None] | None = None,
        on_task_event: Callable[[TaskWindow, ControlEvent], None] | None = None,
        on_task_end: Callable[[TaskWindow, CloseReason, bool], None] | None = None,
        is_member_present: Callable[[int], bool] | None = None,
        on_capture_lost: Callable[[int], None] | None = None,
    ) -> None:
        self.guild_id = guild_id
        self._provider = provider
        self._output = output
        self._consent = consent
        self._memory = memory
        self.settings = settings or LiveWindowSettings.from_config()
        self._store_sessions = (
            Config.LIVE_STORE_SESSIONS if store_sessions is None else store_sessions
        )
        self._clock = clock
        self._loop = loop or asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._tick_interval_s = tick_interval_s
        self._on_status_change = on_status_change
        self._on_busy = on_busy
        self._on_health = on_health
        self._on_task_start = on_task_start
        self._on_task_event = on_task_event
        self._on_task_end = on_task_end
        self._is_member_present = is_member_present
        self._on_capture_lost = on_capture_lost  # Gets the reader's epoch.

        self._lock = threading.RLock()
        self._policy = LiveWindowPolicy(self.settings)
        self._ctx: _WindowContext | None = None
        self._capture: _CaptureBinding | None = None
        self._recording: _Recording | None = None
        self._tail: _Tail | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._open_tasks: set[asyncio.Task[Any]] = set()
        self._ticker: asyncio.Task[None] | None = None
        self._closed = False
        self._last_status: LiveWindowStatus | None = None
        self._status_pending: LiveWindowStatus | None = None
        self._status_task: asyncio.Task[None] | None = None
        self.last_result: WindowCloseResult | None = None
        consent.subscribe(self._on_consent_revoked_sync)

    # ================================================================ queries
    @property
    def policy(self) -> LiveWindowPolicy:
        """The policy, for inspection only. Mutate it through runtime hooks."""
        return self._policy

    @property
    def state(self) -> LiveWindowState:
        return self._policy.state

    @property
    def window_epoch(self) -> int:
        return self._policy.window_epoch

    @property
    def session(self) -> LiveWindowSession | None:
        ctx = self._ctx
        return None if ctx is None else ctx.session

    @property
    def provider(self) -> LiveProvider:
        return self._provider

    @property
    def has_capture(self) -> bool:
        return self._capture is not None

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def status(self) -> LiveWindowStatus:
        snap = self._consent.snapshot
        with self._lock:
            p = self._policy
            owner = p.owner
            ctx = self._ctx
            stored = p.stored if p.session_id else bool(ctx and ctx.plan.store)
            stale = p.stale_ptt_user_id
            stale_hint = stale is not None and stale in snap.permits
            return LiveWindowStatus(
                state=p.state,
                owner_user_id=owner.user_id if owner else None,
                owner_user_name=owner.user_name if owner else None,
                consent_source=owner.consent_source if owner else None,
                session_id=p.session_id,
                usage_seconds=p.usage_seconds,
                pending_delegations=len(p.pending_delegations),
                stored=stored,
                disclosure_version=snap.disclosure_version,
                stale_ptt_hint=stale_hint,
                window_epoch=p.window_epoch,
                close_reason=p.close_reason,
                last_close_reason=p.last_close_reason,
                last_close_opened=p.last_close_opened,
                stale_ptt_user_id=stale if stale_hint else None,
                answering=owner is not None and p.answers(owner.user_id),
            )

    # ================================================================ capture
    def attach_capture(
        self,
        pump: OwnerPumpPort,
        *,
        guild_session_id: int,
        voice_epoch: int,
        reader_epoch: int,
        channel_id: int | None = None,
    ) -> None:
        """Bind the current reader's owner pump and start its consumers.

        `GuildSession` keeps ownership of the pump's lifecycle. The runtime
        only activates, gates and consumes it.
        """
        self.detach_capture()
        if self._closed:
            return
        binding = _CaptureBinding(
            pump, guild_session_id, voice_epoch, reader_epoch, channel_id
        )
        binding.tasks = [
            self._loop.create_task(
                self._consume_chunks(binding), name=f"live-chunks-{self.guild_id}"
            ),
            self._loop.create_task(
                self._consume_vad(binding), name=f"live-vad-{self.guild_id}"
            ),
        ]
        self._capture = binding
        if self._memory.current:  # From the last model. It expires here as well.
            self._ensure_ticker()

    def detach_capture(self) -> None:
        """Unbind the pump. Closes a window that was using it (``voice_lost``)."""
        binding, self._capture = self._capture, None
        if binding is None:
            return
        self._close_now("voice_lost")
        for task in binding.tasks:
            task.cancel()

    async def _consume_chunks(self, binding: _CaptureBinding) -> None:
        while True:
            try:
                chunk = await binding.pump.chunks.get()
            except asyncio.QueueShutDown:
                if self._capture is binding and self._on_capture_lost is not None:
                    self._on_capture_lost(binding.reader_epoch)
                return
            self._on_owner_chunk(binding, chunk)

    async def _consume_vad(self, binding: _CaptureBinding) -> None:
        while True:
            try:
                event = await binding.pump.vad_events.get()
            except asyncio.QueueShutDown:
                return
            self._on_owner_vad(binding, event)

    def _recording_for(
        self, binding: _CaptureBinding, identity: CaptureIdentity
    ) -> _Recording | None:
        recording = self._recording
        if recording is None or recording.capture is not binding:
            return None
        owner = recording.owner
        if (
            identity.user_id == owner.user_id
            and identity.grant_token == owner.grant_token
            and identity.disclosure_epoch == owner.disclosure_epoch
            and identity.consent_source == owner.consent_source
            and identity.voice_epoch == binding.voice_epoch
            and identity.reader_epoch == binding.reader_epoch
        ):
            return recording
        return None

    def _on_owner_chunk(
        self, binding: _CaptureBinding, chunk: OwnerChunk | UtteranceEnd
    ) -> None:
        with self._consent.publication_lock:
            rec = self._recording_for(binding, chunk.identity)
            if rec is None:
                return
            ctx = self._ctx
            if ctx is not None and ctx.recording is not rec:
                ctx = None  # The last connection is still closing.
            if isinstance(chunk, UtteranceEnd):
                rec.end = chunk
                sent = ctx.pushed_chunks if ctx else 0
                if not chunk.complete or chunk.identity.seq != sent + len(rec.preroll):
                    self._end_question(rec, "incomplete")
                elif not chunk.speech:
                    self._end_question(rec, "no_speech")
                elif ctx is not None and ctx.session is not None:
                    self._request_answer(ctx)
            elif ctx is not None and ctx.session is not None:
                self._push(ctx, chunk.pcm)
            else:
                # Every owner chunk is 40 ms. Never keep the end of a question
                # by evicting its beginning, even when waiting after a wake word.
                if len(rec.preroll) >= max(1, self.settings.preroll_max_ms // 40):
                    self._end_question(rec, "incomplete")
                    return
                rec.preroll.append(chunk.pcm)

    def _end_question(self, rec: _Recording, reason: CloseReason) -> None:
        self._notify_health(
            LiveHealthNotice(self.window_epoch, reason, user_id=rec.owner.user_id)
        )
        self._request_close(
            reason,
            quarantine=reason == "incomplete"
            and self.state is not LiveWindowState.CLOSING,
        )

    def _request_answer(self, ctx: _WindowContext) -> None:
        with self._consent.publication_lock:
            session = ctx.session
            if ctx.fenced or ctx.closing or self._ctx is not ctx:
                return
            sent = (
                ctx.recording.end is not None
                and ctx.pushed_chunks == ctx.recording.end.identity.seq
                and isinstance(session, ManualTurnSession)
                and self._grant_valid(ctx.owner)
                and session.end_utterance()
            )
            if not sent:
                self._end_question(ctx.recording, "incomplete")
                return
            with self._lock:
                self._policy.answer_requested(self._clock())
        self._emit_status()

    def _on_owner_vad(self, binding: _CaptureBinding, event: OwnerVadChanged) -> None:
        with self._consent.publication_lock:
            if self._recording_for(binding, event.identity) is None:
                return
            with self._lock:
                self._policy.on_owner_vad(
                    event.identity,
                    event.speaking,
                    self._clock(),
                    heard_at=event.observed_at,
                )

    # ============================================================ consent
    @staticmethod
    def _grant_matches(snap: ConsentSnapshot, owner: WindowOwner) -> bool:
        grant = snap.get(owner.user_id, owner.consent_source)
        return (
            grant is not None
            and grant.token == owner.grant_token
            and snap.disclosure_epoch == owner.disclosure_epoch
        )

    def _grant_valid(self, owner: WindowOwner) -> bool:
        return self._grant_matches(self._consent.snapshot, owner)

    def _push(self, ctx: _WindowContext, pcm: bytes) -> bool:
        """The only path to ``session.push``. Serialized against revoke under publication_lock."""
        with self._consent.publication_lock:
            session = ctx.session
            if session is None or ctx.fenced or ctx.closing or self._ctx is not ctx:
                return False
            if not self._grant_valid(ctx.owner):
                # The revoke callback should already have fenced us. Fail closed.
                self._revoke_window_sync(
                    ctx, *self._revocation_kind(ctx, ctx.owner.consent_source)
                )
                return False
            if session.push(pcm):
                ctx.pushed_chunks += 1
                ctx.pushed_bytes += len(pcm)
                return True
            return False

    def _revocation_kind(
        self, ctx: _WindowContext, source: ConsentSource
    ) -> tuple[CloseReason, bool]:
        stale_epoch = (
            self._consent.snapshot.disclosure_epoch != ctx.owner.disclosure_epoch
        )
        # A new disclosure must not go on from the vendor's copy of this call.
        if stale_epoch or source == "wake_word":
            return "consent_revoked", stale_epoch
        return "ptt_released", False

    def _on_consent_revoked_sync(self, grant: ConsentGrant) -> None:
        """Registry revoke listener: a fence without awaits, under its lock.

        May run on any thread. It concerns only what this very grant allowed.
        """
        if self._closed or grant.source == "call":  # This window has one speaker.
            return
        if self._tail is not None and self._tail.owner.grant_token == grant.token:
            self._flush_tail()
        rec = self._recording
        if rec is not None and rec.owner.grant_token == grant.token:
            ctx = self._ctx
            if ctx is not None and ctx.recording is rec:
                self._revoke_window_sync(ctx, *self._revocation_kind(ctx, grant.source))
            else:
                self._request_close("consent_revoked")
            self._drop_old_recording()

    def _revoke_window_sync(
        self, ctx: _WindowContext, reason: CloseReason, quarantine: bool
    ) -> None:
        ctx.fenced = True
        with self._lock:
            actions: Actions = ()
            if self._policy.window_epoch == ctx.epoch:
                actions = self._policy.request_close(
                    reason, self._clock(), quarantine=quarantine
                )
        self._sync_gates(ctx, reason, quarantine)
        self._dispatch(actions)

    # ========================================================== hooks
    def on_wake_word_detected(
        self,
        user_id: int,
        grant_token: int,
        *,
        user_name: str = "",
        after_seq: int | None = None,
    ) -> Admission:
        """Wake word from `user_id` under `grant_token` (from `WakeWordPool`)."""
        snap = self._consent.snapshot
        grant = snap.grants.get(user_id)
        if grant is None or grant.token != grant_token:
            return "denied"
        return self._admit(snap, grant, "wake_word", user_name, after_seq)

    def on_ptt_added(self, user_id: int, *, user_name: str = "") -> Admission:
        """PTT reaction added. Requires a live PTT permit in the registry."""
        snap = self._consent.snapshot
        grant = snap.permits.get(user_id)
        if grant is None:
            return "denied"
        return self._admit(snap, grant, "ptt", user_name, None)

    def _admit(
        self,
        snap: ConsentSnapshot,
        grant: ConsentGrant,
        source: ConsentSource,
        user_name: str,
        after_seq: int | None,
    ) -> Admission:
        if self._closed:
            return "closed"
        if grant.disclosure_epoch != snap.disclosure_epoch:
            return "denied"
        if self._capture is None:
            return "no_capture"
        owner = WindowOwner(
            guild_id=self.guild_id,
            user_id=grant.user_id,
            user_name=user_name,
            consent_source=source,
            grant_token=grant.token,
            disclosure_epoch=grant.disclosure_epoch,
            disclosure_version=snap.disclosure_version,
        )
        with self._consent.publication_lock:
            if not self._grant_valid(owner):
                return "denied"
            now = self._clock()
            with self._lock:
                previous = self._policy.owner
                waiting = self._policy.waiting_for_reply
                decision = self._policy.request_open(owner, now)
            if decision.admission in ("opened", "handoff"):
                if (
                    previous
                    and previous.user_id != owner.user_id
                    and waiting
                    and self._output.snapshot().speech_state in ("idle", "priming")
                ):
                    self._notify_health(
                        LiveHealthNotice(
                            self.window_epoch, "replaced", user_id=previous.user_id
                        )
                    )
                self._flush_tail()
                self._drop_old_recording()
                capture = self._capture
                admission = TaskAdmission(owner)
                try:
                    self._activate(capture, owner, after_seq)
                except (ValueError, RuntimeError):
                    self._notify_health(
                        LiveHealthNotice(
                            self.window_epoch, "incomplete", user_id=owner.user_id
                        )
                    )
                    if decision.admission == "handoff":
                        self._request_close("error")
                else:
                    self._recording = _Recording(owner, capture, admission)
                    if self._on_task_start:
                        self._on_task_start(admission)
            self._dispatch(decision.actions)
        return decision.admission

    def _drop_old_recording(self) -> None:
        """Only the floor controls the pump. A closing socket never does."""
        with self._consent.publication_lock:
            rec = self._recording
            with self._lock:
                if rec is None or rec.owner is self._policy.owner:
                    return
            self._recording = None
            rec.capture.pump.gate_close_sync()
            rec.preroll.clear()
            if rec.released:
                self._consent.retire_permit(rec.owner.grant_token)

    def answers(self, user_id: int) -> bool:
        with self._lock:
            return self._policy.answers(user_id)

    def on_ptt_released(self, user_id: int) -> bool:
        """Seal once. Its permit still covers the audio already captured."""
        with self._consent.publication_lock:
            with self._lock:
                if not self._policy.release_manual(user_id):
                    return False
            rec = self._recording
            if rec is not None and not rec.released:
                rec.released = True
                rec.capture.pump.finish_sync()
        self._emit_status()
        return True

    def on_ptt_removed(self, user_id: int) -> bool:
        """The PTT permission is gone. Returns True if it closed the window."""
        with self._lock:
            actions = self._policy.ptt_released(user_id, self._clock())
        ctx = self._ctx
        if actions and ctx is not None:
            ctx.fenced = True
        self._dispatch(actions)
        return bool(actions)

    def hangup(self, reason: CloseReason = "user_hangup") -> bool:
        """End capture and playback, including any waiting recording. Keep memory."""
        return self._close_now(reason)

    def on_member_left(self, user_id: int) -> None:
        """Keep listening if it was somebody else who left."""
        with self._lock:
            owner = self._policy.owner
        if self._tail is not None and self._tail.owner.user_id == user_id:
            self._flush_tail()
        if owner is not None and owner.user_id == user_id:
            self._request_close("member_left")

    def on_voice_lost(self) -> None:
        """``A -> None`` reconnect: close, keep memory for a later ``A -> A``."""
        self._close_now("voice_lost")
        self.detach_capture()

    def on_channel_moved(self) -> None:
        """``A -> B``: close the window and forget the conversation."""
        self._close_and_forget("channel_moved")

    def on_disconnect(self) -> None:
        """``/disconnect``: close the window and forget the conversation."""
        self._close_and_forget("disconnect")

    def _close_and_forget(self, reason: CloseReason) -> None:
        self._memory.forget()
        self._close_now(reason)
        self.detach_capture()

    def forget(self) -> tuple[bool, bool]:
        """``/clear``: start over. Return whether there was a history, and a call.

        A call knows the conversation, so it ends. Whoever waits for the next one has
        already said something, so that goes too.
        """
        known = self._memory.forget()
        return known, self._close_now("cleared", quarantine=True)

    def _close_now(self, reason: CloseReason, *, quarantine: bool = False) -> bool:
        self._flush_tail()
        recording = self._recording is not None
        return self._request_close(reason, quarantine=quarantine) or recording

    def _request_close(self, reason: CloseReason, *, quarantine: bool = False) -> bool:
        with self._lock:
            actions = self._policy.request_close(
                reason, self._clock(), quarantine=quarantine
            )
        self._dispatch(actions)
        return bool(actions)

    # ============================================================ timers
    def tick(self) -> None:
        """Evaluate idle, cap, expiry and delegation timers once."""
        if self._closed:
            return
        snapshot = self._output.snapshot()
        cue = self._output.is_playing_cue()
        now = self._clock()
        if self._ctx is None and self._memory.current.expired(
            now, self.settings.context_ttl_s
        ):
            self._memory.forget()
        with self._lock:
            self._policy.observe_output(snapshot.speech_state, cue, now)
            actions = self._policy.tick(now)
        self._dispatch(actions)
        self._emit_status()

    def _ensure_ticker(self) -> None:
        if self._tick_interval_s is None or self._closed:
            return
        if self._ticker is None or self._ticker.done():
            self._ticker = self._loop.create_task(
                self._tick_loop(self._tick_interval_s),
                name=f"live-tick-{self.guild_id}",
            )

    async def _tick_loop(self, interval: float) -> None:
        while not self._closed:
            await asyncio.sleep(interval)
            self.tick()
            if (
                self._policy.state is LiveWindowState.STANDBY
                and not self._memory.current
            ):
                return

    # ========================================================== dispatch
    def _on_loop_thread(self) -> bool:
        return threading.get_ident() == self._loop_thread

    def _dispatch(self, actions: Actions) -> None:
        """Run policy actions on the loop, hopping threads if necessary."""
        if not self._on_loop_thread():
            self._loop.call_soon_threadsafe(self._dispatch, actions)
            return
        self._drop_old_recording()
        for action in actions:
            match action:
                case OpenWindowAction():
                    self._start_open(action)
                case CloseWindowAction():
                    self._start_close(action)
                case BusyNotice():
                    if self._on_busy is not None:
                        self._spawn(self._on_busy(action), "live-busy")
                case DelegationExpiredAction():
                    if action.background:
                        ctx = self._ctx
                        if (
                            ctx
                            and ctx.epoch == action.window_epoch
                            and ctx.tasks
                            and self._on_task_event
                        ):
                            self._on_task_event(
                                ctx.tasks,
                                DelegationFinishedEvent(
                                    ctx.epoch,
                                    ctx.tasks.socket_epoch,
                                    action.delegation_id,
                                    None,
                                    "expired",
                                ),
                            )
                        continue
                    logger.warning(
                        "Guild %s: Live delegation expired after %.1fs; cleared.",
                        self.guild_id,
                        action.waited_s,
                    )
                    ctx = self._ctx
                    self._notify_health(
                        LiveHealthNotice(
                            action.window_epoch,
                            "delegation_timeout",
                            f"waited {action.waited_s:.1f}s",
                            user_id=(
                                ctx.owner.user_id
                                if ctx is not None and ctx.epoch == action.window_epoch
                                else None
                            ),
                        )
                    )
        self._emit_status()

    def _spawn(
        self, coro: Coroutine[Any, Any, Any], name: str, *, opening: bool = False
    ) -> asyncio.Task[Any]:
        task = self._loop.create_task(coro, name=f"{name}-{self.guild_id}")
        (self._open_tasks if opening else self._tasks).add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        self._open_tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log_unexpected(
                logger,
                "Guild %s: Live task %s failed",
                self.guild_id,
                task.get_name(),
                exc=exc,
                level=logging.ERROR,
            )

    def _notify_health(self, notice: LiveHealthNotice) -> None:
        if self._on_health is not None:
            self._spawn(self._on_health(notice), "live-health")

    # ============================================================== open
    def _fail_open_sync(self, epoch: int) -> None:
        with self._lock:
            _, actions = self._policy.on_open_failed(epoch, self._clock())
        self._dispatch(actions)

    def _store_for(self, snap: ConsentSnapshot) -> bool:
        # Server-side storage only under a disclosure that announces it.
        return self._store_sessions and is_stored_disclosure(snap.disclosure_version)

    def _capture_identity(
        self, capture: _CaptureBinding, owner: WindowOwner
    ) -> CaptureIdentity:
        return CaptureIdentity(
            guild_session_id=capture.guild_session_id,
            voice_epoch=capture.voice_epoch,
            reader_epoch=capture.reader_epoch,
            user_id=owner.user_id,
            consent_source=owner.consent_source,
            grant_token=owner.grant_token,
            disclosure_epoch=owner.disclosure_epoch,
            captured_at=self._clock(),
            seq=0,
        )

    def _activate(
        self, capture: _CaptureBinding, owner: WindowOwner, after_seq: int | None
    ) -> None:
        identity = self._capture_identity(capture, owner)
        try:
            capture.pump.activate(identity, after_seq=after_seq)
        except ValueError:
            if after_seq is None:
                raise
            capture.pump.activate(identity)  # The wake boundary aged out.

    def _start_open(self, action: OpenWindowAction) -> None:
        owner = action.owner
        now = self._clock()
        with self._consent.publication_lock:
            snap = self._consent.snapshot
            rec = self._recording
            if (
                self._closed
                or rec is None
                or rec.owner is not owner
                or rec.capture is not self._capture
                or not self._grant_matches(snap, owner)
                or (
                    self._is_member_present is not None
                    and not self._is_member_present(owner.user_id)
                )
            ):
                self._fail_open_sync(action.window_epoch)
                return
            try:
                fingerprint = self._provider.config_fingerprint()
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Guild %s: cannot open Live window",
                    self.guild_id,
                    exc=exc,
                    level=logging.ERROR,
                )
                self._fail_open_sync(action.window_epoch)
                return
            if self._memory.current.expired(now, self.settings.context_ttl_s):
                self._memory.forget()
            conversation = self._memory.current
            plan = conversation.plan(
                agreed=snap.agreed,
                store=self._store_for(snap),
                config_fingerprint=fingerprint,
                disclosure_epoch=owner.disclosure_epoch,
            )
            conversation.heard((owner.user_id,))
            ctx = self._ctx = _WindowContext(
                action.window_epoch, rec, conversation, plan, AttemptCancelSignal()
            )
        logger.info(
            "Guild %s: Live window %s opening trigger=%s continuity=%s store=%s.",
            self.guild_id,
            action.window_epoch,
            owner.consent_source,
            ctx.plan.mode,
            ctx.plan.store,
        )
        self._spawn(self._open_window(ctx), "live-open", opening=True)
        self._ensure_ticker()

    def _ready_check(self, ctx: _WindowContext) -> bool:
        return (
            not self._closed
            and self._ctx is ctx
            and not ctx.fenced
            and not ctx.signal.cancelled
            and self._grant_valid(ctx.owner)
        )

    async def _open_window(self, ctx: _WindowContext) -> None:
        try:
            session = await self._provider.open_window(
                window_epoch=ctx.epoch,
                continuity=ctx.plan,
                output=self._output,
                events=lambda event: (
                    self._event_sink(event) if self._ctx is ctx else None
                ),
                owner=ctx.owner,
                cancel_signal=ctx.signal,
                on_ready_check=lambda: self._ready_check(ctx),
            )
        except asyncio.CancelledError:
            self._on_open_failed(ctx)
            raise
        except Exception as exc:
            if not ctx.signal.cancelled:
                # Never log or surface the exception text: it may echo secrets.
                category = classify_open_error(exc)
                logger.warning(
                    "Guild %s: Live window %s failed to open: %s category=%s",
                    self.guild_id,
                    ctx.epoch,
                    type(exc).__name__,
                    category,
                )
                self._notify_health(
                    LiveHealthNotice(
                        ctx.epoch, "open_failed", category, user_id=ctx.owner.user_id
                    )
                )
            self._on_open_failed(ctx)
            return
        self._on_opened(ctx, session)

    def _on_open_failed(self, ctx: _WindowContext) -> None:
        if ctx.plan.mode == "fork" and not ctx.signal.cancelled:
            ctx.conversation.drop_session_id()
        self._teardown(ctx)
        self._fail_open_sync(ctx.epoch)

    def _on_opened(self, ctx: _WindowContext, session: LiveWindowSession) -> None:
        with self._lock:
            activated, actions = self._policy.on_open_succeeded(
                ctx.epoch, self._clock(), session_id=session.session_id
            )
        if self._ctx is not ctx:
            # Settled or superseded while opening: never leak a billed socket.
            self._spawn(self._close_orphan(ctx, session), "live-orphan-close")
            return
        ctx.session = session
        if not activated:
            # Cancelled while opening, but the provider handed back a live
            # session anyway: the dispatched close gates and settles it.
            self._dispatch(actions)
            return
        if ctx.fenced or not self._grant_valid(ctx.owner):
            self._revoke_window_sync(
                ctx, *self._revocation_kind(ctx, ctx.owner.consent_source)
            )
            return
        with self._consent.publication_lock:
            if (
                not ctx.closing
                and not ctx.fenced
                and isinstance(session, TaskWindowSession)
                and ctx.recording.capture.channel_id is not None
            ):
                ctx.tasks = TaskWindow(
                    ctx.recording.admission,
                    session,
                    ctx.recording.capture.channel_id,
                    ctx.epoch,
                    session.socket_epoch,
                    lambda: (
                        self._ready_check(ctx)
                        and not ctx.closing
                        and ctx.session is session
                        and self.state is LiveWindowState.ACTIVE
                    ),
                    self._event_sink,
                    self._policy.manual,
                    lambda: self._policy.speech(self._clock()),
                    ctx.conversation.knows_others(ctx.owner.user_id),
                )
            early, ctx.recording.admission.early = ctx.recording.admission.early, []
            for event in early:
                self._handle_event(event)
        # Flush pre-roll in capture order inside this synchronous step, so no
        # live chunk can interleave ahead of it.
        chunks = ctx.recording.preroll
        preroll_count = len(chunks)
        while chunks:
            if not self._push(ctx, chunks.popleft()):
                if not ctx.fenced and not ctx.closing:
                    self._end_question(ctx.recording, "incomplete")
                return
        if ctx.recording.end is not None:
            self._request_answer(ctx)
        ctx.active_at = self._clock()
        open_ms = max(0, int((ctx.active_at - self._policy.attempt_started_at) * 1000))
        logger.info(
            "Guild %s: Live window %s active session=%s open_ms=%d preroll_chunks=%d.",
            self.guild_id,
            ctx.epoch,
            session.session_id,
            open_ms,
            preroll_count,
        )
        self._emit_status()

    async def _close_orphan(
        self, ctx: _WindowContext, session: LiveWindowSession
    ) -> None:
        quarantine = ctx.fenced
        session.gate_close_sync(quarantine=quarantine)
        try:
            await asyncio.wait_for(
                session.close("open_cancelled", quarantine=quarantine),
                self.settings.close_timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_unexpected(
                logger, "Guild %s: orphan Live close failed", self.guild_id, exc=exc
            )

    # ============================================================= close
    def _flush_output(self) -> None:
        if self._on_loop_thread():
            self._output.flush()
        else:
            self._loop.call_soon_threadsafe(self._output.flush)

    def _flush_tail(self) -> None:
        """Stop a reply that outlived its call. A newer stream is left alone."""
        tail, self._tail = self._tail, None
        if tail is None:
            return
        if self._on_loop_thread():
            self._output.flush(tail.handle)
        else:
            self._loop.call_soon_threadsafe(self._output.flush, tail.handle)

    def _reset_output_owner_vad(self) -> None:
        reset = self._output.reset_owner_vad
        if self._on_loop_thread():
            reset()
        else:
            self._loop.call_soon_threadsafe(reset)

    def _sync_gates(
        self,
        ctx: _WindowContext,
        reason: CloseReason,
        quarantine: bool,
        *,
        flush_output: bool = True,
    ) -> None:
        """Synchronous half of every close: no audio may leave after this.

        Idempotent per quarantine level. A repeat call only upgrades a plain
        gate to quarantine, or gates a session that arrived after cancellation.
        """
        ctx.closing = True
        if ctx.gated_at is None:
            ctx.gated_at = self._clock()
        if quarantine:
            ctx.fenced = True
        session = ctx.session
        if session is not None and not _covers(ctx.session_gate_level, quarantine):
            ctx.session_gate_level = quarantine
            session.gate_close_sync(quarantine=quarantine)
        if _covers(ctx.gate_level, quarantine):
            return
        ctx.gate_level = quarantine
        ctx.recording.admission.early.clear()
        if ctx.tasks and self._on_task_end:
            self._on_task_end(ctx.tasks, reason, quarantine)
        if session is None:
            # AttemptCancelSignal.cancel is thread-safe and sets flags under its
            # own lock immediately before waking the event loop.
            ctx.signal.cancel(reason, quarantine=quarantine)
        if flush_output:
            self._flush_output()

    def _start_close(self, action: CloseWindowAction) -> None:
        ctx = self._ctx
        if ctx is None or ctx.epoch != action.window_epoch:
            return
        if action.reason == "no_answer":
            self._notify_health(
                LiveHealthNotice(ctx.epoch, action.reason, user_id=ctx.owner.user_id)
            )
        self._sync_gates(ctx, action.reason, action.quarantine)
        if ctx.session is not None and ctx.close_task is None:
            ctx.close_task = self._spawn(
                self._close_session(ctx, ctx.session, action.reason, action.quarantine),
                "live-close",
            )

    async def _close_session(
        self,
        ctx: _WindowContext,
        session: LiveWindowSession,
        reason: CloseReason,
        quarantine: bool,
    ) -> None:
        try:
            # The provider bounds its close. Timing out its shielded waiter
            # here would let the next connection open alongside the old one.
            result = await session.close(reason, quarantine=quarantine)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_unexpected(
                logger,
                "Guild %s: Live window %s close failed",
                self.guild_id,
                ctx.epoch,
                exc=exc,
            )
            result = WindowCloseResult(
                session_id=session.session_id,
                local_reason=reason,
                server_reason=None,
                finalized=False,
                stored=False,
                quarantined=quarantine,
                usage_seconds=None,
                error=type(exc).__name__,
            )
        self._settle(ctx, result)

    def _teardown(self, ctx: _WindowContext) -> None:
        with self._consent.publication_lock:
            self._teardown_publication_fenced(ctx)
        self._reset_output_owner_vad()

    def _teardown_publication_fenced(self, ctx: _WindowContext) -> None:
        """Caller holds `ConsentRegistry.publication_lock` (not `_action_lock`)."""
        ctx.closing = True
        ctx.recording.admission.early.clear()
        if self._ctx is ctx:
            self._ctx = None

    def _settle(self, ctx: _WindowContext, result: WindowCloseResult) -> None:
        now = self._clock()
        with self._consent.publication_lock:
            with self._lock:
                accepted, actions = self._policy.on_window_closed(
                    ctx.epoch, result, now
                )
            if not accepted:
                return
            self.last_result = result
            ctx.conversation.settle(
                result,
                config_fingerprint=ctx.plan.config_fingerprint,
                disclosure_epoch=ctx.owner.disclosure_epoch,
                now=now,
            )
            self._teardown_publication_fenced(ctx)
        self._reset_output_owner_vad()
        active_s = (
            0.0 if ctx.active_at is None else (ctx.gated_at or now) - ctx.active_at
        )
        logger.info(
            "Guild %s: Live window %s settled reason=%s server=%s active_s=%.1f usage=%s "
            "pushed_chunks=%d pushed_bytes=%d health_errors=%d error=%s.",
            self.guild_id,
            ctx.epoch,
            result.local_reason,
            _loggable_reason(result.server_reason),
            active_s,
            result.usage_seconds,
            ctx.pushed_chunks,
            ctx.pushed_bytes,
            ctx.health_errors,
            result.error,
        )
        self._dispatch(actions)

    # ============================================================= events
    def _event_sink(self, event: ControlEvent) -> None:
        """`ControlEventSink` handed to the provider. Hops onto the loop if needed."""
        if self._on_loop_thread():
            self._handle_event(event)
        else:
            self._loop.call_soon_threadsafe(self._handle_event, event)

    def _handle_event(self, event: ControlEvent) -> None:
        ctx = self._ctx
        if ctx is None or ctx.epoch != event.window_epoch:
            return
        now = self._clock()
        with self._consent.publication_lock:
            if ctx.closing and not isinstance(event, WindowClosedEvent):
                self._record_late_words(ctx, event, now)
                return
            if isinstance(event, _TASK_EVENTS):
                if not self._ready_check(ctx):
                    self._record_late_words(ctx, event, now)
                    return
                session = ctx.session
                if session is None:
                    if ctx.recording.admission.revoked:
                        return
                    ctx.early_size += len(str(event).encode(errors="replace"))
                    if isinstance(event, ToolBatchRequestedEvent):
                        ctx.early_size += sum(
                            len(c.arguments_json.encode(errors="replace"))
                            for c in event.calls
                        )
                    if (
                        len(ctx.recording.admission.early) >= 64
                        or ctx.early_size > 32768
                    ):
                        self._revoke_window_sync(ctx, "error", True)
                    else:
                        ctx.recording.admission.early.append(event)
                    return
                if (
                    session.socket_epoch != event.socket_epoch
                    or session.window_epoch != event.window_epoch
                    or (ctx.tasks and ctx.tasks.session is not session)
                ):
                    return
            with self._lock:
                accepted = self._policy.on_event(event, now)
            if (
                accepted
                and ctx.tasks
                and self._on_task_event
                and isinstance(event, _TASK_EVENTS)
            ):
                self._on_task_event(ctx.tasks, event)
        if not accepted or ctx is None or ctx.epoch != event.window_epoch:
            return  # Stale window epoch: silently discarded.
        match event:
            case TranscriptDeltaEvent():
                ctx.conversation.record(
                    event.role, event.delta, speakers=(ctx.owner.user_id,), now=now
                )
            case WindowHealthEvent():
                if event.kind != "unknown_event":
                    ctx.health_errors += 1
                detail = safe_code(event.detail, "error") if event.detail else ""
                logger.log(
                    logging.DEBUG if event.kind == "unknown_event" else logging.WARNING,
                    "Guild %s: Live health %s: %s",
                    self.guild_id,
                    event.kind,
                    detail,
                )
                self._notify_health(
                    LiveHealthNotice(
                        event.window_epoch,
                        event.kind,
                        detail,
                        user_id=ctx.owner.user_id,
                    )
                )
            case WindowClosedEvent():
                if event.result.local_reason == "incomplete" and not ctx.closing:
                    self._notify_health(
                        LiveHealthNotice(
                            ctx.epoch, "incomplete", user_id=ctx.owner.user_id
                        )
                    )
                # Server-initiated close: fence locally, then settle. Remaining
                # assistant audio may finish unless this was a quarantine, but it
                # must stay revocable after the window is gone.
                handle = self._output.snapshot().active_handle
                if (
                    handle is not None
                    and not event.result.quarantined
                    and not ctx.closing
                ):
                    self._tail = _Tail(ctx.owner, handle)
                self._sync_gates(
                    ctx,
                    event.result.local_reason,
                    event.result.quarantined,
                    flush_output=event.result.quarantined,
                )
                self._settle(ctx, event.result)
                return
            case _:
                pass
        self._emit_status()

    @staticmethod
    def _record_late_words(
        ctx: _WindowContext, event: ControlEvent, now: float
    ) -> None:
        """Said before the end, transcribed after it. It asks for nothing any more."""
        session = ctx.session
        if (
            isinstance(event, TranscriptDeltaEvent)
            and event.role == "user"
            and session is not None
            and session.socket_epoch == event.socket_epoch
        ):
            ctx.conversation.record(
                "user", event.delta, speakers=(ctx.owner.user_id,), now=now
            )

    # ============================================================= status
    def _emit_status(self) -> None:
        if not self._on_loop_thread():
            self._loop.call_soon_threadsafe(self._emit_status)
            return
        status = self.status
        if status == self._last_status:
            return
        self._last_status = status
        if self._on_status_change is None or self._closed:
            return
        self._status_pending = status
        if self._status_task is None or self._status_task.done():
            self._status_task = self._spawn(self._deliver_status(), "live-status")

    async def _deliver_status(self) -> None:
        callback = self._on_status_change
        while callback is not None and self._status_pending is not None:
            status, self._status_pending = self._status_pending, None
            try:
                await callback(status)
            except Exception as exc:
                log_unexpected(
                    logger,
                    "Guild %s: Live status callback failed",
                    self.guild_id,
                    exc=exc,
                )

    # =========================================================== lifecycle
    async def wait_idle(self) -> None:
        """Await close/settlement and callback tasks until none remain.

        In-flight `open_window` attempts are excluded, because they may wait on
        the network indefinitely. `shutdown` cancels and drains them.
        """
        while self._tasks:
            pending = [task for task in self._tasks if not task.done()]
            if pending:
                await asyncio.wait(pending)
            else:
                # Finished tasks leave the set via call_soon done-callbacks.
                await asyncio.sleep(0)

    async def shutdown(self) -> None:
        """Close any window, stop timers/consumers and unsubscribe from consent.

        The conversation stays: the next model may go on with it.
        """
        if self._closed:
            return
        self._consent.unsubscribe(self._on_consent_revoked_sync)
        self._close_now("disconnect")
        inflight = self._tasks | self._open_tasks
        if inflight:
            _, pending = await asyncio.wait(
                tuple(inflight), timeout=self.settings.close_timeout_s + 5.0
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        self._closed = True
        binding, self._capture = self._capture, None
        doomed = list(binding.tasks) if binding is not None else []
        if self._ticker is not None:
            doomed.append(self._ticker)
        for task in doomed:
            task.cancel()
        if doomed:
            await asyncio.gather(*doomed, return_exceptions=True)
        ctx, self._ctx = self._ctx, None
        if ctx is not None:
            ctx.signal.cancel("disconnect")
            self._reset_output_owner_vad()
        await self.wait_idle()
