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
  registry snapshot. Pre-roll captured while ``OPENING`` is buffered locally
  and discarded if the attempt is aborted.
* Revoking the owner's grant (or advancing the disclosure epoch) fences
  synchronously inside the registry's revoke callback, with zero awaits. That
  fence cancels the opening attempt with quarantine, or closes the session's
  ingress gate, gates the pump, flushes output and wipes continuity memory.
  No chunk is pushed afterwards.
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
from src.bot.session.conversation_memory import ConversationMemory, ScopeKey
from src.bot.session.live_policy import (
    BusyReason,
    Actions,
    Admission,
    CloseWindowAction,
    DelegationExpiredAction,
    LiveWindowPolicy,
    LiveWindowSettings,
    LiveWindowState,
    OpenWindowAction,
    OwnerSpeech,
    RejectAction,
)
from src.bot.session.notices import SAFE_CODE
from src.config.config import Config
from src.core.consent import (
    ConsentGrant,
    ConsentRegistry,
    ConsentSnapshot,
    is_stored_disclosure,
)
from src.exceptions import ConfigurationError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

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
class BusyNotice:
    """`user_id` was refused because `active_owner_user_id` holds the window."""

    user_id: int
    active_owner_user_id: int | None
    reason: BusyReason = "call"
    source: ConsentSource = "ptt"  # What `user_id` tried.


@dataclass(frozen=True, slots=True)
class LiveHealthNotice:
    window_epoch: int
    kind: str
    detail: str = ""
    user_id: int | None = None


type OpenErrorCategory = Literal[
    "config", "timeout", "auth", "not_found", "rate_limited", "connection"
]

_AUTH_NAMES = ("Authentication", "PermissionDenied", "Unauthorized", "Forbidden")
_NOT_FOUND_NAMES = ("NotFound",)
_RATE_LIMIT_NAMES = ("RateLimit",)
# Name tokens are matched only on vendor classes: stdlib types such as
# `FileNotFoundError` or `PermissionError` say nothing about the provider.
_STDLIB_ROOTS = frozenset(
    {
        "builtins",
        "asyncio",
        "concurrent",
        "socket",
        "ssl",
        "http",
        "urllib",
        "json",
        "os",
    }
)


def _vendor_class_names(exc: BaseException) -> tuple[str, ...]:
    return tuple(
        cls.__name__
        for cls in type(exc).__mro__
        if cls.__module__.partition(".")[0] not in _STDLIB_ROOTS
    )


def _status_codes(exc: BaseException) -> set[int]:
    codes: set[int] = set()
    candidates = (
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
    )
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool):
            codes.add(value)
    return codes


def classify_open_error(exc: BaseException) -> OpenErrorCategory:
    """Map an `open_window` failure to a coarse, user-safe category.

    Pure. Looks only at the exception type, its non-stdlib class names and
    integer status attributes. It never reads ``str(exc)``: provider auth
    errors can echo part of the API key.
    """
    if isinstance(exc, ConfigurationError):
        return "config"
    if isinstance(exc, TimeoutError):
        return "timeout"
    codes = _status_codes(exc)
    names = _vendor_class_names(exc)

    def has(tokens: tuple[str, ...]) -> bool:
        return any(token in name for name in names for token in tokens)

    if codes & {401, 403} or has(_AUTH_NAMES):
        return "auth"
    if 404 in codes or has(_NOT_FOUND_NAMES):
        return "not_found"
    if 429 in codes or has(_RATE_LIMIT_NAMES):
        return "rate_limited"
    return "connection"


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
    """A reply still playing after the server closed its call.

    It names the people it depends on: the history may be gone before it ends.
    """

    owner: WindowOwner
    contributors: frozenset[int]
    handle: PlaybackStreamHandle

    def depends_on(
        self, user_id: int, source: ConsentSource, token: int | None
    ) -> bool:
        return token == self.owner.grant_token or (
            source == "wake_word" and user_id in self.contributors
        )


@dataclass(slots=True)
class _Preroll:
    """Captured before the connection was ready. The oldest audio goes first."""

    chunks: deque[bytes] = field(default_factory=deque)
    ms: float = 0.0
    dropped: int = 0

    def add(self, pcm: bytes, bytes_per_ms: float, limit_ms: float) -> None:
        self.chunks.append(pcm)
        self.ms += len(pcm) / bytes_per_ms
        while self.chunks and self.ms > limit_ms:
            self.ms -= len(self.chunks.popleft()) / bytes_per_ms
            self.dropped += 1

    def clear(self) -> None:
        self.chunks.clear()
        self.ms = 0.0


@dataclass(slots=True)
class _NextPress:
    """A press made while the last window still closes: only connecting waits."""

    owner: WindowOwner
    capture: _CaptureBinding
    preroll: _Preroll = field(default_factory=_Preroll)
    released: bool = False
    speech: bool | None = None  # Known once all of it was captured.


@dataclass(slots=True)
class _WindowContext:
    epoch: int
    owner: WindowOwner
    key: ScopeKey
    continuity_token: int
    plan: ContinuityPlan
    contributors: frozenset[int]  # Whose words its answers may use.
    signal: AttemptCancelSignal
    capture: _CaptureBinding
    admission: TaskAdmission
    manual: bool  # One push-to-talk utterance and its answer.
    session: LiveWindowSession | None = None
    preroll: _Preroll = field(default_factory=_Preroll)
    fenced: bool = False
    discard_memory: bool = False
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
    released: bool = False  # Manual windows: the speaker let go,
    ended: bool = False  # and everything they said was captured.


def _covers(applied: bool | None, quarantine: bool) -> bool:
    """True if a gate already applied at `applied` subsumes a `quarantine` request."""
    return applied is not None and (applied or not quarantine)


def _loggable_reason(reason: str | None) -> str:
    """The provider's close reason, unless it is not shaped like an identifier."""
    if reason is None:
        return "none"
    return reason if SAFE_CODE.fullmatch(reason) else "other"


def _plan_has_history(plan: ContinuityPlan) -> bool:
    """True when a continuity plan carries prior transcript text or a fork ID."""
    return (
        plan.mode in ("fork", "input")
        or bool(plan.fork_session_id)
        or bool(plan.initial_input)
    )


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
        self._next_admission: TaskAdmission | None = None
        self._on_task_event = on_task_event
        self._on_task_end = on_task_end
        self._is_member_present = is_member_present

        self._lock = threading.RLock()
        self._policy = LiveWindowPolicy(
            self.settings, manual_ptt=provider.capabilities.manual_turns
        )
        self._ctx: _WindowContext | None = None
        self._capture: _CaptureBinding | None = None
        self._next_press: _NextPress | None = None
        self._tail: _Tail | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._open_tasks: set[asyncio.Task[Any]] = set()
        self._ticker: asyncio.Task[None] | None = None
        self._closed = False
        self._known_disclosure_epoch = consent.disclosure_epoch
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

    def detach_capture(self) -> None:
        """Unbind the pump. Closes a window that was using it (``voice_lost``)."""
        binding, self._capture = self._capture, None
        if binding is None:
            return
        ctx = self._ctx
        if ctx is not None and ctx.capture is binding:
            self._close_now("voice_lost")
        for task in binding.tasks:
            task.cancel()

    async def _consume_chunks(self, binding: _CaptureBinding) -> None:
        while True:
            try:
                chunk = await binding.pump.chunks.get()
            except asyncio.QueueShutDown:
                return
            self._on_owner_chunk(binding, chunk)

    async def _consume_vad(self, binding: _CaptureBinding) -> None:
        while True:
            try:
                event = await binding.pump.vad_events.get()
            except asyncio.QueueShutDown:
                return
            self._on_owner_vad(binding, event)

    @staticmethod
    def _identity_matches(ctx: _WindowContext, identity: CaptureIdentity) -> bool:
        owner = ctx.owner
        return (
            identity.user_id == owner.user_id
            and identity.grant_token == owner.grant_token
            and identity.disclosure_epoch == owner.disclosure_epoch
            and identity.consent_source == owner.consent_source
            and identity.voice_epoch == ctx.capture.voice_epoch
            and identity.reader_epoch == ctx.capture.reader_epoch
        )

    def _buffer(self, preroll: _Preroll, pcm: bytes) -> None:
        rate, channels = self._provider.processing_audio_format
        preroll.add(pcm, rate * channels * 2 / 1000, self.settings.preroll_max_ms)

    def _on_owner_chunk(
        self, binding: _CaptureBinding, chunk: OwnerChunk | UtteranceEnd
    ) -> None:
        press = self._next_press
        if press and chunk.identity.grant_token == press.owner.grant_token:
            if isinstance(chunk, UtteranceEnd):
                press.speech = chunk.speech
            else:
                self._buffer(press.preroll, chunk.pcm)
            return
        ctx = self._ctx
        if (
            ctx is None
            or ctx.capture is not binding
            or ctx.fenced
            or ctx.closing
            or not self._identity_matches(ctx, chunk.identity)
        ):
            return
        with self._lock:
            if self._policy.window_epoch != ctx.epoch:
                return
            state = self._policy.state
        if isinstance(chunk, UtteranceEnd):
            self._on_utterance_end(ctx, speech=chunk.speech)
            return
        if state is LiveWindowState.OPENING:
            self._buffer(ctx.preroll, chunk.pcm)
        elif state is LiveWindowState.ACTIVE and ctx.session is not None:
            self._push(ctx, chunk.pcm)

    def _on_utterance_end(self, ctx: _WindowContext, *, speech: bool) -> None:
        """All of a released press was captured. An empty one is not worth an answer."""
        if not speech:
            with self._lock:
                actions = self._policy.request_close("no_speech", self._clock())
            self._dispatch(actions)
            return
        ctx.ended = True
        if ctx.session is not None and self.state is LiveWindowState.ACTIVE:
            self._request_answer(ctx)

    def _request_answer(self, ctx: _WindowContext) -> None:
        with self._consent.publication_lock:
            session = ctx.session
            if ctx.fenced or ctx.closing or self._ctx is not ctx:
                return
            sent = (
                isinstance(session, ManualTurnSession)
                and self._grant_valid(ctx.owner)
                and session.end_utterance()
            )
            with self._lock:
                if sent:
                    self._policy.answer_requested(self._clock())
                    actions: Actions = ()
                else:
                    actions = self._policy.request_close("error", self._clock())
        self._dispatch(actions)
        self._emit_status()

    def _on_owner_vad(self, binding: _CaptureBinding, event: OwnerVadChanged) -> None:
        ctx = self._ctx
        if (
            ctx is None
            or ctx.capture is not binding
            or ctx.fenced
            or not self._identity_matches(ctx, event.identity)
        ):
            return
        with self._lock:
            accepted = (
                ctx.epoch == self._policy.window_epoch
                and self._policy.on_owner_vad(
                    event.identity,
                    event.speaking,
                    self._clock(),
                    heard_at=event.observed_at,
                )
            )
        if accepted and self._provider.capabilities.interruption_signal == "none":
            self._output.on_owner_vad(event)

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
        if stale_epoch or source == "wake_word":
            return "consent_revoked", True
        # A PTT permit is per-press. Removing it is a release, not a consent
        # withdrawal: fence audio, but keep continuity.
        return "ptt_released", False

    def withdraw_sync(self, user_id: int | None = None) -> None:
        """End the wake consent of one person, or of everyone, with or without a grant.

        A lit reaction can be missing in the ledger, after an outage or a click that
        was refused. Its removal then reaches no revoke listener.
        """
        with self._consent.publication_lock:
            people = {user_id} if user_id is not None else set[int]()
            if user_id is None:
                if self._ctx is not None:
                    self._ctx.discard_memory = True
                for call in (self._ctx, self._tail):
                    people |= call.contributors if call is not None else set()
                with self._lock:
                    if (pending := self._policy.pending_handoff) is not None:
                        people.add(pending[0].user_id)
            for person in people:
                self._end_consent(person, "wake_word", None)

    def _on_consent_revoked_sync(self, grant: ConsentGrant) -> None:
        """Registry revoke listener. May run on any thread, under its lock."""
        if grant.source != "call":  # This window belongs to one speaker.
            self._end_consent(grant.user_id, grant.source, grant.token)

    def _end_consent(
        self, user_id: int, source: ConsentSource, token: int | None
    ) -> None:
        """Synchronous fence, zero awaits. `token` is None if no grant was recorded."""
        if self._closed:
            return
        snap = self._consent.snapshot
        guild_wiped = False
        if snap.disclosure_epoch != self._known_disclosure_epoch:
            self._known_disclosure_epoch = snap.disclosure_epoch
            self._memory.clear_guild(self.guild_id)
            guild_wiped = True
        cleared_keys: set[ScopeKey] = set()
        if source == "wake_word":
            cleared_keys = self._memory.clear_user(self.guild_id, user_id)
        if self._tail is not None and self._tail.depends_on(user_id, source, token):
            self._flush_tail()
        ctx = self._ctx
        key_cleared = ctx is not None and (guild_wiped or ctx.key in cleared_keys)
        owner_wake_revoked = (
            ctx is not None and source == "wake_word" and user_id == ctx.owner.user_id
        )
        if ctx is not None and (owner_wake_revoked or key_cleared):
            # Even a PTT or shared-channel window must not retain history after
            # a contributor withdraws consent.
            ctx.discard_memory = True
            if owner_wake_revoked:
                # A new channel owner is not in participant_tokens until settlement.
                self._memory.wipe(ctx.key)
        with self._lock:
            pending = self._policy.pending_handoff
            if pending is not None and (
                pending[0].grant_token == token
                or source == "wake_word"
                # Like a manual window, a manual press that waits ends with either.
                and (self._policy.manual_ptt or pending[0].consent_source == source)
            ):
                self._policy.drop_pending_handoff(user_id)
        self._drop_lost_press()
        if ctx is not None and owner_wake_revoked and ctx.manual:
            # Nothing is held while the answer comes, so this is how to stop it.
            self._revoke_window_sync(ctx, "consent_revoked", True)
            return
        owner_hit = (
            ctx is not None
            and user_id == ctx.owner.user_id
            and token == ctx.owner.grant_token
        )
        stale_epoch = (
            ctx is not None and snap.disclosure_epoch != ctx.owner.disclosure_epoch
        )
        continuity_tainted = (
            ctx is not None
            and source == "wake_word"
            and _plan_has_history(ctx.plan)
            and (owner_wake_revoked or key_cleared)
        )
        if ctx is None or not (owner_hit or stale_epoch or continuity_tainted):
            return
        if continuity_tainted and not owner_hit:
            self._revoke_window_sync(ctx, "consent_revoked", True)
            return
        reason, quarantine = self._revocation_kind(ctx, source)
        self._revoke_window_sync(ctx, reason, quarantine)

    def _revoke_window_sync(
        self, ctx: _WindowContext, reason: CloseReason, quarantine: bool
    ) -> None:
        ctx.fenced = True
        if quarantine:
            ctx.discard_memory = True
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
        if (
            self._policy.manual_ptt
            and self._tail
            and self._tail.owner.user_id == user_id
        ):
            self._flush_tail()  # A new question replaces the old answer.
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
        # Refresh live playback state outside the policy lock so an admission
        # arriving between ticks cannot mistake active speech for idle output.
        output_snap = self._output.snapshot()
        cue_playing = self._output.is_playing_cue()
        now = self._clock()
        with self._consent.publication_lock:
            with self._lock:
                self._policy.observe_output(output_snap.speech_state, cue_playing, now)
                decision = self._policy.request_open(owner, now, after_seq=after_seq)
                pending = self._policy.pending_handoff
            # The policy has one opening or queued successor. A duplicate
            # trigger must not renew a revoked generation.
            if decision.admission == "opened" or (pending and pending[0] is owner):
                self._next_admission = TaskAdmission(owner)
                if self._on_task_start:
                    self._on_task_start(self._next_admission)
        if decision.admission in ("handoff", "busy"):
            logger.info(
                "Guild %s: Live window admission=%s trigger=%s user=%s.",
                self.guild_id,
                decision.admission,
                source,
                grant.user_id,
            )
        self._dispatch(decision.actions)
        if decision.admission == "handoff" and source == "ptt":
            self._record_next_press(owner)
        return decision.admission

    def _record_next_press(self, owner: WindowOwner) -> None:
        """Record from the press on, although the last window has yet to close."""
        capture = self._capture
        with self._consent.publication_lock:
            with self._lock:
                pending = self._policy.pending_handoff
            if (
                not self._policy.manual_ptt
                or capture is None
                or pending is None
                or pending[0] is not owner  # A duplicate press.
            ):
                return
            try:
                self._activate(capture, owner, None)
            except (ValueError, RuntimeError):
                return  # Tried again when the window opens.
            self._next_press = _NextPress(owner, capture)

    def _drop_lost_press(self) -> None:
        """Stop recording a press whose window will not open any more."""
        with self._consent.publication_lock:
            press = self._next_press
            if press is None:
                return
            with self._lock:
                pending = self._policy.pending_handoff
                if press.owner is self._policy.owner or (
                    pending is not None and pending[0] is press.owner
                ):
                    return
            self._next_press = None
            press.preroll.clear()
            press.capture.pump.gate_close_sync()
            if press.released:
                self._consent.retire_permit(press.owner.grant_token)

    def answers(self, user_id: int) -> bool:
        """True while a released press of `user_id` waits for or plays its answer."""
        press = self._next_press
        if press is not None and press.released and press.owner.user_id == user_id:
            return True
        with self._lock:
            return self._policy.answers(user_id)

    def on_ptt_released(self, user_id: int) -> bool:
        """The speaker let go. True if the press is now being answered.

        Its permit must then stay: it still covers the audio already captured.
        """
        with self._consent.publication_lock:
            with self._lock:
                released = self._policy.release_manual(user_id)
            press = self._next_press
            if released and self._ctx is not None:
                self._ctx.released = True
                self._ctx.capture.pump.finish_sync()
            elif press is not None and press.owner.user_id == user_id:
                released = press.released = True
                press.capture.pump.finish_sync()
        if released:
            self._emit_status()
        return released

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
        """Close the window cleanly and cancel any queued handoff. Memory is kept."""
        self._flush_tail()
        with self._lock:
            had_handoff = self._policy.pending_handoff is not None
            self._policy.drop_pending_handoff()
            actions = self._policy.request_close(
                reason, self._clock(), quarantine=False
            )
        self._dispatch(actions)
        return bool(actions) or had_handoff

    def on_member_left(self, user_id: int) -> None:
        """Cancel a departed requester's handoff or end their current call."""
        with self._lock:
            self._policy.drop_pending_handoff(user_id)
            owner = self._policy.owner
        self._drop_lost_press()
        if self._tail is not None and self._tail.owner.user_id == user_id:
            self._flush_tail()
        if owner is not None and owner.user_id == user_id:
            self.hangup("voice_lost")

    def on_voice_lost(self) -> None:
        """``A -> None`` reconnect: close, keep memory for a later ``A -> A``."""
        with self._lock:
            self._policy.drop_pending_handoff()
        self._close_now("voice_lost")
        self.detach_capture()

    def on_channel_moved(self) -> None:
        """``A -> B``: close the window and forget the guild's continuity."""
        self._close_and_forget("channel_moved")

    def on_disconnect(self) -> None:
        """``/disconnect``: close the window and forget the guild's continuity."""
        self._close_and_forget("disconnect")

    def _close_and_forget(self, reason: CloseReason) -> None:
        ctx = self._ctx
        if ctx is not None:
            ctx.discard_memory = True
        with self._lock:
            self._policy.drop_pending_handoff()
        self._close_now(reason)
        self._memory.clear_guild(self.guild_id)
        self.detach_capture()

    def _close_now(self, reason: CloseReason, *, quarantine: bool = False) -> bool:
        self._flush_tail()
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
        ctx = self._ctx
        self._memory.evict_expired(
            now=now,
            ttl_s=self.settings.context_ttl_s,
            exclude_key=ctx.key if ctx else None,
        )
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
            if self._policy.state is LiveWindowState.STANDBY and not self._memory:
                return

    # ========================================================== dispatch
    def _on_loop_thread(self) -> bool:
        return threading.get_ident() == self._loop_thread

    def _dispatch(self, actions: Actions) -> None:
        """Run policy actions on the loop, hopping threads if necessary."""
        if not self._on_loop_thread():
            self._loop.call_soon_threadsafe(self._dispatch, actions)
            return
        self._drop_lost_press()
        for action in actions:
            match action:
                case OpenWindowAction():
                    self._start_open(action)
                case CloseWindowAction():
                    self._start_close(action)
                case RejectAction():
                    if self._on_busy is not None:
                        notice = BusyNotice(
                            action.user_id,
                            action.active_owner_user_id,
                            action.reason,
                            action.source,
                        )
                        self._spawn(self._on_busy(notice), "live-busy")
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
        capture = self._capture
        now = self._clock()
        ctx: _WindowContext | None = None
        with self._consent.publication_lock:
            snap = self._consent.snapshot
            admission, self._next_admission = self._next_admission, None
            press = self._next_press
            if (
                self._closed
                or admission is None
                or admission.owner is not owner
                or capture is None
                or (press is not None and press.capture is not capture)
                or not self._grant_matches(snap, owner)
                or (
                    self._is_member_present is not None
                    and not self._is_member_present(owner.user_id)
                )
            ):
                ctx = None
            else:
                if owner.consent_source == "wake_word":
                    continuity_token = owner.grant_token
                else:
                    wake = snap.grants.get(owner.user_id)
                    continuity_token = wake.token if wake is not None else 0
                try:
                    key = self._memory.key_for(
                        self.guild_id,
                        user_id=owner.user_id,
                        channel_id=capture.channel_id,
                    )
                    fingerprint = self._provider.config_fingerprint()
                except Exception as exc:
                    log_unexpected(
                        logger,
                        "Guild %s: cannot open Live window",
                        self.guild_id,
                        exc=exc,
                        level=logging.ERROR,
                    )
                    ctx = None
                else:
                    plan = self._memory.build_continuity_plan(
                        key,
                        store=self._store_for(snap),
                        config_fingerprint=fingerprint,
                        grant_token=continuity_token,
                        disclosure_epoch=owner.disclosure_epoch,
                        ttl_s=self.settings.context_ttl_s,
                        now=now,
                        user_id=owner.user_id,
                    )
                    contributors = frozenset({owner.user_id})
                    if _plan_has_history(plan):
                        contributors |= self._memory.contributors(key)
                    candidate = _WindowContext(
                        epoch=action.window_epoch,
                        owner=owner,
                        key=key,
                        continuity_token=continuity_token,
                        plan=plan,
                        contributors=contributors,
                        signal=AttemptCancelSignal(),
                        capture=capture,
                        admission=admission,
                        manual=self._policy.manual,
                    )
                    try:
                        if press is None:  # Otherwise it records since the press.
                            self._activate(capture, owner, action.after_seq)
                    except (ValueError, RuntimeError) as exc:
                        logger.info(
                            "Guild %s: Live capture refused (%s)",
                            self.guild_id,
                            type(exc).__name__,
                        )
                        ctx = None
                    else:
                        self._ctx = candidate
                        ctx = candidate
                if ctx is not None and press is not None:
                    self._next_press = None
                    ctx.preroll = press.preroll
                    if press.released:
                        ctx.released = True
                        with self._lock:
                            self._policy.release_manual(owner.user_id)
        if ctx is None:
            self._fail_open_sync(action.window_epoch)  # Drops the press as well.
            return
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
        if press is not None and press.speech is not None:
            self._on_utterance_end(ctx, speech=press.speech)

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
            self._memory.invalidate_session_id(ctx.key)
        self._teardown(ctx)
        if ctx.discard_memory:
            self._memory.wipe(ctx.key)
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
                and ctx.capture.channel_id is not None
            ):
                ctx.tasks = TaskWindow(
                    ctx.admission,
                    session,
                    ctx.capture.channel_id,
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
                )
            early, ctx.admission.early = ctx.admission.early, []
            for event in early:
                self._handle_event(event)
        # Flush pre-roll in capture order inside this synchronous step, so no
        # live chunk can interleave ahead of it.
        chunks = ctx.preroll.chunks
        preroll_count = len(chunks)
        dropped = 0
        while chunks:
            if not self._push(ctx, chunks.popleft()):
                dropped = 1 + len(chunks)
                ctx.preroll.dropped += dropped
                break
        ctx.preroll.clear()
        if ctx.ended:
            self._request_answer(ctx)
        ctx.active_at = self._clock()
        open_ms = max(0, int((ctx.active_at - self._policy.attempt_started_at) * 1000))
        logger.info(
            "Guild %s: Live window %s active session=%s open_ms=%d preroll_chunks=%d dropped_preroll=%d.",
            self.guild_id,
            ctx.epoch,
            session.session_id,
            open_ms,
            preroll_count - dropped,
            dropped,
        )
        if dropped and not ctx.fenced and not ctx.closing:
            logger.warning(
                "Guild %s: Live window %s dropped %d pre-roll chunks on push backpressure.",
                self.guild_id,
                ctx.epoch,
                dropped,
            )
            self._notify_health(
                LiveHealthNotice(
                    ctx.epoch,
                    "preroll_dropped",
                    f"dropped={dropped}",
                    user_id=ctx.owner.user_id,
                )
            )
        self._emit_status()

    async def _close_orphan(
        self, ctx: _WindowContext, session: LiveWindowSession
    ) -> None:
        quarantine = ctx.fenced or ctx.discard_memory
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
        if ctx.released:
            # Now, so that a press during the close gets a permit of its own.
            self._consent.retire_permit(ctx.owner.grant_token)
        if quarantine:
            ctx.fenced = True
            ctx.discard_memory = True
        session = ctx.session
        if session is not None and not _covers(ctx.session_gate_level, quarantine):
            ctx.session_gate_level = quarantine
            session.gate_close_sync(quarantine=quarantine)
        if _covers(ctx.gate_level, quarantine):
            return
        ctx.gate_level = quarantine
        ctx.admission.early.clear()
        if ctx.tasks and self._on_task_end:
            self._on_task_end(ctx.tasks, reason, quarantine)
        if session is None:
            # AttemptCancelSignal.cancel is thread-safe and sets flags under its
            # own lock immediately before waking the event loop.
            ctx.signal.cancel(reason, quarantine=quarantine)
        if self._next_press is None:  # It has taken the pump over.
            ctx.capture.pump.gate_close_sync()
        ctx.preroll.clear()
        tail = self._tail
        if flush_output and not (
            # Somebody else's reply, still playing because this call never spoke.
            tail is not None and tail.handle == self._output.snapshot().active_handle
        ):
            self._flush_output()

    def _start_close(self, action: CloseWindowAction) -> None:
        ctx = self._ctx
        if ctx is None or ctx.epoch != action.window_epoch:
            return
        if action.reason in ("no_speech", "no_answer"):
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
            result = await asyncio.wait_for(
                session.close(reason, quarantine=quarantine),
                self.settings.close_timeout_s,
            )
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
        ctx.admission.early.clear()
        ctx.preroll.clear()
        if self._ctx is ctx:
            # Only the current window may gate the shared pump: a superseded
            # context must never cut a newer owner's capture.
            self._ctx = None
            if self._next_press is None:
                ctx.capture.pump.gate_close_sync()
        if ctx.released:
            self._consent.retire_permit(ctx.owner.grant_token)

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
            if ctx.discard_memory:
                self._memory.wipe(ctx.key)
            else:
                self._memory.record_window_closed(
                    ctx.key,
                    result,
                    config_fingerprint=ctx.plan.config_fingerprint,
                    grant_token=ctx.continuity_token,
                    disclosure_epoch=ctx.owner.disclosure_epoch,
                    now=now,
                    user_id=ctx.owner.user_id,
                )
            self._teardown_publication_fenced(ctx)
        self._reset_output_owner_vad()
        active_s = (
            0.0 if ctx.active_at is None else (ctx.gated_at or now) - ctx.active_at
        )
        logger.info(
            "Guild %s: Live window %s settled reason=%s server=%s active_s=%.1f usage=%s "
            "pushed_chunks=%d pushed_bytes=%d dropped_preroll=%d health_errors=%d error=%s.",
            self.guild_id,
            ctx.epoch,
            result.local_reason,
            _loggable_reason(result.server_reason),
            active_s,
            result.usage_seconds,
            ctx.pushed_chunks,
            ctx.pushed_bytes,
            ctx.preroll.dropped,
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
            if isinstance(event, _TASK_EVENTS):
                if ctx.closing or not self._ready_check(ctx):
                    return
                session = ctx.session
                if session is None:
                    if ctx.admission.revoked:
                        return
                    ctx.early_size += len(str(event).encode(errors="replace"))
                    if isinstance(event, ToolBatchRequestedEvent):
                        ctx.early_size += sum(
                            len(c.arguments_json.encode(errors="replace"))
                            for c in event.calls
                        )
                    if len(ctx.admission.early) >= 64 or ctx.early_size > 32768:
                        self._revoke_window_sync(ctx, "error", True)
                    else:
                        ctx.admission.early.append(event)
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
                with self._consent.publication_lock:
                    if self._ctx is ctx and not ctx.fenced and not ctx.discard_memory:
                        self._memory.record_transcript_delta(
                            ctx.key,
                            event.role,
                            event.delta,
                            now=now,
                            speaker=(ctx.owner.user_id, ctx.continuity_token),
                        )
            case WindowHealthEvent():
                if event.kind != "unknown_event":
                    ctx.health_errors += 1
                logger.log(
                    logging.DEBUG if event.kind == "unknown_event" else logging.WARNING,
                    "Guild %s: Live health %s: %s",
                    self.guild_id,
                    event.kind,
                    event.detail,
                )
                self._notify_health(
                    LiveHealthNotice(
                        event.window_epoch,
                        event.kind,
                        event.detail,
                        user_id=ctx.owner.user_id,
                    )
                )
            case WindowClosedEvent():
                # Server-initiated close: fence locally, then settle. Remaining
                # assistant audio may finish unless this was a quarantine, but it
                # must stay revocable after the window is gone.
                handle = self._output.snapshot().active_handle
                if (
                    handle is not None
                    and not event.result.quarantined
                    # A call that never spoke must not take over the last reply.
                    and (self._tail is None or self._tail.handle != handle)
                ):
                    self._tail = _Tail(ctx.owner, ctx.contributors, handle)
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

    async def shutdown(self, *, clear_memory: bool = True) -> None:
        """Close any window, stop timers/consumers and unsubscribe from consent."""
        if self._closed:
            return
        self._consent.unsubscribe(self._on_consent_revoked_sync)
        with self._lock:
            self._policy.drop_pending_handoff()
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
            ctx.capture.pump.gate_close_sync()
            self._reset_output_owner_vad()
        if clear_memory:
            self._memory.clear_guild(self.guild_id)
        await self.wait_idle()
