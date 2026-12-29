"""One shared call per voice channel: people in it, and one connection to the AI.

Nobody owns the call. Without people a connection can only tell a result;
it then sends silence and ends by itself.

A person takes part exactly as long as the consent registry holds a "call" permit
for them. Whatever ends the permit ends the participation, in the same step.
Everything here runs on the event loop, including withdrawals.
"""

from __future__ import annotations

import asyncio
import logging
import json
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NamedTuple

from src.ai_services.events import (
    AttemptCancelSignal,
    CloseReason,
    History,
    ControlEvent,
    ReplyAudio,
    DelegationFinishedEvent,
    DelegationSearchEvent,
    DelegationStartedEvent,
    SharedCall,
    ToolBatchRequestedEvent,
    ToolCall,
    TranscriptDeltaEvent,
    WindowClosedEvent,
    WindowCloseResult,
    WindowClosingEvent,
    WindowHealthEvent,
    WindowStartedEvent,
)
from src.ai_services.interface import (
    AnnouncingSession,
    BackgroundSession,
    LiveProvider,
    PendingCreates,
    SharedCallSession,
    TaskWindowSession,
    TypedInputSession,
)
from src.ai_services.local_tools import NOT_AVAILABLE
from src.audio.call_mixer import CallMixer
from src.audio.contracts import (
    CallChunk,
    CaptureIdentity,
    OutputPort,
)
from src.bot.session.announcements import Announcement, Announcements
from src.bot.session.call_roster import CallRoster, Person, Way
from src.bot.session.call_turns import Answer, CallTurns, Progress, Claim, Evidence
from src.bot.session.conversation_memory import Conversation, ConversationMemory
from src.bot.session.call_settings import LiveWindowSettings, LiveWindowState
from src.bot.session.open_errors import classify_open_error, transient_open_error
from src.bot.session.notices import wake_word_name
from src.bot.session.show_text import PendingPosts, Replies, TextChannel, outputs
from src.bot.tasks.task_board import TaskBoard, TaskDecision
from src.core.consent import ConsentGrant, ConsentRegistry
from src.config.config import Config
from src.exceptions import AIConnectionError, ConfigurationError
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected, safe_code

logger = get_logger(__name__)

CHUNK_MS = 40
COST_INTERVAL_S = 900
TROUBLE_AFTER_S = 1.0  # An error that ends the call does so sooner than this.
BLAME_WITHIN_S = 10.0  # A later end has another cause.
RETRY_DELAYS_S = (1.0, 2.0, 4.0)
STABLE_S = 30.0
PROGRESS_INTERVAL_S = 2.0
ANSWER_GAP_S = 3.0
VISIT_S = 60.0
RENEW_BY_S = 2.0  # Stop waiting for quiet this far ahead of a known expiry.

# A known refusal ends the call. Unknown codes get the same three tries as a drop.
_FINAL = {
    "auth",
    "unauthenticated",
    "authentication_error",
    "invalid_api_key",
    "permission_denied",
    "not_found",
    "model_not_found",
    "invalid_model",
    "resource_exhausted",
    "insufficient_quota",
    "credit_balance_exhausted",
    "rate_limited",
    "rate_limit_exceeded",
    "slow_down",
    "config",
    "invalid_argument",
    "failed_precondition",
    "responses_validation_failed",
    "storage",
    "content",
    "content_policy_violation",
    "invalid_request_error",
    "unknown_parameter",
    "immutable_field_update",
}

# How joining went. Everything but "joined" and "again" means: not in the call.
# "ending": the last connection is stuck, and there is never a second one.
type Outcome = Literal[
    "joined", "again", "failed", "ending", "left", "absent", "denied", "no_capture"
]

# Somebody wanted it. For all other reasons, whoever still waits to join is told that
# it failed.
_ON_PURPOSE: frozenset[CloseReason] = frozenset(
    {"user_hangup", "consent_revoked", "member_left", "channel_moved", "disconnect"}
)


class WakeWord(NamedTuple):
    """What the detector knows about the word that somebody said to join."""

    ear_token: int  # Their 👂: the permit ends with it.
    after_seq: int | None = None  # What they said after this counts too.
    arrival_at: float | None = None


class Participant(NamedTuple):
    user_id: int
    name: str
    way: Way
    connected: bool  # The AI hears them now. False while a connection opens.


class PersonLeft(NamedTuple):
    person: Participant
    reason: CloseReason
    idle_s: float
    no_reply_s: float


class CallFailed(NamedTuple):
    """The call is over for everybody, and nobody asked for it."""

    category: str
    opened: bool
    code: str | None = None  # The vendor's own, if it refused to open.
    tries: int = 0


class SpeechLost(NamedTuple):
    """Some of the speech captured while connecting no longer fits."""


class ToolFailed(NamedTuple):
    """A request may never have reached the board."""


@dataclass(frozen=True, slots=True, eq=False)
class CostReminder:
    seconds: int


class CallTrouble(NamedTuple):
    """The vendor reported an error, and the call goes on."""

    code: str


type CallNotice = (
    PersonLeft | CallFailed | CostReminder | CallTrouble | SpeechLost | ToolFailed
)


@dataclass(frozen=True, slots=True)
class CallStatus:
    state: LiveWindowState
    people: tuple[Participant, ...]
    window_epoch: int
    reconnecting: bool = False
    announcing: bool = False
    progress: Progress | None = None


@dataclass(slots=True, eq=False)
class _Visit:
    item: Announcement
    since: float
    conn: _Connection | None
    sent: bool = False
    quiet_since: float | None = None


class _Waiter(NamedTuple):
    outcome: asyncio.Future[Outcome]
    success: Outcome


@dataclass(slots=True, eq=False)
class _Connection:
    epoch: int
    conversation: Conversation
    history: History
    turns: CallTurns
    signal: AttemptCancelSignal = field(default_factory=AttemptCancelSignal)
    session: SharedCallSession | None = None
    close_reason: CloseReason | None = None
    quarantine: bool = False
    ended: CloseReason | None = None  # The vendor hung up before we had the session.
    active_since: float | None = None
    expires_at: float | None = None
    failure: str | None = None  # Why it did not open, if the provider knows.
    error: tuple[str, float] | None = None  # The vendor's last code, and when.
    # Since when each code came up, None once it was told.
    troubles: dict[str, float | None] = field(default_factory=dict)
    overdue: bool = False  # It should be gone by now, and is not.
    posts: PendingPosts = field(default_factory=PendingPosts)
    # Ending a stay invalidates pending messages, even from a listener without a mic.
    typists: dict[int, object] = field(default_factory=dict)
    writing: Announcement | None = None
    last_question: str | None = None
    opening_notes: list[str] = field(default_factory=list, repr=False)

    def stop_typing(self, user_id: int) -> None:
        if token := self.typists.pop(user_id, None):
            self.turns.stop(token)

    def recent_error(self, now: float) -> str | None:
        if self.error and now - self.error[1] <= BLAME_WITHIN_S:
            return self.error[0]
        return None

    @property
    def closing(self) -> bool:
        return self.close_reason is not None

    @property
    def state(self) -> LiveWindowState:
        if self.closing:
            return LiveWindowState.CLOSING
        opening = self.active_since is None
        return LiveWindowState.OPENING if opening else LiveWindowState.ACTIVE


@dataclass(slots=True, eq=False)
class _Capture:
    mixer: CallMixer
    reader_epoch: int
    task: asyncio.Task[None] | None = None


def _failure(task: asyncio.Task[Any]) -> BaseException | None:
    return asyncio.CancelledError() if task.cancelled() else task.exception()


def _participant(person: Person, connected: bool) -> Participant:
    return Participant(person.user_id, person.name, person.way, connected)


class LiveCall:
    def __init__(
        self,
        *,
        guild_id: int,
        channel_id: int,
        provider: LiveProvider,
        output: OutputPort,
        consent: ConsentRegistry,
        memory: ConversationMemory,
        is_member_present: Callable[[int], bool],
        link_ok: Callable[[], bool],
        settings: LiveWindowSettings | None = None,
        news: Announcements,
        may_visit: Callable[[], bool],
        has_access: Callable[[int], bool],
        on_access_lost: Callable[[int], object],
        tick_interval_s: float | None = 0.5,
        on_status_change: Callable[[CallStatus], None] | None = None,
        on_notice: Callable[[CallNotice], None] | None = None,
        on_capture_lost: Callable[[int], None] | None = None,
        on_join: Callable[[int], None] | None = None,
        on_voice_leave: Callable[[int, CloseReason], object] | None = None,
        on_sound: Callable[[Participant | Literal["end", "fail", "question"]], None]
        | None = None,
        board: TaskBoard | None = None,
        admission: object | None = None,
        text_channel: TextChannel | None = None,
    ) -> None:
        self.provider = provider
        self.settings = settings or LiveWindowSettings.from_config()
        self._call = SharedCall(guild_id, channel_id)
        self._output = output
        self._consent = consent
        self._memory = memory
        self._is_member_present = is_member_present
        self._link_ok = link_ok
        self._clock = news.clock
        self._news = news
        self._may_visit = may_visit
        self._has_access = has_access
        self._on_access_lost = on_access_lost
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._tick_interval_s = tick_interval_s
        self._ticker: asyncio.Task[None] | None = None
        self._on_status_change = on_status_change
        self._on_notice = on_notice
        self._on_sound = on_sound
        self._on_join = on_join
        self._on_voice_leave = on_voice_leave or self.stop_user
        self._ever_active = False
        self._first_attempted = False
        self._on_capture_lost = on_capture_lost  # Gets the reader's epoch.
        self._board = board
        self._admission = (
            admission if admission is not None else board.admission if board else None
        )
        self._text_channel = text_channel
        self._visit: _Visit | None = None
        news.on_ear_off = self._check_visit
        news.on_background = self._background
        self._last_status: CallStatus | None = None
        self._next_progress = 0.0
        self._roster = CallRoster(
            word_idle_s=self.settings.idle_timeout_s,
            button_idle_s=self.settings.button_idle_s,
            no_reply_s=self.settings.no_reply_s,
            button_no_reply_s=self.settings.button_no_reply_s,
            min_speech_s=self.settings.min_speech_s,
        )
        self._capture: _Capture | None = None
        self._identities: dict[int, CaptureIdentity] = {}
        self._waiting: dict[int, list[_Waiter]] = {}
        self._leaving: dict[int, CloseReason] = {}
        # What people said while there was no connection to send it to.
        self._kept: deque[CallChunk] = deque(
            maxlen=max(1, self.settings.preroll_max_ms // CHUNK_MS)
        )
        self._lost_speech = False
        self._conn: _Connection | None = None
        self._retry_at: float | None = None
        self._tries = 0
        self._epoch = 0
        self._anybody_speaks = False
        self._connected_s = 0.0
        self._billing_since: float | None = None
        self.reminder: CostReminder | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._notices: deque[CallNotice] = deque()
        self._publishing = False
        self._changing_provider = False  # Wait for disposal, including pending creates.
        self._stopping = False  # Nothing new begins.
        self._closed = False
        self._shutdown_task: asyncio.Task[None] | None = None
        consent.subscribe(self._on_permit_ended_sync)

    # ============================================================ queries
    @property
    def state(self) -> LiveWindowState:
        conn = self._conn
        if conn is not None:
            return conn.state
        # Between attempts there is still a call.
        return LiveWindowState.OPENING if self._roster else LiveWindowState.STANDBY

    @property
    def has_capture(self) -> bool:
        return self._capture is not None

    @property
    def status(self) -> CallStatus:
        active = self.state is LiveWindowState.ACTIVE
        return CallStatus(
            self.state,
            tuple(_participant(p, self.hears(p.user_id)) for p in self._roster),
            self._epoch,
            bool(self._roster)
            and not active
            and (
                self._retry_at is not None
                or self._tries > 0
                or any(p.connected for p in self._roster)
            ),
            announcing=self._visit is not None,
            progress=self._conn.turns.progress(self._clock())
            if active and self._conn
            else None,
        )

    def hears(self, user_id: int) -> bool:
        """Recheck at the time a cue or a delayed answer actually goes out."""
        capture, person = self._capture, self._roster.get(user_id)
        return (
            self.state is LiveWindowState.ACTIVE
            and person is not None
            and person.connected
            and capture is not None
            and self._link_ok()
            and self._is_member_present(user_id)
            and capture.mixer.hears(user_id, self._identities[user_id].grant_token)
        )

    def __contains__(self, user_id: object) -> bool:
        return user_id in self._roster

    # ============================================================ capture
    def attach_capture(
        self,
        mixer: CallMixer,
        *,
        reader_epoch: int,
    ) -> None:
        """Use this reader's mixer. Its owner closes it."""
        self.detach_capture()
        if self._stopping:
            return
        capture = _Capture(mixer, reader_epoch)
        capture.task = self._loop.create_task(self._consume(capture))
        self._capture = capture
        if self._ticker is None and self._tick_interval_s is not None:
            self._ticker = self._loop.create_task(self._tick_loop())

    def detach_capture(self) -> None:
        """Nobody can be heard any more, so nobody is in the call."""
        self._everybody_leaves("voice_lost")
        capture, self._capture = self._capture, None
        if capture is not None and capture.task is not None:
            self._track(capture.task)
            if capture.task is not asyncio.current_task():
                capture.task.cancel()

    async def _consume(self, capture: _Capture) -> None:
        """Until the reader ends, which also ends the call: nobody is heard any more."""
        try:
            while self._capture is capture:
                chunk = await capture.mixer.chunks.get()
                if self._capture is capture:
                    self._on_chunk(chunk)
        except asyncio.QueueShutDown:
            pass
        except Exception as exc:
            log_unexpected(logger, "Shared call: listening failed", exc=exc)
        if self._capture is capture and not self._stopping:
            logger.warning("Shared call: the voice reader ended.")
            self.detach_capture()
            self._tell(self._on_capture_lost, capture.reader_epoch)

    def _on_chunk(self, chunk: CallChunk) -> None:
        self.recheck_access()
        if not self._link_ok():
            return
        now, conn = self._clock(), self._conn
        with self._consent.publication_lock:
            chunk, permits = self._permitted(chunk)
            speaking = {permits[token] for token in chunk.speaking}
            # The VAD goes on for a while after a click. Sound must be there too.
            sounding = {permits[token] for token, _ in chunk.voices}
            self._roster.heard(speaking & sounding, CHUNK_MS / 1000, now)
            if conn and not conn.closing:
                conn.turns.evidence(chunk.spoken_at)
            if conn is not None and conn.state is LiveWindowState.ACTIVE:
                sent = self._send(conn, chunk)
            else:
                self._keep(chunk)
                sent = True
        self._anybody_speaks = bool(speaking)
        if not sent:
            self._replace("error", CallFailed("stalled", True))

    def _keep(self, chunk: CallChunk) -> None:
        # Never displace words with silence during a long pause.
        full = len(self._kept) == self._kept.maxlen
        if not self._roster or (not chunk.voices and (not self._kept or full)):
            return
        if full and self._kept[0].voices and not self._lost_speech:
            self._lost_speech = True
            self._notify(SpeechLost())
        self._kept.append(chunk)

    def _permitted(self, chunk: CallChunk) -> tuple[CallChunk, dict[int, int]]:
        """Only the voices that may be sent now, and whose they are."""
        calls = self._consent.snapshot.calls.values()
        permits = {p.token: p.user_id for p in calls if p.user_id in self._roster}
        for token in {t for t, _ in chunk.voices} | chunk.speaking:
            if token not in permits:
                chunk = chunk.without(token)
        return chunk, permits

    def _send(self, conn: _Connection, chunk: CallChunk) -> bool:
        """The only path to the vendor. The caller holds `publication_lock`."""
        assert conn.session is not None
        chunk, _ = self._permitted(chunk)
        if not conn.session.push(chunk):
            return False
        if any(token in chunk.speaking for token, _ in chunk.voices):
            conn.turns.heard(CHUNK_MS)
        return True

    def _forget_speech(self) -> None:
        self._kept.clear()
        self._lost_speech = False
        self._anybody_speaks = False
        self._roster.forget_speech()

    # =============================================================== people
    def join(
        self, user_id: int, name: str, word: WakeWord | None = None
    ) -> asyncio.Future[Outcome]:
        """Hear this person from now on. The result says when they really are in.

        Without a `word` they clicked the button, which does not depend on their 👂.
        """
        capture = self._capture
        if self._stopping or capture is None:
            return self._answer("no_capture")
        if not self._is_member_present(user_id):
            return self._answer("absent")
        if self._conn is not None and self._conn.overdue:
            return self._answer("ending")
        with self._consent.publication_lock:
            permit = self._consent.join_call(
                user_id,
                ear_token=word.ear_token if word else None,
                called=word is not None,
            )
            if permit is None:
                return self._answer("denied")
            if user_id not in self._roster:
                identity = self._identity(capture, permit)
                try:
                    capture.mixer.add(
                        identity, after_seq=word.after_seq if word else None
                    )
                except (ValueError, RuntimeError) as exc:
                    logger.warning("Shared call: no lane (%s).", type(exc).__name__)
                    self._consent.leave_call_sync(user_id)
                    # What they said before `/clear`, for example, calls nobody.
                    stale = word is not None and isinstance(exc, ValueError)
                    return self._answer("denied" if stale else "no_capture")
                self._identities[user_id] = identity
            way: Way = "word" if word else "button"
            self._roster.join(
                user_id,
                name,
                way,
                self._clock(),
                self._board.settings.current if self._board else None,
            )
            self._news.joined(user_id, word.ear_token if word else None)
            self._tell(self._on_join, user_id)
            # Adopt only after the lane and permit are both ours. An unsent
            # item stays queued; an in-flight write still owns its claim.
            visit, self._visit = self._visit, None
            if visit and visit.sent:
                self._news.done(visit.item, "sent")
        capture.mixer.set_running(True)
        outcome: asyncio.Future[Outcome] = self._loop.create_future()
        person = self._roster.get(user_id)
        success = "again" if person is not None and person.connected else "joined"
        self._waiting.setdefault(user_id, []).append(_Waiter(outcome, success))
        self._ensure_connection()
        if word:
            self.wake_in_call(user_id, permit.token, word.arrival_at)
        if self.state is LiveWindowState.ACTIVE and self._check_listeners():
            self._confirm_joins()
        self._emit_status()
        return outcome

    def button_limit(self, uid: int) -> float:
        person = self._roster.get(uid)
        return person.idle_s if person else self.settings.button_idle_s

    def wake_in_call(self, uid: int, token: int, arrival_at: float | None) -> None:
        """A call-only detection cannot grant an ear, join or splice pre-roll."""
        permit = self._consent.snapshot.calls.get(uid)
        person = self._roster.get(uid)
        if not permit or permit.token != token or not person:
            return
        now = self._clock()
        self._roster.join(
            uid,
            person.name,
            person.way,
            now,
            self._board.settings.current if self._board else None,
        )
        conn = self._conn
        if conn and not conn.closing and arrival_at is not None:
            conn.turns.wake(uid, token, now, arrival_at)

    def _answer(self, outcome: Outcome) -> asyncio.Future[Outcome]:
        future: asyncio.Future[Outcome] = self._loop.create_future()
        future.set_result(outcome)
        return future

    def _identity(self, capture: _Capture, permit: ConsentGrant) -> CaptureIdentity:
        return CaptureIdentity(
            reader_epoch=capture.reader_epoch,
            user_id=permit.user_id,
            consent_source="call",
            grant_token=permit.token,
            captured_at=time.monotonic(),
            seq=0,
        )

    def _may_hear(self, uid: int) -> bool:
        return self._is_member_present(uid) and self._has_access(uid)

    def recheck_access(self) -> None:
        """Also fence non-mic typists and pending delegations while disconnected."""
        users = set(self._identities)
        conn = self._conn
        if conn:
            users.update(conn.typists)
            users.update(conn.turns.senders())
            for wait in conn.turns.waits.values():
                if wait.fresh:
                    users.update(wait.users)
        for uid in users:
            if not self._has_access(uid):
                if conn:
                    conn.turns.invalidate()
                self._on_access_lost(uid)

    def _check_listeners(self) -> bool:
        """Revalidate before opening, and again before sending kept voices."""
        self.recheck_access()
        capture = self._capture
        # Discord can change voice servers without leaving the channel.
        # A momentary disconnect blocks publication; on_voice_lost ends the call.
        if self._stopping or capture is None or not self._link_ok():
            return False
        for person in self._roster:
            uid = person.user_id
            if not self._is_member_present(uid):
                self.stop_user(uid, "member_left")
            elif not capture.mixer.hears(uid, self._identities[uid].grant_token):
                self.stop_user(uid, "error")
        return bool(self._roster)

    def _confirm_joins(self, *, new_connection: bool = False) -> None:
        """Tell whoever waits that they are in, once they really are."""
        if self._roster and self._billing_since is None:
            self._billing_since = self._clock()
        reconnecting = new_connection and self._ever_active
        if self._roster:
            self._ever_active = True
        if reconnecting:
            self._loop.call_soon(self._ready, tuple(self._roster), self._conn)
        new = any(not person.connected for person in self._roster)
        for person in self._roster:
            if not person.connected and not reconnecting:
                self._loop.call_soon(self._ready, (person,), self._conn)
            person.connected = True
            self._resolve(person.user_id)
        conn = self._conn
        if (
            new
            and conn
            and self._board
            and self.provider.capabilities.announces_results
        ):
            playing = self._output.snapshot().speech_state != "idle"
            self._board.remind(
                self._news, conn.signal, conn.last_question if playing else None
            )

    def _ready(self, people: tuple[Person, ...], conn: _Connection | None) -> None:
        if self._conn is conn:
            for person in people:
                if (
                    person.cue
                    and self._roster.get(person.user_id) is person
                    and self.hears(person.user_id)
                ):
                    self._tell(self._on_sound, _participant(person, True))
                    break

    def _resolve(self, user_id: int, outcome: Outcome | None = None) -> None:
        """Answer everybody who waits for this person. None: it worked."""
        for waiter in self._waiting.pop(user_id, ()):
            if not waiter.outcome.done():
                waiter.outcome.set_result(outcome or waiter.success)

    def stop_user(self, user_id: int, reason: CloseReason = "user_hangup") -> bool:
        """This person is out at once. False if they were not in the call."""
        self._check_visit()
        if user_id not in self._roster:
            if self._conn:
                self._conn.stop_typing(user_id)
            return False
        self._leaving[user_id] = reason
        self._consent.leave_call_sync(user_id)
        return True

    def _everybody_leaves(self, reason: CloseReason) -> None:
        self._end_visit(reason)
        for person in self._roster:
            self.stop_user(person.user_id, reason)

    def _on_permit_ended_sync(self, grant: ConsentGrant) -> None:
        """The registry's listener: under its lock, without an await.

        An error here makes the session end everything, which is right for a
        withdrawal from another thread: playback could not be stopped at once.
        """
        if grant.source != "call" or self._closed:
            return
        if threading.get_ident() != self._loop_thread:
            raise RuntimeError("A call permit must end on the event loop")
        user_id, token = grant.user_id, grant.token
        identity = self._identities.get(user_id)
        if identity is None or identity.grant_token != token:
            return
        if self._conn:
            self._conn.stop_typing(user_id)
        del self._identities[user_id]
        person = self._roster.leave(user_id)
        reason = self._leaving.pop(user_id, "consent_revoked")
        self._kept = deque(
            (chunk.without(token) for chunk in self._kept), self._kept.maxlen
        )
        conn = self._conn
        if conn is not None and conn.session is not None:
            conn.session.drop_voice_sync(token)
        if not self._roster:
            self._ever_active = False
            self._first_attempted = False
            self.reminder = None
            self._tries, self._retry_at = 0, None
            self._forget_speech()
            self._close(reason, cue=bool(person and person.cue))
            self._connected_s = 0
            if self._capture is not None:
                self._capture.mixer.set_running(False)
        self._resolve(user_id, "left" if reason in _ON_PURPOSE else "failed")
        if person is not None and person.connected:
            self._notify(
                PersonLeft(
                    _participant(person, True), reason, person.idle_s, person.no_reply_s
                )
            )
        self._emit_status()

    # =========================================================== connection
    def _replace(self, reason: CloseReason, failure: CallFailed | None = None) -> None:
        """Retire this connection. Only _ensure_connection can open the next.

        Clearing forgets history without changing the retry count or delay.
        """
        if self._visit:
            self._end_visit(reason)
            return
        now, conn = self._clock(), self._conn
        if (
            conn
            and not conn.closing
            and conn.active_since is not None
            and now - conn.active_since >= STABLE_S
        ):
            self._tries = 0
        if failure is not None:
            cause = failure.category
            if cause == "connection" and failure.code:
                cause = safe_code(failure.code, "error")
            if cause.lower() in _FINAL or self._tries >= len(RETRY_DELAYS_S):
                self._fail(failure)
                return
            delay = RETRY_DELAYS_S[self._tries]
            if reason == "expired" and not self._tries:
                delay = 0.0  # A planned restart, not a broken connection.
            self._retry_at = now + delay
            logger.info(
                "Shared call: reconnecting after %s, try %d.", cause, self._tries + 1
            )
        self._close(reason, quarantine=reason == "cleared")
        self._ensure_connection()
        self._emit_status()

    @property
    def _wanted(self) -> bool:
        return bool(self._roster) or self._visit is not None

    def _can_connect(self, conn: _Connection) -> bool:
        if conn.closing or self._stopping or self._conn is not conn:
            return False
        if visit := self._visit:
            return (
                visit.conn is conn
                and self._may_visit()
                and self._audience(visit.item)
                and self._news.valid(visit.item)
                and self._clock() - visit.since < VISIT_S
            )
        return self._check_listeners()

    def _ensure_connection(self, *, repeat_for: frozenset[int] = frozenset()) -> None:
        """The last one closes completely first."""
        if (
            self._changing_provider
            or self._stopping
            or not self._wanted
            or self._conn is not None
        ):
            return
        if self._retry_at is not None and self._clock() < self._retry_at:
            return
        conversation = self._memory.current
        self._epoch += 1
        turns = CallTurns(self.settings.min_speech_s)
        self._conn = conn = _Connection(
            self._epoch, conversation, conversation.begin(), turns
        )
        if self._visit:
            self._visit.conn = conn
        if self._capture and self._first_attempted:
            # A detector result from the previous socket (or the gap) may
            # never identify a speaker on the new one.
            for person in self._roster:
                self._capture.mixer.ingress.forget_wake(person.user_id)
        self._spawn(self._open(conn, repeat_for), "call-open")

    async def _open_session(
        self, conn: _Connection, repeat_for: frozenset[int]
    ) -> None:
        if not self._can_connect(conn):
            self._gone(conn)
            return
        if repeat_for and not any(
            i.grant_token in repeat_for for i in self._identities.values()
        ):
            raise AIConnectionError("Original call permits ended")
        session = await self.provider.open_window(
            window_epoch=conn.epoch,
            history=conn.history,
            output=self._output,
            events=lambda event: self._on_event(conn, event),
            owner=self._call,
            cancel_signal=conn.signal,
            on_ready_check=lambda: (
                self._can_connect(conn)
                if self._visit
                else not conn.closing and not self._stopping
            ),
        )
        if not isinstance(session, SharedCallSession):
            await session.close("error")  # It is paid for: do not leak it.
            raise ConfigurationError("This model cannot hold a shared call")
        # No await from here on. The session already runs: its first events need to find
        # it, and its writer must find what was said meanwhile.
        conn.session = session
        if conn.closing:  # It came up although we had cancelled it.
            session.gate_close_sync(quarantine=conn.quarantine)
            self._spawn(self._finish(conn), "call-close")
        elif conn.ended:
            self._ended_by_vendor(conn, conn.ended)
        else:
            self._connected(conn)

    def _connected(self, conn: _Connection) -> None:
        if not self._can_connect(conn):
            self._end_visit("voice_lost")
            return
        with self._consent.publication_lock:
            kept = len(self._kept)
            while self._kept:
                if not self._send(conn, self._kept[0]):
                    self._replace("error", CallFailed("stalled", True))
                    return
                self._kept.popleft()
        conn.active_since = self._clock()
        for text in conn.opening_notes:
            self._background(conn.conversation, text)
        conn.opening_notes.clear()
        self._lost_speech = False
        logger.info("Shared call %s active, kept_chunks=%d.", conn.epoch, kept)
        self._confirm_joins(new_connection=True)
        self._emit_status()

    async def _open(self, conn: _Connection, repeat_for: frozenset[int]) -> None:
        # Automatic first retries have already waited and verified cleanup.
        if not repeat_for and isinstance(self.provider, PendingCreates):
            try:
                async with asyncio.timeout(min(5, self.settings.close_timeout_s)):
                    await self.provider.wait_for_pending_creates(conn.signal)
            except Exception:
                if not conn.closing:
                    self._fail(CallFailed("timeout", False))
                self._gone(conn)
                return
        if not self._can_connect(conn):
            self._gone(conn)
            return
        if self._retry_at is not None:
            self._tries += 1
            self._retry_at = None
        first = (
            bool(self._roster)
            and not self._first_attempted
            and not self._tries
            and not self._ever_active
        )
        if self._roster:
            self._first_attempted = True
        original = (
            frozenset(i.grant_token for i in self._identities.values())
            if first
            else frozenset()
        )
        opening = self._loop.create_task(self._open_session(conn, repeat_for))
        try:
            await self._wait_for(opening, conn, self.settings.open_timeout_s)
        except asyncio.CancelledError:
            opening.cancel()
            await asyncio.gather(opening, return_exceptions=True)
            self._gone(conn)
            raise
        if (exc := _failure(opening)) is None:
            return
        if conn.session is not None:  # It is open, and we failed to use it.
            log_unexpected(logger, "Shared call %s failed", conn.epoch, exc=exc)
            self._fail(CallFailed("error", True))
            return
        retry = False
        if (
            first
            and not conn.closing
            and not conn.failure
            and transient_open_error(exc)
        ):
            retry = True
            if isinstance(self.provider, PendingCreates):
                try:
                    async with asyncio.timeout(min(5, self.settings.close_timeout_s)):
                        retry = await self.provider.wait_for_pending_creates(
                            conn.signal
                        )
                except Exception:
                    retry = False
            retry = (
                retry
                and self._can_connect(conn)
                and any(i.grant_token in original for i in self._identities.values())
            )
        asked = conn.closing or self._visit is not None
        self._gone(conn)
        if retry and not asked:
            self._ensure_connection(repeat_for=original)
            return
        if not asked:
            category = conn.failure or classify_open_error(exc)
            logger.warning(
                "Shared call %s failed to open: %s category=%s.",
                conn.epoch,
                type(exc).__name__,
                category,
            )
            code = exc.code if isinstance(exc, AIConnectionError) else None
            failure = CallFailed(category, False, code)
            if self._tries or any(p.connected for p in self._roster):
                self._replace("error", failure)
            else:
                self._fail(failure)

    async def _wait_for(
        self, task: asyncio.Task[Any], conn: _Connection, limit: float
    ) -> None:
        """Wait to the end, but let nobody wait for it longer than `limit`.

        Until it ends the connection may still exist, so it keeps its place: there is
        never a second one next to it.
        """
        done, _ = await asyncio.wait({task}, timeout=limit)
        if not done:
            logger.warning("Shared call %s: %s is late.", conn.epoch, conn.state.value)
            self._overdue(conn, "timeout")
            await asyncio.wait({task})

    def _overdue(self, conn: _Connection, category: str) -> None:
        conn.overdue = True
        if self._conn is conn and (self._roster or self._visit):
            self._fail(CallFailed(category, False))

    def _close(
        self, reason: CloseReason, *, quarantine: bool = False, cue: bool | None = None
    ) -> None:
        """End the connection. People who are still in get a new one.

        On one that closes already, `quarantine` still makes it the hard way.
        """
        if self._billing_since is not None:
            if cue is None:
                cue = any(p.cue for p in self._roster)
            if cue:
                self._loop.call_soon(self._tell, self._on_sound, "end")
            self._connected_s += self._clock() - self._billing_since
            self._billing_since = None
        self._output.flush()
        conn = self._conn
        if conn is None or (conn.closing and (conn.quarantine or not quarantine)):
            return
        begun = conn.closing
        conn.close_reason = conn.close_reason or reason
        conn.quarantine = quarantine
        self._news.disconnected(conn.signal)
        conn.turns.waits.clear()
        conn.posts.cancel()
        if conn.session is None:
            conn.signal.cancel(reason, quarantine=quarantine)
            return
        conn.session.gate_close_sync(quarantine=quarantine)
        if not begun:
            self._spawn(self._finish(conn), "call-close")

    async def _finish(self, conn: _Connection) -> None:
        session = conn.session
        assert session is not None
        reason = conn.close_reason or "error"
        closing = self._loop.create_task(
            session.close(reason, quarantine=conn.quarantine)
        )
        try:
            await self._wait_for(closing, conn, self.settings.close_timeout_s)
        except asyncio.CancelledError:
            closing.cancel()
            raise
        if (exc := _failure(closing)) is None:
            result = closing.result()
        else:
            log_unexpected(logger, "Shared call %s: close failed", conn.epoch, exc=exc)
            self._overdue(conn, "connection")
            result = WindowCloseResult(
                session_id=session.session_id,
                local_reason=reason,
                server_reason=None,
                finalized=False,
                quarantined=conn.quarantine,
                usage_seconds=None,
                error=type(exc).__name__,
            )
        self._settle(conn, result)

    def _settle(self, conn: _Connection, result: WindowCloseResult) -> None:
        if self._conn is not conn:
            return
        conn.conversation.settle(result)
        logger.info(
            "Shared call %s settled reason=%s finalized=%s usage=%s.",
            conn.epoch,
            result.local_reason,
            result.finalized,
            result.usage_seconds,
        )
        # A final refusal can cross our request to renew.
        if result.server_reason == "content" and self._retry_at is not None:
            self._fail(CallFailed("content", True))
        self._gone(conn)

    def _gone(self, conn: _Connection) -> None:
        """Nothing is left of this connection, so another one may open."""
        if self._conn is not conn:
            return
        if self._visit and self._visit.conn is conn:
            self._end_visit("error")
        stats = self._output.take_playback_stats()
        logger.info(
            "Playback max_queued_ms=%.0f dropped_ms=%.0f skipped_silence_ms=%.0f",
            stats.max_queued_ms,
            stats.dropped_ms,
            stats.skipped_silence_ms,
        )
        asked = conn.closing
        self._news.disconnected(conn.signal)
        self._conn = None
        if asked:
            self._ensure_connection()
        self._emit_status()

    def _fail(self, failure: CallFailed) -> None:
        """We cannot go on. Everybody is out, and they are told why."""
        if self._visit:
            self._end_visit("error")
            return
        if not self._ever_active and any(p.cue for p in self._roster):
            self._loop.call_soon(self._tell, self._on_sound, "fail")
        tries = self._tries
        self._everybody_leaves("error")
        self._notify(failure._replace(tries=tries))

    # =============================================================== events
    def _on_event(self, conn: _Connection, event: ControlEvent) -> None:
        if threading.get_ident() != self._loop_thread:
            self._loop.call_soon_threadsafe(self._on_event, conn, event)
            return
        session = conn.session
        if (
            event.window_epoch != conn.epoch
            or self._conn is not conn
            or (session is not None and event.socket_epoch != session.socket_epoch)
        ):
            return
        match event:
            case TranscriptDeltaEvent():
                self._record(conn, event)
            case WindowStartedEvent():
                conn.expires_at = event.expires_at_mono
            case WindowClosingEvent() if session is None:
                conn.ended = event.reason
                self._end_visit(event.reason)
            case WindowClosedEvent() if session is None:
                conn.ended = event.result.local_reason
                self._end_visit(event.result.local_reason)
            case WindowClosingEvent():
                if not conn.closing:
                    self._ended_by_vendor(conn, event.reason)
            case WindowClosedEvent():
                if not conn.closing:
                    self._ended_by_vendor(conn, event.result.local_reason)
                self._settle(conn, event.result)
            case WindowHealthEvent():
                detail = safe_code(event.detail, "error") if event.detail else ""
                if event.kind == "open_failed":
                    conn.failure = detail
                elif event.kind == "error" and not self._visit:
                    now, code = self._clock(), detail or "error"
                    # A socket error after a refusal must not make us retry it.
                    previous = conn.recent_error(now) or ""
                    if code.lower() in _FINAL or previous.lower() not in _FINAL:
                        conn.error = code, now
                    if len(conn.troubles) < 5:  # Enough to tell in one call.
                        conn.troubles.setdefault(code, now)
                known = event.kind != "unknown_event"
                logger.log(
                    logging.WARNING if known else logging.DEBUG,
                    "Shared call health %s: %s",
                    event.kind,
                    detail,
                )
            case _ if conn.closing:
                pass
            case ReplyAudio():
                if conn.turns.reply.receive(
                    event, self._clock(), self._roster, commentary=conn.turns.commentary
                ):
                    conn.turns.wakes.clear()
            case DelegationStartedEvent():
                self._interaction(conn)
                targets = self._board.targets() if self._board else {}
                conn.turns.start(
                    event,
                    self._clock(),
                    targets,
                    frozenset(self._consent.snapshot.calls),
                )
            case DelegationSearchEvent():
                conn.turns.search(event)
                self._emit_status()
            case DelegationFinishedEvent():
                if event.status == "failed" and self._roster:
                    self._notify(ToolFailed())
                conn.turns.finish(event)
                self._emit_status()
            case ToolBatchRequestedEvent():
                if isinstance(session, TaskWindowSession):
                    self._tools(conn, session, event)
            case _:
                pass

    def _interaction(self, conn: _Connection) -> None:
        if not conn.turns.commentary:
            for person in self._roster.recent():
                person.alone_s, person.alone_at = 0, self._clock()

    def _leave(self, conn: _Connection, call: ToolCall, proof: Evidence) -> str:
        try:
            valid = json.loads(call.arguments_json) == {}
        except (TypeError, ValueError, RecursionError):
            valid = False
        if not call.call_id or call.call_id in conn.turns.leave_ids or not valid:
            proof = "missing"
        conn.turns.leave_ids.add(call.call_id)
        if isinstance(proof, Claim):
            uid = proof.user_id
            permit = self._consent.snapshot.calls.get(uid)
            person = self._roster.get(uid)
            if permit and permit.token == proof.token and person:
                self._on_voice_leave(uid, "user_hangup")
                logger.info("Voice leave: success delay_s=%.2f", proof.delay_s)
                name = json.dumps(person.name, ensure_ascii=False)
                return f"Participant {name} left. Confirm by name in one sentence."
            proof = "expired"
        logger.info("Voice leave: %s", proof)
        return f"Could not identify the speaker. Ask them to say “{wake_word_name()}, 没你事了” or press Leave."

    def _tools(
        self,
        conn: _Connection,
        session: TaskWindowSession,
        event: ToolBatchRequestedEvent,
    ) -> None:
        """Local jobs share the delegation's speech. Text only needs a live call."""

        def current() -> bool:
            return (
                self._conn is conn
                and not conn.closing
                and not self._stopping
                and session.socket_epoch == event.socket_epoch
            )

        if not current():
            return
        now = self._clock()
        atomic: Evidence = "missing"
        if event.atomic:
            self._interaction(conn)
            atomic = conn.turns.snapshot(now)
        cancel = any(c.name == "cancel_task" for c in event.calls)
        conflict = cancel and sum(c.name != "read_task" for c in event.calls) > 1
        leave_result = ""
        for call in () if conflict else event.calls:
            if call.name == "leave_call":
                proof = (
                    atomic
                    if event.atomic
                    else conn.turns.take_claim(
                        event.delegation_id, now, self.settings.delegation_max_wait_s
                    )
                )
                leave_result = self._leave(conn, call, proof)
                break
        heard = self._check_listeners()
        if not current():
            return
        key = event.delegation_id
        wait = conn.turns.waits.get(key) if key else None
        if cancel and wait:
            wait = (
                conn.turns.unspent(wait)
                if now - wait.since < self.settings.delegation_max_wait_s
                else None
            )
        # A mixed voice cannot tell us which participant made the request.
        users = set(self._consent.snapshot.calls)
        if wait:
            users.update(wait.users)
        allowed = heard and all(map(self._has_access, users))
        accepted = refused = lookups = 0

        def submit(call: ToolCall) -> str:
            nonlocal accepted, refused, lookups
            if call.name == "leave_call":
                return leave_result
            decision = (
                self._board.submit_tool(
                    call,
                    link=self._news,
                    admission=self._admission,
                    fresh_speech=bool(wait and wait.fresh),
                    targets=wait.targets if wait else {},
                    voice_users=tuple(users),
                )
                if allowed and self.provider.capabilities.pi_tools and self._board
                else TaskDecision(NOT_AVAILABLE)
            )
            if decision.spends_speech and wait:
                conn.turns.spend(wait, exclusive=cancel)
            if call.name == "read_task":
                lookups += 1
            elif decision.accepted:
                accepted += 1
            else:
                refused += 1
            return decision.text

        replies: Replies
        if conflict:
            reason = "Nothing done. Ask which one task to stop, separately from any other action."
            replies = [(c.call_id, reason) for c in event.calls]
        else:
            replies = conn.posts.prepare(
                event.calls,
                self._text_channel if heard else None,
                conn.conversation,
                lambda: current() and self._check_listeners(),
                submit,
            )
        logger.info(
            "Shared call %s tool batch: accepted=%d refused=%d lookups=%d text requests=%d.",
            conn.epoch,
            accepted,
            refused,
            lookups,
            sum(c.name == "show_text" for c in event.calls),
        )

        async def respond() -> None:
            answers = await outputs(replies)
            async with asyncio.timeout(3):
                await session.submit_tool_outputs(
                    event.batch_id, answers, can_publish=current
                )

        self._spawn(respond(), "call-tools")

    async def say(
        self,
        user_id: int,
        text: str,
        *,
        acknowledge: Callable[[], Awaitable[None]] | None = None,
    ) -> str:
        """One message to this connection. Nobody joins by typing."""
        if not self.provider.capabilities.typed_input:
            return "This model doesn’t support typed messages."
        conn = self._conn
        if not self._roster:
            return f"No active call. Mute in Discord, press **Join**, then try `{Config.COMMAND_PREFIX}say`."
        if (
            conn is None
            or conn.state is not LiveWindowState.ACTIVE
            or not isinstance(session := conn.session, TypedInputSession)
            or not self._may_visit()
        ):
            return "Wait for 🟢 and check that I’m not muted."
        token = conn.typists.setdefault(user_id, object())
        due: Answer | None = None
        position: int | None = None

        def current() -> bool:
            return (
                self._conn is conn
                and not conn.closing
                and conn.conversation is self._memory.current
                and self._may_visit()
                and self._may_hear(user_id)
                and self._check_listeners()
                and conn.typists.get(user_id) is token
            )

        def before_write() -> bool:
            nonlocal due, position
            if not current():
                return False
            playing = self._output.snapshot().speech_state != "idle"
            due = conn.turns.typed(
                self._clock(), playing=playing, user_id=user_id, token=token
            )
            position = conn.conversation.reserve_typed()
            return True

        def on_result(sent: bool) -> None:
            assert due is not None and position is not None
            if not conn.turns.settle(due, accepted=sent and current()):
                return
            conn.conversation.typed(text, position)
            if person := self._roster.get(user_id):
                person.restart(self._clock())

        if acknowledge:
            await acknowledge()
        try:
            async with asyncio.timeout(3):
                sent = await session.typed(
                    text, can_publish=before_write, on_result=on_result
                )
        except TimeoutError:
            sent = None if due else False
        finally:
            # On timeout or cancellation it may still answer, but unconfirmed
            # input must not authorize future work. An accepted send is settled.
            if due is not None:
                conn.turns.settle(due, accepted=False)
        if sent is None:
            return "I can’t confirm delivery. I won’t resend it."
        if not sent:
            conn.turns.refuse(due)
            return "Not sent. Check the call and try again."
        if not current():
            return "Sent. You may not hear an answer now."
        return "Sent to the call. Listen for the answer."

    def _background(self, conversation: Conversation, text: str) -> None:
        conn = self._conn
        if conn is None or conn.conversation is not conversation or conn.closing:
            return
        if conn.state is LiveWindowState.OPENING:
            # begin() already froze this connection's history.
            conn.opening_notes.append(text)
            return
        session = conn.session
        if not isinstance(session, BackgroundSession):
            return

        def current() -> bool:
            return (
                self._conn is conn
                and not conn.closing
                and not self._stopping
                and conversation is self._memory.current
                and self.provider.capabilities.pi_tools
                and self._board is not None
                and self._board.voice_enabled(self._news, self._admission)
            )

        async def send() -> None:
            async with asyncio.timeout(3):
                await session.background(text, can_publish=current)

        if current():
            self._spawn(send(), "call-background")

    # ======================================================== announcements
    def _audience(self, item: Announcement) -> bool:
        return any(self._may_hear(uid) for uid in item.ticket.audience)

    def _check_visit(self) -> None:
        if self._visit and not self._audience(self._visit.item):
            self._end_visit("consent_revoked")

    def _reserve(self, conn: _Connection | None) -> _Visit | None:
        if not self._may_visit():
            return None
        while item := self._news.peek():
            if item.connection is None and not item.tried and self._audience(item):
                item.tried = True
                return _Visit(item, self._clock(), conn)
            self._news.done(item, "nobody there")
        return None

    def _end_visit(self, reason: CloseReason) -> None:
        visit, self._visit = self._visit, None
        if visit is None:
            return
        self._news.done(visit.item, "sent" if visit.sent else reason)
        if self._capture is not None:
            self._capture.mixer.set_running(False)
        self._close(reason, quarantine=reason == "cleared")
        self._emit_status()

    def _visit_tick(self, visit: _Visit, now: float, speaking: bool) -> None:
        conn = visit.conn
        if conn is None or not self._audience(visit.item):
            self._end_visit("member_left")
            return
        if now - visit.since >= VISIT_S:
            self._end_visit("incomplete" if visit.sent else "no_answer")
            return
        if not visit.sent:
            if not self._news.valid(visit.item):
                self._end_visit("expired")
            return
        if speaking:
            visit.quiet_since = None
            return
        if visit.quiet_since is None:
            visit.quiet_since = now
        if conn.turns.busy or now - visit.quiet_since < ANSWER_GAP_S:
            return
        # Reuse the stream only after a clean idle boundary.
        self._news.done(visit.item, "sent")
        if following := self._reserve(conn):
            self._visit = following
        else:
            self._end_visit("answered")

    def _announce(self, conn: _Connection) -> None:
        session, visit = conn.session, self._visit
        item = visit.item if visit else self._news.peek()
        if item is None or item.claimed:
            return
        if not isinstance(session, AnnouncingSession):
            self._news.done(item, "unsupported")
            self._end_visit("error")
            return

        def quiet() -> bool:
            return not self._roster or (
                not self._anybody_speaks and self._roster.quiet_s >= ANSWER_GAP_S
            )

        def ready() -> bool:
            if (
                self._conn is not conn
                or conn.state is not LiveWindowState.ACTIVE
                or not self._news.valid(item)
                or (item.connection is not None and item.connection is not conn.signal)
                or item.ticket.conversation is not conn.conversation
                or not self._may_visit()
                or conn.turns.busy
                or self._output.snapshot().speech_state != "idle"
            ):
                return False
            if self._visit:
                return self._visit is visit and self._can_connect(conn)
            return self._check_listeners() and any(
                self._may_hear(p.user_id) for p in self._roster
            )

        def prompt() -> str:
            if not item.question:
                return item.line.text
            # A job can ask after switching to a call without tell_task.
            voice = bool(
                self.provider.capabilities.pi_tools
                and self._board
                and self._board.voice_enabled(self._news, self._admission)
            )
            return item.question.prompt(voice, visiting=not self._roster)

        due: Answer | None = None

        def before_write() -> bool:
            nonlocal due
            if (
                due is not None
                or conn.writing is not item
                or not ready()
                or text != prompt()
            ):
                return False
            due = conn.turns.announce(self._clock(), quiet=quiet())
            conn.last_question = None
            if item.question:
                item.question.written()
                conn.last_question = item.question.question_id
                if self._board and self._board.settings.current.LIVE_READY_CUE:
                    self._tell(self._on_sound, "question")
            return True

        async def send() -> None:
            # Only a definite non-send in a normal call can be retried.
            sent = None
            try:
                async with asyncio.timeout(3):
                    sent = await session.announce(text, can_publish=before_write)
            finally:
                conn.writing = None
                conn.turns.announced(due, self._clock(), sent=sent)
                if visit is not None and self._visit is visit:
                    if sent:
                        visit.sent = True
                        visit.quiet_since = self._clock()
                    else:
                        self._end_visit("error")
                elif sent is False and (due is None or not item.question):
                    self._news.give_back(item)
                else:
                    self._news.done(item, "sent" if sent else "unknown")

        if ready() and self._news.take(item):
            text = prompt()
            conn.writing = item
            self._spawn(send(), "call-announce")

    def _record(self, conn: _Connection, event: TranscriptDeltaEvent) -> None:
        if event.role == "user":
            conn.conversation.record("user", event.delta, now=self._clock())
        elif not conn.closing:
            conn.conversation.record("assistant", event.delta, now=self._clock())

    def _ended_by_vendor(self, conn: _Connection, reason: CloseReason) -> None:
        """It listens no more. Nobody may believe that they are still heard."""
        category: str = reason
        if reason in ("error", "disconnect"):
            category = conn.recent_error(self._clock()) or "disconnect"
        self._replace(reason, CallFailed(category, True))

    # ================================================================ whole
    def change_provider(self, provider: LiveProvider) -> None:
        """Keep the roster and retry budget. Never send PCM at the wrong rate."""
        self._changing_provider = True
        self._replace("handoff")
        capture = self._capture
        rate = provider.processing_audio_format[0]
        if capture is not None and capture.mixer.target_rate != rate:
            if not self._lost_speech and any(chunk.voices for chunk in self._kept):
                self._notify(SpeechLost())
            self._kept.clear()
            capture.mixer.forget_sync(target_rate=rate)
            self._anybody_speaks = False
        self.provider = provider
        self._admission = self._board.admission if self._board else None

    def provider_ready(self) -> None:
        """The old provider is disposed. The closing connection still owns its slot."""
        self._changing_provider = False
        self._ensure_connection()
        self._emit_status()

    def forget(self) -> tuple[bool, bool]:
        """``/clear``: start over. Whoever is in the call stays in it.

        The connection knows the conversation, so a new one takes its place.
        """
        self._news.forget()
        known = self._memory.forget()
        if self._board:
            self._board.refresh(self._news, keep_audience=True)
        in_call = bool(self._roster)
        if self._capture is not None:
            self._capture.mixer.forget_sync()
        self._forget_speech()
        self._replace("cleared")
        return known, in_call

    def hangup(self, reason: CloseReason = "user_hangup") -> bool:
        """End it for everybody."""
        in_call = bool(self._roster)
        self._everybody_leaves(reason)
        return in_call

    def on_voice_lost(self) -> None:
        self.detach_capture()

    def on_channel_moved(self) -> None:
        self._end_and_forget("channel_moved")

    def on_disconnect(self) -> None:
        self._end_and_forget("disconnect")

    def _end_and_forget(self, reason: CloseReason) -> None:
        self._news.forget()
        self._memory.forget()
        self._everybody_leaves(reason)
        if self._board and reason == "channel_moved":
            self._board.refresh(self._news, keep_audience=False)
        self._close(reason, quarantine=True)
        self.detach_capture()

    # =============================================================== timers
    async def _tick_loop(self) -> None:
        assert self._tick_interval_s is not None
        while not self._stopping:
            await asyncio.sleep(self._tick_interval_s)
            try:
                self.tick()
            except Exception as exc:
                log_unexpected(logger, "Shared call: the timer failed", exc=exc)

    def tick(self) -> None:
        now, conn = self._clock(), self._conn
        if not self.provider.capabilities.announces_results:
            while item := self._news.peek():
                self._news.done(item, "unsupported")
        if conn is None:
            if (
                not self._roster
                and not self._visit
                and self._capture
                and not self._changing_provider
                and not self._stopping
                and self.provider.capabilities.announces_results
            ):
                self._visit = self._reserve(None)
                if self._visit:
                    self._capture.mixer.set_running(True)
            self._ensure_connection()
        else:
            # Discord may have been between voice servers when the vendor answered.
            if conn.session is not None and conn.state is LiveWindowState.OPENING:
                self._connected(conn)
            elif (
                self._waiting
                and conn.state is LiveWindowState.ACTIVE
                and self._check_listeners()
            ):
                self._confirm_joins()
            for key in conn.turns.expire(now, self.settings.delegation_max_wait_s):
                if isinstance(conn.session, TaskWindowSession):
                    conn.session.finish_delegation(key)
            if self._roster:
                self._note_trouble(conn, now)
        speaking = self._output.snapshot().speech_state != "idle"
        if conn:
            conn.turns.observe(now, speaking)
            if not conn.turns.commentary:
                conn.last_question = None
        paused = (
            self.state is not LiveWindowState.ACTIVE
            or conn is None
            or conn.turns.busy
            or speaking
        )
        for person in self._roster.tick(now, paused=paused):
            reason = self._roster.expired(person)
            assert reason is not None
            logger.info("Shared call: timeout reason=%s way=%s.", reason, person.way)
            self.stop_user(person.user_id, reason)
        if (
            conn
            and conn.state is LiveWindowState.ACTIVE
            and conn.expires_at is not None
        ):
            left = conn.expires_at - now
            quiet = not paused and self._roster.quiet_s >= ANSWER_GAP_S
            if left <= RENEW_BY_S or (quiet and left <= self.settings.expiry_margin_s):
                self._replace("expired", CallFailed("expired", True))
                return
        if self._visit:
            self._visit_tick(self._visit, now, speaking)
        if conn and not paused and conn.writing is None and not conn.closing:
            self._announce(conn)
        if self._billing_since is not None:
            seconds = self._connected_s + now - self._billing_since
            elapsed = int(seconds // COST_INTERVAL_S) * COST_INTERVAL_S
            if elapsed and (not self.reminder or self.reminder.seconds < elapsed):
                self.reminder = CostReminder(elapsed)
                self._notify(self.reminder)
        self._emit_status()

    def _note_trouble(self, conn: _Connection, now: float) -> None:
        """An error that did not end the call may still have cost an answer."""
        if conn.state is not LiveWindowState.ACTIVE:
            return
        for code, since in tuple(conn.troubles.items()):
            if since is not None and now - since >= TROUBLE_AFTER_S:
                conn.troubles[code] = None
                self._notify(CallTrouble(code))

    # ============================================================= plumbing
    def track_cost_notice(self, work: Coroutine[Any, Any, None]) -> None:
        """Unlike transient notices, final deletion must survive session fencing."""
        self._spawn(work, "call-cost")

    def _spawn(self, coro: Coroutine[Any, Any, None], name: str) -> None:
        self._track(self._loop.create_task(coro, name=f"{name}-{self._call.guild_id}"))

    def _track(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            log_unexpected(logger, "Shared call task failed", exc=exc)

    def _notify(self, notice: CallNotice) -> None:
        self._notices.append(notice)
        self._emit_status()

    def _emit_status(self) -> None:
        """Tell the outside soon, not now: this may be the middle of a withdrawal."""
        if not self._publishing:
            self._publishing = True
            self._loop.call_soon(self._publish)

    def _publish(self) -> None:
        self._publishing = False
        while self._notices:
            self._tell(self._on_notice, self._notices.popleft())
        if (status := self.status) != self._last_status:
            # The ticker retries from live state. Never hold a roster change or
            # the end of work behind a cosmetic switch between activity labels.
            previous = self._last_status
            if status.progress:
                now = self._clock()
                if (
                    previous
                    and previous.progress
                    and now < self._next_progress
                    and replace(previous, progress=status.progress) == status
                ):
                    return
                self._next_progress = now + PROGRESS_INTERVAL_S
            self._last_status = status
            self._tell(self._on_status_change, status)

    @staticmethod
    def _tell(callback: Callable[[Any], None] | None, news: Any) -> None:
        if callback is None:
            return
        try:
            callback(news)
        except Exception as exc:
            log_unexpected(logger, "Shared call: a listener failed", exc=exc)

    async def wait_idle(self) -> None:
        """Wait until no connection opens or closes any more, and that is told."""
        while self._tasks or self._publishing:
            if self._tasks:
                await asyncio.wait(tuple(self._tasks))
            await asyncio.sleep(0)

    async def shutdown(self) -> None:
        """End the call. The conversation stays: the next model may go on with it.

        It goes on if the caller is cancelled, and can be awaited again.
        """
        self._stopping = True
        if self._shutdown_task is None:
            self._shutdown_task = self._loop.create_task(self._shutdown())
        await asyncio.shield(self._shutdown_task)

    async def _shutdown(self) -> None:
        self.detach_capture()
        if self._ticker is not None:
            self._ticker.cancel()
            await asyncio.gather(self._ticker, return_exceptions=True)
        limit = self._loop.time() + self.settings.close_timeout_s + 5.0
        while self._tasks and (left := limit - self._loop.time()) > 0:
            await asyncio.wait(tuple(self._tasks), timeout=left)
        for task in (late := tuple(self._tasks)):
            task.cancel()
        await asyncio.gather(*late, return_exceptions=True)
        # One that is still closing belongs to its provider now, which ends it in
        # `aclose`. Nothing it says may get into the conversation of the next call.
        self._conn = None
        self._closed = True
        self._news.on_ear_off = None
        self._news.on_background = None
        self._consent.unsubscribe(self._on_permit_ended_sync)
        self._publish()
