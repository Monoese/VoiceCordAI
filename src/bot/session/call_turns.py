"""Speech credit and pending answers on one shared connection."""

from collections import deque
from dataclasses import dataclass
from math import ceil, inf
from typing import Literal, NamedTuple

from src.audio.output import AUDIBLE_HOLD_S, AUDIBLE_PEAK, pcm_peak
from src.bot.session.call_roster import Person, CallRoster
from src.ai_services.events import (
    ReplyAudio,
    DelegationFinishedEvent,
    DelegationSearchEvent,
    DelegationStartedEvent,
)

from src.bot.tasks.task_sleep import Targets

SPEAK_WITHIN_S = 10.0
SHOW_AFTER_S = 2.0
type Progress = Literal["checking", "searching"]


@dataclass(slots=True, eq=False)
class Answer:
    deadline: float
    withdrawn: bool = False
    # Only commentary waits for people to finish talking.
    voice_ms: int | None = None
    ambiguous: bool = False


@dataclass(slots=True)
class Wake:
    token: int
    when: float
    last_packet: float
    speech_ms: int = 0


class Claim(NamedTuple):
    user_id: int
    token: int
    delay_s: float


type Evidence = Claim | Literal["ambiguous", "expired", "missing"]


class Delegation(NamedTuple):
    since: float
    response_id: str | None
    targets: Targets
    speech_ms: int
    written: int
    users: frozenset[int]
    confirmed: bool
    pending: tuple[tuple[int, Answer], ...]
    typed_n: int
    searching: bool = False
    claim: Evidence = "missing"

    @property
    def fresh(self) -> bool:
        return self.confirmed or any(not due.withdrawn for _, due in self.pending)


class ReplyMeter:
    """One output handle may stream silence between many different answers."""

    def __init__(self) -> None:
        self._token: int | None = None
        self._last = -inf
        self._gap = inf
        self._voiced = 0
        self._candidates: tuple[Person, ...] = ()

    def receive(
        self, event: ReplyAudio, now: float, roster: CallRoster, *, commentary: bool
    ) -> bool:
        handle = event.handle
        rate, channels = handle.response_format
        if handle.token != self._token or now - self._last >= AUDIBLE_HOLD_S:
            self._token = handle.token
            self._gap = inf
        self._last = now
        size = rate // 50 * channels * 2
        pcm = event.pcm
        started = False
        # A short first delta already consumes a wake, even if a tool
        # arrives before the next delta completes 20 ms.
        for pos in range(0, len(pcm), size):
            frame = pcm[pos : pos + size]
            samples = len(frame) // (2 * channels)
            if pcm_peak(frame) < AUDIBLE_PEAK:
                self._gap += samples / rate
                continue
            if self._gap >= AUDIBLE_HOLD_S:
                started = True
                self._voiced = 0
                self._candidates = roster.recent()
            self._gap = 0
            if commentary:
                self._candidates = ()
            self._voiced += samples
            if self._candidates and self._voiced * 1000 >= 400 * rate:
                # Person objects are unique to a stay, never reused after a stop.
                for p in self._candidates:
                    if roster.get(p.user_id) is p:
                        p.alone_s, p.alone_at = 0, now
                self._candidates = ()
        return started


class CallTurns:
    def __init__(self, min_speech_s: float):
        self._threshold_ms = max(1, ceil(min_speech_s * 1000))
        self._heard_ms = self._used_ms = 0
        # Two independent high-water marks: audio duration and /say write order.
        self._written = self._spent = 0
        self._confirmed: dict[int, int] = {}
        self._pending: dict[Answer, tuple[int, int, object]] = {}
        self.waits: dict[str, Delegation] = {}
        self._show_at = inf
        self._owed: deque[Answer] = deque()
        self._playing = False
        self._playing_update = False
        self._late_update = False
        self.reply = ReplyMeter()
        self.wakes: dict[int, Wake] = {}
        self.leave_ids: set[str] = set()

    def wake(self, uid: int, token: int, now: float, last_packet: float) -> None:
        self.wakes = {u: w for u, w in self.wakes.items() if now - w.when <= 8}
        self.wakes[uid] = Wake(token, now, last_packet)

    def evidence(self, packets: tuple[tuple[int, float], ...]) -> None:
        if not self.wakes:
            return
        by_token = {w.token: w for w in self.wakes.values()}
        for token, at in packets:
            if (w := by_token.get(token)) and at > w.last_packet:
                w.speech_ms += 20
                w.last_packet = at

    def snapshot(self, now: float) -> Evidence:
        wakes, self.wakes = self.wakes, {}
        recent = [(uid, w) for uid, w in wakes.items() if now - w.when <= 8]
        if len(recent) > 1:
            return "ambiguous"
        if not recent:
            return "expired" if wakes else "missing"
        uid, w = recent[0]
        if w.speech_ms < self._threshold_ms:
            return "missing"
        return Claim(uid, w.token, now - w.when)

    def take_claim(self, key: str | None, now: float, limit: float) -> Evidence:
        if not key or not (wait := self.waits.get(key)):
            return "missing"
        self.waits[key] = wait._replace(claim="missing")
        return "expired" if now - wait.since >= limit else wait.claim

    @property
    def commentary(self) -> bool:
        return (
            self._playing_update
            or self._late_update
            or any(a.voice_ms is not None for a in self._owed)
        )

    def heard(self, ms: int) -> None:
        self._heard_ms += ms

    def typed(
        self, now: float, *, playing: bool, user_id: int, token: object
    ) -> Answer:
        due = self.expect(now, playing=playing)
        self._written += 1
        self._pending[due] = self._written, user_id, token
        return due

    def settle(self, due: Answer, *, accepted: bool) -> bool:
        """Confirm once, or withdraw even from an in-flight delegation."""
        entry = self._pending.pop(due, None)
        if entry is None:
            return False
        n, uid, _ = entry
        if accepted and n > self._spent:
            self._confirmed[uid] = max(self._confirmed.get(uid, 0), n)
        elif not accepted:
            due.withdrawn = True  # Never unspend an already admitted job.
        return accepted

    def stop(self, token: object) -> None:
        for due, (_, _, sender) in tuple(self._pending.items()):
            if sender is token:
                self.settle(due, accepted=False)

    def senders(self) -> set[int]:
        return self._confirmed.keys() | {
            uid for n, uid, _ in self._pending.values() if n > self._spent
        }

    def invalidate(self) -> None:
        """A mixed request cannot be attributed. Keep only response timers."""
        self._used_ms, self._spent = self._heard_ms, self._written
        self._confirmed.clear()
        for due in tuple(self._pending):
            self.settle(due, accepted=False)
        for key, wait in self.waits.items():
            self.waits[key] = wait._replace(confirmed=False, pending=(), typed_n=0)

    def start(
        self,
        event: DelegationStartedEvent,
        now: float,
        targets: Targets,
        participants: frozenset[int] = frozenset(),
    ) -> None:
        if not self.waits:
            self._show_at = now + SHOW_AFTER_S
        voice = self._heard_ms - self._used_ms >= self._threshold_ms
        self.waits[event.delegation_id] = Delegation(
            now,
            event.response_id,
            targets,
            self._heard_ms,
            self._written,
            participants | self.senders(),
            voice or bool(self._confirmed),
            tuple(
                (n, due) for due, (n, _, _) in self._pending.items() if n > self._spent
            ),
            max(self._confirmed.values(), default=0),
            claim=self.snapshot(now),
        )

    def search(self, event: DelegationSearchEvent) -> None:
        if wait := self.waits.get(event.delegation_id):
            self.waits[event.delegation_id] = wait._replace(searching=event.searching)

    def progress(self, now: float) -> Progress | None:
        # Overlapping work keeps one line until the last delegation ends.
        if not self.waits or now < self._show_at:
            return None
        return (
            "searching"
            if any(wait.searching for wait in self.waits.values())
            else "checking"
        )

    def unspent(self, request: Delegation) -> Delegation:
        return request._replace(
            confirmed=request.speech_ms - self._used_ms >= self._threshold_ms
            or request.typed_n > self._spent,
            pending=tuple((n, due) for n, due in request.pending if n > self._spent),
        )

    def spend(self, request: Delegation, *, exclusive: bool = False) -> None:
        self._used_ms = max(self._used_ms, request.speech_ms)
        self._spent = max(self._spent, request.written)
        self._confirmed = {
            uid: n for uid, n in self._confirmed.items() if n > self._spent
        }

        if exclusive:
            # A stop cannot fund sibling actions, including late continuations.
            for key, wait in self.waits.items():
                self.waits[key] = self.unspent(wait)

    def finish(self, event: DelegationFinishedEvent) -> None:
        for key, wait in tuple(self.waits.items()):
            if key == event.delegation_id or (
                wait.response_id is not None and wait.response_id == event.response_id
            ):
                del self.waits[key]

    def expire(self, now: float, limit: float) -> list[str]:
        late = [key for key, wait in self.waits.items() if now - wait.since >= limit]
        for key in late:
            del self.waits[key]
        return late

    @property
    def busy(self) -> bool:
        return bool(self.waits or self._owed)

    def expect(self, now: float, *, playing: bool) -> Answer:
        self.observe(now, playing)
        due = Answer(inf if playing else now + SPEAK_WITHIN_S)
        self._owed.append(due)
        return due

    def announce(self, now: float, *, quiet: bool) -> Answer:
        # Commentary can't borrow old speech or consume a question still being asked.
        if quiet:
            self._used_ms = self._heard_ms
            self._spent = self._written
            self._confirmed.clear()
        due = self.expect(now, playing=False)
        due.voice_ms = self._heard_ms
        due.ambiguous = self._heard_ms > self._used_ms
        return due

    def announced(self, due: Answer | None, now: float, *, sent: bool | None) -> None:
        # Reserve in write order, but start the timeout when the write returns.
        if sent is False:
            self.refuse(due)
        elif due is not None and due.deadline != inf:
            due.deadline = now + SPEAK_WITHIN_S

    def refuse(self, due: Answer | None) -> None:
        if due is not None and due in self._owed:
            self._owed.remove(due)

    def observe(self, now: float, playing: bool) -> None:
        if self._owed and (first := self._owed[0]).voice_ms is not None:
            # Count from actual voice, not a latched VAD (which can outlive a mic).
            if first.voice_ms != self._heard_ms or self.waits:
                first.voice_ms = self._heard_ms
                first.ambiguous = True
                first.deadline = max(first.deadline, now + SPEAK_WITHIN_S)
        while self._owed and self._owed[0].deadline <= now:
            if self._owed.popleft().voice_ms is not None:
                self._late_update = True
        if playing == self._playing:
            return
        self._playing = playing
        self._playing_update = playing and self.commentary
        if playing:
            self._late_update = False
            if not self._owed:
                return
            first = self._owed[0]
            if first.ambiguous:
                # No playback IDs: this may be the speaker's own answer. Allow
                # another start or ten seconds of idle before sending more.
                first.ambiguous = False
                first.deadline = inf
            else:
                self._owed.popleft()
                if first.voice_ms is not None and self._owed:
                    # A /say crossed the commentary. Either could have played.
                    self._late_update = True
                    self._owed[0].deadline = inf
        else:
            # A write during old playback gets its full wait once that ends.
            for due in self._owed:
                if due.deadline == inf:
                    due.deadline = now + SPEAK_WITHIN_S
