"""Speech credit and pending answers on one shared connection."""

from collections import deque
from dataclasses import dataclass
from math import ceil, inf
from typing import Literal, NamedTuple

from src.ai_services.events import (
    DelegationFinishedEvent,
    DelegationSearchEvent,
    DelegationStartedEvent,
)

from src.bot.session.task_sleep import Targets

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


class Delegation(NamedTuple):
    since: float
    response_id: str | None
    targets: Targets
    speech_ms: int
    written: int
    confirmed: bool
    pending: tuple[Answer, ...]
    searching: bool = False

    @property
    def fresh(self) -> bool:
        return self.confirmed or any(not due.withdrawn for due in self.pending)


class CallTurns:
    def __init__(self, min_speech_s: float):
        self._threshold_ms = max(1, ceil(min_speech_s * 1000))
        self._heard_ms = self._used_ms = 0
        # Two independent high-water marks: audio duration and /say write order.
        self._written = self._accepted = self._spent = 0
        self._pending: dict[Answer, tuple[int, object]] = {}
        self.waits: dict[str, Delegation] = {}
        self._show_at = inf
        self._owed: deque[Answer] = deque()
        self._playing = False

    def heard(self, ms: int) -> None:
        self._heard_ms += ms

    def typed(self, now: float, *, playing: bool, token: object) -> Answer:
        due = self.expect(now, playing=playing)
        self._written += 1
        self._pending[due] = self._written, token
        return due

    def settle(self, due: Answer, *, accepted: bool) -> bool:
        """Confirm once, or withdraw even from an in-flight delegation."""
        entry = self._pending.pop(due, None)
        if entry is None:
            return False
        if accepted:
            self._accepted = max(self._accepted, entry[0])
        else:
            due.withdrawn = True  # Never unspend an already admitted job.
        return accepted

    def stop(self, token: object) -> None:
        for due, (_, sender) in tuple(self._pending.items()):
            if sender is token:
                self.settle(due, accepted=False)

    def start(
        self, event: DelegationStartedEvent, now: float, targets: Targets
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
            voice or self._accepted > self._spent,
            tuple(due for due, (n, _) in self._pending.items() if n > self._spent),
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

    def spend(self, request: Delegation) -> None:
        self._used_ms = max(self._used_ms, request.speech_ms)
        self._spent = max(self._spent, request.written)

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
            self._owed.popleft()
        if playing == self._playing:
            return
        self._playing = playing
        if playing:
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
                    self._owed[0].deadline = inf
        else:
            # A write during old playback gets its full wait once that ends.
            for due in self._owed:
                if due.deadline == inf:
                    due.deadline = now + SPEAK_WITHIN_S
