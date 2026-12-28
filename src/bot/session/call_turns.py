"""Speech credit and pending answers on one shared connection."""

from collections import deque
from dataclasses import dataclass
from math import ceil, inf
from typing import NamedTuple

from src.ai_services.events import DelegationFinishedEvent, DelegationStartedEvent

SPEAK_WITHIN_S = 10.0


@dataclass(slots=True, eq=False)
class Answer:
    deadline: float
    withdrawn: bool = False


class Delegation(NamedTuple):
    since: float
    response_id: str | None
    questions: dict[int, int]
    speech_ms: int
    written: int
    confirmed: bool
    pending: tuple[Answer, ...]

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
        self, event: DelegationStartedEvent, now: float, questions: dict[int, int]
    ) -> None:
        voice = self._heard_ms - self._used_ms >= self._threshold_ms
        self.waits[event.delegation_id] = Delegation(
            now,
            event.response_id,
            questions,
            self._heard_ms,
            self._written,
            voice or self._accepted > self._spent,
            tuple(due for due, (n, _) in self._pending.items() if n > self._spent),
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
        return self.expect(now, playing=False)

    def announced(self, due: Answer | None, now: float, *, sent: bool | None) -> None:
        # Reserve in write order, but start the timeout when the write returns.
        if sent is False:
            self.refuse(due)
        elif due is not None:
            due.deadline = now + SPEAK_WITHIN_S

    def refuse(self, due: Answer | None) -> None:
        if due is not None and due in self._owed:
            self._owed.remove(due)

    def observe(self, now: float, playing: bool) -> None:
        while self._owed and self._owed[0].deadline <= now:
            self._owed.popleft()
        if playing == self._playing:
            return
        self._playing = playing
        if playing:
            if self._owed:
                self._owed.popleft()
        else:
            # A write during old playback gets its full wait once that ends.
            for due in self._owed:
                if due.deadline == inf:
                    due.deadline = now + SPEAK_WITHIN_S
