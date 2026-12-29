"""Who is in the shared call, and since when each of them has been silent.

Pure: no I/O, and every method takes ``now``.
"""

from __future__ import annotations

from collections.abc import Iterator, Set
from dataclasses import dataclass
from typing import Literal
from src.core.preferences import GuildSettings

type Way = Literal["button", "word"]

# A longer gap between two ticks means that we were stuck, not that they were silent.
_MAX_STEP_S = 2.0


@dataclass(slots=True)
class Person:
    user_id: int
    name: str
    way: Way
    counted_at: float  # Silence is counted up to here.
    alone_at: float
    idle_s: float = 0.0
    no_reply_s: float = 0.0
    cue: bool = True
    alone_s: float = 0.0
    spoke: bool = False
    connected: bool = False  # They were told that they are in.
    quiet_s: float = 0.0
    speaking_s: float = 0.0  # Without a break until now.

    def restart(self, now: float) -> None:
        self.alone_at = self.counted_at = now
        self.alone_s = self.quiet_s = 0.0
        self.spoke = False


class CallRoster:
    """Everybody has silence time of their own, so nobody ends the call for others.

    The time stands still while the call is `paused`: the AI speaks, a result is
    awaited, or the connection is not up yet. A click or a key is no speech.
    """

    def __init__(
        self,
        *,
        word_idle_s: float,
        button_idle_s: float,
        min_speech_s: float,
        no_reply_s: float = GuildSettings.LIVE_NO_REPLY_SECONDS,
        button_no_reply_s: float = GuildSettings.LIVE_BUTTON_NO_REPLY_SECONDS,
    ):
        self._defaults = GuildSettings(
            LIVE_WINDOW_IDLE_SECONDS=word_idle_s,
            LIVE_NO_REPLY_SECONDS=no_reply_s,
            LIVE_BUTTON_IDLE_SECONDS=button_idle_s,
            LIVE_BUTTON_NO_REPLY_SECONDS=button_no_reply_s,
        )
        self._min_speech_s = min_speech_s
        self._people: dict[int, Person] = {}
        self._was_paused = True
        # For how long nobody has said anything, whoever came or went meanwhile.
        self.quiet_s = 0.0
        self._quiet_at = 0.0  # Counted up to here.

    def __len__(self) -> int:
        return len(self._people)

    def __contains__(self, user_id: object) -> bool:
        return user_id in self._people

    def __iter__(self) -> Iterator[Person]:
        return iter(tuple(self._people.values()))

    def get(self, user_id: int) -> Person | None:
        return self._people.get(user_id)

    def join(
        self,
        user_id: int,
        name: str,
        way: Way,
        now: float,
        settings: GuildSettings | None = None,
    ) -> bool:
        """True if they are new. Joining again restarts the silence time.

        The button wins if both ways were used: it is the longer promise.
        """
        person = self._people.get(user_id)
        if not self._people:
            self.quiet_s, self._quiet_at = 0.0, now
        new = person is None
        if person is None:
            person = self._people[user_id] = Person(user_id, name, way, now, now)
        person.name = name
        person.restart(now)
        if way == "button":
            person.way = way
        settings = settings or self._defaults
        button = person.way == "button"
        person.idle_s = (
            settings.LIVE_BUTTON_IDLE_SECONDS
            if button
            else settings.LIVE_WINDOW_IDLE_SECONDS
        )
        person.no_reply_s = (
            settings.LIVE_BUTTON_NO_REPLY_SECONDS
            if button
            else settings.LIVE_NO_REPLY_SECONDS
        )
        person.cue = settings.LIVE_READY_CUE
        return new

    def leave(self, user_id: int) -> Person | None:
        person = self._people.pop(user_id, None)
        if not self._people:
            self.quiet_s = 0.0
        return person

    def heard(self, speaking: Set[int], seconds: float, now: float) -> None:
        """Who spoke in the next `seconds` of audio, however late they are processed."""
        for person in self._people.values():
            if person.user_id in speaking:
                person.speaking_s += seconds
            else:
                person.speaking_s = 0.0
            if self._really_speaks(person):
                person.spoke = True
                person.quiet_s, person.counted_at = 0.0, now
                self.quiet_s, self._quiet_at = 0.0, now

    def forget_speech(self) -> None:
        """What they are saying right now does not count."""
        for person in self._people.values():
            person.speaking_s = 0.0
            person.spoke = False

    def recent(self) -> tuple[Person, ...]:
        return tuple(p for p in self if p.spoke and p.quiet_s <= 10)

    def _really_speaks(self, person: Person) -> bool:
        return person.speaking_s >= self._min_speech_s - 1e-9

    @staticmethod
    def _step(since: float, now: float) -> float:
        return min(max(0.0, now - since), _MAX_STEP_S)

    def tick(self, now: float, *, paused: bool) -> tuple[Person, ...]:
        """Count the silence since the last tick. Returns whose time is up.

        Only a hard limit can cut off somebody mid-word.
        """
        counts = not (paused or self._was_paused)
        self._was_paused = paused
        if counts and not any(map(self._really_speaks, self._people.values())):
            self.quiet_s += self._step(self._quiet_at, now)
        self._quiet_at = now
        for person in self._people.values():
            if counts and not self._really_speaks(person):
                person.quiet_s += self._step(person.counted_at, now)
            person.counted_at = now
            if counts:
                person.alone_s += self._step(person.alone_at, now)
            person.alone_at = now
        if paused:
            return ()
        return tuple(person for person in self._people.values() if self.expired(person))

    def expired(self, p: Person) -> Literal["no_reply", "idle"] | None:
        if not p.speaking_s and p.quiet_s >= p.idle_s:
            return "idle"
        limit = p.no_reply_s
        if p.alone_s >= limit and (
            p.way == "button"
            or p.alone_s >= limit + 30
            or (p.quiet_s >= 5 and not p.speaking_s)
        ):
            return "no_reply"
        return None
