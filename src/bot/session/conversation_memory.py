"""The conversation of a session: everybody shares it, whichever model answers.

A session is in one voice channel at a time, so there is one conversation. It lives
in memory only, as plain text in our own format. A provider turns it into what its
API takes when a connection opens.

* Leaving a call or withdrawing 👂 only stops the listening. What was said with
  consent stays, until `/clear`, a channel move, the end of the session or a long
  pause.
* Every line knows whose words it depends on. It goes to a vendor only if all of
  them agreed to the current terms, so it can outlive a change of the vendor.
* A forgotten conversation stays forgotten: whoever still holds it, such as a
  connection that is closing, writes into nothing.

The vendors stream transcripts as deltas without marking the end of a message, so a
pause of 1.2 s ends one.

Everything is synchronous. A lock guards it, because consent callbacks may run on any
thread. It is never held across I/O.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Set
from dataclasses import dataclass, field, replace
from typing import Literal

from src.ai_services.events import ContinuityMessage, ContinuityPlan, WindowCloseResult

MAX_CONTINUITY_MESSAGES = 128
"""Hard cap on replayed messages, comfortably under ``SessionConfigParam.input`` limits."""

MAX_CONTINUITY_TOKENS = 8192
"""Hard cap on estimated replay tokens (see `estimate_tokens`)."""

SEGMENT_GAP_S = 1.2
"""A same-role delta later than this starts a new message (no ``transcript.done`` exists)."""

FORKABLE_SERVER_REASONS = frozenset({"close_requested", "expired"})
"""Server close reasons after which a stored session may be forked."""

type TranscriptRole = Literal["user", "assistant"]

# One estimated token per 3 UTF-8 bytes. ASCII runs ~4 chars/token, so this
# over-counts English. CJK is 3 bytes/char, i.e. one token per character, which
# matches or exceeds modern tokenizers. Either way the cap is conservative.
_BYTES_PER_TOKEN = 3
_MAX_SEGMENT_BYTES = MAX_CONTINUITY_TOKENS * _BYTES_PER_TOKEN


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: ceil(utf8_bytes / 3), at least 1."""
    return max(1, -(-len(text.encode("utf-8")) // _BYTES_PER_TOKEN))


def _keep_tail_within(text: str, max_tokens: int) -> str:
    """Keep the newest suffix of `text` whose estimate fits `max_tokens`."""
    if max_tokens <= 0:
        return ""
    budget = max_tokens * _BYTES_PER_TOKEN
    used = 0
    start = len(text)
    while start > 0:
        size = len(text[start - 1].encode("utf-8"))
        if used + size > budget:
            break
        used += size
        start -= 1
    return text[start:].lstrip()


@dataclass(frozen=True, slots=True)
class Line:
    """One message, and everybody whose words are in it or behind it."""

    role: TranscriptRole
    text: str
    people: frozenset[int] = frozenset()


def bound_lines(
    lines: list[Line],
    *,
    max_messages: int = MAX_CONTINUITY_MESSAGES,
    max_tokens: int = MAX_CONTINUITY_TOKENS,
) -> list[Line]:
    """Drop the oldest messages until both caps hold.

    If the newest message alone exceeds the token cap, it is truncated to its
    newest tail, the most recent speech, so the total stays within budget.
    """
    kept = list(lines[-max_messages:]) if max_messages > 0 else []
    costs = [estimate_tokens(m.text) for m in kept]
    total = sum(costs)
    start = 0
    while total > max_tokens and len(kept) - start > 1:
        total -= costs[start]
        start += 1
    kept = kept[start:]
    if kept and total > max_tokens:
        newest = kept[-1]
        text = _keep_tail_within(newest.text, max_tokens)
        kept = [replace(newest, text=text)] if text else []
    return kept


@dataclass(slots=True)
class _OpenLine:
    role: TranscriptRole
    parts: list[str]
    size: int
    last_delta_at: float
    people: set[int] = field(default_factory=set)

    def sealed(self) -> Line | None:
        text = "".join(self.parts).strip()
        return Line(self.role, text, frozenset(self.people)) if text else None


@dataclass(frozen=True, slots=True)
class _StoredCopy:
    """What a vendor stored of the last call. It may hold more than our lines do."""

    session_id: str
    config_fingerprint: str
    disclosure_epoch: int
    people: frozenset[int]  # Everybody it heard or was told about.
    missing: tuple[Line, ...]  # Lines it was not told.


class Conversation:
    """The lines so far, and the vendor's stored copy if the last call left one."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lines: list[Line] = []
        self._open: _OpenLine | None = None
        self._known: set[int] = set()  # Whose words the connected model has.
        self._untold: tuple[Line, ...] = ()  # What it was not told.
        self._copy: _StoredCopy | None = None
        self._updated_at = 0.0
        self._forgotten = False

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._lines or self._open or self._copy)

    @property
    def forgotten(self) -> bool:
        return self._forgotten

    @property
    def lines(self) -> tuple[Line, ...]:
        with self._lock:
            line = self._open.sealed() if self._open is not None else None
            return (*self._lines, *((line,) if line else ()))

    @property
    def session_id(self) -> str | None:
        """The vendor's stored copy that the next call may go on from."""
        copy = self._copy
        return copy.session_id if copy is not None else None

    def expired(self, now: float, ttl_s: float) -> bool:
        with self._lock:
            return bool(self) and now - self._updated_at > ttl_s

    # ----------------------------------------------------------------- write
    def heard(self, people: Iterable[int]) -> None:
        """The connected model hears them, so its answers may depend on them."""
        with self._lock:
            if not self._forgotten:
                self._known.update(people)

    def knows_others(self, user_id: int) -> bool:
        """True if the connected model may repeat or follow words of somebody else."""
        with self._lock:
            return bool(self._known - {user_id})

    def record(
        self,
        role: TranscriptRole,
        delta: str,
        *,
        speakers: Iterable[int] = (),
        now: float | None = None,
    ) -> None:
        """Add to the open line, or start a new one after a pause or a change of role.

        `speakers` said it, or may have: words of nobody could go to anybody. An
        answer depends on all the model knows.
        A delta of only spaces separates words, but never starts a line.
        """
        at = time.monotonic() if now is None else now
        people = frozenset(speakers)
        if role == "user" and not people:
            raise ValueError("Somebody must have said it")
        with self._lock:
            if self._forgotten or not delta:
                return
            if role == "user":
                self._known.update(people)
            line = self._open
            if (
                line is None
                or line.role != role
                or at - line.last_delta_at > SEGMENT_GAP_S + 1e-9
            ):
                if not (delta := delta.lstrip()):
                    return
                self._seal()
                line = self._open = _OpenLine(role, [], 0, at)
            line.people.update(people if role == "user" else self._known)
            line.parts.append(delta)
            line.size += len(delta.encode("utf-8"))
            line.last_delta_at = self._updated_at = at
            if line.size > _MAX_SEGMENT_BYTES:
                text = _keep_tail_within("".join(line.parts), MAX_CONTINUITY_TOKENS)
                line.parts, line.size = [text], len(text.encode("utf-8"))

    def _seal(self) -> None:
        line, self._open = self._open, None
        if line is not None and (sealed := line.sealed()) is not None:
            self._lines = bound_lines([*self._lines, sealed])

    def settle(
        self,
        result: WindowCloseResult,
        *,
        config_fingerprint: str,
        disclosure_epoch: int,
        now: float,
    ) -> None:
        """A connection is over.

        Its stored copy counts only if the vendor closed it in an orderly way. What the
        vendor refused for its content would be refused again, so all of it goes.
        """
        with self._lock:
            if result.local_reason == "content" or result.server_reason == "content":
                self.forget()
            if self._forgotten:
                return
            self._seal()
            usable = (
                result.stored
                and result.finalized
                and not result.quarantined
                and result.server_reason in FORKABLE_SERVER_REASONS
            )
            self._copy = (
                _StoredCopy(
                    result.session_id,
                    config_fingerprint,
                    disclosure_epoch,
                    frozenset(self._known),
                    self._untold,
                )
                if usable and result.session_id
                else None
            )
            self._known.clear()
            self._updated_at = now

    def drop_session_id(self) -> None:
        """The vendor did not accept its stored copy."""
        with self._lock:
            self._copy = None

    def forget(self) -> None:
        """For good: nothing is written into it any more."""
        with self._lock:
            self._forgotten = True
            self._lines.clear()
            self._open = self._copy = None
            self._known.clear()
            self._untold = ()

    # ------------------------------------------------------------------ read
    def plan(
        self,
        *,
        agreed: Set[int],
        store: bool,
        config_fingerprint: str,
        disclosure_epoch: int,
    ) -> ContinuityPlan:
        """What the next connection starts with.

        The stored copy is used only under the terms and settings it was made with, and
        only while it has every line the vendor may know. The plan still carries the
        text, in case the vendor refuses the copy. The answers then still count as if it
        had been used: that may hold a line back, but never sends one too many.
        """
        with self._lock:
            self._seal()
            lines = [line for line in self._lines if line.people <= agreed]
            self._untold = tuple(
                line for line in self._lines if not line.people <= agreed
            )
            self._known = {person for line in lines for person in line.people}
            copy, fork = self._copy, None
            if (
                store
                and copy is not None
                and (copy.config_fingerprint, copy.disclosure_epoch)
                == (config_fingerprint, disclosure_epoch)
                and copy.people <= agreed
                and not any(line.people <= agreed for line in copy.missing)
            ):
                fork = copy.session_id
                self._known |= copy.people
            return ContinuityPlan(
                mode="fork" if fork else "input" if lines else "fresh",
                fork_session_id=fork,
                initial_input=tuple(
                    ContinuityMessage(line.role, line.text) for line in lines
                ),
                store=store,
                config_fingerprint=config_fingerprint,
            )


class ConversationMemory:
    """Holds the current conversation of a session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current = Conversation()

    @property
    def current(self) -> Conversation:
        with self._lock:
            if self._current.forgotten:
                self._current = Conversation()
            return self._current

    def forget(self) -> bool:
        """Start over. True if there was anything to forget."""
        current = self.current
        known = bool(current)
        current.forget()
        return known
