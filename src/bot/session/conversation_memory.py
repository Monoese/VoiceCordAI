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
from collections.abc import Callable, Iterable, Set
from dataclasses import dataclass, field, replace
from typing import Literal

from src.ai_services.events import ContinuityMessage, History, WindowCloseResult

MAX_CONTINUITY_MESSAGES = 128
"""Hard cap on replayed messages, comfortably under ``SessionConfigParam.input`` limits."""

MAX_CONTINUITY_TOKENS = 8192
"""Hard cap on estimated replay tokens (see `estimate_tokens`)."""

SEGMENT_GAP_S = 1.2
"""A same-role delta later than this starts a new message (no ``transcript.done`` exists)."""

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


class Conversation:
    """The lines so far and the people the current connection has heard."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lines: list[Line] = []
        self._open: _OpenLine | None = None
        self._known: set[int] = set()  # Whose words the connected model has.
        self._updated_at = 0.0
        self._forgotten = False

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._lines or self._open)

    @property
    def forgotten(self) -> bool:
        return self._forgotten

    @property
    def lines(self) -> tuple[Line, ...]:
        with self._lock:
            line = self._open.sealed() if self._open is not None else None
            return (*self._lines, *((line,) if line else ()))

    def expired(self, now: float, ttl_s: float) -> bool:
        with self._lock:
            return bool(self) and now - self._updated_at > ttl_s

    # ----------------------------------------------------------------- write
    def heard(self, people: Iterable[int]) -> None:
        """The connected model hears them, so its answers may depend on them."""
        with self._lock:
            if not self._forgotten:
                self._known.update(people)

    def task_result_sink(
        self, on_line: Callable[[Line], None] | None = None
    ) -> Callable[[int, str], None]:
        """Bind a board callback to this conversation and what the model knows now."""
        with self._lock:
            people = frozenset(self._known)

        def finish(number: int, scrubbed: str) -> None:
            paragraph = []
            for line in scrubbed.strip().splitlines():
                if not line.strip():
                    break
                paragraph.extend(line.split())
            summary = " ".join(paragraph)
            if len(summary) > 400:
                summary = summary[:399].rstrip() + "…"
            result = Line("assistant", f"Result of task {number}: {summary}", people)
            with self._lock:
                if self._forgotten:
                    return
                # Not speech: neither change what the current connection knows
                # nor restart the conversation's idle clock.
                self._seal()
                self._lines = bound_lines([*self._lines, result])
            if on_line is not None:
                on_line(result)

        return finish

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

    def settle(self, result: WindowCloseResult, *, now: float) -> None:
        """Seal the last line. Do not replay content the vendor refused."""
        with self._lock:
            if result.local_reason == "content" or result.server_reason == "content":
                self.forget()
            if self._forgotten:
                return
            self._seal()
            self._known.clear()
            self._updated_at = now

    def forget(self) -> None:
        """For good: nothing is written into it any more."""
        with self._lock:
            self._forgotten = True
            self._lines.clear()
            self._open = None
            self._known.clear()

    # ------------------------------------------------------------------ read
    def begin(self, agreed: Set[int]) -> History:
        """Start a connection with the lines everybody involved has agreed to share."""
        with self._lock:
            self._seal()
            lines = [line for line in self._lines if line.people <= agreed]
            self._known = {person for line in lines for person in line.people}
            return tuple(ContinuityMessage(line.role, line.text) for line in lines)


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
