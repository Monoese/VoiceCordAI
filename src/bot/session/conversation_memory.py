"""The conversation of a session: everybody shares it, whichever model answers.

A session is in one voice channel at a time, so there is one conversation. It lives
in memory only, as plain text in our own format. A provider turns it into what its
API takes when a connection opens.

* Leaving a call or withdrawing 👂 only stops the listening. What was said with
  consent stays, until `/clear`, a channel move, or the end of the session.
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
from bisect import bisect_left
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import count
from typing import TYPE_CHECKING, Literal

from src.ai_services.events import ContinuityMessage as Line, History, WindowCloseResult

if TYPE_CHECKING:
    from src.bot.session.task_job import TaskRecord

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
    started: int
    position: int | None = None

    def sealed(self) -> Line | None:
        text = "".join(self.parts).strip()
        return Line(self.role, text) if text else None


class Conversation:
    """The bounded conversation shared by every model in this session."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lines: list[Line] = []
        # (replay position, start). A sentence spanning a confirmed write sorts just before it.
        self._positions: list[tuple[int, int]] = []
        self._sequence = count()
        self._open: _OpenLine | None = None
        self._forgotten = False
        self._on_forget: set[Callable[[Conversation], None]] = set()
        self._tasks: deque[TaskRecord] = deque(maxlen=20)

    def __bool__(self) -> bool:
        with self._lock:
            return bool(self._lines or self._open)

    @property
    def forgotten(self) -> bool:
        return self._forgotten

    @property
    def lines(self) -> tuple[Line, ...]:
        with self._lock:
            lines = self._lines.copy()
            if self._open and (line := self._open.sealed()):
                lines.insert(self._index(self._open.position), line)
            return tuple(lines)

    # ----------------------------------------------------------------- write
    @property
    def tasks(self) -> tuple[TaskRecord, ...]:
        with self._lock:
            return tuple(self._tasks)

    def remember_task(self, record: TaskRecord) -> None:
        with self._lock:
            if not self._forgotten and record.conversation is self:
                self._tasks = deque(
                    (r for r in self._tasks if r.number != record.number), maxlen=20
                )
                self._tasks.append(record)

    def task_result_sink(
        self, on_line: Callable[[Line], object] | None = None
    ) -> Callable[[str], None]:
        """Bind the result to this conversation; a clear ends delivery."""

        def finish(line: str) -> None:
            with self._lock:
                if self._forgotten:
                    return
                result = Line("assistant", line)
                self._insert(result)
            if on_line is not None:
                on_line(result)

        return finish

    def _index(self, position: int | None) -> int:
        return (
            len(self._lines)
            if position is None
            else bisect_left(self._positions, (position, position))
        )

    def _insert(
        self, line: Line, position: int | None = None, started: int | None = None
    ) -> None:
        index = self._index(position)
        if position is None:
            position = next(self._sequence)
        self._positions.insert(
            index, (position, position if started is None else started)
        )
        self._lines.insert(index, line)
        self._lines = bound_lines(self._lines)
        del self._positions[: len(self._positions) - len(self._lines)]

    def reserve_typed(self) -> int:
        """Reserve write order, not content. Never split speech already underway."""
        with self._lock:
            return next(self._sequence)

    def typed(self, text: str, position: int) -> None:
        with self._lock:
            if self._forgotten:
                return
            # Only confirmation changes ordering, even if a task result arrived
            # mid-sentence. The older speech may have sealed while we waited.
            line = self._open
            if line and line.started < position:
                if line.position is None or position < line.position:
                    line.position = position
            else:
                for i, (sealed, started) in enumerate(self._positions):
                    if started < position < sealed:
                        self._positions.pop(i)
                        self._insert(self._lines.pop(i), position, started)
                        break
            self._insert(Line("user", text), position)

    def note(self, line: str | None) -> None:
        """End the question now, even if its task card is still being posted."""
        with self._lock:
            if self._open is not None and self._open.role == "user":
                self._seal()
            if line is not None:
                self.task_result_sink()(line)

    def record(
        self,
        role: TranscriptRole,
        delta: str,
        *,
        now: float | None = None,
    ) -> None:
        """Add to the open line, or start a new one after a pause or a change of role.

        A delta of only spaces separates words, but never starts a line.
        """
        at = time.monotonic() if now is None else now
        with self._lock:
            if self._forgotten or not delta:
                return
            line = self._open
            if (
                line is None
                or line.role != role
                or at - line.last_delta_at > SEGMENT_GAP_S + 1e-9
            ):
                if not (delta := delta.lstrip()):
                    return
                self._seal()
                line = self._open = _OpenLine(role, [], 0, at, next(self._sequence))
            line.parts.append(delta)
            line.size += len(delta.encode("utf-8"))
            line.last_delta_at = at
            if line.size > _MAX_SEGMENT_BYTES:
                text = _keep_tail_within("".join(line.parts), MAX_CONTINUITY_TOKENS)
                line.parts, line.size = [text], len(text.encode("utf-8"))

    def _seal(self) -> None:
        line, self._open = self._open, None
        if line is not None and (sealed := line.sealed()) is not None:
            self._insert(sealed, line.position, line.started)

    def settle(self, result: WindowCloseResult) -> None:
        """Seal the last line. Never replay content the vendor refused."""
        with self._lock:
            if result.local_reason == "content" or result.server_reason == "content":
                self.forget()
            else:
                self._seal()

    def on_forget(self, callback: Callable[[Conversation], None]) -> None:
        """Session collaborators fence their own state at the same boundary."""
        with self._lock:
            if not self._forgotten:
                self._on_forget.add(callback)

    def forget(self) -> None:
        """For good: nothing is written into it any more."""
        with self._lock:
            self._forgotten = True
            self._lines.clear()
            self._positions.clear()
            self._tasks.clear()
            self._open = None
            callbacks, self._on_forget = self._on_forget, set()
        for callback in callbacks:
            callback(self)

    # ------------------------------------------------------------------ read
    def begin(self) -> History:
        """Give a new connection the conversation so far."""
        with self._lock:
            self._seal()
            return tuple(self._lines)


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
