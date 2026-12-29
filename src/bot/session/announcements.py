"""Who is waiting for each task, across calls and model changes."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING
from collections.abc import Callable
from dataclasses import dataclass

from src.bot.session.conversation_memory import Conversation, ConversationMemory, Line
from src.core.consent import ConsentGrant, ConsentRegistry
from src.utils.logger import get_logger

if TYPE_CHECKING:
    from src.bot.tasks.task_question import Question

logger = get_logger(__name__)
KEEP_S = 120.0
LIMIT = 8
BACKGROUND = "Background, not a request. "


class Updates:
    """One round. Only future events follow it to a new voice session."""

    def __init__(self, number: int) -> None:
        self.number = number
        self.memory: ConversationMemory | None = None
        self._ticket: Ticket | None = None

    @property
    def ticket(self) -> Ticket | None:
        ticket = self._ticket
        # A provider can also discard a conversation on content rejection.
        if ticket and self.memory and ticket.conversation.forgotten:
            self.bind(ticket.news, self.memory, keep_audience=True)
        return self._ticket

    def bind(
        self,
        news: Announcements | None = None,
        memory: ConversationMemory | None = None,
        *,
        keep_audience: bool = False,
    ) -> None:
        old = self._ticket
        if old:
            old.news.close(old)
        self.memory = memory
        self._ticket = (
            news.expect(memory.current, self.number) if news and memory else None
        )
        if keep_audience and old and self._ticket:
            self._ticket.audience = old.audience.copy()


class Ticket:
    def __init__(
        self,
        news: Announcements,
        conversation: Conversation,
        audience: dict[int, int | None],
    ):
        self.news = news
        self.conversation = conversation
        self.audience = audience
        self.task_number: int | None = None
        self.result = conversation.task_result_sink(self.say)

    def note(self, line: str, *, background: str | None = None) -> None:
        """Tool replies already reach the model. Mirror only text actions silently."""
        if background is None:
            self.conversation.note(line)
        else:
            self.conversation.task_result_sink()(line)
            if self.news.on_background and not self.conversation.forgotten:
                self.news.on_background(self.conversation, BACKGROUND + background)

    def say(
        self,
        line: Line,
        *,
        question: Question | None = None,
        connection: object | None = None,
    ) -> Announcement:
        item = Announcement(
            line,
            self,
            self.news.clock(),
            question=question,
            connection=connection,
        )
        self.news.offer(item)
        return item


@dataclass(eq=False, slots=True)
class Announcement:
    line: Line
    ticket: Ticket
    ready_at: float
    tried: bool = False
    claimed: bool = False
    question: Question | None = None
    connection: object | None = None  # Reminders may not open or extend a visit.


class Announcements:
    def __init__(self, consent: ConsentRegistry, clock: Callable[[], float]) -> None:
        self.clock = clock
        self._consent = consent
        self._thread = threading.get_ident()
        self._jobs: set[Ticket] = set()
        self._items: list[Announcement] = []
        self.on_empty: Callable[[], None] | None = None
        self.on_background: Callable[[Conversation, str], None] | None = None
        self.on_ear_off: Callable[[], None] | None = None
        consent.subscribe(self.ear_off)

    def expect(
        self, conversation: Conversation, task_number: int | None = None
    ) -> Ticket:
        with self._consent.publication_lock:
            ticket = Ticket(self, conversation, self._consent.callers())
            ticket.task_number = task_number
            self._jobs.add(ticket)
            return ticket

    def close(self, ticket: Ticket) -> None:
        # The result still carries its ticket until delivery ends.
        self._jobs.discard(ticket)

    def disconnected(self, connection: object) -> None:
        for item in tuple(self._items):
            if item.connection is connection:
                self.done(item, "disconnected")

    def retire(self, number: int) -> None:
        for item in tuple(self._items):
            if item.ticket.task_number == number:
                self.done(item, "continued")

    def _tickets(self) -> set[Ticket]:
        return self._jobs.union(item.ticket for item in self._items)

    def joined(self, user_id: int, ear_token: int | None) -> None:
        for ticket in self._tickets():
            if user_id not in ticket.audience or ticket.audience[user_id] is not None:
                ticket.audience[user_id] = ear_token

    def opt_out(self, user_id: int, *, ear: int | None = None) -> bool:
        changed = False
        for ticket in self._tickets():
            if user_id not in ticket.audience or (
                ear is not None and ticket.audience[user_id] != ear
            ):
                continue
            if threading.get_ident() != self._thread:
                raise RuntimeError("An audience must change on the event loop")
            del ticket.audience[user_id]
            changed = True
        if not changed:
            return False
        for item in tuple(self._items):
            if not item.ticket.audience:
                self.done(item, "opted out")
        return True

    def ear_off(self, grant: ConsentGrant) -> None:
        if grant.source == "wake_word" and self.opt_out(grant.user_id, ear=grant.token):
            if self.on_ear_off:
                self.on_ear_off()

    def offer(self, item: Announcement) -> None:
        if item.ticket not in self._jobs or item.ticket.conversation.forgotten:
            return
        if not item.ticket.audience:
            self._report(item, "nobody there")
            return
        self._items.append(item)
        if len(self._items) > LIMIT:
            # The audience of a claimed line must survive through playback.
            self.done(next(line for line in self._items if not line.claimed), "full")

    def valid(self, item: Announcement) -> bool:
        return (
            item in self._items
            and not item.ticket.conversation.forgotten
            and self.clock() - item.ready_at < KEEP_S
            and (item.question is None or item.question.needed(item))
        )

    @property
    def pending(self) -> bool:
        return any(self.valid(item) for item in self._items)

    def peek(self) -> Announcement | None:
        for item in tuple(self._items):
            if not self.valid(item):
                self.done(item, "expired")
            elif not item.claimed:
                return item
        return None

    def take(self, item: Announcement) -> bool:
        if item.claimed or not self.valid(item):
            return False
        item.claimed = True
        return True

    def give_back(self, item: Announcement) -> None:
        item.claimed = False

    def done(self, item: Announcement, outcome: str) -> None:
        if item in self._items:
            self._items.remove(item)
            if item.question and item.question.item is item:
                item.question.item = None
            self._report(item, outcome)
            if not self._items and self.on_empty:
                self.on_empty()

    def _report(self, item: Announcement, outcome: str) -> None:
        logger.info(
            "Shared call: task result %s waited_s=%.1f.",
            outcome,
            self.clock() - item.ready_at,
        )

    def forget(self) -> None:
        self._jobs.clear()
        for item in tuple(self._items):
            self.done(item, "forgotten")
