"""Short-lived Discord posts. Unlike Pi jobs they belong to one live connection."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import discord

from src.ai_services.events import ToolCall, ToolOutput
from src.ai_services.local_tools import NOT_AVAILABLE, parse_display
from src.bot.session.context import SessionDeps
from src.bot.session.conversation_memory import Conversation
from src.bot.session.display_links import clip_links, display_links
from src.bot.session.task_cards import message_parts, scrub, visible
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
POST_TIMEOUT_S = 5.0
FAILED = "Could not be shown."


async def _send(
    channel: discord.abc.Messageable, content: str, file: discord.File | None = None
) -> None:
    # Even an empty list of files is one for Discord. See `BoardCard.finish`.
    upload: dict[str, Any] = {"file": file} if file else {}
    await channel.send(
        content,
        **upload,
        allowed_mentions=discord.AllowedMentions.none(),
        suppress_embeds=True,
    )


class TextChannel:
    """One rolling limit per guild session, including across model switches."""

    def __init__(self, deps: SessionDeps) -> None:
        self._deps = deps
        self._recent: deque[float] = deque()

    async def show(
        self, raw: str, current: Callable[[], bool], record: Callable[[str], None]
    ) -> str:
        card = self._deps.ui.standby_message
        now = time.monotonic()
        while self._recent and self._recent[0] <= now - 60:
            self._recent.popleft()
        if not card or len(self._recent) >= 3 or not current():
            return FAILED
        try:
            title, body = parse_display(raw)
        except ValueError:
            return FAILED
        self._recent.append(now)
        try:
            async with asyncio.timeout(POST_TIMEOUT_S) as deadline:
                title = clip_links(
                    " ".join(visible(display_links(title, scrub)).split()), 120
                )
                body = visible(display_links(body, scrub))
                header = f"**Voice AI · {title}**\n"
                content, file = message_parts(header, body, "details.txt")
                if not current():
                    return FAILED
                shown = "Shown in the text channel"
                try:
                    await _send(card.channel, content, file)
                except discord.Forbidden:
                    # A rejected upload is safe to replace. A timeout may have posted.
                    if not file or not current() or deadline.expired():
                        return FAILED
                    content, _ = message_parts(header, body)
                    await _send(card.channel, content)
                    shown = "Only the beginning could be shown in the text channel"
                    body = content.removeprefix(header)
        except Exception as exc:
            log_unexpected(logger, "Discord text post failed", exc=exc)
            return FAILED
        task = asyncio.current_task()
        if deadline.expired() or not current() or (task and task.cancelling()):
            return FAILED
        preview = clip_links(" ".join(body.split()), 200)
        record(f"{shown} ({title}): {preview}")
        return shown + "."


type Replies = list[tuple[str, str | asyncio.Task[str]]]


class PendingPosts:
    """Cancel this connection's sends even when Discord is waiting for a rate limit."""

    def __init__(self) -> None:
        self._sending: set[asyncio.Task[str]] = set()

    def cancel(self) -> None:
        for task in self._sending:
            task.cancel()

    def prepare(
        self,
        calls: tuple[ToolCall, ...],
        channel: TextChannel | None,
        conversation: Conversation,
        current: Callable[[], bool],
        submit: Callable[[ToolCall], str],
    ) -> Replies:
        # Admit sibling jobs synchronously. Start posts concurrently, but preserve
        # the provider's order and one continuation per complete batch.
        replies: Replies = []
        for call in calls:
            if call.name != "show_text":
                # The board uses the current conversation in this synchronous step.
                reply = NOT_AVAILABLE if conversation.forgotten else submit(call)
                replies.append((call.call_id, reply))
            elif channel is None:
                replies.append((call.call_id, FAILED))
            else:
                task = asyncio.create_task(
                    channel.show(
                        call.arguments_json, current, conversation.task_result_sink()
                    )
                )
                self._sending.add(task)
                task.add_done_callback(self._sending.discard)
                replies.append((call.call_id, task))
        return replies


async def outputs(replies: Replies) -> tuple[ToolOutput, ...]:
    pending = [reply for _, reply in replies if not isinstance(reply, str)]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
    results = []
    for key, reply in replies:
        if isinstance(reply, asyncio.Task):
            reply = FAILED if reply.cancelled() else reply.result()
        results.append(ToolOutput(key, reply))
    return tuple(results)
