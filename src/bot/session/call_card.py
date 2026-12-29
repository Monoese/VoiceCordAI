"""What the status card says about a call that everybody shares."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.bot.session.live_call import CallStatus
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.notices import discord_length, escape_inline
from src.config.config import Config

JOIN, LEAVE = "Join", "Leave"
NAME_LIMIT = 32
PEOPLE_BUDGET = 300


@dataclass(frozen=True, slots=True)
class CallCard:
    status: CallStatus | None = None
    since: int | None = None  # When the open connection began, in Unix time.
    last: str = ""  # Why the last call broke off, if nobody ended it.


def duration(seconds: float) -> str:
    return f"{seconds / 60:g} min" if seconds >= 60 else f"{seconds:g}s"


def join_names(names: Iterable[str], budget: int) -> str:
    """As many names as fit, and how many more there are."""
    names = list(names)
    shown: list[str] = []
    for index, name in enumerate(names):
        rest = len(names) - index - 1
        suffix = f", +{rest} more" if rest else ""
        if discord_length(", ".join([*shown, name]) + suffix) > budget:
            shown.append(f"+{rest + 1} more")
            break
        shown.append(name)
    return ", ".join(shown)


def how_to_lines(typed_input: bool) -> str:
    line = f"**{JOIN}** to talk · **{LEAVE}** to stop"
    if typed_input:
        line += f" · `{Config.COMMAND_PREFIX}say` to type in a call"
    return line


def billing(card: CallCard) -> str:
    since = f" <t:{card.since}:R>" if card.since is not None else ""
    return f"connected{since} · silence costs too"


def status_lines(card: CallCard, model: str) -> str:
    status = card.status
    activity = ""
    if status and status.progress:
        activity = (
            "\nSearching the web…" if status.progress == "searching" else "\nChecking…"
        )
    if status and status.announcing:
        return f"🔊 **{model} · Pi update** · no mics sent. This connection can cost money.{activity}"
    if not status or not status.people:
        if status and status.state is LiveWindowState.CLOSING:
            return f"**{model} · ending the call…**"
        last = f"\n**Last call:** {card.last}" if card.last else ""
        return f"⚪ **{model} · Ready** — no mics sent{last}"
    if status.reconnecting:
        heading = f"🟡 **Reconnecting to {model}** · only a few seconds of speech fit. Wait for 🟢."
        label = "Still in"
    elif any(person.connected for person in status.people):
        heading = f"🟢 **{model}** · {billing(card)}"
        label = "Mics in the call"
    else:
        heading = f"🟡 **Connecting to {model}** · wait for 🟢 before saying much."
        label = "Waiting"
    names = (
        escape_inline(p.name[:NAME_LIMIT])
        + (" (connecting)" if not p.connected and label == "Mics in the call" else "")
        for p in status.people
    )
    return f"{heading}\n**{label}:** {join_names(names, PEOPLE_BUDGET)}{activity}"
