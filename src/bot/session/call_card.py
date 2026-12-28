"""What the status card says about a call that everybody shares."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.bot.session.live_call import CallStatus, Participant
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.notices import discord_length, escape_inline, wake_word_name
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


def _name(person: Participant) -> str:
    name = escape_inline(person.name[:NAME_LIMIT])
    return name if person.connected else f"{name} (connecting)"


def how_to_lines() -> str:
    ear = Config.REACTION_GRANT_CONSENT
    word = f"'{wake_word_name()}'"
    return (
        f"- **Join**: Press **{JOIN}** and talk with the AI and each other. Press "
        f"**{LEAVE}** to stop. After {duration(Config.LIVE_BUTTON_IDLE_SECONDS)} without "
        "a word from you, you are out.\n"
        f"- **Type**: `{Config.COMMAND_PREFIX}say <text>` asks in an active call without turning on your mic.\n"
        f"- **Hands-free**: Add {ear} once, then say {word} to join. "
        f"**{LEAVE}**, `{Config.COMMAND_PREFIX}hangup` or "
        f"{duration(Config.LIVE_WINDOW_IDLE_SECONDS)} of silence takes you out. "
        f"Remove {ear} and I stop listening for {word}. That also ends a call you "
        f"joined by {word}, but not after **{JOIN}**: then press **{LEAVE}**.\n"
    )


def status_lines(card: CallCard, *, waiting: bool) -> str:
    """Who is in, and whether it costs money. `waiting`: the bot is in the channel."""
    status = card.status
    people = status.people if status else ()
    lines = ""
    if people:
        names = join_names(map(_name, people), PEOPLE_BUDGET)
        lines += f"- **In the call**: {names}\n"
    elif status and status.announcing:
        lines += "- **In the call**: nobody\n"
    else:
        lines += "- **In the call**: nobody, so no audio is sent\n"
        if card.last:
            lines += f"- **Last call**: {card.last}\n"
    state = status.state if status else LiveWindowState.STANDBY
    if not waiting:
        text = "Initializing..."
    elif status and status.announcing:
        text = "🔊 Task announcement. No microphone is on"
    elif state is LiveWindowState.ACTIVE:
        text = "🟢 Connected"
        if card.since is not None:
            text += f" <t:{card.since}:R>"
        text += ". Connected time costs money, silence too"
    elif status and status.reconnecting:
        text = "🟡 Connection ended. Reconnecting. Wait for 🟢 before you say much"
    elif people:
        text = "🟡 Connecting. You can speak now, but wait for 🟢 before you say much"
    elif state is LiveWindowState.STANDBY:
        text = "⚪ Not connected, so it costs nothing"
    else:
        text = "🟠 Ending the connection..."
    return f"{lines}- **AI**: {text}\n"
