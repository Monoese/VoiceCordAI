"""Shared dependencies, transport state and resource ownership for one guild."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import discord

from src.config.config import Config
from src.core.access import AccessPolicy, Action

if TYPE_CHECKING:
    from discord.ext import commands

    from src.bot.session.ai_service_coordinator import AIServiceCoordinator
    from src.bot.session.announcements import Announcements
    from src.bot.session.conversation_memory import ConversationMemory
    from src.bot.session.notices import SessionNotices
    from src.bot.session.session_ui_manager import SessionUIManager
    from src.bot.session.voice_connection_manager import VoiceConnectionManager
    from src.bot.state import BotState
    from src.core.consent import ConsentRegistry


@dataclass
class SessionFlags:
    closed: bool = False
    control_lost: bool = False
    # Temporary: reactions cannot reach us, so nothing may be captured.
    control_link_down: bool = False
    gateway_unverified: bool = False  # No automatic announcements, even during grace.
    switching_provider: bool = False
    voice_epoch: int = 0
    reader_epoch: int = 0
    voice_ok: bool = True
    reader_ok: bool = True
    deafened: bool = False  # By a moderator: Discord sends us nobody's voice.


class TaskRegistry:
    """Track owned work separately from provider cancellation tasks."""

    def __init__(self) -> None:
        self.background: set[asyncio.Task] = set()
        self.control: set[asyncio.Task] = set()

    def spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    def track_control(self, task: asyncio.Task | None) -> None:
        if task is not None:
            self.control.add(task)
            task.add_done_callback(self.control.discard)


@dataclass(frozen=True)
class SessionDeps:
    guild: discord.Guild
    bot: commands.Bot
    lock: asyncio.Lock
    bot_state: BotState
    ui: SessionUIManager
    voice: VoiceConnectionManager
    coordinator: AIServiceCoordinator
    consent: ConsentRegistry
    memory: ConversationMemory
    news: Announcements
    notices: SessionNotices
    tasks: TaskRegistry
    on_reader_stopped: Callable[[], None]
    reconcile_under_lock: Callable[[], Awaitable[None]]
    ensure_detector: Callable[[int], None]
    on_ui_control_lost: Callable[[], None]

    def restore_detectors(self) -> None:
        snap = self.consent.snapshot
        for user_id in snap.grants.keys() | snap.calls.keys():
            self.ensure_detector(user_id)


type ConnectionIssue = Literal["voice", "control", "reader"]


def connection_issue(
    flags: SessionFlags, connection: VoiceConnectionManager
) -> ConnectionIssue | None:
    """What keeps the bot from hearing people, the first thing to recover first."""
    if flags.control_link_down:
        return "control"
    if not flags.voice_ok or not connection.is_connected():
        return "voice"
    return None if flags.reader_ok else "reader"


def in_voice_channel(
    connection: VoiceConnectionManager,
    user_id: int,
) -> bool:
    """True if `user_id` is in the bot's current voice channel."""
    channel = connection.current_channel()
    if channel is None:
        return False
    return user_id in channel.voice_states


def current_access_policy() -> AccessPolicy:
    """Build the policy from Config at check time, so it never goes stale."""
    return AccessPolicy(
        frozenset(Config.ALLOWED_ROLE_IDS), frozenset(Config.ALLOWED_USER_IDS)
    )


def may_interact(
    guild: discord.Guild,
    user_id: int,
    member: discord.Member | discord.User | None = None,
) -> bool:
    """True if `user_id` may grant consent or be captured.

    Fails closed when the policy is restricted and the member is not cached.
    """
    policy = current_access_policy()
    if not policy.is_restricted:
        return True
    if member is None or isinstance(member, discord.User):
        member = guild.get_member(user_id)
    return policy.is_allowed(member, Action.INTERACT, user_id=user_id)


def refusal(
    flags: SessionFlags,
    guild: discord.Guild,
    user_id: int,
    member: discord.Member | discord.User | None = None,
) -> Literal["access", "switching"] | None:
    """Why a new call or press is refused. An ear alone starts neither."""
    if not may_interact(guild, user_id, member):
        return "access"
    return "switching" if flags.switching_provider else None
