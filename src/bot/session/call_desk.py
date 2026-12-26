"""How people get in and out of the shared call, and what they are told about it."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any

import discord
from discord.ext import commands

from src.ai_services.interface import LiveProvider
from src.bot.session.call_card import JOIN, LEAVE, CallCard, duration
from src.bot.session.call_errors import call_error, open_error, vendor_name
from src.bot.session.context import (
    SessionDeps,
    SessionFlags,
    connection_issue,
    in_voice_channel,
    refusal,
)
from src.bot.session.live_call import (
    CallFailed,
    CallNotice,
    CallQuiet,
    CallStatus,
    LiveCall,
    Outcome,
    PersonLeft,
    WakeWord,
)
from src.bot.session.live_policy import LiveWindowState
from src.bot.session.notices import (
    IgnoredReason,
    escape_inline,
    member_display_name,
    wake_word_name,
)
from src.config.config import Config
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

type Click = Callable[[discord.Interaction], Awaitable[None]]

_ENDED = {
    "expired": "the provider's time limit was reached",
    "window_cap": "the provider's time limit was reached",
    "content": "the provider ended it",
    "requires_reconnection": "the provider ended it",
    "stalled": "the connection was too slow for your voices",
}


class CallButtons(discord.ui.View):
    def __init__(self, join: Click, leave: Click) -> None:
        super().__init__(timeout=None)
        self._join, self._leave = join, leave

    @discord.ui.button(label=JOIN, style=discord.ButtonStyle.success)
    async def join_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button[CallButtons]
    ) -> None:
        await self._join(interaction)

    @discord.ui.button(label=LEAVE, style=discord.ButtonStyle.secondary)
    async def leave_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button[CallButtons]
    ) -> None:
        await self._leave(interaction)

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "A button of the status card failed", exc=error)


class CallDesk:
    """Buttons, wake word and texts for one `LiveCall`."""

    def __init__(
        self, deps: SessionDeps, flags: SessionFlags, provider: LiveProvider
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._since: int | None = None
        self._last = ""
        channel = deps.voice.current_channel()
        self.call = LiveCall(
            guild_id=deps.guild.id,
            channel_id=channel.id if channel is not None else deps.guild.id,
            provider=provider,
            output=deps.voice.audio_playback_manager,
            consent=deps.consent,
            memory=deps.memory,
            is_member_present=lambda uid: in_voice_channel(deps.voice, uid),
            on_status_change=self._on_status,
            on_notice=self._on_notice,
        )

    def buttons(self) -> CallButtons:
        return CallButtons(self.join_clicked, self.leave_clicked)

    # -------------------------------------------------------------- joining
    def _refusal(self, user: discord.User | discord.Member) -> IgnoredReason | None:
        flags = self._flags
        if flags.closed or flags.control_lost:
            return "ended"
        return refusal(flags, self._deps.guild, user.id, user) or connection_issue(
            flags, self._deps.voice
        )

    async def join_clicked(self, interaction: discord.Interaction) -> None:
        """They are in before the first await. What they get to read follows that."""
        user = interaction.user
        if why := self._refusal(user):
            await self._answer(interaction, self._deps.notices.why("join", why))
            return
        name = member_display_name(self._deps.guild, user.id, user)
        outcome = self.call.join(user.id, name)
        if outcome.done():
            await self._answer(interaction, self._outcome_text(outcome.result()))
            return
        # Connecting may take longer than Discord waits for a first answer.
        waiting = await self._deliver(
            interaction.response.defer(ephemeral=True, thinking=True)
        )
        text = self._outcome_text(await outcome)
        if outcome.result() == "failed" and (why := self._refusal(user)):
            text = self._deps.notices.why("join", why)
        if not waiting or not await self._deliver(
            interaction.followup.send(text, ephemeral=True)
        ):
            self._tell_in_channel(user.id, name, text)

    async def leave_clicked(self, interaction: discord.Interaction) -> None:
        """Always possible, also for somebody who may not join any more."""
        await self._answer(interaction, self._leave(interaction.user.id))

    def _leave(self, user_id: int) -> str:
        if not self.call.leave(user_id):
            return "You are not in the call, so nothing you say is sent."
        if self.call.status.people:
            return "You left. Nothing you say is sent any more. The others go on."
        return "You left. Nobody is in the call any more, so it ends."

    async def _answer(self, interaction: discord.Interaction, text: str) -> None:
        if not await self._deliver(
            interaction.response.send_message(text, ephemeral=True)
        ):
            user = interaction.user
            name = member_display_name(self._deps.guild, user.id, user)
            self._tell_in_channel(user.id, name, text)

    async def _deliver(self, sending: Awaitable[object]) -> bool:
        """Discord may have given up on the click. That changes nothing in the call."""
        try:
            await sending
            return True
        except Exception as exc:
            logger.warning(
                "Could not answer a click in guild %s (%s).",
                self._deps.guild.id,
                type(exc).__name__,
            )
            return False

    def _tell_in_channel(self, user_id: int, name: str, text: str) -> None:
        self._deps.notices.throttled_notice(
            ("click", user_id, text), f"{escape_inline(name)}: {text}", 20.0
        )

    def _outcome_text(self, outcome: Outcome) -> str:
        why = self._deps.notices.why
        limit = duration(Config.LIVE_BUTTON_IDLE_SECONDS)
        match outcome:
            case "joined":
                return (
                    f"You're in. I hear you now. Press **{LEAVE}** to stop. "
                    f"After {limit} without a word from you, you are out."
                )
            case "again":
                return f"You're already in the call. I hear you, for another {limit}."
            case "left":
                return "You left before the call was ready."
            case "absent":
                return why("join", "absent")
            case "failed":
                return "That didn't work, so you are not in the call. The status card says why."
            case "denied" | "no_capture":
                return why("join", "voice")

    def said_wake_word(self, user_id: int, grant_token: int, after_seq: int) -> None:
        """The cue means: I hear you now. So it comes only when that is true."""
        name = member_display_name(self._deps.guild, user_id)
        outcome = self.call.join(user_id, name, WakeWord(grant_token, after_seq))
        permit = self._deps.consent.snapshot.get(user_id, "call")

        def answer(done: asyncio.Future[Outcome]) -> None:
            if done.cancelled():
                return
            if done.result() == "no_capture":
                self._deps.notices.ignored(user_id, "word", "voice")
            elif done.result() in ("joined", "again"):
                now = self._deps.consent.snapshot.get(user_id, "call")
                if permit is not None and now is permit:  # They are still in.
                    self._cue()

        outcome.add_done_callback(answer)

    def _cue(self) -> None:
        if not Config.LIVE_READY_CUE or self._flags.closed or self._flags.control_lost:
            return
        try:
            self._deps.voice.audio_playback_manager.overlay_cue("live_start")
        except Exception as exc:
            log_unexpected(
                logger, "The cue failed in guild %s", self._deps.guild.id, exc=exc
            )

    # ------------------------------------------------------------- commands
    async def hangup(self, ctx: commands.Context) -> None:
        """`/hangup` takes out only whoever sends it."""
        others = bool(self.call.status.people)
        if ctx.author.id in self.call:
            await ctx.send(self._leave(ctx.author.id))
        elif others:
            await ctx.send(
                "You are not in the call. "
                f"`{Config.COMMAND_PREFIX}disconnect` ends it for everybody."
            )
        else:
            await ctx.send("There is no call to end.")

    # ---------------------------------------------------------------- news
    def _on_status(self, status: CallStatus) -> None:
        if not status.people:
            self._since = None
        elif status.state is LiveWindowState.ACTIVE:
            self._last = ""
            self._since = self._since or int(time.time())
        self._show(status)

    def _show(self, status: CallStatus) -> None:
        self._deps.ui.call_card = CallCard(status, self._since, self._last)
        self._deps.ui.schedule_update()

    def _on_notice(self, notice: CallNotice) -> None:
        notices, spec = self._deps.notices, self._deps.coordinator.active_spec
        match notice:
            case PersonLeft(person, "idle") if person.way == "button":
                limit = duration(Config.LIVE_BUTTON_IDLE_SECONDS)
                notices.spawn_notice(
                    f"{escape_inline(person.name)}: you said nothing for {limit}, so I "
                    f"took you out of the call. Press **{JOIN}** to come back."
                )
            case PersonLeft(_, "voice_lost"):
                self._last = "ended when the connection to Discord dropped"
                self._show(self.call.status)
            case PersonLeft():
                pass  # They did it themselves, or everybody is told why.
            case CallFailed(category, opened=False):
                ref = secrets.token_hex(4)
                logger.warning(
                    "Guild %s: shared call failed to open category=%s ref=%s",
                    self._deps.guild.id,
                    category,
                    ref,
                )
                self._broke_off(
                    f"Couldn't start the call: {open_error(category, spec)}.",
                    f" (ref `{ref}`)",
                )
            case CallFailed(category):
                cause = f": {_ENDED[category]}" if category in _ENDED else None
                self._broke_off(
                    f"The call ended for everybody{cause or call_error(category, spec)}.",
                    f" Press **{JOIN}** or say '{wake_word_name()}' to start again.",
                )
            case CallQuiet(seconds):
                notices.throttled_notice(
                    ("call_quiet",),
                    f"Nobody has said anything for {duration(seconds)}. I'm still "
                    f"listening, and {vendor_name(spec)} still charges for the call. "
                    f"Press **{LEAVE}** if you are done.",
                    600.0,
                )

    def _broke_off(self, what: str, more: str) -> None:
        self._last = what
        self._show(self.call.status)
        self._deps.notices.throttled_notice(("call_failed", what), what + more, 10.0)
