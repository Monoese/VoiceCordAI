"""How people get in and out of the shared call, and what they are told about it."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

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
    CallTrouble,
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

type Press = Callable[[discord.Interaction, Literal["join", "leave"]], Awaitable[None]]

_ENDED = {
    "disconnect": "the connection broke",
    "expired": "the provider's time limit was reached",
    "window_cap": "the provider's time limit was reached",
    "content": "the provider ended it",
    "requires_reconnection": "the provider ended it",
    "stalled": "the connection was too slow for your voices",
}


class CallButtons(discord.ui.View):
    """Belongs to a card, which may outlive the call. So it is told what was pressed."""

    def __init__(self, press: Press) -> None:
        super().__init__(timeout=None)
        self._press = press

    @discord.ui.button(label=JOIN, style=discord.ButtonStyle.success)
    async def join_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button[CallButtons]
    ) -> None:
        await self._press(interaction, "join")

    @discord.ui.button(label=LEAVE, style=discord.ButtonStyle.secondary)
    async def leave_button(
        self, interaction: discord.Interaction, _button: discord.ui.Button[CallButtons]
    ) -> None:
        await self._press(interaction, "leave")

    async def on_error(
        self,
        interaction: discord.Interaction,
        error: Exception,
        item: discord.ui.Item[Any],
    ) -> None:
        log_unexpected(logger, "A button of the status card failed", exc=error)


async def deliver(sending: Awaitable[object]) -> bool:
    """Discord may have given up on the click. That changes nothing in the call."""
    try:
        await sending
        return True
    except Exception as exc:
        logger.warning("Could not answer a click (%s).", type(exc).__name__)
        return False


def cannot_join(
    deps: SessionDeps, flags: SessionFlags, user: discord.User | discord.Member
) -> IgnoredReason | None:
    if flags.closed or flags.control_lost:
        return "ended"
    if why := refusal(flags, deps.guild, user.id, user):
        return why
    return connection_issue(flags, deps.voice) or ("deaf" if flags.deafened else None)


class CallDesk:
    """Buttons, wake word and texts for one `LiveCall`."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        provider: LiveProvider,
        on_capture_lost: Callable[[int], None],
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._since: int | None = None
        self._since_epoch = 0  # Which connection that was.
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
            on_capture_lost=on_capture_lost,
        )

    # -------------------------------------------------------------- joining
    async def join_clicked(self, interaction: discord.Interaction) -> None:
        """They are in before the first await. What they get to read follows that."""
        user = interaction.user
        if why := cannot_join(self._deps, self._flags, user):
            await self._answer(interaction, self._deps.notices.why("join", why))
            return
        name = member_display_name(self._deps.guild, user.id, user)
        outcome = self.call.join(user.id, name)
        if outcome.done():
            await self._answer(interaction, self._join_text(user, outcome.result()))
            return
        # Connecting may take longer than Discord waits for a first answer.
        waiting = await deliver(
            interaction.response.defer(ephemeral=True, thinking=True)
        )
        await outcome
        # They may have done something else since, so the text is made only now.
        text = self._join_text(user, outcome.result())
        if not waiting or not await deliver(
            interaction.followup.send(text, ephemeral=True)
        ):
            self._tell_in_channel(user)

    async def leave_clicked(self, interaction: discord.Interaction) -> None:
        """Always possible, also for somebody who may not join any more."""
        await self._answer(interaction, self._leave(interaction.user.id))

    def _leave(self, user_id: int) -> str:
        if not self.call.leave(user_id):
            return "You are not in the call, so nothing you say is sent."
        text = "You left. Nothing you say is sent any more."
        if user_id in self._deps.consent.snapshot.grants:
            text += f" I still listen for '{wake_word_name()}'."
        if self.call.status.people:
            return f"{text} The others go on."
        return f"{text} Nobody is in the call any more, so it ends."

    async def _answer(self, interaction: discord.Interaction, text: str) -> None:
        if not await deliver(interaction.response.send_message(text, ephemeral=True)):
            self._tell_in_channel(interaction.user)

    def _presence(self, user_id: int) -> Literal["heard", "waiting", "out"]:
        """Whether this person is in the call at this moment."""
        for person in self.call.status.people:
            if person.user_id == user_id:
                return "heard" if person.connected else "waiting"
        return "out"

    def _tell_in_channel(self, user: discord.User | discord.Member) -> None:
        """Discord lost a private answer. Say only what the card shows anyway."""
        text = {
            "heard": "you are in the call, and I hear you.",
            "waiting": "you are in the call, and I'm still connecting.",
            "out": "you are not in the call.",
        }[self._presence(user.id)]
        name = member_display_name(self._deps.guild, user.id, user)
        self._deps.notices.spawn_notice(f"{escape_inline(name)}: {text}")

    def _join_text(self, user: discord.User | discord.Member, outcome: Outcome) -> str:
        why = self._deps.notices.why
        limit = duration(Config.LIVE_BUTTON_IDLE_SECONDS)
        match self._presence(user.id), outcome:
            case "heard", "again":
                return f"You're already in the call. I hear you, for another {limit}."
            case "heard", _:
                return (
                    f"You're in. I hear you now. Press **{LEAVE}** to stop. "
                    f"After {limit} without a word from you, you are out."
                )
            case "waiting", _:
                return "You're in the call, but I'm connecting again. Wait for 🟢 on the card."
            case _, "joined" | "again":
                return "You are out of the call again, so nothing you say is sent."
            case _, "left":
                return "You left before the call was ready."
            case _, "absent" | "ending" as reason:
                return why("join", reason)
        if reason := cannot_join(self._deps, self._flags, user):
            return why("join", reason)
        if outcome == "failed":
            return "That didn't work, so you are not in the call. The status card says why."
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
            elif done.result() == "ending":
                self._deps.notices.ignored(user_id, "word", "ending")
            elif done.result() in ("joined", "again"):
                now = self._deps.consent.snapshot.get(user_id, "call")
                heard = self._presence(user_id) == "heard"
                if heard and now is permit and not self._cue():
                    self._deps.notices.spawn_notice(
                        f"{escape_inline(name)}: you're in the call, and I hear you."
                    )

        outcome.add_done_callback(answer)

    def _cue(self) -> bool:
        """False if it should have played, and did not."""
        if not Config.LIVE_READY_CUE or self._flags.closed or self._flags.control_lost:
            return True
        try:
            return self._deps.voice.audio_playback_manager.overlay_cue("live_start")
        except Exception as exc:
            log_unexpected(
                logger, "The cue failed in guild %s", self._deps.guild.id, exc=exc
            )
            return False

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
        new = status.window_epoch != self._since_epoch
        if status.people and status.state is LiveWindowState.ACTIVE and new:
            self._last = ""
            self._since, self._since_epoch = int(time.time()), status.window_epoch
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
                    ("call_quiet", self.call.status.window_epoch),
                    f"Nobody has said anything for {duration(seconds)}. I'm still "
                    f"connected to {vendor_name(spec)}, and that costs money in silence "
                    f"too. Press **{LEAVE}** if you are done.",
                    600.0,
                )
            case CallTrouble(code):
                notices.throttled_notice(
                    ("call_trouble",),
                    f"The call goes on, but it hit an error{call_error(code, spec)}. "
                    "If you didn't get an answer, please ask again.",
                    10.0,
                )

    def _broke_off(self, what: str, more: str) -> None:
        self._last = what
        self._show(self.call.status)
        self._deps.notices.throttled_notice(("call_failed", what), what + more, 10.0)
