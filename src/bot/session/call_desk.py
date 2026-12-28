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
    may_interact,
    refusal,
)
from src.bot.session.show_text import TextChannel
from src.bot.session.task_text import normalize, typed_refusal
from src.bot.session.live_call import (
    CallFailed,
    CallNotice,
    CallQuiet,
    CallStatus,
    CallTrouble,
    LiveCall,
    Outcome,
    PersonLeft,
    SpeechLost,
    SubmitTool,
    ToolFailed,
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
from src.core.consent import ConsentGrant
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)

type Press = Callable[[discord.Interaction, Literal["join", "leave"]], Awaitable[None]]

_ENDED = {
    "disconnect": "the connection broke",
    "expired": "the provider ended the connection",
    "content": "the provider refused the content",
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


def not_in_call(opted_out: bool) -> str:
    if opted_out:
        return "You are not in the call, and I won't read results aloud for you."
    return "You are not in the call."


class CallDesk:
    """Buttons, wake word and texts for one `LiveCall`."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        provider: LiveProvider,
        on_capture_lost: Callable[[int], None],
        stop_user: Callable[[int], tuple[bool, bool]],
        *,
        submit_tool: SubmitTool | None,
        text_channel: TextChannel,
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._stop_user = stop_user
        self._since: int | None = None
        self._since_epoch = 0  # Which connection that was.
        self._last = ""
        self._reconnecting = False
        self._heard = False
        self._end_pending = False
        channel = deps.voice.current_channel()
        self.call = LiveCall(
            guild_id=deps.guild.id,
            channel_id=channel.id if channel is not None else deps.guild.id,
            provider=provider,
            output=deps.voice.audio_playback_manager,
            consent=deps.consent,
            memory=deps.memory,
            news=deps.news,
            may_visit=self._may_visit,
            may_hear=lambda uid: (
                in_voice_channel(deps.voice, uid) and may_interact(deps.guild, uid)
            ),
            is_member_present=lambda uid: in_voice_channel(deps.voice, uid),
            link_ok=self._link_ok,
            on_status_change=self._on_status,
            on_notice=self._on_notice,
            on_capture_lost=on_capture_lost,
            submit_tool=submit_tool,
            text_channel=text_channel,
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
        permit = self._permit(user.id)
        if outcome.done():
            text = self._join_text(user, outcome.result(), permit)
            await self._answer(interaction, text)
            return
        # Connecting may take longer than Discord waits for a first answer.
        waiting = await deliver(
            interaction.response.defer(ephemeral=True, thinking=True)
        )
        await outcome
        # Anything may have happened since, so the text is made only now.
        text = self._join_text(user, outcome.result(), permit)
        if not waiting or not await deliver(
            interaction.followup.send(text, ephemeral=True)
        ):
            self._tell_in_channel(user)

    def _permit(self, user_id: int) -> ConsentGrant | None:
        """One stay in the call: another one, in any call, has another permit."""
        return self._deps.consent.snapshot.get(user_id, "call")

    async def leave_clicked(self, interaction: discord.Interaction) -> None:
        """Always possible, also for somebody who may not join any more."""
        user_id = interaction.user.id
        left, opted_out = self._stop_user(user_id)
        await self._answer(interaction, self._left_text(user_id, left, opted_out))

    def _left_text(self, user_id: int, left: bool, opted_out: bool) -> str:
        if not left:
            return not_in_call(opted_out)
        text = "You left. Nothing you say is sent any more."
        if user_id in self._deps.consent.snapshot.grants:
            text += f" I still listen for '{wake_word_name()}'."
        if self.call.status.people:
            return f"{text} The others go on."
        return f"{text} Nobody is in the call any more, so it ends."

    async def _answer(self, interaction: discord.Interaction, text: str) -> None:
        if not await deliver(interaction.response.send_message(text, ephemeral=True)):
            self._tell_in_channel(interaction.user)

    def _tell_in_channel(self, user: discord.User | discord.Member) -> None:
        """Discord lost a private answer. This stays true whatever they do next."""
        name = member_display_name(self._deps.guild, user.id, user)
        self._deps.notices.spawn_notice(
            f"{escape_inline(name)}: I couldn't answer your click. "
            "The status card shows who is in the call."
        )

    def _link_ok(self) -> bool:
        return (
            not self._flags.closed
            and not self._flags.control_lost
            and connection_issue(self._flags, self._deps.voice) is None
        )

    def _may_visit(self) -> bool:
        me = self._deps.guild.me
        voice = me.voice if me is not None else None
        return (
            self._link_ok()
            and not self._flags.switching_provider
            and not self._flags.gateway_unverified
            and voice is not None
            and not voice.mute
        )

    def _join_text(
        self,
        user: discord.User | discord.Member,
        outcome: Outcome,
        permit: ConsentGrant | None,
    ) -> str:
        why = self._deps.notices.why
        now = self._permit(user.id)
        if now is not permit and (now or outcome in ("joined", "again")):
            return "That was an earlier click. The status card shows who is in the call now."
        limit = duration(Config.LIVE_BUTTON_IDLE_SECONDS)
        if now is not None and self._flags.deafened:
            return "You're in the call, but I can't hear you: I'm server-deafened."
        if now is not None and not self.call.hears(user.id):
            return (
                "You're in the call, but I'm connecting again. Wait for 🟢 on the card."
            )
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
            case "absent" | "ending":
                return why("join", outcome)
        if reason := cannot_join(self._deps, self._flags, user):
            return why("join", reason)
        if outcome == "failed":
            return "That didn't work, so you are not in the call. The status card says why."
        return why("join", "voice")

    def said_wake_word(self, user_id: int, grant_token: int, after_seq: int) -> None:
        """The cue means: I hear you now. So it comes only when that is true."""
        name = member_display_name(self._deps.guild, user_id)
        outcome = self.call.join(user_id, name, WakeWord(grant_token, after_seq))
        permit = self._permit(user_id)

        def answer(done: asyncio.Future[Outcome]) -> None:
            if done.cancelled():
                return
            if done.result() == "no_capture":
                self._deps.notices.ignored(user_id, "word", "voice")
            elif done.result() == "ending":
                self._deps.notices.ignored(user_id, "word", "ending")
            elif done.result() in ("joined", "again") and not self._reconnecting:
                still = self._permit(user_id) is permit and self.call.hears(user_id)
                if still and not self._flags.deafened and not self._cue():
                    self._deps.notices.spawn_notice(
                        f"{escape_inline(name)}: you're in the call, and I hear you."
                    )

        outcome.add_done_callback(answer)

    def _cue(self, sound: str = "live_start") -> bool:
        """False if it should have played, and did not."""
        if not Config.LIVE_READY_CUE or self._flags.closed or self._flags.control_lost:
            return True
        try:
            return self._deps.voice.audio_playback_manager.overlay_cue(sound)
        except Exception as exc:
            log_unexpected(
                logger, "The cue failed in guild %s", self._deps.guild.id, exc=exc
            )
            return False

    # ------------------------------------------------------------- commands
    async def say(self, ctx: commands.Context, text: str) -> None:
        async def acknowledge() -> None:
            await ctx.defer(ephemeral=True)

        uid = ctx.author.id
        text = normalize(text)
        if not in_voice_channel(self._deps.voice, uid):
            reply = "Join my voice channel first."
        elif reason := typed_refusal(text):
            reply = reason
        else:
            reply = await self.call.say(uid, text, acknowledge=acknowledge)
        await ctx.send(reply)

    def end_for_switch(self) -> None:
        if self.call.hangup("handoff"):
            self._interrupted()

    async def answer_hangup(
        self, ctx: commands.Context, left: bool, opted_out: bool
    ) -> None:
        """`/hangup` took out only whoever sent it."""
        await ctx.send(self._left_text(ctx.author.id, left, opted_out))

    # ---------------------------------------------------------------- news
    def _interrupted(self) -> None:
        """One end sound per stretch of connected speech, even if recovery fails."""
        if self._heard:
            self._heard = False
            self._end_pending = True
            if self._flags.voice_ok and self._deps.voice.is_connected():
                self.voice_restored()

    def voice_restored(self) -> None:
        if self._end_pending:
            self._end_pending = False
            self._cue("live_end")

    def _on_status(self, status: CallStatus) -> None:
        if status.announcing:
            self._since = None
        if status.reconnecting:
            self._interrupted()
        connected = any(p.connected for p in status.people)
        if connected or not status.people:
            self._heard = connected
        if self._reconnecting and not self._flags.deafened and connected:
            self._cue()
        self._reconnecting = status.reconnecting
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
                self._interrupted()
                self._last = "ended when the connection to Discord dropped"
                self._show(self.call.status)
            case PersonLeft():
                pass  # They did it themselves, or everybody is told why.
            case ToolFailed():
                notices.spawn_notice(
                    "The last request may not have worked. "
                    "If it was a task, check its card before you ask again."
                )
            case SpeechLost():
                notices.spawn_notice(
                    "I missed some words while connecting. Please repeat them when the card turns green."
                )
            case CallFailed(category, False, code, tries):
                ref = secrets.token_hex(4)
                logger.warning(
                    "Guild %s: shared call failed to open category=%s ref=%s",
                    self._deps.guild.id,
                    category,
                    ref,
                )
                refused = category == "connection" and code is not None
                reason = (
                    call_error(code, spec)
                    if refused
                    else f": {open_error(category, spec)}"
                )
                if tries:
                    self._ended(reason, tries)
                else:
                    self._broke_off(
                        f"Couldn't start the call{reason}.", f" (ref `{ref}`)"
                    )
            case CallFailed(category, tries=tries):
                cause = f": {_ENDED[category]}" if category in _ENDED else None
                self._ended(cause or call_error(category, spec), tries)
            case CallQuiet(seconds):
                notices.spawn_notice(
                    f"Nobody has spoken for {duration(seconds)}. I'm still connected to "
                    f"{vendor_name(spec)}. Even silence can cost money. "
                    f"Press **{LEAVE}** if you're done."
                )
            case CallTrouble(code):
                notices.spawn_notice(
                    f"The call goes on, but it hit an error{call_error(code, spec)}. "
                    "If you didn't get an answer, please ask again."
                )

    def _ended(self, cause: str, tries: int) -> None:
        after = f" after {tries} tries" if tries > 1 else ""
        self._broke_off(
            f"The call ended for everybody{after}{cause}.",
            f" Press **{JOIN}** or say '{wake_word_name()}' to start again.",
        )

    def _broke_off(self, what: str, more: str) -> None:
        self._interrupted()
        self._last = what
        self._show(self.call.status)
        self._deps.notices.spawn_notice(what + more)
