"""How people get in and out of the shared call, and what they are told about it."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import secrets
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import discord
from discord.ext import commands

from src.ai_services.interface import LiveProvider
from src.bot.session.call_card import JOIN, LEAVE, CallCard, duration
from src.bot.session.call_errors import ASK_AGAIN, call_error, open_error, vendor_name
from src.bot.session.context import (
    SessionDeps,
    SessionFlags,
    connection_issue,
    in_voice_channel,
    refusal,
)
from src.bot.session.show_text import TextChannel
from src.bot.tasks.task_board import TaskBoard
from src.bot.tasks.task_text import normalize, typed_refusal
from src.ai_services.events import CloseReason
from src.bot.session.live_call import (
    CallFailed,
    CallNotice,
    CostReminder,
    Participant,
    CallStatus,
    CallTrouble,
    LiveCall,
    Outcome,
    PersonLeft,
    SpeechLost,
    ToolFailed,
    WakeWord,
)
from src.bot.session.call_settings import LiveWindowState
from src.bot.session.notices import (
    DEAFENED,
    RECEIPT_S,
    receipt,
    IgnoredReason,
    escape_inline,
    member_display_name,
    wake_word_name,
)
from src.config.config import Config
from src.core.consent import ConsentGrant
from src.bot.session.past_cards import record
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
    if why := refusal(flags, deps, user.id):
        return why
    return connection_issue(flags, deps.voice) or ("deaf" if flags.deafened else None)


EARLIER_CLICK = "That was an earlier click. Check the card for current mics."


def stop_text(deps: SessionDeps, user_id: int, ended: bool, opted_out: bool) -> str:
    text = "Your mic is out of the call." if ended else "You’re not in the call."
    if user_id in deps.consent.snapshot.grants:
        text += f" Remove {Config.REACTION_GRANT_CONSENT} to turn off “{wake_word_name()}” too."
    if opted_out:
        text += " You opted out of spoken updates. Others may still hear them."
    if deps.ui.has_work():
        text += f" Tasks continue. Use `{Config.COMMAND_PREFIX}cancel` to stop one."
    return text


class CallDesk:
    """Buttons, wake word and texts for one `LiveCall`."""

    def __init__(
        self,
        deps: SessionDeps,
        flags: SessionFlags,
        provider: LiveProvider,
        on_capture_lost: Callable[[int], None],
        stop_user: Callable[[int, CloseReason], tuple[bool, bool]],
        *,
        board: TaskBoard,
        text_channel: TextChannel,
    ) -> None:
        self._deps = deps
        self._flags = flags
        self._stop_user = stop_user
        self._since: int | None = None
        self._since_epoch = 0  # Which connection that was.
        self._last = ""
        self._end_pending = False
        self._cost_message: discord.Message | None = None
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
            has_access=deps.coordinator.board.settings.allows,
            on_access_lost=lambda uid: stop_user(uid, "access"),
            is_member_present=lambda uid: in_voice_channel(deps.voice, uid),
            link_ok=self._link_ok,
            on_status_change=self._on_status,
            on_sound=self._sound,
            on_join=deps.ensure_detector,
            on_voice_leave=stop_user,
            on_notice=self._on_notice,
            on_capture_lost=on_capture_lost,
            board=board,
            admission=deps.coordinator.manager_admission,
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
        if waiting:
            try:
                reply = await interaction.followup.send(text, ephemeral=True, wait=True)
            except Exception as exc:
                logger.warning("Could not answer a click (%s).", type(exc).__name__)
            else:
                with suppress(Exception):
                    await reply.delete(delay=RECEIPT_S)
                return
        self._tell_in_channel(user)

    def _permit(self, user_id: int) -> ConsentGrant | None:
        """One stay in the call: another one, in any call, has another permit."""
        return self._deps.consent.snapshot.get(user_id, "call")

    async def leave_clicked(self, interaction: discord.Interaction) -> None:
        """Always possible, also for somebody who may not join any more."""
        user_id = interaction.user.id
        left, opted_out = self._stop_user(user_id, "user_hangup")
        await self._answer(interaction, stop_text(self._deps, user_id, left, opted_out))

    async def _answer(self, interaction: discord.Interaction, text: str) -> None:
        if not await deliver(
            interaction.response.send_message(
                text, ephemeral=True, delete_after=RECEIPT_S
            )
        ):
            self._tell_in_channel(interaction.user)

    def _tell_in_channel(self, user: discord.User | discord.Member) -> None:
        """Discord lost a private answer. This stays true whatever they do next."""
        name = member_display_name(self._deps.guild, user.id, user)
        self._deps.notices.spawn_notice(
            f"{escape_inline(name)}: check the card for your mic status."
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
            return EARLIER_CLICK
        limit = duration(self.call.button_limit(user.id))
        if now is not None and self._flags.deafened:
            return DEAFENED
        if now is not None and not self.call.hears(user.id):
            return "Reconnecting. Wait for 🟢 on the card."
        match outcome:
            case "joined":
                return f"You’re in. **{LEAVE}** stops your mic. You’re out after {limit} of silence."
            case "again":
                return f"Still in. Your {limit} silence timer restarted."
            case "left":
                return "You left before the call was ready."
            case "absent" | "ending":
                return why("join", outcome)
        if reason := cannot_join(self._deps, self._flags, user):
            return why("join", reason)
        if outcome == "failed":
            return "You’re not connected. Check the card for the reason."
        return why("join", "voice")

    def said_wake_word(
        self,
        user_id: int,
        grant_token: int,
        after_seq: int,
        arrival_at: float | None = None,
    ) -> None:
        """The cue means: I hear you now. So it comes only when that is true."""
        name = member_display_name(self._deps.guild, user_id)
        outcome = self.call.join(
            user_id, name, WakeWord(grant_token, after_seq, arrival_at)
        )

        def answer(done: asyncio.Future[Outcome]) -> None:
            if done.cancelled():
                return
            if done.result() == "no_capture":
                self._deps.notices.ignored(user_id, "word", "voice")
            elif done.result() == "ending":
                self._deps.notices.ignored(user_id, "word", "ending")

        outcome.add_done_callback(answer)

    def _sound(self, cue: Participant | Literal["end", "fail"]) -> None:
        if cue == "end":
            self._end_pending = True
            if self._flags.voice_ok and self._deps.voice.is_connected():
                self.voice_restored()
        elif cue == "fail":
            self._cue("live_fail")
        elif not self._flags.deafened and not self._cue() and cue.way == "word":
            self._deps.notices.spawn_notice(
                f"{escape_inline(cue.name)}, you can speak now."
            )

    def _cue(self, sound: str = "live_start") -> bool:
        """False if it should have played, and did not."""
        if self._flags.closed or self._flags.control_lost:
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
            reply = "Join my voice channel first. You can stay muted."
        elif reason := typed_refusal(text):
            reply = reason
        else:
            reply = await self.call.say(uid, text, acknowledge=acknowledge)
        await receipt(ctx, reply)

    def end_for_switch(self) -> None:
        self.call.hangup("handoff")

    async def answer_hangup(
        self, ctx: commands.Context, left: bool, opted_out: bool
    ) -> None:
        """`/hangup` took out only whoever sent it."""
        await receipt(ctx, stop_text(self._deps, ctx.author.id, left, opted_out))

    # ---------------------------------------------------------------- news
    def voice_restored(self) -> None:
        if self._end_pending:
            self._end_pending = False
            self._cue("live_end")

    def _on_status(self, status: CallStatus) -> None:
        if self._cost_message is not None and self.call.reminder is None:
            self.call.track_cost_notice(self._delete_cost(self._cost_message))
            self._cost_message = None
        new = status.window_epoch != self._since_epoch
        if status.state is LiveWindowState.ACTIVE and new:
            if status.people:
                self._last = ""
            self._since, self._since_epoch = int(time.time()), status.window_epoch
        self._show(status)

    def _show(self, status: CallStatus) -> None:
        self._deps.ui.call_card = CallCard(status, self._since, self._last)
        self._deps.ui.schedule_update()

    def _on_notice(self, notice: CallNotice) -> None:
        notices, spec = self._deps.notices, self._deps.coordinator.active_spec
        match notice:
            case PersonLeft(person, "no_reply") if person.way == "button":
                limit = duration(notice.no_reply_s)
                notices.spawn_notice(
                    f"{escape_inline(person.name)}: you left after {limit} without interaction. **{JOIN}** to return."
                )
            case PersonLeft(person, "idle") if person.way == "button":
                limit = duration(notice.idle_s)
                notices.spawn_notice(
                    f"{escape_inline(person.name)}: you left the call after {limit} of silence. **{JOIN}** to return."
                )
            case PersonLeft(_, "voice_lost"):
                self._last = "ended when the connection to Discord dropped"
                self._show(self.call.status)
            case PersonLeft():
                pass  # They did it themselves, or everybody is told why.
            case ToolFailed():
                notices.spawn_notice(
                    "I couldn’t confirm that request. Check the task card before repeating it.",
                    keep=True,
                )
            case SpeechLost():
                notices.spawn_notice(
                    "I missed some words. Please repeat them when the card shows 🟢."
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
                    call_error(code, spec) if refused else open_error(category, spec)
                )
                if tries:
                    self._ended(reason, tries)
                else:
                    self._broke_off(
                        f"Couldn’t start the call: {reason}.", f" (ref `{ref}`)"
                    )
            case CallFailed(category, tries=tries):
                cause = _ENDED.get(category)
                self._ended(cause or call_error(category, spec), tries)
            case CostReminder():
                self.call.track_cost_notice(self._cost(notice, vendor_name(spec)))
            case CallTrouble(code):
                notices.spawn_notice(
                    f"Call continues, but {call_error(code, spec)}. {ASK_AGAIN}"
                )

    async def _delete_cost(self, message: discord.Message) -> None:
        with suppress(Exception):
            async with asyncio.timeout(5):
                await message.delete()
            await record(self._deps.ui.database, self._deps.guild.id, message, None)

    async def _cost(self, notice: CostReminder, vendor: str) -> None:
        def current() -> bool:
            return (
                self.call.reminder is notice
                and not self._flags.closed
                and not self._flags.control_lost
            )

        card = self._deps.ui.standby_message
        if not current() or card is None:
            return
        old, self._cost_message = self._cost_message, None
        if old:
            await self._delete_cost(old)
        if not current():
            return
        try:
            async with asyncio.timeout(5):
                sent = await card.channel.send(
                    f"Connected for {duration(notice.seconds)} total. {vendor} costs money even in silence. **{LEAVE}** if you’re done.",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
        except Exception as exc:
            log_unexpected(logger, "Could not send call cost reminder", exc=exc)
            return
        await record(self._deps.ui.database, self._deps.guild.id, sent, "cost")
        if current():
            self._cost_message = sent
        else:
            await self._delete_cost(sent)

    def _ended(self, cause: str, tries: int) -> None:
        after = f" after {tries} tries" if tries > 1 else ""
        self._broke_off(
            f"Call ended for everyone{after}: {cause}.",
            f" Press **{JOIN}** to return.",
        )

    def _broke_off(self, what: str, more: str) -> None:
        self._last = what
        self._show(self.call.status)
        self._deps.notices.spawn_notice(what + more)
