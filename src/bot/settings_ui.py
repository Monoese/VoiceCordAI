"""One private panel and its short-lived Discord forms. No settings live in a view."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, TYPE_CHECKING, cast

import discord
from discord import ui

from src.ai_services.registry import PROVIDERS
from src.bot.session.call_card import duration
from src.bot.session.notices import escape_inline, wake_word_name
from src.bot.settings import DENIED, GuildConfig, defaults, moved_settings_present
from src.bot.tasks.task_cards import task_channel
from src.config.config import Config
from src.core.access import AccessPolicy
from src.core.preferences import SETTINGS, GuildSettings
from src.storage import joined
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

if TYPE_CHECKING:
    from src.bot.session.guild_session import GuildSession

logger = get_logger(__name__)
OWNER_ONLY = "Only the bot owner can change this."
STALE = "This changed. Open /settings again."
UNAVAILABLE = "Settings are read-only. Check the host logs."
TIMEOUT = 300
TIMERS = {
    "LIVE_WINDOW_IDLE_SECONDS": "Wake word: silence",
    "LIVE_NO_REPLY_SECONDS": "Wake word: no interaction",
    "LIVE_BUTTON_IDLE_SECONDS": "Join: silence",
    "LIVE_BUTTON_NO_REPLY_SECONDS": "Join: no interaction",
}
LABELS = {
    **TIMERS,
    "STYLE": "Speaking style",
    "LIVE_READY_CUE": "Sound cues",
    "LIVE_ENABLE_WEB_SEARCH": "OpenAI web search",
    "TASK_APPROVAL": "Task approval",
    "TASK_CARD_CHANNEL": "Task cards channel",
    "PI_MAX_JOBS_PER_GUILD": "Concurrent tasks",
    "AI_SERVICE_PROVIDER": "Model",
    "DELEGATION_MODE": "Pi",
    "ACCESS": "Access",
    **{s.voice_field: f"{s.vendor_label} voice" for s in PROVIDERS.values()},
}


def voice_fields():
    for spec in PROVIDERS.values():
        if spec.is_usable():
            yield spec.voice_field
            if spec.search_field:
                yield spec.search_field
    yield "STYLE"
    yield "LIVE_READY_CUE"


def display(name: str, value: Any) -> str:
    if name in TIMERS:
        return duration(value)
    if name == "DELEGATION_MODE":
        return "on" if value == "local" else "off"
    if name == "TASK_CARD_CHANNEL":
        return f"<#{value}>" if value else "request channel"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, AccessPolicy):
        mode = "list" if value.is_restricted else "open · inactive list"
        return f"{mode} · {len(value.allowed_user_ids)} people, {len(value.allowed_role_ids)} roles"
    return escape_inline(str(value))


def summary(config: GuildConfig, owner: bool) -> list[str]:
    saved = config.current
    standard = defaults()

    def field(name: str) -> str:
        value = vars(saved)[name]
        default = vars(standard)[name]
        note = f" (default {display(name, default)})" if value != default else ""
        return display(name, value) + note

    word = escape_inline(wake_word_name()[:32])
    lines = [
        f"Saved: {field('AI_SERVICE_PROVIDER')} · Pi {field('DELEGATION_MODE')} · /set to change",
        " · ".join(f"{LABELS[key]}: {field(key)}" for key in voice_fields()),
        f"Silence: {field('LIVE_BUTTON_IDLE_SECONDS')} after Join · {field('LIVE_WINDOW_IDLE_SECONDS')} after {word}",
        f"Without interaction: {field('LIVE_BUTTON_NO_REPLY_SECONDS')} after Join · {field('LIVE_NO_REPLY_SECONDS')} after {word}, then a 5s pause or 30s more.",
        f"Approval: {field('TASK_APPROVAL')} · Cards: {field('TASK_CARD_CHANNEL')} · Concurrent tasks: {field('PI_MAX_JOBS_PER_GUILD')}",
        "Access: " + field("ACCESS"),
    ]
    if owner:
        if not config.database:
            lines.append(UNAVAILABLE)
        elif saved.ACCESS == AccessPolicy():
            lines.append(
                "Only you have access. Add people in Access or choose Open to everyone."
            )
        if config.invalid:
            lines.append("Check Pi settings and save them before enabling Pi.")
        if config.database and moved_settings_present():
            lines.append(
                "Settings moved. Remove the old names listed in the startup log from .env."
            )
    return lines


def notification(actor: int, old: GuildSettings, new: GuildSettings) -> str:
    changed = [LABELS[k] for k in SETTINGS if vars(old)[k] != vars(new)[k]]
    if "Access" in changed:
        changed = ["Access"]
    return f"<@{actor}> updated {', '.join(changed)}."


async def reply(i: discord.Interaction, text: str, view: ui.View | None = None) -> None:
    send = i.followup.send if i.response.is_done() else i.response.send_message
    options: dict[str, Any] = dict(
        ephemeral=True, allowed_mentions=discord.AllowedMentions.none()
    )
    if view is not None:
        options["view"] = view
    await send(text, **options)


async def failed(i: discord.Interaction, error: Exception) -> None:
    log_unexpected(logger, "Discord settings interaction failed", exc=error)
    try:
        await reply(i, "I couldn’t finish that. Check /settings before trying again.")
    except Exception:
        pass


class Buttons(ui.View):
    def __init__(self):
        super().__init__(timeout=TIMEOUT)

    def button(
        self, label: str, action: Callable[[discord.Interaction], Awaitable[None]]
    ) -> None:
        button = ui.Button(label=label, style=discord.ButtonStyle.secondary)

        async def callback(interaction: discord.Interaction) -> None:
            await action(interaction)

        button.callback = callback
        self.add_item(button)

    async def on_error(
        self, interaction: discord.Interaction, error: Exception, item: ui.Item
    ) -> None:
        await failed(interaction, error)


class Panel:
    def __init__(
        self,
        config: GuildConfig,
        guild: discord.Guild,
        actor: int,
        current: Callable[[], bool],
        session: Callable[[], GuildSession | None],
    ):
        self.config = config
        self.guild = guild
        self.actor = actor
        self.current = current
        self.session = session
        # Display hints only; never pass REST lookups to the access check.
        self.found: set[int] = set()
        self.left: set[int] = set()

    @property
    def owner(self) -> bool:
        return self.actor == self.config.owner_id

    async def lookup(self) -> None:
        ids = self.config.current.ACCESS.allowed_user_ids
        if not self.owner or len(ids) > 25:
            return

        async def fetch(uid: int) -> None:
            try:
                member = await self.guild.fetch_member(uid)
                if member and member.id == uid:
                    self.found.add(uid)
            except discord.NotFound:
                self.left.add(uid)
            except Exception:
                pass

        try:
            async with asyncio.timeout(3):
                await asyncio.gather(
                    *(fetch(uid) for uid in ids if not self.guild.get_member(uid))
                )
        except TimeoutError:
            pass

    def valid(self, i: discord.Interaction) -> bool:
        return (
            i.guild_id == self.guild.id
            and i.guild is self.guild
            and i.user.id == self.actor
            and self.current()
            and self.config.allows(self.actor)
        )

    async def check(self, i: discord.Interaction, owner: bool = False) -> bool:
        if owner and (not self.owner or i.user.id != self.config.owner_id):
            await reply(i, OWNER_ONLY)
        elif not self.valid(i):
            await reply(i, DENIED)
        elif not self.config.database:
            await reply(i, UNAVAILABLE)
        else:
            return True
        return False

    def buttons(self) -> Buttons:
        buttons = Buttons()

        def opener(
            form: type[VoiceForm] | type[TimersForm] | type[PiForm] | type[AccessForm],
        ):
            async def open_form(i: discord.Interaction) -> None:
                if await self.check(i, form in (PiForm, AccessForm)):
                    await i.response.send_modal(form(self))

            return open_form

        for label, form in (
            ("Voice", VoiceForm),
            ("Auto-leave", TimersForm),
            ("Pi", PiForm),
            ("Access", AccessForm),
        ):
            buttons.button(label, opener(form))
        base = self.config.current

        async def change(i: discord.Interaction) -> None:
            if not await self.check(i, True):
                return
            if self.config.current.ACCESS != base.ACCESS:
                await reply(i, STALE)
                return
            if base.ACCESS.is_restricted:
                confirm = Buttons()

                async def yes(click: discord.Interaction) -> None:
                    await self.save(
                        click, base, {"ACCESS": replace(base.ACCESS, mode="open")}
                    )

                confirm.button("Confirm", yes)
                await reply(
                    i,
                    "Everyone on this server can use voice at your cost. Pi turns off. Your list is kept.",
                    confirm,
                )
            else:
                await self.save(i, base, {"ACCESS": replace(base.ACCESS, mode="list")})

        if self.owner:
            buttons.button(
                "Open to everyone"
                if base.ACCESS.is_restricted
                else "Use the list again",
                change,
            )
        return buttons

    async def save(
        self,
        i: discord.Interaction,
        base: GuildSettings,
        values: dict[str, Any],
        *,
        repair: frozenset[str] = frozenset(),
    ) -> None:
        if not await self.check(i, any(SETTINGS[k].metadata["owner"] for k in values)):
            return
        changes = {
            k: None if v == vars(defaults())[k] else v
            for k, v in values.items()
            if v != vars(base)[k] or k in repair
        }
        if not changes:
            await reply(i, "Nothing changed.")
            return
        # Start the write (notably the synchronous Pi fence) before yielding to Discord.
        ack = asyncio.create_task(i.response.defer(ephemeral=True, thinking=True))
        try:
            error = await self.config.save(
                self.actor, changes, base=base, valid=lambda: self.valid(i)
            )
            current = self.config.current
            buttons = None
            if not error and self.valid(i):
                text, buttons = await self.receipt(current, set(changes))
            else:
                text = error or STALE
        finally:
            await joined(ack)
        if not self.valid(i):
            await reply(i, DENIED)
        elif not error and self.config.current is not current:
            await reply(i, STALE)
        else:
            await reply(i, text, buttons)

    async def receipt(
        self, current: GuildSettings, changes: set[str]
    ) -> tuple[str, Buttons | None]:
        lines = []
        for key in SETTINGS:
            if key not in changes:
                continue
            when = ""
            if key in {"TASK_CARD_CHANNEL", "PI_MAX_JOBS_PER_GUILD"}:
                when = " · from the next new task"
            elif key == "TASK_APPROVAL":
                when = " · from the next round"
            lines.append(f"{LABELS[key]}: {display(key, vars(current)[key])}{when}")
        if changes.intersection({*TIMERS, "LIVE_READY_CUE"}):
            lines.append("For each person on their next Join or wake word.")
        if "ACCESS" in changes:
            lines.append(
                "Effective now."
                if current.ACCESS.is_restricted
                else "Voice open now. Pi off. Your list is kept."
            )
        voice = bool(changes.intersection(set(voice_fields()) - {"LIVE_READY_CUE"}))
        session = self.session()
        buttons = None
        if voice and not session:
            lines.append("Voice saved for the next /connect.")
        if session and (
            voice
            or "TASK_APPROVAL" in changes
            or (not session.ai_coordinator.voice_current and "ACCESS" in changes)
        ):
            coord = session.ai_coordinator
            manager = coord.active_ai_service_manager
            epoch = session.flags.voice_epoch

            def valid() -> bool:
                return (
                    self.session() is session
                    and not session.is_closed
                    and self.current()
                    and self.config.current is current
                    and session.flags.voice_epoch == epoch
                    and manager is coord.active_ai_service_manager
                    and self.config.allows(self.actor)
                )

            if voice and session.consent_registry.snapshot.calls:

                async def apply(click: discord.Interaction) -> None:
                    if not await self.check(click):
                        return
                    if not valid():
                        await reply(click, STALE)
                        return
                    await click.response.defer(ephemeral=True, thinking=True)
                    ok = await session.switcher.refresh(self.actor, valid, voice=True)
                    await reply(
                        click,
                        "Applied. Wait for green before speaking."
                        if ok
                        else "Voice not updated. Check /settings.",
                    )

                lines.append(
                    "Voice starts with the next /connect. Apply now reconnects everyone."
                )
                buttons = Buttons()
                buttons.button("Apply now", apply)
            elif await session.switcher.refresh(self.actor, valid, voice=voice):
                if voice:
                    lines.append("Voice applied now.")
            elif voice:
                lines.append("Voice saved for the next /connect. Not applied now.")
            else:
                lines.append("Voice tools not updated. Retry /set.")
        return "\n".join(lines), buttons


def fields(i: discord.Interaction, modal: ui.Modal) -> dict[str, Any]:
    # discord.py may drop a subset of IDs when resolved is incomplete.
    data = cast(dict[str, Any], i.data)
    raw = {
        r["component"]["custom_id"]: r["component"]
        for r in data["components"]
        if r["type"] == 18
    }
    result = {}
    for row in modal.to_components():
        if row["type"] != 18:
            continue
        spec = row["component"]
        key = spec["custom_id"]
        item = raw[key]
        if spec["type"] == 4:
            result[key] = item["value"]
        elif spec["type"] == 3 and spec["required"]:
            (value,) = item["values"]
            if value not in {o["value"] for o in spec["options"]}:
                raise ValueError
            result[key] = value
        else:
            ids = frozenset(int(v) for v in item["values"])
            if len(ids) > spec["max_values"]:
                raise ValueError
            result[key] = ids
    return result


def choice(
    key: str, value: str, options: tuple[str, ...], description: str | None = None
) -> ui.Label:
    select = ui.Select(
        custom_id=key,
        options=[
            discord.SelectOption(label=s, value=s, default=s == value) for s in options
        ],
    )
    return ui.Label(text=LABELS[key], component=select, description=description)


class VoiceForm(ui.Modal, title="Voice settings"):
    def __init__(self, panel: Panel):
        super().__init__(timeout=TIMEOUT)
        self.panel = panel
        self.base = panel.config.current
        for spec in PROVIDERS.values():
            if not spec.is_usable():
                continue
            key = spec.voice_field
            value = vars(self.base)[key]
            try:
                names = spec.voices()
            except (ImportError, AttributeError):
                names = ()
            options = tuple(dict.fromkeys((*names, value)))
            if names and len(options) <= 25:
                self.add_item(choice(key, value, options))
            else:
                self.add_item(
                    ui.Label(
                        text=LABELS[key],
                        description=f"Blank resets to {SETTINGS[key].default}.",
                        component=ui.TextInput(
                            custom_id=key, default=value, max_length=64, required=False
                        ),
                    )
                )
        self.add_item(
            choice("STYLE", self.base.STYLE, SETTINGS["STYLE"].metadata["choices"])
        )
        for key in voice_fields():
            if SETTINGS[key].type is bool:
                self.add_item(
                    choice(key, display(key, vars(self.base)[key]), ("on", "off"))
                )

    async def on_submit(self, i: discord.Interaction) -> None:
        if not await self.panel.check(i):
            return
        values = fields(i, self)
        for key, value in values.items():
            if SETTINGS[key].type is bool:
                values[key] = value == "on"
            else:
                values[key] = value.strip() or SETTINGS[key].default
        await self.panel.save(i, self.base, values)

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        await failed(interaction, error)


class TimersForm(ui.Modal, title="Auto-leave"):
    def __init__(
        self,
        panel: Panel,
        base: GuildSettings | None = None,
        draft: dict[str, str] | None = None,
    ):
        super().__init__(timeout=TIMEOUT)
        self.panel = panel
        self.base = base or panel.config.current
        for key, label in TIMERS.items():
            value = vars(self.base)[key]
            default = (
                draft[key]
                if draft
                else f"{int(value) if value == int(value) else value}s"
            )
            self.add_item(
                ui.Label(
                    text=label,
                    description=f"Up to {duration(SETTINGS[key].metadata['maximum'])}. Blank resets to {duration(vars(defaults())[key])}.",
                    component=ui.TextInput(
                        custom_id=key, default=default, max_length=40, required=False
                    ),
                )
            )

    async def on_submit(self, i: discord.Interaction) -> None:
        if not await self.panel.check(i):
            return
        draft = fields(i, self)
        values = {}
        errors = []
        for key, raw in draft.items():
            seconds = vars(defaults())[key]
            raw = raw.strip()
            if raw:
                m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(s|m|min)?", raw, re.I)
                seconds = (
                    float(m[1]) * (60 if (m[2] or "").lower() in ("m", "min") else 1)
                    if m
                    else 0
                )
            if not 0 < seconds <= SETTINGS[key].metadata["maximum"]:
                errors.append(
                    f"Invalid {TIMERS[key]} (max {duration(SETTINGS[key].metadata['maximum'])})."
                )
            values[key] = seconds
        if errors:

            async def edit(click: discord.Interaction) -> None:
                if await self.panel.check(click):
                    await click.response.send_modal(
                        TimersForm(self.panel, self.base, draft)
                    )

            buttons = Buttons()
            buttons.button("Edit again", edit)
            lines = [
                f"{TIMERS[k]}: {escape_inline(v) or '(blank)'}"
                for k, v in draft.items()
            ]
            await reply(
                i,
                "\n".join(
                    [*lines, *errors, "Use 60, 60s, 2m or 1 min. Nothing saved."]
                ),
                buttons,
            )
            return
        await self.panel.save(i, self.base, values)

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        await failed(interaction, error)


class PiForm(ui.Modal, title="Pi settings · Bot owner"):
    def __init__(self, panel: Panel):
        super().__init__(timeout=TIMEOUT)
        self.panel = panel
        self.base = panel.config.current
        self.invalid = panel.config.invalid
        self.add_item(
            choice(
                "TASK_APPROVAL",
                self.base.TASK_APPROVAL,
                SETTINGS["TASK_APPROVAL"].metadata["choices"],
                "Owner: wait for Run before every round. Off: start immediately.",
            )
        )
        cid = self.base.TASK_CARD_CHANNEL
        selected = task_channel(panel.guild, None, cid)
        self.add_item(
            ui.Label(
                text=LABELS["TASK_CARD_CHANNEL"],
                description="Leave blank to post where the task was requested."
                if not cid or selected
                else "Saved channel unavailable. Saving blank resets it to the request channel.",
                component=ui.ChannelSelect(
                    custom_id="TASK_CARD_CHANNEL",
                    min_values=0,
                    required=False,
                    default_values=[discord.Object(cid)] if cid and selected else [],
                ),
            )
        )
        key = "PI_MAX_JOBS_PER_GUILD"
        self.add_item(
            choice(
                key,
                str(self.base.PI_MAX_JOBS_PER_GUILD),
                tuple(map(str, range(1, SETTINGS[key].metadata["maximum"] + 1))),
            )
        )

    async def on_submit(self, i: discord.Interaction) -> None:
        if not await self.panel.check(i, True):
            return
        values = fields(i, self)
        cid = next(iter(values["TASK_CARD_CHANNEL"]), None)
        if cid and not task_channel(self.panel.guild, None, cid):
            await reply(i, "Choose a channel in this server. Nothing saved.")
            return
        values["TASK_CARD_CHANNEL"] = cid
        values["PI_MAX_JOBS_PER_GUILD"] = int(values["PI_MAX_JOBS_PER_GUILD"])
        await self.panel.save(i, self.base, values, repair=self.invalid)

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        await failed(interaction, error)


class AccessForm(ui.Modal, title="Access · Bot owner"):
    def __init__(self, panel: Panel):
        super().__init__(timeout=TIMEOUT)
        self.panel = panel
        self.base = panel.config.current
        access = self.base.ACCESS
        people = access.allowed_user_ids
        self.hidden = frozenset(
            uid
            for uid in people
            if uid not in panel.found and not panel.guild.get_member(uid)
        )
        if len(people) > 25:
            self.add_item(
                ui.TextDisplay(
                    f"{len(people)} people kept. Over 25: use roles instead."
                )
            )
        else:
            self.add_item(
                ui.Label(
                    text="Allowed people",
                    description="The bot owner always has access.",
                    component=ui.UserSelect(
                        custom_id="people",
                        min_values=0,
                        max_values=25,
                        required=False,
                        default_values=[
                            discord.Object(uid) for uid in sorted(people - self.hidden)
                        ],
                    ),
                )
            )
            if self.hidden:
                self.add_item(
                    ui.Label(
                        text=f"Remove unavailable people ({len(self.hidden)})",
                        description="Kept unless you select them here.",
                        component=ui.Select(
                            custom_id="remove",
                            min_values=0,
                            max_values=len(self.hidden),
                            required=False,
                            options=[
                                discord.SelectOption(
                                    label=f"{'Left the server' if uid in panel.left else 'Unknown'} · …{str(uid)[-4:]}",
                                    value=str(uid),
                                )
                                for uid in sorted(self.hidden)
                            ],
                        ),
                    )
                )
        roles = access.allowed_role_ids
        self.missing = frozenset(r for r in roles if not panel.guild.get_role(r))
        if not Config.MEMBERS_INTENT:
            self.add_item(
                ui.TextDisplay(
                    "For roles, enable Server Members Intent, set MEMBERS_INTENT=1 and restart."
                )
            )
        elif len(roles) > 25:
            self.add_item(
                ui.TextDisplay(f"{len(roles)} roles kept. Discord can edit up to 25.")
            )
        else:
            self.add_item(
                ui.Label(
                    text="Allowed roles",
                    description=f"{len(self.missing)} unavailable roles kept. Do not select @everyone.",
                    component=ui.RoleSelect(
                        custom_id="roles",
                        min_values=0,
                        max_values=25,
                        required=False,
                        default_values=[
                            discord.Object(r) for r in sorted(roles - self.missing)
                        ],
                    ),
                )
            )
        if not access.is_restricted:
            self.add_item(
                ui.TextDisplay("Voice stays open until you choose Use the list again.")
            )

    async def on_submit(self, i: discord.Interaction) -> None:
        if not await self.panel.check(i, True):
            return
        values = fields(i, self)
        access = self.base.ACCESS
        people = access.allowed_user_ids
        roles = access.allowed_role_ids
        if "people" in values:
            remove = values.get("remove", frozenset())
            if not remove <= self.hidden:
                await reply(i, STALE)
                return
            people = values["people"] | (self.hidden - remove)
        if "roles" in values:
            if any(
                r == self.panel.guild.id or not self.panel.guild.get_role(r)
                for r in values["roles"]
            ):
                await reply(
                    i, "Choose roles in this server, not @everyone. Nothing saved."
                )
                return
            roles = values["roles"] | self.missing
        if ("people" in values and len(people) > 25) or (
            "roles" in values and len(roles) > 25
        ):
            await reply(
                i,
                "Discord supports up to 25 per list, including unavailable entries. Nothing saved.",
            )
            return
        await self.panel.save(
            i, self.base, {"ACCESS": AccessPolicy(roles, people, access.mode)}
        )

    async def on_error(
        self, interaction: discord.Interaction, error: Exception
    ) -> None:
        await failed(interaction, error)
