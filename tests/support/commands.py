"""Invoke the real discord.py command paths; only Discord's I/O is fake."""

from unittest.mock import AsyncMock, MagicMock

import discord
from discord import app_commands
from discord.ext import commands
from discord.ext.commands.view import StringView

from main import VoiceBot
from src.bot.cogs.voice_cog import VoiceCog
from tests.support import probe
from tests.support.sessions import Click
from tests.support.settings import OfflineGuild


opened_bots = []


class CommandCog(VoiceCog, name="VoiceCog"):
    def attached(self):
        self._loaded = True

    def _config(self, gid):
        if gid in self._boards:
            return self._boards[gid].settings
        if gid not in self._configs:
            self._configs[gid] = OfflineGuild(
                gid, lambda uid: self.bot.get_guild(uid), self.task_owner_id
            )
        return self._configs[gid]


async def command_bot(providers=None, session=None):
    bot = VoiceBot(
        command_prefix="!",
        intents=discord.Intents.default(),
        help_command=None,
        allowed_mentions=discord.AllowedMentions.none(),
    )
    bot.dispatch = MagicMock()
    cog = CommandCog(bot, providers or {})
    if session:
        probe.register_session(cog, session)
    await bot.add_cog(cog)
    opened_bots.append(bot)
    if session:
        cog.attached()
    elif not bot.guilds:
        await cog.on_ready()
    return bot


async def text_command(bot, guild, user, name, args=""):
    ctx = commands.Context(
        bot=bot,
        message=MagicMock(
            guild=guild,
            author=user,
            created_at=discord.utils.utcnow(),
            channel=guild.get_channel_or_thread(8)
            if hasattr(guild, "get_channel_or_thread")
            else MagicMock(),
        ),
        prefix="!",
        command=bot.get_command(name),
        invoked_with=name,
        view=StringView(args),
    )
    ctx.send = AsyncMock()
    await bot.invoke(ctx)
    return ctx.send


class Menu(Click):
    def __init__(self, user):
        super().__init__(user)
        self.response.is_done = lambda: (
            self.response.defer.called or self.response.send_message.called
        )

    async def invoke(
        self,
        bot,
        guild,
        name,
        *,
        channel=None,
        focused=None,
        locale=discord.Locale.american_english,
        denied=False,
        **options,
    ):
        self.private = denied or name not in {"set", "clear", "disconnect"}
        args = [dict(name=k, type=3, value=v) for k, v in options.items()]
        kind = discord.InteractionType.application_command
        if focused:
            kind = discord.InteractionType.autocomplete
            self.response.autocomplete = AsyncMock()
            for option in args:
                option["focused"] = option["name"] == focused
        if channel is None and hasattr(guild, "get_channel_or_thread"):
            channel = guild.get_channel_or_thread(8)
        if channel is not None:
            channel.guild = guild
        interaction = MagicMock(
            spec=discord.Interaction,
            client=bot,
            created_at=discord.utils.utcnow(),
            guild=guild,
            user=self.user,
            channel=channel or MagicMock(guild=guild),
            channel_id=7,
            message=None,
            locale=locale,
            type=kind,
            command_failed=False,
            command=bot.tree.get_command(name),
            data={"name": name, "options": args},
            response=self.response,
            followup=self.followup,
        )
        self.interaction = interaction
        interaction.is_expired.return_value = False
        interaction.namespace = app_commands.Namespace(interaction, {}, args)
        await probe.invoke_menu(bot, interaction)
