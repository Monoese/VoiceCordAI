"""The Discord menu: discovery, acknowledgement, and the result of each command."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

import main
from src.bot.cogs import voice_cog
from src.config.config import Config
from src.core.tasks import DELEGATION_MODES
from tests.support.commands import Menu, command_bot, text_command
from tests.support.live_sessions import live_session, open_call, session_on_fakes
from tests.support.providers import spec, specs
from tests.support.sessions import make_guild_and_channel, wait_until

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("fails", [False, True])
async def test_register_once_before_ready_and_keep_text_on_failure(fails, caplog):
    bot = await command_bot()
    cog = bot.get_cog("VoiceCog")
    bot.tree.sync = AsyncMock(side_effect=RuntimeError("private") if fails else None)
    await bot.setup_hook()
    bot.tree.sync.assert_awaited_once_with()
    await cog.on_ready()
    await cog.on_ready()
    await cog.on_resumed()
    bot.tree.sync.assert_awaited_once_with()
    assert "private" not in caplog.text
    assert ("RuntimeError" in caplog.text) is fails
    sent = await text_command(bot, MagicMock(), MagicMock(), "help")
    assert "connect" in sent.await_args.args[0]
    assert (
        main.bot.allowed_mentions.to_dict() == discord.AllowedMentions.none().to_dict()
    )


async def test_stale_menu_entry_gets_a_private_reply_without_logging_input(caplog):
    interaction = MagicMock()
    interaction.response.is_done.return_value = False
    interaction.response.send_message = AsyncMock()
    await main.bot.tree.on_error(
        interaction, discord.app_commands.AppCommandError("private")
    )
    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"]
    assert "private" not in caplog.text


async def test_expired_menu_reply_never_falls_back_to_a_channel_post():
    bot = await command_bot()
    interaction = MagicMock(
        spec=discord.Interaction, client=bot, command=bot.get_command("help")
    )
    interaction.is_expired.return_value = True
    ctx = await bot.get_context(interaction)
    with pytest.raises(discord.ClientException):
        await ctx.send("private")


async def test_menu_descriptions_modes_and_only_usable_models():
    bot = await command_bot(
        specs(
            spec("gemini", api_key=lambda: "test"), spec("openai", api_key=lambda: None)
        )
    )
    menu = {cmd.name: cmd for cmd in bot.tree.get_commands()}
    assert menu.keys() == {cmd.name for cmd in bot.commands}
    for cmd in menu.values():
        assert cmd.guild_only and cmd.description not in ("", "…")
        assert all(p.description not in ("", "…") for p in cmd.parameters)
    for name in ("set", "brain"):
        modes = menu[name].get_parameter("mode")
        assert (
            not modes.required
            and tuple(c.value for c in modes.choices) == DELEGATION_MODES
        )
    for typed, expected in [("", ["gemini"]), ("Gem", ["gemini"]), ("other", [])]:
        request = Menu(MagicMock())
        await request.invoke(
            bot, MagicMock(), "set", provider_name=typed, focused="provider_name"
        )
        assert [
            c.value for c in request.response.autocomplete.await_args.args[0]
        ] == expected


@pytest.mark.parametrize("works", [True, False])
async def test_slow_connect_finishes_privately_and_posts_a_channel_card_only_on_success(
    monkeypatch, works
):
    monkeypatch.setattr(Config, "AI_SERVICE_PROVIDER", "openai")
    bot = await command_bot()
    guild, _, text, member, _ = make_guild_and_channel()
    text.guild = guild
    session = session_on_fakes(guild, bot, "openai")
    monkeypatch.setattr(voice_cog, "GuildSession", lambda **kwargs: session)
    go = asyncio.Event()

    async def connect(channel):
        await go.wait()
        return works

    session.voice_connection.connect_to_channel = AsyncMock(side_effect=connect)
    session.switcher.initialize_capture = AsyncMock(return_value=True)
    request = Menu(member)
    task = asyncio.create_task(request.invoke(bot, guild, "connect", channel=text))
    try:
        await wait_until(
            lambda: task.done() or session.voice_connection.connect_to_channel.called
        )
        if task.done():
            await task
        request.response.defer.assert_awaited_once_with(ephemeral=True)
        request.followup.send.assert_not_awaited()
        busy = Menu(member)
        await asyncio.wait_for(busy.invoke(bot, guild, "connect", channel=text), 1)
        busy.response.defer.assert_not_awaited()
        assert "voice change is in progress" in busy.answer
        go.set()
        await task
        if works:
            assert "joined" in request.answer
            text.send.assert_awaited_once()
            assert session.ui_manager.standby_message.channel is text
        else:
            assert "Failed to connect" in request.answer
            text.send.assert_not_awaited()
    finally:
        go.set()
        await task
        await bot.remove_cog("VoiceCog")


@pytest.mark.parametrize("unload", [False, True])
async def test_stop_while_discord_acknowledges_connect_prevents_join(
    monkeypatch, unload
):
    bot = await command_bot()
    guild, _, text, member, _ = make_guild_and_channel()
    text.guild = guild
    session = session_on_fakes(guild, bot, "openai")
    session.initialize_session = AsyncMock(return_value=True)
    monkeypatch.setattr(voice_cog, "GuildSession", lambda **kwargs: session)
    request = Menu(member)
    release = asyncio.Event()

    async def defer(**kwargs):
        await release.wait()

    request.response.defer.side_effect = defer
    connect = asyncio.create_task(request.invoke(bot, guild, "connect", channel=text))
    await wait_until(lambda: request.response.defer.called)
    stop = asyncio.create_task(
        bot.remove_cog("VoiceCog")
        if unload
        else Menu(member).invoke(bot, guild, "disconnect")
    )
    try:
        await wait_until(lambda: session.is_closed or stop.done())
    finally:
        release.set()
        await asyncio.gather(connect, stop)
        await bot.remove_cog("VoiceCog")
    session.initialize_session.assert_not_awaited()
    assert session.is_cleaned_up
    assert "session changed" in request.answer


@pytest.mark.parametrize("menu", [True, False])
async def test_hangup_is_personal_even_after_losing_access(monkeypatch, menu):
    session, provider = await live_session()
    call = await open_call(session, provider)
    bot = await command_bot(session=session)

    async def hangup(uid):
        user = SimpleNamespace(id=uid)
        if menu:
            request = Menu(user)
            await request.invoke(bot, session.guild, "hangup")
            return request.answer
        reply = await text_command(bot, session.guild, user, "hangup")
        return reply.await_args.args[0]

    try:
        assert "someone else" in await hangup(2)
        assert not call.gated
        monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {2})
        assert "ended" in await hangup(1)
        assert call.gated
    finally:
        await bot.remove_cog("VoiceCog")
        await session.cleanup()


@pytest.mark.parametrize("name", ["hangup", "disconnect", "clear"])
async def test_a_stop_takes_effect_before_discord_can_answer(name):
    session, provider = await live_session()
    call = await open_call(session, provider)
    bot = await command_bot(session=session)
    request = Menu(SimpleNamespace(id=1))
    go = asyncio.Event()
    seen = []

    async def acknowledge(**kwargs):
        seen.append(call.gated)
        await go.wait()
        return MagicMock()

    request.response.defer.side_effect = acknowledge
    request.response.send_message.side_effect = acknowledge
    provider.may_close.clear()
    task = asyncio.create_task(request.invoke(bot, session.guild, name))
    try:
        await wait_until(lambda: task.done() or seen)
        if task.done():
            await task
        assert seen == [True]
        if name != "clear":
            request.response.defer.assert_awaited_once()
        go.set()
        provider.may_close.set()
        await task
        if name == "disconnect":
            assert request.answer == "Session ended."
        else:
            assert request.answer
    finally:
        go.set()
        provider.may_close.set()
        await task
        await bot.remove_cog("VoiceCog")


async def test_failed_acknowledgement_cannot_strand_a_fenced_session(caplog):
    session, _ = await live_session()
    bot = await command_bot(session=session)
    request = Menu(SimpleNamespace(id=1))
    request.response.defer.side_effect = RuntimeError("private")
    request.response.is_done = lambda: False
    try:
        await request.invoke(bot, session.guild, "disconnect")
        await wait_until(lambda: session.cleanup_task and session.cleanup_task.done())
        assert "private" not in caplog.text
    finally:
        await bot.remove_cog("VoiceCog")


@pytest.mark.parametrize("name", ["set", "brain"])
@pytest.mark.parametrize("raises", [True, False])
async def test_switch_finishes_if_it_raises_or_the_session_ends(name, raises, caplog):
    session, _ = await live_session()
    session.ai_coordinator.provider_specs = specs(spec("openai"))
    bot = await command_bot(session=session)
    request = Menu(SimpleNamespace(id=1))
    observed = []

    async def ended(ctx, *args, acknowledge):
        await acknowledge()
        observed.append((request.response.defer.called, args))
        if raises:
            raise RuntimeError("private")
        session.fence_cleanup()  # The switcher returns without a reply in this case.

    session.set_provider = session.switcher.set_brain = ended
    options = {"provider_name": "gemini"} if name == "set" else {}
    try:
        await request.invoke(bot, session.guild, name, mode="cloud", **options)
        request.response.defer.assert_awaited_once_with(ephemeral=False)
        assert observed == [(True, (*options.values(), "cloud"))]
        request.followup.send.assert_awaited_once()
        expected = "couldn't finish" if raises else "session"
        text = request.followup.send.await_args.kwargs["content"]
        assert expected in text.lower()
        assert "private" not in text + caplog.text
    finally:
        await bot.remove_cog("VoiceCog")
