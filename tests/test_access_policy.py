"""Role/user access policy: parsing, owner-by-default rules and every enforcement gate."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest
from discord.ext import commands

import main as main_module
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.settings import GuildConfig
from tests.support.settings import OfflineGuild
from tests.support.settings import Scenario
from src.config.config import Config, parse_id_set_env
from src.core.access import AccessPolicy, Action
from src.exceptions import ConfigurationError
from tests.support.commands import Menu, command_bot, text_command
from tests.support.live_sessions import live_session

ROLE = 500
OTHER_ROLE = 501
STATUS_ID = 77
BOT_ID = 999


def member(user_id: int, *role_ids: int) -> SimpleNamespace:
    return SimpleNamespace(
        id=user_id,
        roles=[SimpleNamespace(id=r) for r in role_ids],
        display_name=f"user{user_id}",
        name=f"user{user_id}",
        voice=None,
    )


def restrict(monkeypatch, *, roles=(), users=()) -> None:
    monkeypatch.setattr(Scenario, "ALLOWED_ROLE_IDS", frozenset(roles))
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", frozenset(users))


# --- parse_id_set_env --------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   ", "\t\n"])
def test_parse_id_set_unset_or_blank_is_empty(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("VCAI_TEST_IDS", raising=False)
    else:
        monkeypatch.setenv("VCAI_TEST_IDS", raw)
    assert parse_id_set_env("VCAI_TEST_IDS") == frozenset()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("123", {123}),
        (" 1 , 2 ,3 ", {1, 2, 3}),
        ("7,7", {7}),
        ("1234567890123456789", {1234567890123456789}),
    ],
)
def test_parse_id_set_accepts_positive_ids(monkeypatch, raw, expected):
    monkeypatch.setenv("VCAI_TEST_IDS", raw)
    assert parse_id_set_env("VCAI_TEST_IDS") == frozenset(expected)


@pytest.mark.parametrize(
    "raw", ["1,,2", "1,", ",1", "abc", "0", "-5", "+5", "1_000", "1.5", "１", "1 2"]
)
def test_parse_id_set_rejects_bad_entries_and_names_the_variable(monkeypatch, raw):
    monkeypatch.setenv("VCAI_TEST_IDS", raw)
    with pytest.raises(ConfigurationError, match="VCAI_TEST_IDS"):
        parse_id_set_env("VCAI_TEST_IDS")


def test_unconfigured_owner_only():
    config = GuildConfig(1, lambda _: None, 99)
    assert config.allows(99) and not config.allows(9)
    assert not AccessPolicy().is_allowed(None, Action.CONTROL, user_id=9)


# --- AccessPolicy -------------------------------------------------------------


@pytest.mark.parametrize("action", list(Action))
def test_unrestricted_policy_allows_everyone(action):
    policy = AccessPolicy(mode="open")
    assert not policy.is_restricted
    assert policy.is_allowed(None, action)
    assert policy.is_allowed(member(1), action, user_id=1)


@pytest.mark.parametrize("action", list(Action))
def test_role_match_allows_and_other_roles_deny(action):
    policy = AccessPolicy(allowed_role_ids=frozenset({ROLE}))
    assert policy.is_restricted
    assert policy.is_allowed(member(1, OTHER_ROLE, ROLE), action)
    assert not policy.is_allowed(member(1, OTHER_ROLE), action)
    assert not policy.is_allowed(member(1), action)


def test_user_id_match_works_with_or_without_a_member():
    policy = AccessPolicy(allowed_user_ids=frozenset({7}))
    assert policy.is_allowed(member(7), Action.CONTROL)
    assert policy.is_allowed(None, Action.INTERACT, user_id=7)
    assert not policy.is_allowed(member(8, ROLE), Action.CONTROL)
    # The member's own ID wins over a mismatched hint.
    assert not policy.is_allowed(member(8), Action.CONTROL, user_id=7)


def test_restricted_policy_fails_closed_without_a_member():
    policy = AccessPolicy(allowed_role_ids=frozenset({ROLE}))
    assert not policy.is_allowed(None, Action.INTERACT)
    assert not policy.is_allowed(None, Action.INTERACT, user_id=1)


def test_may_interact_resolves_uncached_members_from_the_guild(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    cached = member(1, ROLE)
    guild = SimpleNamespace(
        unavailable=False, get_member=lambda uid: cached if uid == 1 else None
    )
    settings = OfflineGuild(1, lambda _: guild, None)
    assert settings.allows(1) and not settings.allows(2)


# --- Gate 1: commands ---------------------------------------------------------


def _ctx(author) -> MagicMock:
    ctx = MagicMock()
    ctx.author = author
    ctx.interaction = None
    ctx.send = AsyncMock()
    ctx.bot.can_run = AsyncMock(return_value=True)
    return ctx


def _discord_member(user_id: int, *role_ids: int) -> MagicMock:
    m = MagicMock(spec=discord.Member)
    m.id = user_id
    m.roles = [SimpleNamespace(id=r) for r in role_ids]
    return m


@pytest.mark.asyncio
async def test_cog_check_before_ready_fails_closed():
    cog = VoiceCog(MagicMock(), {})
    assert not await cog.cog_check(_ctx(_discord_member(1)))


@pytest.mark.asyncio
async def test_cog_check_enforces_cached_roles_and_user_ids(monkeypatch):
    restrict(monkeypatch, roles=[ROLE], users=[9])
    bot = await command_bot()
    guild = SimpleNamespace(
        unavailable=False, get_member=lambda _: _discord_member(1, ROLE)
    )
    bot.get_guild = lambda _: guild
    cog = bot.get_cog("VoiceCog")
    ctx = _ctx(_discord_member(1, OTHER_ROLE))
    ctx.guild = guild
    guild.id = 1
    assert await cog.cog_check(ctx)
    guild.get_member = lambda _: _discord_member(1, OTHER_ROLE)
    ctx.author = _discord_member(1, ROLE)
    assert not await cog.cog_check(ctx)
    ctx.author = _discord_member(9)
    assert await cog.cog_check(ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "connect",
        "disconnect",
        "set",
        "hangup",
        "brain",
        "settings",
        "help",
        "clear",
        "cancel",
    ],
)
async def test_every_command_checks_access_by_text_and_menu(monkeypatch, name):
    restrict(monkeypatch, roles=[ROLE])
    bot = await command_bot()
    guild = MagicMock(id=1, unavailable=False)
    bot.get_guild = lambda _: guild
    options = {"model": "example"} if name == "set" else {}
    for allowed in [False, True]:
        user = _discord_member(1, ROLE if allowed else OTHER_ROLE)
        user.voice = None
        guild.get_member.return_value = user
        sent = await text_command(bot, guild, user, name, " ".join(options.values()))
        if name == "brain":
            assert (sent.await_count == 1) is allowed
            assert bot.tree.get_command(name) is None
            continue
        request = Menu(user)
        await request.invoke(bot, guild, name, denied=not allowed, **options)
        if allowed:
            answer = sent.await_args.args[0]
            if name == "settings":
                hint = "Open /settings from the / menu to edit.\n"
                assert hint in answer and not sent.await_args.kwargs.get("view")
                assert request.response.send_message.await_args.kwargs["view"]
                answer = answer.replace(hint, "")
            assert request.answer == answer
        else:
            sent.assert_not_awaited()
            assert "don’t have access" in request.answer


@pytest.mark.asyncio
async def test_check_failure_is_silent_in_cog_and_global_handlers(caplog):
    cog = VoiceCog(MagicMock(), {})
    ctx = _ctx(_discord_member(1))
    caplog.set_level(logging.DEBUG)
    await cog.cog_command_error(ctx, commands.CheckFailure("denied"))
    ctx.cog = None
    ctx.command = None
    await main_module.on_command_error(ctx, commands.CheckFailure("denied"))
    ctx.send.assert_not_awaited()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.asyncio
async def test_no_private_message_still_gets_a_reply():
    cog = VoiceCog(MagicMock(), {})
    ctx = _ctx(MagicMock(spec=discord.User))
    await cog.cog_command_error(ctx, commands.NoPrivateMessage())
    ctx.send.assert_awaited_once()


# --- Gate 2: reactions --------------------------------------------------------


async def _reaction_session(members: dict[int, SimpleNamespace]):
    session, _ = await live_session()
    session.guild.get_member = members.get
    session.guild.name = "AccessGuild"
    session.voice_connection.current_channel.return_value = SimpleNamespace(
        id=7, voice_states={1: None, 2: None, 3: None}
    )
    session.bot.user = SimpleNamespace(id=BOT_ID)
    session.ui_manager.standby_message = MagicMock(id=STATUS_ID)
    session.ui_manager.schedule_update = MagicMock()
    return session


def raw(user_id: int, emoji: str, member=None) -> SimpleNamespace:
    return SimpleNamespace(
        guild_id=1,
        message_id=STATUS_ID,
        user_id=user_id,
        emoji=discord.PartialEmoji(name=emoji),
        member=member,
    )


@pytest.mark.asyncio
async def test_reactions_from_unauthorized_users_are_ignored(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    session = await _reaction_session({2: member(2, OTHER_ROLE)})
    handler = session.interaction_handler
    await handler.handle_raw_reaction(raw(2, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(raw(3, Config.REACTION_GRANT_CONSENT), True)
    await session.wait_quiescent()
    assert session.bot_state.get_consented_user_ids() == set()
    assert not session.consent_registry.snapshot.calls
    await session.cleanup()


@pytest.mark.asyncio
async def test_reactions_from_authorized_users_pass(monkeypatch):
    restrict(monkeypatch, roles=[ROLE], users=[3])
    session = await _reaction_session({2: member(2, ROLE)})
    handler = session.interaction_handler
    # Role from the current cache; user 3 is uncached but allow-listed.
    await handler.handle_raw_reaction(
        raw(2, Config.REACTION_GRANT_CONSENT, member(2, ROLE)), True
    )
    await handler.handle_raw_reaction(raw(3, Config.REACTION_GRANT_CONSENT), True)
    assert session.bot_state.get_consented_user_ids() == {2, 3}
    await session.cleanup()


@pytest.mark.asyncio
async def test_removals_are_never_gated(monkeypatch):
    session = await _reaction_session({})
    handler = session.interaction_handler
    await handler.handle_raw_reaction(raw(2, Config.REACTION_GRANT_CONSENT), True)

    restrict(monkeypatch, roles=[ROLE])  # user 2 is now outside the policy
    await handler.handle_raw_reaction(raw(2, Config.REACTION_GRANT_CONSENT), False)
    assert session.bot_state.get_consented_user_ids() == set()
    await session.cleanup()


@pytest.mark.asyncio
async def test_guild_session_guards_direct_grants(monkeypatch):
    restrict(monkeypatch, users=[3])
    session = await _reaction_session({2: member(2, ROLE)})
    await session.handle_consent_reaction(2, True)
    assert session.bot_state.get_consented_user_ids() == set()
    assert not session.consent_registry.snapshot.calls
    await session.handle_consent_reaction(3, True)
    assert session.bot_state.get_consented_user_ids() == {3}
    await session.cleanup()


@pytest.mark.asyncio
async def test_next_reaction_uses_current_roles_even_with_a_cached_member(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    session = await _reaction_session({2: member(2, ROLE)})
    react = session.interaction_handler.handle_raw_reaction
    try:
        await react(raw(2, Config.REACTION_GRANT_CONSENT, member(2, ROLE)), True)
        session.notices.ignored = MagicMock()
        denied = member(2)
        session.guild.get_member = lambda _: denied
        await react(raw(2, Config.REACTION_GRANT_CONSENT, denied), True)
        session.notices.ignored.assert_called_once_with(2, "ear", "access", denied)
        assert not session.consent_registry.snapshot.calls
        assert session.live.wake_pool.has_user(2)
        await react(raw(2, Config.REACTION_GRANT_CONSENT), False)
        assert not session.live.wake_pool.has_user(2)
    finally:
        await session.cleanup()
