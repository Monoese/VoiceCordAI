"""Role/user access policy: parsing, open-by-default rules and every enforcement gate."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
from discord.ext import commands

import main as main_module
from src.bot.cogs.voice_cog import VoiceCog
from src.bot.session.context import current_access_policy, may_interact
from src.bot.state import BotStateEnum
from src.config.config import Config, parse_id_set_env
from src.core.access import AccessPolicy, Action
from src.exceptions import ConfigurationError
from tests.support.sessions import make_turn_session

ROLE = 500
OTHER_ROLE = 501
STATUS_ID = 77
BOT_ID = 999


def member(user_id: int, *role_ids: int, guild_id: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        id=user_id,
        roles=[SimpleNamespace(id=r) for r in role_ids],
        guild=SimpleNamespace(id=guild_id),
        display_name=f"user{user_id}",
        name=f"user{user_id}",
        voice=None,
    )


def restrict(monkeypatch, *, roles=(), users=()) -> None:
    monkeypatch.setattr(Config, "ALLOWED_ROLE_IDS", frozenset(roles))
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", frozenset(users))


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


def test_config_allow_lists_default_to_unrestricted():
    assert Config.ALLOWED_ROLE_IDS == frozenset()
    assert Config.ALLOWED_USER_IDS == frozenset()
    assert current_access_policy().is_restricted is False


def test_current_policy_reads_config_at_call_time(monkeypatch):
    restrict(monkeypatch, roles=[ROLE], users=[9])
    assert current_access_policy() == AccessPolicy(frozenset({ROLE}), frozenset({9}))


# --- AccessPolicy -------------------------------------------------------------


@pytest.mark.parametrize("action", list(Action))
def test_unrestricted_policy_allows_everyone(action):
    policy = AccessPolicy()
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
    guild = SimpleNamespace(get_member=lambda uid: cached if uid == 1 else None)
    assert may_interact(guild, 1)  # type: ignore[arg-type]
    assert not may_interact(guild, 2)  # type: ignore[arg-type]
    user = MagicMock(spec=discord.User)  # a User has no roles: look the member up
    user.id = 1
    assert may_interact(guild, 1, user)  # type: ignore[arg-type]


# --- Gate 1: commands ---------------------------------------------------------


def _ctx(author) -> MagicMock:
    ctx = MagicMock()
    ctx.author = author
    ctx.send = AsyncMock()
    ctx.bot.can_run = AsyncMock(return_value=True)
    return ctx


def _discord_member(user_id: int, *role_ids: int) -> MagicMock:
    m = MagicMock(spec=discord.Member)
    m.id = user_id
    m.roles = [SimpleNamespace(id=r) for r in role_ids]
    return m


@pytest.mark.asyncio
async def test_cog_check_is_open_when_unconfigured():
    cog = VoiceCog(MagicMock(), {})
    assert await cog.cog_check(_ctx(_discord_member(1)))


@pytest.mark.asyncio
async def test_cog_check_enforces_roles_and_user_ids(monkeypatch):
    restrict(monkeypatch, roles=[ROLE], users=[9])
    cog = VoiceCog(MagicMock(), {})
    assert await cog.cog_check(_ctx(_discord_member(1, ROLE)))
    assert not await cog.cog_check(_ctx(_discord_member(1, OTHER_ROLE)))
    assert await cog.cog_check(_ctx(_discord_member(9)))
    dm_user = MagicMock(spec=discord.User)
    dm_user.id = 9
    assert await cog.cog_check(_ctx(dm_user))
    dm_user.id = 1
    assert not await cog.cog_check(_ctx(dm_user))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["connect", "disconnect", "set", "hangup", "brain", "settings", "help"]
)
async def test_every_command_runs_the_cog_check(monkeypatch, name):
    restrict(monkeypatch, roles=[ROLE])
    bot = commands.Bot(
        command_prefix="/", intents=discord.Intents.none(), help_command=None
    )
    await bot.add_cog(VoiceCog(bot, {}))
    command = bot.get_command(name)
    assert command is not None
    assert await command.can_run(_ctx(_discord_member(1))) is False
    assert await command.can_run(_ctx(_discord_member(1, ROLE))) is True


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
    session = await make_turn_session()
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
    await handler.handle_raw_reaction(raw(2, Config.REACTION_TRIGGER_PTT), True)
    await session.wait_quiescent()
    assert session.bot_state.get_consented_user_ids() == set()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    await session.cleanup()


@pytest.mark.asyncio
async def test_reactions_from_authorized_users_pass(monkeypatch):
    restrict(monkeypatch, roles=[ROLE], users=[3])
    session = await _reaction_session({})
    handler = session.interaction_handler
    # Role from the gateway payload's member; user 3 is uncached but allow-listed.
    await handler.handle_raw_reaction(
        raw(2, Config.REACTION_GRANT_CONSENT, member(2, ROLE)), True
    )
    await handler.handle_raw_reaction(raw(3, Config.REACTION_GRANT_CONSENT), True)
    assert session.bot_state.get_consented_user_ids() == {2, 3}
    await handler.handle_raw_reaction(raw(3, Config.REACTION_TRIGGER_PTT), True)
    assert session.bot_state.current_state is BotStateEnum.RECORDING
    assert session.bot_state.authority_user_id == 3
    await session.cleanup()


@pytest.mark.asyncio
async def test_removals_are_never_gated(monkeypatch):
    session = await _reaction_session({})
    handler = session.interaction_handler
    await handler.handle_raw_reaction(raw(2, Config.REACTION_GRANT_CONSENT), True)
    await handler.handle_raw_reaction(raw(2, Config.REACTION_TRIGGER_PTT), True)
    assert session.bot_state.current_state is BotStateEnum.RECORDING

    restrict(monkeypatch, roles=[ROLE])  # user 2 is now outside the policy
    await handler.handle_raw_reaction(raw(2, Config.REACTION_TRIGGER_PTT), False)
    await handler.handle_raw_reaction(raw(2, Config.REACTION_GRANT_CONSENT), False)
    await session.wait_quiescent()
    assert session.bot_state.current_state is not BotStateEnum.RECORDING
    assert session.bot_state.get_consented_user_ids() == set()
    await session.cleanup()


@pytest.mark.asyncio
async def test_guild_session_guards_direct_grants(monkeypatch):
    restrict(monkeypatch, users=[3])
    session = await _reaction_session({2: member(2, ROLE)})
    await session.handle_consent_reaction(2, True)
    await session.handle_pushtotalk_reaction(2, True, member=None)
    assert session.bot_state.get_consented_user_ids() == set()
    assert session.bot_state.current_state is BotStateEnum.STANDBY
    await session.handle_consent_reaction(3, True)
    assert session.bot_state.get_consented_user_ids() == {3}
    await session.cleanup()


# --- Gate 4: mid-session role removal ------------------------------------------


async def _cog_with_session(members):
    """Register a ready Turn session through the public `/connect` command."""
    session = await _reaction_session(members)
    session.initialize_session = AsyncMock(return_value=True)
    cog = VoiceCog(MagicMock(), {})
    ctx = _ctx(_discord_member(1))
    ctx.guild = session.guild
    with patch("src.bot.cogs.voice_cog.GuildSession", return_value=session):
        await cog.connect_command.callback(cog, ctx)
    return cog, session


@pytest.mark.asyncio
async def test_role_removal_revokes_wake_consent_and_turn_ptt(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    before, after = member(2, ROLE), member(2, OTHER_ROLE)
    cog, session = await _cog_with_session({2: before})
    await session.handle_consent_reaction(2, True)
    await session.handle_pushtotalk_reaction(2, True, member=None)
    assert session.bot_state.current_state is BotStateEnum.RECORDING

    await cog.on_member_update(before, after)  # type: ignore[arg-type]
    await session.wait_quiescent()
    assert session.bot_state.get_consented_user_ids() == set()
    assert session.bot_state.current_state is not BotStateEnum.RECORDING
    await session.cleanup()


@pytest.mark.asyncio
async def test_role_removal_revokes_live_ptt_permit(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    before, after = member(2, ROLE), member(2)
    cog, session = await _cog_with_session({2: before})
    runtime = MagicMock()
    session.live.runtime = runtime
    session.consent_registry.issue_ptt_permit(2)
    assert 2 in session.consent_registry.snapshot.permits

    await cog.on_member_update(before, after)  # type: ignore[arg-type]
    runtime.on_ptt_removed.assert_called_once_with(2)
    assert 2 not in session.consent_registry.snapshot.permits
    session.live.runtime = None
    await session.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("policy", "before_roles", "after_roles"),
    [
        ({}, (ROLE,), ()),  # unrestricted: roles do not matter
        ({"roles": [ROLE]}, (), ()),  # never had access
        ({"roles": [ROLE]}, (ROLE,), (ROLE, OTHER_ROLE)),  # still allowed
        ({"roles": [ROLE], "users": [2]}, (ROLE,), ()),  # allowed by user ID
    ],
)
async def test_member_updates_that_keep_access_change_nothing(
    monkeypatch, policy, before_roles, after_roles
):
    restrict(monkeypatch, **policy)
    cog, session = await _cog_with_session({})
    session.handle_consent_reaction = AsyncMock()
    session.handle_pushtotalk_reaction = AsyncMock()
    await cog.on_member_update(member(2, *before_roles), member(2, *after_roles))  # type: ignore[arg-type]
    session.handle_consent_reaction.assert_not_awaited()
    session.handle_pushtotalk_reaction.assert_not_awaited()
    await session.cleanup()


@pytest.mark.asyncio
async def test_member_update_in_a_guild_without_a_session_is_ignored(monkeypatch):
    restrict(monkeypatch, roles=[ROLE])
    cog, session = await _cog_with_session({})
    session.handle_consent_reaction = AsyncMock()
    session.handle_pushtotalk_reaction = AsyncMock()
    before, after = member(2, ROLE, guild_id=2), member(2, guild_id=2)
    await cog.on_member_update(before, after)  # type: ignore[arg-type]
    session.handle_consent_reaction.assert_not_awaited()
    session.handle_pushtotalk_reaction.assert_not_awaited()
    await session.cleanup()
