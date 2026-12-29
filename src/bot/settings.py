"""Guild settings. Only the database worker sees rows or migration values."""

import asyncio
import json
import re
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import discord

from src.ai_services.registry import PROVIDERS, default_provider, removed_provider_hint
from src.config.config import (
    Config,
    legacy_names,
    legacy_value,
    parse_bool_env,
    parse_id_set_env,
)
from src.core.access import AccessPolicy, Action
from src.core.preferences import SETTINGS, GuildSettings
from src.exceptions import ConfigurationError
from src.storage import Database, joined
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
_LISTS = {"ALLOWED_ROLE_IDS", "ALLOWED_USER_IDS"}
_LEGACY = (set(SETTINGS) - {"ACCESS", "STYLE"}) | _LISTS
_READ_ONLY = "Settings are read-only. Ask the bot owner to check the host logs."
NOT_SAVED = "Settings could not be saved."
DENIED = "You don’t have access here. Ask the bot owner to add you with /settings."
type Snapshot = tuple[GuildSettings, frozenset[str]]


def moved_settings_present() -> bool:
    return bool(legacy_names(_LEGACY))


def defaults() -> GuildSettings:
    return GuildSettings(AI_SERVICE_PROVIDER=default_provider())


def validate(name: str, value: Any, guild_id: int) -> bool:
    spec = SETTINGS[name]
    if name == "ACCESS":
        return (
            type(value) is AccessPolicy
            and value.mode in ("list", "open")
            and guild_id not in value.allowed_role_ids
            and all(
                type(ids) is frozenset
                and all(type(i) is int and 0 < i < 2**64 for i in ids)
                for ids in (value.allowed_user_ids, value.allowed_role_ids)
            )
        )
    if name == "AI_SERVICE_PROVIDER":
        return type(value) is str and value in PROVIDERS
    if limit := spec.metadata["maximum"]:
        types = (int, float) if spec.type is float else (int,)
        return type(value) in types and 0 < value <= limit
    if type(value) is not spec.type:
        return False
    if choices := spec.metadata["choices"]:
        return value in choices
    if spec.type is str:
        return bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value))
    return True


def encode(value: Any) -> str:
    if isinstance(value, AccessPolicy):
        value = [
            value.mode,
            sorted(value.allowed_role_ids),
            sorted(value.allowed_user_ids),
        ]
    return json.dumps(value, allow_nan=False)


def decode(name: str, raw: str, gid: int) -> Any:
    value = json.loads(raw)
    if name == "ACCESS":
        if (
            type(value) is not list
            or len(value) != 3
            or not all(type(a) is list for a in value[1:])
        ):
            raise ValueError
        value = AccessPolicy(frozenset(value[1]), frozenset(value[2]), value[0])
        # Reject duplicates, including boolean/integer aliases in corrupt rows.
        if raw != encode(value):
            raise ValueError
    if not validate(name, value, gid):
        raise ValueError
    return value


def _legacy(names: list[str]) -> dict[str, Any]:
    result = {}
    try:
        access = AccessPolicy(
            parse_id_set_env("ALLOWED_ROLE_IDS"), parse_id_set_env("ALLOWED_USER_IDS")
        )
        if access.allowed_role_ids or access.allowed_user_ids:
            result["ACCESS"] = access
    except ConfigurationError:
        logger.warning("Invalid ALLOWED_USER_IDS or ALLOWED_ROLE_IDS")
    if "ACCESS" not in result:
        logger.warning("Only the bot owner has access. Add people with /settings.")
    for name in names:
        if name in _LISTS or not (raw := legacy_value(name)):
            continue
        item = SETTINGS[name]
        try:
            if item.type is bool:
                value = parse_bool_env(name, bool(item.default))
            elif item.type is float:
                value = float(raw)
            elif item.metadata["maximum"]:
                if not re.fullmatch("[0-9]{1,20}", raw):
                    raise ValueError
                value = int(raw)
            elif item.metadata["choices"] or name == "AI_SERVICE_PROVIDER":
                value = raw.lower()
                if name == "AI_SERVICE_PROVIDER" and removed_provider_hint(raw):
                    logger.warning(
                        "AI_SERVICE_PROVIDER was removed. Choose a replacement with /set."
                    )
            else:
                value = raw
            if not validate(name, value, 0):
                raise ValueError
            result[name] = value
        except (ConfigurationError, ValueError):
            logger.warning("Invalid old setting: %s", name)
            if item.metadata["group"] == "Pi":
                # Persist a quarantine, not a silent switch to public delivery or no approval.
                result[name] = None
    return result


def write(db: sqlite3.Connection, gid: int, changes: dict[str, Any]) -> None:
    for name, value in changes.items():
        if value is None:
            db.execute("DELETE FROM settings WHERE guild_id=? AND name=?", (gid, name))
        else:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES(?,?,?)",
                (gid, name, encode(value)),
            )


def read(db: sqlite3.Connection, gid: int) -> Snapshot:
    values = {}
    invalid = set()
    for name, raw in db.execute(
        "SELECT name,value FROM settings WHERE guild_id=?", (gid,)
    ):
        if name not in SETTINGS:
            logger.warning("Unrecognized setting name")
            continue
        try:
            values[name] = decode(name, raw, gid)
        except (ValueError, TypeError, RecursionError):
            logger.warning("Invalid setting: %s", name)
            if SETTINGS[name].metadata["group"] == "Pi":
                invalid.add(name)
    current = replace(defaults(), **values)
    if invalid or not current.ACCESS.is_restricted:
        current = replace(current, DELEGATION_MODE="cloud")
    return current, frozenset(invalid)


def load(db: sqlite3.Connection, guilds: tuple[int, ...]) -> dict[int, Snapshot]:
    """Version 4 is the import marker, including on an empty first READY."""
    # quick_check alone cannot tell a truncated schema from a valid old bot.
    db.execute("SELECT guild_id,next,checked FROM counters LIMIT 0")
    db.execute("SELECT guild_id,job_id,deleting FROM tasks LIMIT 0")
    names = legacy_names(_LEGACY)
    if db.execute("PRAGMA user_version").fetchone()[0] == 3:
        db.execute("""CREATE TABLE settings (
            guild_id INTEGER NOT NULL CHECK(guild_id>0),
            name TEXT NOT NULL, value TEXT NOT NULL,
            PRIMARY KEY(guild_id,name)) STRICT""")
        values = _legacy(names)
        for gid in guilds:
            for name, value in values.items():
                if name == "ACCESS" and not validate(name, value, gid):
                    logger.warning("Invalid ACCESS; @everyone cannot be listed")
                    continue
                db.execute(
                    "INSERT INTO settings VALUES(?,?,?)", (gid, name, encode(value))
                )
        db.execute("PRAGMA user_version=4")
    columns = [(r["name"], r["pk"]) for r in db.execute("PRAGMA table_info(settings)")]
    if columns != [("guild_id", 1), ("name", 2), ("value", 0)]:
        raise ValueError("Invalid settings table")
    if names:
        logger.warning("Moved to /settings; remove from .env: %s", ", ".join(names))
    if "ALLOWED_ROLE_IDS" in names:
        logger.warning(
            "Use MEMBERS_INTENT instead of ALLOWED_ROLE_IDS for role support."
        )
    snapshots = {
        gid: read(db, gid)
        for (gid,) in db.execute("SELECT DISTINCT guild_id FROM settings")
    }
    if not Config.MEMBERS_INTENT and any(
        s.ACCESS.allowed_role_ids for s, _ in snapshots.values()
    ):
        logger.warning(
            "Role access disabled. Enable Server Members Intent and MEMBERS_INTENT."
        )
    return snapshots


class GuildConfig:
    def __init__(
        self,
        gid: int,
        lookup: Callable[[int], discord.Guild | None],
        owner_id: int | None,
        database: Database | None = None,
        stop_pi: Callable[[], None] = lambda: None,
        changed: Callable[[int, GuildSettings, GuildSettings], None] | None = None,
    ):
        self.guild_id = gid
        self.lookup = lookup
        self.owner_id = owner_id
        self.database = database
        self.current, self.invalid = defaults(), frozenset()
        self.stop_pi = stop_pi
        self.changed = changed
        self._lock = asyncio.Lock()

    def allows(self, uid: int, *, task: bool = False) -> bool:
        if self.owner_id is not None and uid == self.owner_id:
            return True
        policy = self.current.ACCESS
        if not policy.is_restricted:
            return not task
        if uid in policy.allowed_user_ids:
            return True
        if not Config.MEMBERS_INTENT or not policy.allowed_role_ids:
            return False
        guild = self.lookup(self.guild_id)
        member = guild.get_member(uid) if guild and not guild.unavailable else None
        return bool(
            member and member.id == uid and policy.is_allowed(member, Action.INTERACT)
        )

    @property
    def pi_allowed(self) -> bool:
        return (
            self.database is not None
            and self.current.ACCESS.is_restricted
            and not self.invalid
        )

    async def save(
        self,
        actor: int,
        changes: dict[str, Any],
        *,
        base: GuildSettings | None = None,
        valid: Callable[[], bool] = lambda: True,
    ) -> str | None:
        changes = changes.copy()
        requested = changes.get("ACCESS")
        opening = (
            isinstance(requested, AccessPolicy)
            and not requested.is_restricted
            and self.current.ACCESS.is_restricted
        )
        if (
            opening
            and actor == self.owner_id
            and valid()
            and self.database
            and (not base or base.ACCESS == self.current.ACCESS)
        ):
            # Fence a pending /set local even while another write holds the lock.
            self.stop_pi()
        async with self._lock:
            if not self.database:
                return _READ_ONLY
            old = self.current
            if not self.allows(actor) or not valid():
                return DENIED
            for name, value in changes.items():
                if name not in SETTINGS or (
                    value is not None and not validate(name, value, self.guild_id)
                ):
                    return "Invalid setting."
                if SETTINGS[name].metadata["owner"] and actor != self.owner_id:
                    return "Only the bot owner can change this."
                if base and vars(base)[name] != vars(old)[name]:
                    if name == "ACCESS":
                        a = old.ACCESS
                        return f"Access changed to {a.mode} ({len(a.allowed_user_ids)} people, {len(a.allowed_role_ids)} roles). Check the new list and try again."
                    return (
                        f"{name} changed to {vars(old)[name]}. Check it and try again."
                    )
            if (
                (access := changes.get("ACCESS"))
                and not Config.MEMBERS_INTENT
                and access.allowed_role_ids - old.ACCESS.allowed_role_ids
            ):
                return "Enable Server Members Intent and MEMBERS_INTENT first."
            new = replace(
                old,
                **{
                    k: v if v is not None else vars(defaults())[k]
                    for k, v in changes.items()
                },
            )
            if not new.ACCESS.is_restricted:
                if old.ACCESS.is_restricted and not opening:
                    return "Confirm public access separately."
                if changes.get("DELEGATION_MODE") == "local":
                    return "Pi needs a list. Ask the owner to update /settings."
                changes["DELEGATION_MODE"] = "cloud"
                new = replace(new, DELEGATION_MODE="cloud")
            if self.invalid or not old.ACCESS.is_restricted:
                if new.DELEGATION_MODE == "local":
                    return "Check Pi settings before turning Pi on."
                changes["DELEGATION_MODE"] = "cloud"
            error = await joined(
                asyncio.create_task(self._commit(actor, valid, changes, new))
            )
            if error and opening:
                return f"Pi off. {error} It may turn back on after restart."
            return error

    async def _commit(
        self,
        actor: int,
        valid: Callable[[], bool],
        changes: dict[str, Any],
        new: GuildSettings,
    ) -> str | None:
        assert self.database
        if not self.allows(actor) or not valid():
            return DENIED
        old = self.current
        try:
            await self.database.transaction(
                lambda db: write(db, self.guild_id, changes)
            )
            invalid = self.invalid.difference(changes)
            if (
                changes.get("DELEGATION_MODE") == "local"
                and old.DELEGATION_MODE == "cloud"
                and (not self.allows(actor) or not valid())
            ):
                await self.database.transaction(
                    lambda db: write(db, self.guild_id, {"DELEGATION_MODE": "cloud"})
                )
                new = replace(new, DELEGATION_MODE="cloud")
        except Exception as exc:
            log_unexpected(logger, "Settings write failed", exc=exc)
            # A commit can have succeeded even if acknowledgement was lost.
            try:
                new, invalid = await self.database.run(
                    lambda db: read(db, self.guild_id)
                )
            except Exception as error:
                log_unexpected(logger, "Settings unavailable; owner only", exc=error)
                self.database = None
                new, invalid = defaults(), frozenset({"ACCESS"})
            if new == old and invalid == self.invalid:
                return NOT_SAVED
        self.current, self.invalid = new, frozenset(invalid)
        if self.changed:
            self.changed(actor, old, new)
        if not self.database:
            return _READ_ONLY
        if changes.get("DELEGATION_MODE") == "local" and new.DELEGATION_MODE != "local":
            return DENIED
        return None
