"""The real READY -> settings -> command pipeline; only Discord is a fake."""

import asyncio
import random
import os
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord
import pytest
from unittest.mock import AsyncMock
from tests.support.settings_ui import panel, view, press, form, submit, components

from src.ai_services.registry import PROVIDERS
from src.bot import settings as store
from src.bot.cogs.voice_cog import VoiceCog
from src.exceptions import ConfigurationError
from src.bot.tasks.task_board import TaskBoard
from src.bot.tasks.task_store import MIGRATIONS
from src.config.config import Config
from src.core.access import AccessPolicy
from src.storage import Database
from tests.support.commands import text_command
from tests.support import probe
from tests.support.shared_room import Room
from tests.support.shared_call import ALICE as A, BOB as B
from main import VoiceBot, bot_intents

pytestmark = pytest.mark.asyncio
OWNER = 91
ALICE = 92


def guild(gid):
    return MagicMock(id=gid, unavailable=False, get_member=lambda uid: None)


def access(*uids):
    return AccessPolicy(allowed_user_ids=frozenset(uids))


async def start(*guilds):
    bot = VoiceBot(command_prefix="!", intents=bot_intents(), help_command=None)
    bot.dispatch = MagicMock()
    bot.get_guild = {g.id: g for g in guilds}.get
    cog = VoiceCog(bot, PROVIDERS)
    cog.task_owner_id = OWNER
    await bot.add_cog(cog)
    try:
        await cog.on_ready()
    except BaseException:
        await bot.remove_cog("VoiceCog")
        raise
    return cog


@pytest.fixture
def hosts(monkeypatch):
    monkeypatch.setattr(
        VoiceBot, "guilds", property(lambda bot: list(bot.get_guild.__self__.values()))
    )
    monkeypatch.setattr(Config, "GEMINI_API_KEY", "fake")
    return guild(1), guild(2)


async def test_upgrade_and_restart(hosts, monkeypatch, caplog):
    one, two = hosts
    old = await Database.open(Config.DATA_DIR, MIGRATIONS)
    await old.aclose()
    monkeypatch.setenv("ALLOWED_USER_IDS", str(ALICE))
    monkeypatch.setenv("LIVE_BUTTON_IDLE_SECONDS", "240")
    cog = await start(one)
    try:
        settings = cog.board_for(1).settings
        assert settings.allows(OWNER) and settings.allows(ALICE)
        assert settings.current.LIVE_BUTTON_IDLE_SECONDS == 240
        assert settings.current.AI_SERVICE_PROVIDER == "gemini-live"
        assert not await settings.save(ALICE, {"LIVE_READY_CUE": False})
        assert await settings.save(ALICE, {"ACCESS": access(97)})
        assert not await settings.save(OWNER, {"ACCESS": access(97)})
        assert not settings.allows(ALICE)
    finally:
        await cog.cog_unload()
    monkeypatch.setenv("ALLOWED_USER_IDS", "PRIVATE_MARKER")
    cog = await start(one, two)
    try:
        settings = cog.board_for(1).settings
        assert settings.allows(97) and not settings.current.LIVE_READY_CUE
        new = cog.board_for(2).settings
        assert new.allows(OWNER) and not new.allows(ALICE) and not new.allows(97)
        assert new.current.LIVE_BUTTON_IDLE_SECONDS == 900
        assert "ALLOWED_USER_IDS" in caplog.text and "PRIVATE_MARKER" not in caplog.text
    finally:
        await cog.cog_unload()


async def test_set_without_voice_survives_restart(hosts, monkeypatch):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
    one, two = hosts
    cog = await start(one, two)
    try:
        sent = await text_command(
            cog.bot, one, SimpleNamespace(id=OWNER), "set", "gemini-live local"
        )
        assert "Pi on" in sent.await_args.args[0]
    finally:
        await cog.cog_unload()
    cog = await start(one, two)
    try:
        b = cog.board_for(1)
        assert b.settings.current.AI_SERVICE_PROVIDER == "gemini-live"
        assert b.runner and not cog.board_for(2).runner
        assert not await b.settings.save(OWNER, {"ACCESS": AccessPolicy(mode="open")})
        assert b.settings.allows(ALICE) and not b.runner
        assert b.settings.current.DELEGATION_MODE == "cloud"
        assert not b.access.allowed((ALICE,)) and b.access.allowed((OWNER,))
    finally:
        await cog.cog_unload()


async def fake_launch(*_):
    return MagicMock()


async def test_no_jobs_does_not_disable_settings(hosts, monkeypatch):
    monkeypatch.setattr(Config, "PI_WORKDIR", Config.BASE_DIR)
    cog = await start(*hosts)
    try:
        b = cog.board_for(1)
        assert not b.store.valid
        assert not await b.settings.save(OWNER, {"ACCESS": access(ALICE)})
        assert b.settings.allows(ALICE)
    finally:
        await cog.cog_unload()


async def test_busy_database_stops_even_if_jobs_are_unavailable(hosts, monkeypatch):
    monkeypatch.setattr(Config, "PI_WORKDIR", Config.BASE_DIR)
    cog = await start(*hosts)
    try:
        with pytest.raises(ConfigurationError, match="another DATA_DIR"):
            await start(*hosts)
    finally:
        await cog.cog_unload()


@pytest.mark.parametrize(
    "fault", ["broken", "future", "missing_table", "missing_tasks", "private"]
)
async def test_owner_voice_only_no_rewrite(hosts, monkeypatch, fault):
    monkeypatch.setenv("ALLOWED_USER_IDS", str(ALICE))
    monkeypatch.setenv("DELEGATION_MODE", "local")
    directory = Config.DATA_DIR
    directory.mkdir(mode=0o700)
    path = directory / "bot.db"
    path.touch(mode=0o600)
    if fault == "broken":
        path.write_bytes(b"not a database")
    else:
        with closing(sqlite3.connect(path)) as db:
            db.execute(
                "PRAGMA user_version="
                + (
                    "99"
                    if fault == "future"
                    else "3"
                    if fault == "missing_tasks"
                    else "4"
                )
            )
        if fault == "private":
            path.chmod(0o400)
    before = path.read_bytes()
    cog = await start(*hosts)
    try:
        b = cog.board_for(1)
        assert not b.runner and not b.store.valid
        assert not b.settings.allows(ALICE) and b.settings.allows(OWNER)
        assert "read-only" in await b.settings.save(OWNER, {"ACCESS": access(ALICE)})
    finally:
        await cog.cog_unload()
    assert path.read_bytes() == before


@pytest.mark.parametrize("committed", [False, True])
async def test_crash_import_is_all_or_nothing(hosts, monkeypatch, committed):
    monkeypatch.setenv("ALLOWED_USER_IDS", "95")
    monkeypatch.setenv("LIVE_READY_CUE", "0")
    db = await Database.open(Config.DATA_DIR, MIGRATIONS)

    def crash(conn):
        store.load(conn, (1, 2))
        if committed:
            conn.commit()
        raise OSError

    with pytest.raises(OSError):
        await db.transaction(crash)
    await db.aclose()
    monkeypatch.setenv("ALLOWED_USER_IDS", "96")
    monkeypatch.setenv("LIVE_READY_CUE", "1")
    cog = await start(*hosts)
    try:
        for gid in (1, 2):
            s = cog.board_for(gid).settings
            assert s.current.LIVE_READY_CUE is not committed
            assert s.allows(95) is committed and s.allows(96) is not committed
    finally:
        await cog.cog_unload()


async def test_empty_ready_is_final(hosts, monkeypatch):
    monkeypatch.setenv("ALLOWED_USER_IDS", str(ALICE))
    await (await start()).cog_unload()
    cog = await start(*hosts)
    try:
        assert not cog.board_for(1).settings.allows(ALICE)
    finally:
        await cog.cog_unload()


async def test_bad_old_and_corrupt_values_never_open(hosts, monkeypatch, caplog):
    marker = "PRIVATE_MARKER"
    for k, v in {
        "ALLOWED_USER_IDS": str(ALICE),
        "ALLOWED_ROLE_IDS": marker,
        "TASK_APPROVAL": marker,
        "LIVE_BUTTON_IDLE_SECONDS": "NaN",
        "PI_MAX_JOBS_PER_GUILD": "6",
        "DELEGATION_MODE": "local",
        "AI_SERVICE_PROVIDER": "openai",
        "TASK_CARD_CHANNEL": marker,
    }.items():
        monkeypatch.setenv(k, v)
    cog = await start(*hosts)
    try:
        s = cog.board_for(1).settings
        assert not s.allows(ALICE) and not s.pi_allowed
        assert s.current.LIVE_BUTTON_IDLE_SECONDS == 900
        assert s.current.PI_MAX_JOBS_PER_GUILD == 3
        assert not cog.board_for(1).runner
        await s.database.transaction(
            lambda db: (
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES(1,'ACCESS',?)",
                    ('["open", [], [false]]',),
                ).rowcount
            )
        )
    finally:
        await cog.cog_unload()
    cog = await start(*hosts)
    try:
        s = cog.board_for(1).settings
        assert not s.allows(ALICE) and s.allows(OWNER) and not s.pi_allowed
        assert not await s.save(
            OWNER,
            {
                "TASK_APPROVAL": "owner",
                "TASK_CARD_CHANNEL": None,
                "PI_MAX_JOBS_PER_GUILD": 2,
            },
        )
        assert s.pi_allowed
    finally:
        await cog.cog_unload()
    assert marker not in caplog.text
    cog = await start(*hosts)
    try:
        assert not cog.board_for(1).runner
    finally:
        await cog.cog_unload()


async def test_conflicts_roles_and_reset(hosts, monkeypatch):
    one, two = hosts
    one.get_member = lambda uid: SimpleNamespace(id=uid, roles=[SimpleNamespace(id=7)])
    cog = await start(*hosts)
    try:
        s = cog.board_for(1).settings
        base = s.current
        assert await s.save(OWNER, {"ACCESS": AccessPolicy(frozenset({1}))})
        assert not await s.save(OWNER, {"ACCESS": AccessPolicy(frozenset({7}))})
        assert s.allows(ALICE) and not cog.board_for(2).settings.allows(ALICE)
        assert not await s.save(ALICE, {"LIVE_BUTTON_IDLE_SECONDS": 60}, base=base)
        assert not await s.save(ALICE, {"LIVE_READY_CUE": False}, base=base)
        assert await s.save(
            OWNER,
            {"LIVE_BUTTON_IDLE_SECONDS": 120, "TASK_APPROVAL": "owner"},
            base=base,
        )
        assert (
            s.current.TASK_APPROVAL == "off"
            and s.current.LIVE_BUTTON_IDLE_SECONDS == 60
        )
        assert not await s.save(ALICE, {"LIVE_BUTTON_IDLE_SECONDS": None})
        assert s.current.LIVE_BUTTON_IDLE_SECONDS == 900
        monkeypatch.setattr(Config, "MEMBERS_INTENT", False)
        assert not s.allows(ALICE)
        assert await s.save(OWNER, {"ACCESS": AccessPolicy(frozenset({8}))})
        assert not await s.save(
            OWNER, {"ACCESS": AccessPolicy(frozenset({7}), frozenset({ALICE}))}
        )
        assert s.allows(ALICE)
    finally:
        await cog.cog_unload()


def block(monkeypatch):
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = threading.Event()
    original = store.write

    def pause(*args):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(4)
        original(*args)

    monkeypatch.setattr(store, "write", pause)
    return entered, release


async def test_revocation_serializes_rechecks_and_survives_cancellation(
    hosts, monkeypatch
):
    monkeypatch.setenv("ALLOWED_USER_IDS", str(ALICE))
    cog = await start(*hosts)
    s = cog.board_for(1).settings
    entered, release = block(monkeypatch)
    try:
        revoke = asyncio.create_task(s.save(OWNER, {"ACCESS": access()}))
        await asyncio.wait_for(entered.wait(), 2)
        assert s.allows(ALICE)
        edit = asyncio.create_task(s.save(ALICE, {"LIVE_READY_CUE": False}))
        revoke.cancel()
        await asyncio.sleep(0)
        assert not revoke.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await revoke
        assert await edit and not s.allows(ALICE) and s.current.LIVE_READY_CUE
        assert not await s.save(OWNER, {"ACCESS": access(ALICE)})
    finally:
        release.set()
        await cog.cog_unload()


@pytest.mark.parametrize("stop", ["cloud", "open", "role", "cancel"])
async def test_no_transient_admission_while_committing(hosts, monkeypatch, stop):
    one, two = hosts
    one.get_member = lambda uid: SimpleNamespace(id=uid, roles=[SimpleNamespace(id=7)])
    monkeypatch.setenv("ALLOWED_ROLE_IDS", "7")
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(one, two)
    b = cog.board_for(1)
    entered, release = block(monkeypatch)
    try:
        opening = asyncio.create_task(b.configure(ALICE, "local", None, None))
        await asyncio.wait_for(entered.wait(), 2)
        assert not b.runner
        if stop == "cancel":
            opening.cancel()
        elif stop == "role":
            one.get_member = lambda uid: None
        else:
            close = asyncio.create_task(
                b.configure(OWNER, "cloud", None, None)
                if stop == "cloud"
                else b.settings.save(OWNER, {"ACCESS": AccessPolicy(mode="open")})
            )
        await asyncio.sleep(0)
        release.set()
        if stop == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await opening
        else:
            await opening
            assert not b.runner
            if stop != "role":
                assert not await close
        assert bool(b.runner) == (stop == "cancel")
    finally:
        release.set()
        await cog.cog_unload()
    cog = await start(one, two)
    try:
        assert bool(cog.board_for(1).runner) == (stop == "cancel")
    finally:
        await cog.cog_unload()


@pytest.mark.parametrize("off", ["cloud", "open"])
async def test_close_fences_before_write_failure(hosts, monkeypatch, off):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    b = cog.board_for(1)
    try:
        assert not await b.configure(OWNER, "local", None, None)
        before = b.settings.current
        assert b.runner
        seen = []

        def fail(*args):
            seen.append(b.runner)
            raise OSError

        monkeypatch.setattr(store, "write", fail)
        if off == "open":
            error = await b.settings.save(OWNER, {"ACCESS": AccessPolicy(mode="open")})
        else:
            error = await b.configure(OWNER, "cloud", None, None)
        assert "restart" in error and not b.runner and seen == [None]
        assert b.settings.current == before and not b.settings.allows(ALICE)
    finally:
        await cog.cog_unload()


async def test_live_publication_stops_immediately_and_preserves_join_limits(
    hosts, monkeypatch
):
    one = hosts[0]
    cog = await start(one)
    board = cog.board_for(1)
    s = board.settings
    assert not await s.save(
        OWNER, {"ACCESS": access(A, B), "LIVE_BUTTON_IDLE_SECONDS": 30}
    )
    room = await Room.open(monkeypatch, board=board)
    probe.register_session(cog, room.session)
    try:
        await room.click(A)
        assert not await s.save(
            A, {"LIVE_BUTTON_IDLE_SECONDS": 2, "LIVE_READY_CUE": False}
        )
        await room.click(B)
        await room.let(4)
        assert room.inside == {A} and room.cues == ["live_start"]
        assert "2s" in room.told[-1]
        await room.say_alexa(A)
        await room.let(4)
        assert not room.inside and room.cues == ["live_start"]
        await room.click(A)
        pending = await room.said_alexa(B)
        assert not await s.save(OWNER, {"ACCESS": access()})
        assert not room.inside and B in room.session.consent_registry.snapshot.grants
        assert not await s.save(OWNER, {"ACCESS": access(A, B)})
        await pending()
        assert not room.inside
    finally:
        await cog.cog_unload()
        await room.close()


async def test_settings_restart_fuzz(hosts, monkeypatch):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
    one, two = hosts
    for seed in range(int(os.getenv("VCAI_FUZZ_SEEDS", "8"))):
        rng = random.Random(seed)
        cog = await start(one, two)
        try:
            board = cog.board_for(1)
            settings = board.settings
            assert not await settings.save(OWNER, {"ACCESS": access(ALICE)})
            operations = []
            for _ in range(12):
                actor = rng.choice([OWNER, ALICE])
                event = rng.choice(["access", "set", "set", "set", "ready", "restart"])
                if event == "access":
                    policy = rng.choice(
                        [access(), access(ALICE), AccessPolicy(mode="open")]
                    )
                    action = settings.save(OWNER, {"ACCESS": policy})
                elif event == "set":
                    text = rng.choice(["gemini-live", "openai-live", "local", "cloud"])
                    action = text_command(
                        cog.bot, one, SimpleNamespace(id=actor), "set", text
                    )
                elif event == "ready":
                    action = cog.on_ready()
                else:
                    await asyncio.gather(*operations)
                    operations.clear()
                    expected = settings.current
                    await cog.cog_unload()
                    cog = await start(one, two)
                    board = cog.board_for(1)
                    settings = board.settings
                    assert settings.current == expected
                    assert bool(board.runner) == (expected.DELEGATION_MODE == "local")
                    continue
                operations.append(asyncio.create_task(action))
                if rng.randrange(2):
                    await asyncio.sleep(0)
                if not settings.current.ACCESS.is_restricted:
                    assert not board.runner
            await asyncio.gather(*operations)
            assert not await board.configure(OWNER, "cloud", None, None)
            assert not board.runner
            assert not cog.board_for(2).settings.allows(ALICE)
        finally:
            await cog.cog_unload()


async def test_open_then_list_during_preflight_cannot_reenable_pi(hosts, monkeypatch):
    cog = await start(*hosts)
    b = cog.board_for(1)
    entered, release = block(monkeypatch)
    warm, go = asyncio.Event(), asyncio.Event()

    async def wait():
        warm.set()
        await go.wait()
        return MagicMock()

    monkeypatch.setattr(b, "preflight", wait)
    try:
        opening = asyncio.create_task(
            b.settings.save(OWNER, {"ACCESS": AccessPolicy(mode="open")})
        )
        await asyncio.wait_for(entered.wait(), 2)
        enable = asyncio.create_task(b.configure(OWNER, "local", None, None))
        await asyncio.wait_for(warm.wait(), 2)
        release.set()
        assert not await opening
        assert not await b.settings.save(OWNER, {"ACCESS": access()})
        go.set()
        assert await enable and not b.runner
    finally:
        release.set()
        go.set()
        await cog.cog_unload()


@pytest.mark.parametrize("after", [False, True])
async def test_failed_or_unacknowledged_write_is_verified_before_publication(
    hosts, monkeypatch, after
):
    cog = await start(*hosts)
    b = cog.board_for(1)
    try:
        original = store.write

        def uncertain(db, *args):
            original(db, *args)
            if after:
                db.commit()
            raise sqlite3.OperationalError

        monkeypatch.setattr(store, "write", uncertain)
        error = await b.settings.save(OWNER, {"ACCESS": access(ALICE)})
        assert bool(error) is not after
        assert b.settings.allows(ALICE) is after
    finally:
        await cog.cog_unload()


async def test_corrupt_settings_after_unconfirmed_write_forces_owner_only(
    hosts, monkeypatch
):
    monkeypatch.setenv("ALLOWED_USER_IDS", str(ALICE))
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    b = cog.board_for(1)
    try:
        assert not await b.configure(ALICE, "local", None, None)

        def unavailable(*_):
            raise sqlite3.OperationalError

        monkeypatch.setattr(store, "write", unavailable)
        monkeypatch.setattr(store, "read", unavailable)
        assert await b.settings.save(OWNER, {"ACCESS": access(93)})
        assert not b.settings.allows(ALICE) and not b.settings.allows(93)
        assert b.settings.allows(OWNER) and not b.runner and not b.settings.database
    finally:
        await cog.cog_unload()


async def test_no_voice_late_defer_cannot_overwrite_newer_model(hosts):
    cog = await start(*hosts)
    b = cog.board_for(1)
    entered, release = asyncio.Event(), asyncio.Event()

    async def defer():
        entered.set()
        await release.wait()

    try:
        older = asyncio.create_task(b.configure(OWNER, None, "openai-live", defer))
        await entered.wait()
        assert not await b.configure(OWNER, None, "gemini-live", None)
        release.set()
        assert await older
        assert b.settings.current.AI_SERVICE_PROVIDER == "gemini-live"
    finally:
        release.set()
        await cog.cog_unload()


async def test_failed_enable_cannot_erase_a_concurrent_off(hosts, monkeypatch):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    b = cog.board_for(1)

    async def fail():
        raise ConfigurationError("test")

    try:
        assert not await b.configure(OWNER, "local", None, None)
        monkeypatch.setattr(b, "preflight", fail)
        await asyncio.gather(
            b.configure(OWNER, "cloud", None, None),
            b.configure(OWNER, "local", None, None),
        )
        assert not b.runner and b.settings.current.DELEGATION_MODE == "cloud"
    finally:
        await cog.cog_unload()


async def test_repairing_open_does_not_restore_a_stray_local_row(hosts, monkeypatch):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    try:
        s = cog.board_for(1).settings
        await s.database.transaction(
            lambda db: store.write(
                db, 1, {"ACCESS": AccessPolicy(mode="open"), "DELEGATION_MODE": "local"}
            )
        )
    finally:
        await cog.cog_unload()
    cog = await start(*hosts)
    try:
        b = cog.board_for(1)
        assert not b.runner and not await b.settings.save(
            OWNER, {"ACCESS": access(ALICE)}
        )
    finally:
        await cog.cog_unload()
    cog = await start(*hosts)
    try:
        assert not cog.board_for(1).runner
    finally:
        await cog.cog_unload()


async def test_private_settings_and_retry(hosts, monkeypatch):
    monkeypatch.setenv("LIVE_WINDOW_IDLE_SECONDS", "42")
    cog = await start(*hosts)
    one = hosts[0]
    try:
        s = cog.board_for(1).settings
        p = await panel(cog.bot, one, OWNER)
        assert "default 30s" in p.answer and ".env" in p.answer
        assert {b.label for b in view(p).children} == {
            "Voice",
            "Auto-leave",
            "Pi",
            "Access",
            "Open to everyone",
        }
        sent = await text_command(cog.bot, one, SimpleNamespace(id=OWNER), "settings")
        assert "menu" in sent.await_args.args[0] and not sent.await_args.kwargs.get(
            "view"
        )
        old = s.current
        timer = await form(p, "Auto-leave")
        draft = dict(
            LIVE_WINDOW_IDLE_SECONDS="1 min",
            LIVE_NO_REPLY_SECONDS="2m",
            LIVE_BUTTON_IDLE_SECONDS="oops",
            LIVE_BUTTON_NO_REPLY_SECONDS="60s",
        )
        failed = await submit(p, timer, **draft)
        assert all(
            word in failed.answer for word in [*draft.values(), "Nothing saved", "Join"]
        )
        assert old is s.current
        again = await form(failed, "Edit again")
        assert {k: v["value"] for k, v in components(again).items()} == draft
        saved = await submit(p, again, LIVE_BUTTON_IDLE_SECONDS="60")
        assert "next" in saved.answer and "wake" in saved.answer
        assert (
            s.current.LIVE_WINDOW_IDLE_SECONDS == 60
            and s.current.LIVE_NO_REPLY_SECONDS == 120
        )
        clear = await form(p, "Auto-leave")
        assert not view(await submit(p, clear, LIVE_WINDOW_IDLE_SECONDS=""))
        assert s.current.LIVE_WINDOW_IDLE_SECONDS == 30
    finally:
        await cog.cog_unload()


async def test_owner_access_and_retained_list(hosts, monkeypatch):
    monkeypatch.setattr(Config, "MEMBERS_INTENT", False)
    one = hosts[0]
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    try:
        b = cog.board_for(1)
        s = b.settings
        assert not await s.save(OWNER, {"ACCESS": access(A, ALICE)})
        one.fetch_member = AsyncMock(
            side_effect=lambda uid: SimpleNamespace(id=uid) if uid == ALICE else None
        )
        p = await panel(cog.bot, one, OWNER)
        assert one.fetch_member.await_count == 2
        forbidden = await press(p, "Access", uid=ALICE)
        assert forbidden.answer == "Only the bot owner can change this."
        m = await form(p, "Access")
        assert "roles" not in components(m) and "MEMBERS_INTENT" in str(
            m.to_components()
        )
        assert (await submit(p, m, people=[], uid=ALICE)).answer == forbidden.answer
        assert (await submit(p, m, people=[], guild=hosts[1])).answer
        assert s.current.ACCESS == access(A, ALICE)
        await submit(p, m, people=[])
        assert s.current.ACCESS == access(A)
        assert not await b.configure(OWNER, "local", None, None)
        assert "changed" in (await press(p, "Open to everyone")).answer
        p = await panel(cog.bot, one, OWNER)
        prompt = await press(p, "Open to everyone")
        assert (
            "Pi turns off" in prompt.answer
            and "list is kept" in prompt.answer
            and b.runner
        )
        await press(prompt, "Confirm")
        assert not b.runner and not s.current.ACCESS.is_restricted
        assert s.current.ACCESS.allowed_user_ids == {A}
        assert not s.allows(A, task=True) and s.allows(B)
        assert await b.configure(A, "local", None, None)
        await cog.cog_unload()
        cog = await start(*hosts)
        p = await panel(cog.bot, one, OWNER)
        s = cog.board_for(1).settings
        assert s.allows(B) and not s.allows(A, task=True)
        await press(p, "Use the list again")
        assert (
            s.current.ACCESS == access(A)
            and not s.allows(B)
            and not cog.board_for(1).runner
        )
    finally:
        await cog.cog_unload()


async def test_forms_apply_and_approval(hosts, monkeypatch):
    one = hosts[0]
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(*hosts)
    board = cog.board_for(1)
    assert not await board.settings.save(OWNER, {"ACCESS": access(A, B)})
    assert not await board.configure(OWNER, "local", None, None)
    room = await Room.open(monkeypatch, board=board)
    probe.register_session(cog, room.session)
    try:
        await room.click(A)
        room.session.notices.send_notice = room.session.ui_manager.send_notice
        coord = room.session.ai_coordinator
        manager = coord.active_ai_service_manager
        p = await panel(cog.bot, one, A)
        v = await form(p, "Voice")
        assert len(components(v)) == 5
        saved = await submit(p, v, STYLE=["Shorter"])
        assert "/connect" in saved.answer and "voice:" not in saved.answer.lower()
        assert coord.active_ai_service_manager is manager
        await press(saved, "Apply now")
        await room.settle()
        assert room.inside == {A} and coord.voice_settings.STYLE == "Shorter"
        assert coord.active_ai_service_manager is not manager
        assert any("Speaking style" in card.content for card in room.cards)
        p = await panel(cog.bot, one, OWNER)
        manager = coord.active_ai_service_manager
        change = await submit(p, await form(p, "Pi"), TASK_APPROVAL=["owner"])
        assert "next round" in change.answer
        assert coord.voice_current and coord.active_ai_service_manager is not manager
        assert room.inside == {A}
    finally:
        await cog.cog_unload()
        await room.close()


async def test_last_control_records_only_once(hosts, monkeypatch):
    one = hosts[0]
    cog = await start(one)
    board = cog.board_for(1)
    room = await Room.open(monkeypatch, board=board)
    card = room.cards[0]
    try:
        card.author = SimpleNamespace(id=7)
        card.type = discord.MessageType.default
        card.guild = one
        one.get_channel_or_thread = lambda cid: room.text
        room.text.fetch_message = AsyncMock(return_value=card)
        await cog.cog_unload()
        monkeypatch.setattr(
            VoiceBot, "user", property(lambda bot: SimpleNamespace(id=7))
        )
        cog = await start(one)
        await cog.on_ready()
        await cog.cog_unload()
        assert card.content == "Ended" and card.view is None
        room.text.fetch_message.assert_awaited_once_with(card.id)
    finally:
        await room.close()


async def test_sdk_voices_and_access_selections(hosts, monkeypatch):
    one = hosts[0]
    monkeypatch.setattr(Config, "MEMBERS_INTENT", True)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", None)
    cog = await start(*hosts)
    try:
        s = cog.board_for(1).settings
        p = await panel(cog.bot, one, OWNER)
        keys = components(await form(p, "Voice"))
        assert keys["GEMINI_LIVE_VOICE"]["type"] == 4
        assert "LIVE_VOICE" not in keys and "LIVE_ENABLE_WEB_SEARCH" not in keys
        monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
        from openai.types.live.built_in_voice import BuiltInVoice
        from typing import get_args

        assert not await s.save(OWNER, {"LIVE_VOICE": "custom"})
        fields = components(await form(p, "Voice"))
        assert {o["value"] for o in fields["LIVE_VOICE"]["options"]} == {
            *get_args(BuiltInVoice),
            "custom",
        }
        one.get_role = lambda r: r if r in (1, 7) else None
        one.get_member = lambda uid: (
            SimpleNamespace(id=uid, roles=[SimpleNamespace(id=7)]) if uid == B else None
        )
        m = await form(p, "Access")
        for bad in (1, 9):
            assert (
                "Nothing saved" in (await submit(p, m, people=[A], roles=[bad])).answer
            )
            assert not s.allows(A)
        await submit(p, m, people=[A], roles=[7])
        assert s.allows(A) and s.allows(B)
        # Missing resolved data must not replace either selector with an empty set.
        m = await form(p, "Access")
        assert "remove" in components(m)
        await submit(p, m, roles=[])
        assert s.allows(A) and not s.allows(B)
        await submit(p, await form(p, "Access"), remove=[A])
        assert not s.allows(A)
        long = access(*range(101, 127))
        assert not await s.save(OWNER, {"ACCESS": long})
        p = await panel(cog.bot, one, OWNER)
        m = await form(p, "Access")
        assert "people" not in components(m) and "26 people" in str(m.to_components())
        await submit(p, m, roles=[7])
        assert s.current.ACCESS.allowed_user_ids == long.allowed_user_ids and s.allows(
            B
        )
        one.fetch_member.assert_not_called()
    finally:
        await cog.cog_unload()


async def test_modal_conflict_and_channel_validation(hosts):
    one, two = hosts
    cog = await start(*hosts)
    try:
        p = await panel(cog.bot, one, OWNER)
        s = cog.board_for(1).settings
        channel = MagicMock(spec=discord.TextChannel, id=8, guild=two)
        one.get_channel_or_thread = lambda id: channel
        m = await form(p, "Pi")
        assert (
            "Nothing saved"
            in (
                await submit(p, m, TASK_CARD_CHANNEL=[8], TASK_APPROVAL=["owner"])
            ).answer
        )
        assert s.current.TASK_APPROVAL == "off"
        channel.guild = one
        saved = await submit(p, m, TASK_CARD_CHANNEL=[8])
        assert "Approval" not in saved.answer and "next new task" in saved.answer
        first = await form(p, "Pi")
        second = await form(p, "Pi")
        assert components(first)["TASK_CARD_CHANNEL"]["default_values"]
        await submit(p, first, PI_MAX_JOBS_PER_GUILD=["2"])
        stale = await submit(
            p, second, TASK_CARD_CHANNEL=[], PI_MAX_JOBS_PER_GUILD=["4"]
        )
        assert "changed to 2" in stale.answer and s.current.TASK_CARD_CHANNEL == 8
        await submit(p, second, TASK_CARD_CHANNEL=[])
        assert s.current.PI_MAX_JOBS_PER_GUILD == 2 and not s.current.TASK_CARD_CHANNEL
        again = await form(p, "Auto-leave")
        invalid = await submit(p, again, LIVE_BUTTON_IDLE_SECONDS="  xxx  ")
        assert (
            components(await form(invalid, "Edit again"))["LIVE_BUTTON_IDLE_SECONDS"][
                "value"
            ]
            == "  xxx  "
        )
    finally:
        await cog.cog_unload()


async def test_open_to_list_ejects_immediately_and_notifies_without_names(
    hosts, monkeypatch
):
    one = hosts[0]
    cog = await start(one)
    b = cog.board_for(1)
    assert not await b.settings.save(OWNER, {"ACCESS": access(A)})
    room = await Room.open(monkeypatch, board=b)
    probe.register_session(cog, room.session)
    try:
        room.session.notices.send_notice = room.session.ui_manager.send_notice
        p = await panel(cog.bot, one, OWNER)
        prompt = await press(p, "Open to everyone")
        assert (
            await press(prompt, "Confirm", uid=A)
        ).answer == "Only the bot owner can change this."
        assert b.settings.current.ACCESS == access(A)
        await press(prompt, "Confirm")
        await room.click(A, card=room.cards[0])
        await room.click(B, card=room.cards[0])
        assert room.inside == {A, B} and not b.settings.allows(A, task=True)
        p = await panel(cog.bot, one, OWNER)
        await press(p, "Use the list again")
        await room.settle()
        assert room.inside == {A} and b.settings.allows(A, task=True)
        assert [c.content for c in room.cards if "updated Access" in c.content] == [
            f"<@{OWNER}> updated Access."
        ] * 2
    finally:
        await cog.cog_unload()
        await room.close()


@pytest.mark.parametrize(
    "event", ["access", "settings", "guild", "disconnect", "session", "model"]
)
async def test_apply_is_bound_to_what_was_saved(hosts, monkeypatch, event):
    one = hosts[0]
    cog = await start(one)
    board = cog.board_for(1)
    assert not await board.settings.save(OWNER, {"ACCESS": access(A)})
    room = await Room.open(monkeypatch, board=board)
    probe.register_session(cog, room.session)
    try:
        coord = room.session.ai_coordinator
        p = await panel(cog.bot, one, A)
        v = await form(p, "Voice")
        saved = await submit(p, v, STYLE=["Shorter"])
        assert not view(saved) and "applied now" in saved.answer
        await room.click(A)
        v = await form(p, "Voice")
        saved = await submit(p, v, STYLE=["More detailed"])
        if event == "access":
            await board.settings.save(OWNER, {"ACCESS": access()})
            await board.settings.save(OWNER, {"ACCESS": access(A)})
        if event == "settings":
            await board.settings.save(A, {"STYLE": "Natural"})
        if event == "guild":
            cog.bot.get_guild = lambda gid: guild(gid)
        if event == "disconnect":
            await cog.on_disconnect()
        if event == "session":
            probe.cog_sessions(cog).clear()
        if event == "model":
            await text_command(cog.bot, one, room.people[A], "set", "gemini-live")
        manager = coord.active_ai_service_manager
        assert (await press(saved, "Apply now")).answer
        assert (
            coord.active_ai_service_manager is manager
            and coord.voice_settings.STYLE == "Shorter"
        )
    finally:
        probe.register_session(cog, room.session)
        await cog.cog_unload()
        await room.close()


async def test_refresh_failure_keeps_saved_approval_and_stale_tools_closed(
    hosts, monkeypatch
):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    one = hosts[0]
    cog = await start(one)
    b = cog.board_for(1)
    assert not await b.configure(OWNER, "local", None, None)
    room = await Room.open(monkeypatch, board=b)
    probe.register_session(cog, room.session)
    try:
        coord = room.session.ai_coordinator
        coord.prepare_candidate_provider = AsyncMock(return_value=None)
        p = await panel(cog.bot, one, OWNER)
        receipt = await submit(p, await form(p, "Pi"), TASK_APPROVAL=["owner"])
        assert "Voice tools not updated" in receipt.answer
        assert not coord.voice_current and b.settings.current.TASK_APPROVAL == "owner"
    finally:
        await cog.cog_unload()
        await room.close()


async def test_startup_removes_only_old_verified_cost_notice(hosts, monkeypatch):
    one = hosts[0]
    cog = await start(one)
    b = cog.board_for(1)
    assert not await b.settings.save(OWNER, {"ACCESS": access(A)})
    room = await Room.open(monkeypatch, board=b)
    try:
        await room.click(A)
        await room.let(600)
        await room.click(A)
        await room.let(301)
        await room.settle()
        cost = room.tasks[0]
        card = room.cards[0]
        for message in (cost, card):
            message.guild = one
            message.type = discord.MessageType.default
            message.author = SimpleNamespace(id=7 if message is cost else 8)
        await cog.cog_unload()
        await room.session.ui_manager.stop()
        one.get_channel_or_thread = lambda cid: room.text
        room.text.fetch_message = AsyncMock(
            side_effect=lambda mid: card if mid == card.id else cost
        )
        monkeypatch.setattr(
            VoiceBot, "user", property(lambda bot: SimpleNamespace(id=7))
        )
        cog = await start(one)
        new = await Room.open(monkeypatch, board=cog.board_for(1))
        try:
            await cog.on_ready()
            await cog.cog_unload()
            cost.delete.assert_awaited_once()
            assert card.content != "Ended" and new.cards[0].content != "Ended"
            assert room.text.fetch_message.await_count == 2
        finally:
            await new.close()
    finally:
        await room.close()


async def test_form_restart_fuzz(hosts, monkeypatch):
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    monkeypatch.setattr(Config, "OPENAI_API_KEY", "fake")
    one = hosts[0]
    cog = await start(one)
    try:
        for seed in range(int(os.getenv("VCAI_FUZZ_SEEDS", "8"))):
            rng = random.Random(seed)
            b = cog.board_for(1)
            s = b.settings
            assert not await s.save(OWNER, {"ACCESS": access(A, B), "STYLE": "Natural"})
            room = await Room.open(monkeypatch, board=b)
            probe.register_session(cog, room.session)
            try:
                await room.click(A)
                await room.click(B)
                p = await panel(cog.bot, one, A)
                owner = await panel(cog.bot, one, OWNER)
                saved = await submit(p, await form(p, "Voice"), STYLE=["Shorter"])
                actions = [
                    press(saved, "Apply now"),
                    submit(p, await form(p, "Voice"), STYLE=["More detailed"]),
                    submit(
                        owner,
                        await form(owner, "Pi"),
                        TASK_APPROVAL=[rng.choice(["owner", "off"])],
                    ),
                    room.click(A, "Leave"),
                    text_command(
                        cog.bot,
                        one,
                        room.people[B],
                        "set",
                        rng.choice(["cloud", "local", "gemini-live", "openai-live"]),
                    ),
                ]
                if rng.randrange(2):
                    actions.append(
                        press(await press(owner, "Open to everyone"), "Confirm")
                    )
                else:
                    actions.append(
                        submit(owner, await form(owner, "Access"), people=[B])
                    )
                rng.shuffle(actions)
                work = []
                for action in actions:
                    work.append(asyncio.create_task(action))
                    for _ in range(rng.randrange(4)):
                        await asyncio.sleep(0)
                await asyncio.gather(*work)
                await room.session.wait_quiescent()
                await room.settle()
                assert room.inside == {B}
                if not s.current.ACCESS.is_restricted:
                    assert not b.runner and not s.allows(B, task=True)
                expected = s.current
                await cog.cog_unload()
            finally:
                await room.close()
            cog = await start(one)
            assert (await press(saved, "Apply now")).answer
            new = cog.board_for(1)
            assert new.settings.current == expected
            assert bool(new.runner) == (expected.DELEGATION_MODE == "local")
    finally:
        await cog.cog_unload()


async def test_apply_rechecks_during_staging(hosts, monkeypatch):
    from tests.support.sessions import hold_staging

    one = hosts[0]
    cog = await start(one)
    b = cog.board_for(1)
    assert not await b.settings.save(OWNER, {"ACCESS": access(A, B)})
    room = await Room.open(monkeypatch, board=b)
    probe.register_session(cog, room.session)
    try:
        await room.click(B)
        coord = room.session.ai_coordinator
        manager = coord.active_ai_service_manager
        p = await panel(cog.bot, one, A)
        saved = await submit(p, await form(p, "Voice"), STYLE=["Shorter"])
        entered, release = hold_staging(room.session)
        pending = asyncio.create_task(press(saved, "Apply now"))
        await asyncio.wait_for(entered.wait(), 2)
        assert not await b.settings.save(OWNER, {"ACCESS": access(B)})
        assert not await b.settings.save(OWNER, {"ACCESS": access(A, B)})
        release.set()
        assert "not updated" in (await pending).answer
        assert coord.active_ai_service_manager is manager and room.inside == {B}
    finally:
        await cog.cog_unload()
        await room.close()


async def test_late_or_failed_ack_does_not_gate_refresh(hosts, monkeypatch, caplog):
    from tests.support.settings_ui import click

    one = hosts[0]
    cog = await start(one)
    board = cog.board_for(1)
    room = await Room.open(monkeypatch, board=board)
    probe.register_session(cog, room.session)
    try:
        p = await panel(cog.bot, one, OWNER)
        modal = await form(p, "Voice")
        action = click(one, OWNER)
        action.response.defer.side_effect = RuntimeError("secret-form-text")
        with pytest.raises(RuntimeError) as error:
            await submit(p, modal, action=action, STYLE=["Shorter"])
        await modal.on_error(action, error.value)
        assert "secret-form-text" not in caplog.text + action.answer
        assert board.settings.current.STYLE == "Shorter"
        assert room.session.ai_coordinator.voice_settings.STYLE == "Shorter"
    finally:
        await cog.cog_unload()
        await room.close()


async def test_access_confirmation_conflict_and_form_permission(hosts, monkeypatch):
    one = hosts[0]
    monkeypatch.setattr(TaskBoard, "preflight", fake_launch)
    cog = await start(one)
    b = cog.board_for(1)
    s = b.settings
    try:
        assert not await s.save(OWNER, {"ACCESS": access(ALICE)})
        one.fetch_member = AsyncMock(
            side_effect=discord.NotFound(MagicMock(status=404), "gone")
        )
        p = await panel(cog.bot, one, OWNER)
        a = await form(p, "Access")
        assert "Left the server" in str(a.to_components())
        confirm = await press(p, "Open to everyone")
        stranger = await panel(cog.bot, one, ALICE)
        edit = await form(stranger, "Auto-leave")
        assert not await b.configure(OWNER, "local", None, None)
        await submit(p, a, remove=[ALICE])
        assert "changed" in (await press(confirm, "Confirm")).answer
        assert b.runner and s.current.ACCESS == access()
        assert (
            "access"
            in (await submit(stranger, edit, LIVE_WINDOW_IDLE_SECONDS="90s")).answer
        )
        assert s.current.LIVE_WINDOW_IDLE_SECONDS == 30
        assert "access" in (await press(stranger, "Voice")).answer
    finally:
        await cog.cog_unload()


async def test_unavailable_members_kept_and_not_authorized_by_rest(hosts, monkeypatch):
    one = hosts[0]
    monkeypatch.setattr(Config, "MEMBERS_INTENT", True)
    cog = await start(one)
    try:
        s = cog.board_for(1).settings
        assert not await s.save(
            OWNER, {"ACCESS": AccessPolicy(frozenset({7}), frozenset({A, B}))}
        )
        one.get_role = lambda r: None
        one.fetch_member = AsyncMock(side_effect=OSError)
        p = await panel(cog.bot, one, OWNER)
        m = await form(p, "Access")
        assert "Unknown" in str(m.to_components())
        await submit(p, m, people=[ALICE])
        assert s.current.ACCESS == AccessPolicy(
            frozenset({7}), frozenset({A, B, ALICE})
        )
        one.fetch_member = AsyncMock(
            side_effect=lambda uid: SimpleNamespace(
                id=uid, roles=[SimpleNamespace(id=7)]
            )
        )
        p = await panel(cog.bot, one, OWNER)
        await submit(p, await form(p, "Access"), people=[A, B])
        assert not s.allows(ALICE)
    finally:
        await cog.cog_unload()
