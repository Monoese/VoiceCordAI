"""The real READY -> settings -> command pipeline; only Discord is a fake."""

import asyncio
import random
import os
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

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
