"""Crash images and real card/runner boundaries, always under tmp_path."""

import asyncio
import sqlite3
import os
import random
import shutil
import sys
from contextlib import closing
from unittest.mock import AsyncMock

import discord
import pytest
import pytest_asyncio

from src.bot.tasks import task_store
from src.bot.tasks.task_board import TaskBoard
from src.bot.tasks.task_store import TaskStore, MIGRATIONS
from src.storage import Database
from src.ai_services.harness.pi_workspace import PiWorkspace
from src.config.config import Config
from tests.support.inputs import ALICE, task_click
from tests.support.shared_room import Room
from tests.support.task_threads import threads
from tests.support.fake_runner import runner

pytestmark = pytest.mark.asyncio


class Host:
    def __init__(self, path, room):
        self.path = path
        self.room = room
        self.guild = room.session.guild
        self.user = room.people[ALICE]
        threads(room)
        room.text.fetch_message = AsyncMock(
            side_effect=lambda mid: next(m for m in room.tasks if m.id == mid)
        )
        self.boards = []

    async def boot(self):
        self.store = await TaskStore.open(self.path, self.path / "data")
        self.board = await self.connect()
        self.room.clock.advance(4)
        return self.board

    async def connect(self):
        board = TaskBoard(
            1,
            lambda _: self.guild,
            runner(self.path),
            owner_id=ALICE,
            ready=True,
            clock=self.room.clock,
            store=self.store,
        )
        self.boards.append(board)
        await board.restore()
        return board

    async def close(self):
        for board in self.boards:
            await board.aclose()
        self.boards.clear()
        await self.store.aclose()

    async def submit(self, text="Question\nPRIVATE REQUEST sk-credential"):
        ok, reply = self.board.submit(
            "id", text, fresh_speech=True, channel=self.room.text, by=self.user
        )
        assert ok, reply
        await self.board.wait_settled()
        self.room.clock.advance(4)

    def tell(self):
        return self.board.tell(
            1, "Mountains", by=self.user, source_id=self.user.id, channel=self.room.text
        )

    @property
    def meta(self):
        return self.path / "data/bot.db"

    @property
    def saved(self):
        (saved,) = self.store.saved.values()
        return saved

    async def press(self, message, label):
        click = task_click(self)
        click.message = message
        button = next(b for b in message.view.children if b.label == label)
        assert isinstance(button, discord.ui.DynamicItem)
        await self.board.dispatch_button(button.custom_id, click)
        return click


@pytest_asyncio.fixture
async def host(tmp_path, monkeypatch):
    room = await Room.open(monkeypatch)
    monkeypatch.setattr(Config, "ALLOWED_USER_IDS", {ALICE})
    h = Host(tmp_path, room)
    await h.boot()
    try:
        yield h
    finally:
        await h.close()
        await room.close()


async def test_restart_keep_stop_and_reopen(host):
    h = host
    await h.submit()
    assert h.board.sleeping() == (1,)
    file = h.meta
    assert file.stat().st_mode & 0o777 == 0o600
    result = h.room.tasks[-1]
    assert "Files and memory are kept until <t:" in result.content
    assert [b.label for b in result.view.children] == ["Continue", "Keep"]
    await h.press(result, "Keep")
    assert "Kept" in result.content and h.saved.kept
    await h.close()
    assert (
        b"PRIVATE REQUEST" not in file.read_bytes()
        and b"credential" not in file.read_bytes()
    )
    await h.boot()
    assert h.board.sleeping() == (1,)
    h.board.use(None)
    await h.press(result, "Stop keeping")
    assert not h.saved.kept
    assert "Files and memory are kept until" in result.content
    h.board.runner = runner(h.path)
    assert h.tell().accepted
    await h.board.wait_settled()
    assert (h.path / "trace").read_text().splitlines() == [
        "prompt",
        "EOF",
        "get_state",
        "prompt",
        "remembered",
        "EOF",
    ]
    assert h.board.sleeping() == (1,)


async def test_numbers_lock_and_two_guilds(host):
    h = host
    with pytest.raises(BlockingIOError):
        await TaskStore.open(h.path, h.path / "other")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys,sqlite3; db=sqlite3.connect(sys.argv[1],timeout=0); db.execute('BEGIN EXCLUSIVE')",
        str(h.meta),
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert await proc.wait() != 0

    async def create(gid):
        n = h.store.issue(gid)
        key = f"{gid:012x}"
        h.store.busy.add(key)
        saved = task_store.Saved(gid, key, n, 8, 100, pending="b" * 32)
        workspace = PiWorkspace(h.path, key)
        try:
            await h.store.create(workspace, saved)
        finally:
            workspace.release()
            h.store.busy.remove(key)

    await asyncio.gather(create(1), create(2))
    await h.close()
    await h.boot()
    assert h.store.issue(1) == h.store.issue(2) == 2


@pytest.mark.parametrize("bad", ["corrupt", "truncated", "new", "empty", "readonly"])
async def test_bad_archive_not_touched(host, bad, caplog):
    await host.submit()
    file = host.meta
    await host.close()
    if bad == "corrupt":
        file.write_bytes(b"MARKER" * 100)
    elif bad == "truncated":
        file.write_bytes(file.read_bytes()[:250])
    elif bad == "empty":
        file.write_bytes(b"")
    elif bad == "readonly":
        file.chmod(0o400)
    else:
        with closing(sqlite3.connect(file)) as db:
            db.execute("PRAGMA user_version=99")
    before = file.read_bytes()
    with pytest.raises((ValueError, sqlite3.DatabaseError, OSError)):
        await TaskStore.open(host.path, file.parent)
    assert file.read_bytes() == before and "MARKER" not in caplog.text


async def test_migration_and_lock(tmp_path):
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    old = await Database.open(data, MIGRATIONS[:1])
    await old.transaction(
        lambda db: db.execute("INSERT INTO counters VALUES (1,42)").rowcount
    )
    with pytest.raises(sqlite3.OperationalError):
        await Database.open(data, MIGRATIONS)
    await old.aclose()
    store = await TaskStore.open(tmp_path, data)
    assert store.issue(1) == 42
    await store.aclose()


@pytest.mark.parametrize("phase", ["posting", "waiting", "running", "settled"])
async def test_write_failure(host, monkeypatch, phase):
    write = task_store.persist

    def fail(db, data):
        write(db, data)
        if data.phase == phase:
            raise sqlite3.OperationalError("disk full MARKER")

    monkeypatch.setattr(task_store, "persist", fail)
    await host.submit()
    trace = host.path / "trace"
    assert (trace.exists() and "prompt" in trace.read_text()) == (phase == "settled")
    assert not host.board.sleeping()


async def test_restart_each_write_boundary(host, monkeypatch):
    h = host
    images = []
    write = TaskStore.save

    async def snapshot(self, data):
        await write(self, data)
        image = h.path / f"image-{len(images)}"
        shutil.copytree(h.path / "jobs", image / "jobs")
        (image / "data").mkdir(mode=0o700)

        def backup(db):
            with closing(sqlite3.connect(image / "data/bot.db")) as target:
                db.backup(target)

        await self.database.run(backup)
        (image / "data/bot.db").chmod(0o600)
        images.append((image, data.phase, data.round, data.attempt))

    with monkeypatch.context() as patch:
        patch.setattr(TaskStore, "save", snapshot)
        await h.submit()
        await h.press(h.room.tasks[-1], "Keep")
        assert h.tell().accepted
        await h.board.wait_settled()
    assert [p for _, p, _, _ in images].count("running") == 2
    count = len(h.room.tasks)
    for path, phase, _, pending in images:
        restart = Host(path, h.room)
        try:
            await restart.boot()
            assert not (path / "trace").exists() and len(h.room.tasks) == count
            if phase == "running":
                assert not restart.board.sleeping()
                assert (
                    "Interrupted: the bot restarted. It may have run partly."
                    in h.room.tasks[0].content
                )
            elif phase in {"waiting", "posting"} and pending:
                assert restart.board.sleeping() == (1,)
                assert restart.saved.kept
            elif phase == "settled":
                assert restart.board.sleeping() == (1,)
        finally:
            await restart.close()


async def test_missing_folder_and_bad_session_never_create_replacement(host):
    await host.submit()
    root = host.path / "jobs" / host.saved.job_id
    await host.close()
    root.rename(host.path / "moved")
    await host.boot()
    assert not host.board.sleeping() and not host.saved.continuable
    assert not root.exists()


@pytest.mark.parametrize(
    "invalid", ["data_link", "jobs_link", "inside", "insecure", "db_link"]
)
async def test_storage_paths_are_private_and_outside_jobs(host, monkeypatch, invalid):
    await host.close()
    jobs = host.path / "jobs"
    data = host.meta.parent
    if invalid == "inside":
        monkeypatch.setattr(Config, "DATA_DIR", jobs / "nested")
    if invalid == "insecure":
        data.chmod(0o755)
    if "link" in invalid:
        path = {"data_link": data, "jobs_link": jobs, "db_link": host.meta}[invalid]
        path.rename(host.path / "other")
        path.symlink_to(host.path / "other")
    from src.exceptions import ConfigurationError

    with pytest.raises((ConfigurationError, ValueError, OSError)):
        await TaskStore.open(*Config.storage_paths())


async def test_keep_requires_live_access_and_a_committed_write(host, monkeypatch):
    await host.submit()
    result = host.room.tasks[-1]
    with monkeypatch.context() as patch:
        patch.setattr(Config, "ALLOWED_USER_IDS", {900})
        assert "Not allowed" in (await host.press(result, "Keep")).answer

    def full(db, data):
        raise sqlite3.OperationalError("MARKER")

    monkeypatch.setattr(task_store, "persist", full)
    click = await host.press(result, "Keep")
    assert "Could not confirm" in click.answer and not host.saved.kept
    assert result.view.keep.label == "Keep"


async def test_cog_restores_in_cloud_without_executable_and_no_replay(
    host, monkeypatch
):
    await host.submit()
    result = host.room.tasks[-1]
    key = result.view.keep.custom_id
    await host.close()
    from tests.support.commands import command_bot
    from main import VoiceBot

    monkeypatch.setattr(Config, "PI_COMMAND", "does-not-exist")
    monkeypatch.setattr(Config, "DELEGATION_MODE", "cloud")
    monkeypatch.setattr(VoiceBot, "guilds", [host.guild])
    bot = await command_bot()
    bot.get_guild = lambda gid: host.guild
    cog = bot.get_cog("VoiceCog")
    await cog.on_ready()
    board = cog.board_for(host.guild.id)
    assert board.sleeping() == (1,) and not board.runner
    click = task_click(host)
    click.message = result
    await cog.task_button(key, click)
    assert "Kept" in click.answer
    stale = task_click(host)
    stale.message = result
    await cog.task_button(key, stale)
    assert "expired" in stale.answer
    await cog.on_ready()
    assert board is cog.board_for(host.guild.id)
    assert (host.path / "trace").read_text().count("prompt") == 1
    await bot.remove_cog("VoiceCog")
    await host.boot()
    assert host.saved.kept


async def test_keep_survives_failed_followup(host):
    await host.submit()
    await host.press(host.room.tasks[-1], "Keep")
    host.board.runner = runner(host.path, "wrong_file")
    assert host.tell().accepted
    await host.board.wait_settled()
    result = host.room.tasks[-1]
    assert not host.board.sleeping() and host.saved.kept
    assert [b.label for b in result.view.children] == ["Stop keeping"]
    await host.press(result, "Stop keeping")
    assert not host.saved.kept and not result.view
    assert "kept on the host for 7 days" in result.content


async def test_restart_fuzz(host):
    h = host
    await h.submit()
    for seed in range(int(os.getenv("VCAI_FUZZ_SEEDS", "8"))):
        rng = random.Random(seed)
        await h.close()
        await h.boot()
        result = h.room.tasks[-1]
        if rng.randrange(3) == 0 and seed < 20:
            assert h.tell().accepted
            assert not h.tell().accepted
            await h.board.wait_settled()
        else:
            kept = h.saved.kept
            await h.press(result, "Stop keeping" if kept else "Keep")
            assert h.saved.kept != kept
        assert h.board.sleeping() == (1,)
