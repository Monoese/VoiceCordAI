"""Crash images and real card/runner boundaries, always under tmp_path."""

import asyncio
import fcntl
import threading
import time
import sqlite3
import os
import random
import shutil
import sys
from contextlib import closing
from unittest.mock import AsyncMock, patch

import discord
import pytest
import pytest_asyncio

from src.bot.tasks import task_store, task_retention
from src.bot.tasks.task_materials import Materials
from src.bot.tasks.task_retention import Expiry
from tests.support.sessions import wait_until
from tests.support.settings import OfflineGuild
from src.bot.tasks.task_board import TaskBoard
from src.bot.tasks.task_store import TaskStore, MIGRATIONS
from src.storage import Database
from src.ai_services.harness.pi_workspace import PiWorkspace
from src.ai_services.harness.pi_projects import CHECK_HOST, Project, ProjectError
from tests.support.settings import Scenario
from src.config.config import Config
from tests.support.inputs import ALICE, task_click
from tests.support.shared_room import Room
from tests.support.task_threads import threads
from tests.support.fake_runner import runner
from tests.support.projects import git, repository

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
            OfflineGuild(1, lambda _: self.guild, 999),
            runner(self.path),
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
    monkeypatch.setattr(Scenario, "ALLOWED_USER_IDS", {ALICE})
    h = Host(tmp_path, room)
    await h.boot()
    try:
        yield h
    finally:
        await h.close()
        await room.close()


async def test_restart_expires_all_question_actions_without_replay(host):
    host.board.runner = runner(host.path, "board_pause")
    assert host.board.submit(
        "q",
        "Count the files\n*literally*",
        fresh_speech=True,
        channel=host.room.text,
        by=host.user,
    )[0]
    await wait_until(lambda: host.board.targets()[1].question)
    message = host.room.tasks[-1]
    keys = [item.custom_id for item in message.view.children]
    assert len(keys) == 4
    await host.close()
    await host.boot()
    for key in keys:
        click = task_click(host)
        click.message = message
        await host.board.dispatch_button(key, click)
        assert "expired" in click.answer
    assert not host.board.jobs() and not host.board.sleeping()


@pytest_asyncio.fixture
async def project_host(host, monkeypatch):
    await host.close()
    repo = repository(host.path / "中文 repo")
    host.path = host.path / "pi"
    host.path.mkdir(mode=0o700)
    monkeypatch.setattr(Config, "PI_PROJECTS", f"app={repo},other={repo}")
    await host.boot()
    host.board.runner = runner(host.path, "project")
    return host, repo


async def test_project_round_restart_and_reuse(project_host):
    host, repo = project_host
    base = git(repo, "rev-parse", "HEAD")
    (repo / "file").write_text("staged")
    git(repo, "add", "file")
    (repo / "file").write_text("private")
    (repo / "untracked").write_text("owner")
    original = git(repo, "status", "--porcelain")
    index = (repo / ".git/index").read_bytes()
    await host.submit("#app Review")
    saved = host.saved
    assert saved.project and saved.success and saved.continuable
    assert saved.project.base == base
    tree = host.path / saved.project.relative
    assert (tree / "file").read_text() == "initial"
    assert not (tree / "untracked").exists()
    assert git(tree, "branch", "--show-current") == f"pi/1-{saved.job_id}"
    result = host.room.tasks[-1]
    assert [b.label for b in result.view.children] == ["Continue"]
    assert "Kept on the host" in result.content and "7 days" not in result.content
    assert saved.project.branch in result.content and "1 uncommitted" in result.content
    assert saved.project.label in host.room.tasks[0].content
    assert not any(str(host.path) in m.content for m in host.room.tasks)
    assert saved.size >= sum(p.stat().st_size for p in tree.iterdir())
    git(tree, "add", "added")
    git(tree, "commit", "-qm", "task change")
    await host.close()
    await host.boot()
    assert host.board.sleeping() == (1,)
    host.board.runner = runner(host.path, "project")
    assert host.board.tell(
        1, "#other still here", by=host.user, source_id=992, channel=host.room.text
    ).accepted
    await host.board.wait_settled()
    assert (
        host.saved.success
        and host.saved.round == 1
        and host.saved.project == saved.project
    )
    await expiry(host).scan()
    assert host.saved.project and tree.exists() and host.board.sleeping()
    assert "1 new commits" in host.room.tasks[-1].content
    assert (repo / ".git/index").read_bytes() == index
    assert git(repo, "status", "--porcelain") == original
    assert git(repo, "branch", "--show-current") == "main"
    assert git(repo, "rev-parse", "HEAD") == base
    assert (repo / "file").read_text() == "private"


async def retry_project(host, saved):
    assert host.saved == saved and host.board.sleeping() == (1,)
    (memory,) = (host.path / "jobs" / saved.job_id / "session").iterdir()
    history = memory.read_bytes()
    assert b"Review" in history
    host.room.clock.advance(4)
    result = next(m for m in host.room.tasks if m.id == saved.result)
    click = await host.press(result, "Continue")
    modal = click.response.send_modal.await_args.args[0]
    with patch.object(type(modal.text), "value", "#other still here"):
        await modal.on_submit(task_click(host, 991))
    await host.board.wait_settled()
    assert (
        host.saved.success
        and host.saved.round == 1
        and host.saved.project == saved.project
    )
    assert (
        memory.read_bytes().startswith(history)
        and b"#other still here" in memory.read_bytes()
    )
    assert (host.path / "trace").read_text().count("prompt") == 2


@pytest.mark.parametrize(
    "case",
    [
        "moved",
        "link",
        "branch",
        "detached",
        "missing_ref",
        "locked",
        "replacement",
        "registration",
        "cwd",
        "missing_session",
        "session_id",
    ],
)
async def test_project_resume_requires_original_identity(
    project_host, case, monkeypatch
):
    host, repo = project_host
    await host.submit("#app Review")
    saved = host.saved
    assert saved.success
    tree = host.path / saved.project.relative
    if case in ("moved", "link"):
        moved = tree.rename(host.path / "moved")
        if case == "link":
            tree.symlink_to(moved)
    if case == "branch":
        git(tree, "switch", "-c", "switched")
    if case == "detached":
        git(tree, "switch", "--detach")
    if case == "missing_ref":
        git(tree, "update-ref", "-d", "refs/heads/" + saved.project.branch)
    if case == "locked":
        git(repo, "worktree", "lock", str(tree))
    if case == "replacement":
        repo.rename(repo.with_name("moved"))
        repository(repo)
    if case == "registration":
        other = repository(repo.with_name("another"))
        await host.close()
        monkeypatch.setattr(Config, "PI_PROJECTS", f"app={other}")
        await host.boot()
        host.board.runner = runner(host.path, "project")
        assert saved == host.saved
    if case in ("cwd", "session_id", "missing_session"):
        (session,) = (host.path / "jobs" / saved.job_id / "session").iterdir()
        if case == "missing_session":
            session.unlink()
        elif case == "session_id":
            session.write_text(session.read_text().replace(saved.job_id, "other", 1))
        else:
            session.write_text(session.read_text().replace(str(tree), str(repo)))
    assert host.tell().accepted
    await host.board.wait_settled()
    assert (host.path / "trace").read_text().count("prompt") == 1
    if case in ("cwd", "session_id", "missing_session"):
        assert not host.board.sleeping() and not host.saved.continuable
    else:
        assert host.board.sleeping() == (1,) and host.saved == saved
        assert CHECK_HOST in host.room.tasks[0].content
    if case == "moved":
        assert not tree.exists()
    await expiry(host).scan()
    assert host.saved.project == saved.project
    if case == "branch":
        git(tree, "switch", saved.project.branch)
        await retry_project(host, saved)
    if case == "registration":
        await host.close()
        monkeypatch.setattr(Config, "PI_PROJECTS", f"app={repo}")
        await host.boot()
        host.board.runner = runner(host.path, "project")
        await retry_project(host, saved)


@pytest.mark.parametrize("stage", ["prepare", "before_prompt"])
async def test_branch_changes_during_launch(project_host, monkeypatch, stage):
    from tests.support.task_threads import message

    host, _ = project_host
    await host.submit("#app Review")
    saved = host.saved
    tree = host.path / saved.project.relative
    save = host.store.save
    prepare = PiWorkspace.prepare

    async def switch_before_prompt(job):
        await save(job)
        if job.phase == "running":
            await asyncio.to_thread(git, tree, "switch", "-c", "changed")

    def switch_before_prepare(workspace):
        git(tree, "switch", "-c", "changed")
        return prepare(workspace)

    with monkeypatch.context() as change:
        if stage == "prepare":
            change.setattr(PiWorkspace, "prepare", switch_before_prepare)
        else:
            change.setattr(host.store, "save", switch_before_prompt)
        thread = host.guild.get_thread(saved.thread)
        msg = message(host.room, thread, "<@99> Mountains", 753, uid=ALICE)
        file = AsyncMock(spec=discord.Attachment, filename="notes", id=7, size=1)
        file.read.return_value = b"x"
        msg.attachments = [file]
        assert host.board.mentioned(msg, "Mountains").accepted
        await host.board.wait_settled()
        file.read.assert_awaited_once()
    assert git(tree, "branch", "--show-current") == "changed"
    trace = (host.path / "trace").read_text()
    assert trace.count("prompt") == 1 and trace.count("get_state") == int(
        stage == "before_prompt"
    )
    assert not list((host.path / "jobs" / saved.job_id / "inputs").iterdir())
    assert CHECK_HOST in host.room.tasks[0].content
    git(tree, "switch", saved.project.branch)
    await retry_project(host, saved)


async def test_project_timeout_restores_continue_on_repaired_card(
    project_host, monkeypatch
):
    import subprocess

    host, _ = project_host
    await host.submit("#app Review")
    await host.close()
    with closing(sqlite3.connect(host.meta)) as db:
        db.execute("UPDATE tasks SET repair=1")
        db.commit()
    await host.boot()
    host.board.runner = runner(host.path, "project")
    saved = host.saved
    assert saved.result == saved.card
    communicate = subprocess.Popen.communicate

    def timeout_once(child, *args, **kwargs):
        if child.args[0] == "git":
            monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
            raise subprocess.TimeoutExpired(child.args, 15)
        return communicate(child, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", timeout_once)
    assert host.tell().accepted
    await host.board.wait_settled()
    assert (host.path / "trace").read_text().count("prompt") == 1
    assert CHECK_HOST in host.room.tasks[0].content
    await retry_project(host, saved)


async def test_unknown_project_summary_preserves_continue(project_host, monkeypatch):
    host, _ = project_host

    def unavailable(*args):
        raise ProjectError()

    with monkeypatch.context() as change:
        change.setattr(Project, "summary", unavailable)
        await host.submit("#app Review")
    assert "Worktree status unknown" in host.room.tasks[-1].content
    await retry_project(host, host.saved)


async def test_parallel_project_number_one_on_two_servers(project_host, monkeypatch):
    host, repo = project_host
    second = await Room.open(monkeypatch)
    guild = second.session.guild
    guild.id = 2
    threads(second)
    board = TaskBoard(
        OfflineGuild(2, lambda _: guild, 999),
        runner(host.path, "project"),
        ready=True,
        clock=second.clock,
        store=host.store,
    )
    try:
        await board.restore()
        for room, target, name in (
            (host.room, host.board, "app"),
            (second, board, "other"),
        ):
            assert target.submit(
                "same",
                f"#{name} Review",
                by=room.people[ALICE],
                channel=room.text,
                fresh_speech=True,
            )[0]
        await asyncio.gather(board.wait_settled(), host.board.wait_settled())
        tasks = list(host.store.saved.values())
        assert {s.guild_id for s in tasks} == {1, 2} and all(
            s.success and s.number == 1 for s in tasks
        )
        assert len({s.project.branch for s in tasks}) == 2
        assert git(repo, "branch", "--show-current") == "main"
    finally:
        await board.aclose()
        await second.close()


async def test_unconfirmed_add_preserves_partial_directory(project_host, monkeypatch):
    import subprocess
    from src.ai_services.harness.pi_projects import ProjectError

    host, _ = project_host
    original = subprocess.Popen

    def interrupt(args, *a, **kw):
        if "worktree" in args and "add" in args:
            assert host.saved.project.tree == "?"
            path = host.path / host.saved.project.relative
            path.mkdir()
            (path / "owner").write_text("keep")
            raise ProjectError()
        return original(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", interrupt)
    await host.submit("#app Review")
    await expiry(host).scan()
    assert host.saved.terminal == "Interrupted"
    card = host.room.tasks[0].content
    assert "needs a look on the host" in card and host.saved.job_id in card
    assert (host.path / host.saved.project.relative / "owner").read_text() == "keep"
    assert not (host.path / "trace").exists()


async def test_approval_freezes_project_commit_and_rejection_creates_nothing(
    project_host, monkeypatch
):
    host, repo = project_host
    monkeypatch.setattr(Scenario, "TASK_APPROVAL", "owner")
    base = git(repo, "rev-parse", "HEAD")

    def submit(name, mid):
        return host.board.submit(
            mid,
            f"#{name} Review",
            by=host.user,
            channel=host.room.text,
            fresh_speech=True,
        )

    assert submit("app", 1)[0]
    assert not submit("app", 2)[0]
    await wait_until(lambda: host.store.saved and host.saved.phase == "waiting")
    card = host.room.tasks[0]
    assert "#app" in card.content and base[:12] in card.content
    assert not (host.path / "worktrees").exists()
    (repo / "file").write_text("new")
    git(repo, "commit", "-qam", "new commit")
    click = task_click(host)
    click.user = type("Owner", (), {"id": 999})()
    click.message = card
    await host.board.dispatch_button(card.view.run.custom_id, click)
    await host.board.wait_settled()
    assert host.saved.success and host.saved.project.base == base
    assert (host.path / host.saved.project.relative / "file").read_text() == "initial"
    assert submit("other", 3)[0]
    await wait_until(
        lambda: (
            len(host.store.saved) == 2
            and all(s.phase != "posting" for s in host.store.saved.values())
        )
    )
    card = next(m for m in host.room.tasks if "Needs approval" in m.content)
    click = task_click(host)
    click.user = type("Owner", (), {"id": 999})()
    click.message = card
    await host.board.dispatch_button(card.view.reject.custom_id, click)
    await host.board.wait_settled()
    await expiry(host).scan()
    assert len(host.store.saved) == 2 and not (host.path / "worktrees/other").exists()


async def test_project_crash_after_add_never_replays_or_cleans(
    project_host, monkeypatch
):
    host, repo = project_host
    original = task_store.persist

    def crash(db, job):
        if job.project and len(job.project.tree) == 64:
            raise OSError
        original(db, job)

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "persist", crash)
        await host.submit("#app Review")
    assert host.saved.phase == "waiting" and host.saved.project.tree == "?"
    tree = host.path / host.saved.project.relative
    (tree / "owner").write_text("only copy")
    await host.close()
    await host.boot()
    assert not host.board.sleeping() and host.saved.terminal == "Interrupted"
    assert "needs a look on the host" in host.room.tasks[0].content
    await expiry(host).scan()
    assert host.saved.project.branch in git(repo, "branch", "--list")
    assert (tree / "owner").read_text() == "only copy"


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


@pytest.mark.parametrize("bad", ["corrupt", "truncated", "new", "readonly"])
async def test_bad_archive_not_touched(host, bad, caplog):
    await host.submit()
    file = host.meta
    await host.close()
    if bad == "corrupt":
        file.write_bytes(b"MARKER" * 100)
    elif bad == "truncated":
        file.write_bytes(file.read_bytes()[:250])
    elif bad == "readonly":
        file.chmod(0o400)
    else:
        with closing(sqlite3.connect(file)) as db:
            db.execute("PRAGMA user_version=99")
    before = file.read_bytes()
    with pytest.raises((ValueError, sqlite3.DatabaseError, OSError)):
        await TaskStore.open(host.path, file.parent)
    assert file.read_bytes() == before and "MARKER" not in caplog.text


async def test_empty_database_before_first_migration(tmp_path):
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    (data / "bot.db").touch(mode=0o600)
    db = await Database.open(data, MIGRATIONS)
    await db.aclose()
    assert (data / "bot.db").stat().st_size > 0


async def test_unlink_only_local_names(host):
    import socket

    await host.submit()
    root = host.path / "jobs" / host.saved.job_id
    work = root / "work"
    original = host.path / "external"
    original.write_text("safe")
    (work / "copy").hardlink_to(original)
    (session,) = (root / "session").iterdir()
    other = host.path / "session-copy"
    other.hardlink_to(session)
    expected = session.read_bytes()
    os.mkfifo(work / "pipe")
    with socket.socket(socket.AF_UNIX) as sock:
        fd = os.open(".", os.O_RDONLY)
        try:
            os.chdir(work)
            sock.bind("socket")
        finally:
            os.fchdir(fd)
            os.close(fd)
        await expiry(host).scan()
    assert not root.exists() and original.read_text() == "safe"
    assert other.read_bytes() == expected


@pytest.mark.parametrize("terminal", ["Rejected", "Not started"])
async def test_unstarted_notice(host, terminal):
    from dataclasses import replace

    await host.submit()
    assert "kept" not in replace(host.saved, terminal=terminal).notice


async def test_project_migration_keeps_existing_sleeper(host):
    from src.bot.settings import load

    await host.submit()
    old = host.saved
    await host.close()
    with closing(sqlite3.connect(host.meta)) as db:
        db.row_factory = sqlite3.Row
        db.execute("ALTER TABLE tasks DROP COLUMN project")
        load(db, (1,))
        assert db.execute("PRAGMA user_version").fetchone()[0] == 4
        db.commit()
    await host.boot()
    assert (
        await host.store.database.run(
            lambda db: db.execute("PRAGMA user_version").fetchone()[0]
        )
        == 5
    )
    assert (
        host.saved == old and not host.saved.project and host.board.sleeping() == (1,)
    )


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
        await TaskStore.open(Config.resolve_pi_workdir(), Config.data_path())


async def test_keep_requires_live_access_and_a_committed_write(host, monkeypatch):
    await host.submit()
    result = host.room.tasks[-1]
    with monkeypatch.context() as patch:
        patch.setattr(Scenario, "ALLOWED_USER_IDS", {900})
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
    monkeypatch.setattr(Scenario, "DELEGATION_MODE", "cloud")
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


def expiry(host, advance=task_store.WEEK + 60):
    start = time.time()
    clock = Expiry(
        host.store, host.board.expire, wall=lambda: start, steady=lambda: 0.0
    )
    clock.wall = lambda: start + advance
    clock.steady = lambda: float(advance)
    return clock


@pytest.mark.parametrize("case", ["ok", "download_failed", "crash"])
async def test_expiry_with_materials(host, monkeypatch, case):
    attachment = AsyncMock(size=1)
    attachment.read.return_value = b"" if case == "download_failed" else b"x"
    materials = Materials(host.room.text.id, b"data", (), (("file", attachment),))
    assert host.board.submit(
        "id",
        "Review",
        fresh_speech=True,
        channel=host.room.text,
        by=host.user,
        materials=materials,
    )[0]
    await host.board.wait_settled()
    root = host.path / "jobs" / host.saved.job_id
    inputs = root / "inputs"
    assert inputs.is_dir() and bool(list(inputs.iterdir())) == (
        case != "download_failed"
    )
    assert host.saved.success == (case != "download_failed")
    if case == "crash":

        def crash(*args):
            shutil.rmtree(inputs)
            then = time.time() + task_store.WEEK
            os.utime(root, (then, then))
            raise OSError

        with monkeypatch.context() as patch:
            patch.setattr(task_retention, "purge", crash)
            await expiry(host).scan()
        assert host.saved.deleting and not inputs.exists()
        await host.close()
        await host.boot()
    await expiry(host).scan()
    assert not root.exists() and not host.store.saved


async def test_expiry_keeps_roots_outside_targets_and_counter(host):
    await host.submit()
    jobs = host.path / "jobs"
    root = jobs / host.saved.job_id
    other = jobs / "aaaaaaaaaaaa"
    other.mkdir()
    (other / "outside").write_text("safe")
    (root / "work" / "escape").symlink_to(other)
    (root / "work" / "cycle").symlink_to(jobs)
    (root / "work" / "file").symlink_to(other / "outside")
    result = host.room.tasks[-1]
    stale = result.view.resume.custom_id
    await expiry(host, task_store.WEEK - 2).scan()
    assert root.exists() and host.board.sleeping() == (1,)
    await expiry(host).scan()
    assert not root.exists() and not host.store.saved and not host.board.sleeping()
    assert (other / "outside").read_text() == "safe"
    assert not host.tell().accepted
    click = task_click(host)
    click.message = result
    await host.board.dispatch_button(stale, click)
    assert "expired" in click.answer
    await host.close()
    await host.boot()
    assert host.store.issue(1) == 2


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "link",
        "renamed_jobs",
        "locked",
        "root_mtime",
        "session_mtime",
        "future",
        "unexpected",
        "session_pipe",
        "session_link",
        "record_changed",
        "wrong_owner",
    ],
)
async def test_ambiguous_expiry_is_not_a_deletion(host, case, monkeypatch):
    await host.submit()
    key = host.saved.job_id
    root = host.path / "jobs" / key
    (file,) = (root / "session").iterdir()
    outside = host.path / "outside"
    outside.mkdir()
    fd = None
    if case == "missing":
        root.rename(outside / "lost")
    elif case == "link":
        root.rename(outside / "moved")
        root.symlink_to(outside / "moved")
    elif case == "renamed_jobs":
        root.parent.rename(outside / "moved")
        root.parent.symlink_to(outside / "moved")
    elif case == "locked":
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        fcntl.flock(fd, fcntl.LOCK_EX)
    elif case in {"root_mtime", "session_mtime", "future"}:
        when = time.time() + (2 * task_store.WEEK if case == "future" else 180)
        os.utime(root if case == "root_mtime" else file, (when, when))
    elif case == "unexpected":
        (root / "other").write_text("owner")
    elif case == "session_pipe":
        file.unlink()
        os.mkfifo(file)
    elif case == "session_link":
        file.rename(outside / "mine")
        file.symlink_to(outside / "mine")
    elif case == "record_changed":
        await host.store.database.transaction(
            lambda db: db.execute("UPDATE tasks SET kept=1").rowcount
        )
    elif case == "wrong_owner":
        original = os.getuid()
        monkeypatch.setattr(os, "getuid", lambda: original + 1)
    try:
        await expiry(host).scan()
        assert not host.saved.deleting
        assert (outside / "lost" if case == "missing" else root).exists()
        assert list(host.path.rglob("*.jsonl")) or case == "session_link"
    finally:
        if fd is not None:
            os.close(fd)


@pytest.mark.parametrize("first", ["keep", "continue", "expire"])
async def test_expiry_and_reservation_cannot_both_win(host, first, monkeypatch):
    await host.submit()
    result = host.room.tasks[-1]
    root = host.path / "jobs" / host.saved.job_id
    if first == "continue":
        assert host.tell().accepted
        await expiry(host).scan()
        await host.board.wait_settled()
        assert root.exists() and host.saved.round == 1
        return
    entered, release = threading.Event(), threading.Event()
    target = "purge" if first == "expire" else "persist"
    module = task_retention if first == "expire" else task_store
    original = getattr(module, target)

    def pause(*args):
        entered.set()
        assert release.wait(4)
        return original(*args)

    monkeypatch.setattr(module, target, pause)
    work = asyncio.create_task(
        expiry(host).scan() if first == "expire" else host.press(result, "Keep")
    )
    try:
        await wait_until(entered.is_set)
        if first == "expire":
            assert host.saved.deleting
            assert not host.tell().accepted
            assert "expired" in (await host.press(result, "Keep")).answer
        else:
            await expiry(host).scan()
            assert root.exists()
    finally:
        release.set()
    await work
    if first == "keep":
        await expiry(host).scan()
        assert root.exists() and host.saved.kept
    else:
        assert not root.exists()


@pytest.mark.parametrize("when", ["mark", "mid", "rmdir", "swap"])
async def test_crash_mid_delete_never_resurrects_or_deletes_replacement(
    host, monkeypatch, when
):
    await host.submit()
    root = host.path / "jobs" / host.saved.job_id
    purge = task_retention.purge

    def crash(*args):
        if when == "mid":
            (root / "work" / "poem").unlink()
        elif when == "rmdir":
            purge(*args)
        elif when == "swap":
            root.rename(host.path / "moved")
            root.mkdir(mode=0o700)
            (root / "foreign").write_text("safe")
        raise OSError("MARKER")

    with monkeypatch.context() as patch:
        patch.setattr(task_retention, "purge", crash)
        await expiry(host).scan()
    assert host.saved.deleting
    await host.close()
    await host.boot()
    assert not host.board.sleeping()
    await expiry(host).scan()
    if when == "swap":
        assert (root / "foreign").read_text() == "safe"
    else:
        assert not root.exists() and not host.store.saved


async def test_fast_wall_clock_cannot_expire_recent_work(host):
    await host.submit()
    clock = expiry(host, 365 * 86400)
    clock.steady = lambda: 3600.0
    await clock.scan()
    assert host.board.sleeping() and not host.saved.deleting
    await host.close()
    await host.boot()
    future = time.time() + 365 * 86400
    restarted = Expiry(
        host.store, host.board.expire, wall=lambda: future, steady=lambda: 0.0
    )
    await restarted.scan()
    assert host.board.sleeping() and not host.saved.deleting


async def test_mount_boundary_refuses_the_entire_tree(host, monkeypatch):
    await host.submit()
    root = host.path / "jobs" / host.saved.job_id
    mount = root / "work" / "external"
    mount.mkdir()
    (mount / "other").write_bytes(b"unrelated")
    identity = mount.stat()

    def mount_id(fd):
        return 7 if os.path.samestat(identity, os.fstat(fd)) else 3

    monkeypatch.setattr(task_retention, "mount_id", mount_id)
    await expiry(host).scan()
    assert not host.saved.deleting
    assert (mount / "other").read_bytes() == b"unrelated"
    assert (root / "work" / "poem").is_file()


async def test_failed_deleting_commit_cannot_remove_files(host, monkeypatch):
    await host.submit()
    root = host.path / "jobs" / host.saved.job_id
    persist = task_store.persist

    def full(db, job):
        persist(db, job)
        if job.deleting:
            raise sqlite3.OperationalError("MARKER")

    monkeypatch.setattr(task_store, "persist", full)
    await expiry(host).scan()
    assert root.exists() and not host.saved.deleting and host.board.sleeping()
    await host.close()
    await host.boot()
    assert host.board.sleeping() and not host.saved.deleting


async def test_unload_waits_for_actual_directory_removal_even_if_cancelled(
    host, monkeypatch
):
    await host.submit()
    key = host.saved.job_id
    root = host.path / "jobs" / key
    await host.close()
    # An expired task and a recent, persisted clock sample at startup.
    past = int(time.time() - task_store.WEEK - 90)
    with closing(sqlite3.connect(host.meta)) as db:
        db.execute("UPDATE tasks SET used=?", (past,))
        db.execute("UPDATE counters SET checked=?", (int(time.time()),))
        db.commit()
    for path in (root, *root.joinpath("session").iterdir()):
        os.utime(path, (past, past))
    entered, release = threading.Event(), threading.Event()
    purge = task_retention.purge

    def pause(*args):
        entered.set()
        assert release.wait(4)
        purge(*args)

    monkeypatch.setattr(task_retention, "purge", pause)
    from tests.support.commands import command_bot

    bot = await command_bot()
    try:
        await wait_until(entered.is_set)
        unload = asyncio.create_task(bot.get_cog("VoiceCog").cog_unload())
        await asyncio.sleep(0)
        unload.cancel()
        await asyncio.sleep(0)
        assert not unload.done() and root.exists()
        with pytest.raises(BlockingIOError):
            await TaskStore.open(host.path, host.path / "other")
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await unload
    assert not root.exists()
    await host.boot()
    assert not host.store.saved


async def test_old_clock_sample_limits_recovery_to_one_per_hour(host):
    await host.submit()
    await host.close()
    await host.boot()
    await host.submit("Sea")
    start = time.time() + task_store.WEEK + 3600
    clock = Expiry(
        host.store, host.board.expire, wall=lambda: start, steady=lambda: 0.0
    )
    clock.steady = lambda: 3600
    await clock.scan()
    assert len(host.store.saved) == 2
    clock.steady = lambda: 86400
    await clock.scan()
    assert len(host.store.saved) == 1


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


@pytest.mark.parametrize("follow_up", [False, True])
async def test_restart_during_material_download(host, follow_up):
    from unittest.mock import MagicMock
    from tests.support.task_threads import message

    h = host
    if follow_up:
        await h.submit()
    channel = h.guild.get_thread(h.saved.thread) if follow_up else h.room.text
    msg = message(h.room, channel, "<@99> Review", 923, uid=ALICE)
    read = asyncio.Event()

    async def download():
        read.set()
        await asyncio.Event().wait()

    file = MagicMock(
        spec=discord.Attachment,
        filename="x",
        id=7,
        size=1,
        read=download,
        url="https://cdn.discordapp.com/attachments/1/2/x?hm=PRIVATE",
    )
    msg.attachments = [file]
    assert h.board.mentioned(msg, "Review").accepted
    await asyncio.wait_for(read.wait(), 3)
    assert h.saved.phase == "waiting"
    if follow_up:
        assert not h.room.tasks[0].attachments
    else:
        assert h.room.tasks[0].attachments[0].filename == "message.txt"
    image = h.path / "restart"
    shutil.copytree(h.path / "jobs", image / "jobs")
    (image / "data").mkdir(mode=0o700)

    def backup(db):
        with closing(sqlite3.connect(image / "data/bot.db")) as target:
            db.backup(target)

    await h.store.database.run(backup)
    (image / "data/bot.db").chmod(0o600)
    assert b"PRIVATE" not in (image / "data/bot.db").read_bytes()
    assert h.board.cancel(1, h.user)
    await h.board.wait_settled()
    restart = Host(image, h.room)
    try:
        await restart.boot()
        assert not (image / "trace").exists()
        if follow_up:
            assert restart.board.sleeping() == (1,)
            assert restart.tell().accepted
            await restart.board.wait_settled()
            assert "remembered" in (image / "trace").read_text()
        else:
            assert restart.saved.terminal == "Not started"
            assert not restart.board.sleeping()
    finally:
        await restart.close()
