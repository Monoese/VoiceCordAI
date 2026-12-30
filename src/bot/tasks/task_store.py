"""Durable task transitions; only a busy owner may mutate a task."""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import re
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from src.ai_services.harness.pi_projects import Project, register, LOOK
from src.ai_services.harness.pi_workspace import PiWorkspace
from src.config.config import Config
from src.storage import Database, joined
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
WEEK = 7 * 86400
WARNING_BYTES = 10_000_000_000
INTERRUPTED = "Interrupted: the bot restarted. It may have run partly."
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_JOB = re.compile("[0-9a-f]{12}")
_ATTEMPT = re.compile("[0-9a-f]{32}")

MIGRATIONS = (
    (
        """CREATE TABLE counters (
        guild_id INTEGER PRIMARY KEY CHECK(guild_id>0),
        next INTEGER NOT NULL CHECK(next>0)
    ) STRICT""",
    ),
    (
        """CREATE TABLE tasks (
        guild_id INTEGER NOT NULL CHECK(guild_id>0),
        job_id TEXT PRIMARY KEY CHECK(length(job_id)=12 AND job_id NOT GLOB '*[^0-9a-f]*'),
        number INTEGER NOT NULL CHECK(number>0),
        channel INTEGER NOT NULL CHECK(channel>0),
        used INTEGER NOT NULL CHECK(used>0),
        version INTEGER NOT NULL CHECK(version=1),
        card INTEGER NOT NULL CHECK(card>=0),
        thread INTEGER NOT NULL CHECK(thread=0 OR thread=card),
        result INTEGER NOT NULL CHECK(result>=0),
        round INTEGER NOT NULL CHECK(round BETWEEN 0 AND 20),
        attempt TEXT NOT NULL CHECK(length(attempt) IN (0,32)),
        pending TEXT NOT NULL CHECK(length(pending) IN (0,32)),
        phase TEXT NOT NULL CHECK(phase IN ('posting','waiting','running','settled')),
        terminal TEXT NOT NULL CHECK(terminal IN ('','Result','Rejected','Not started','Cancelled','Ended','Interrupted')),
        preview TEXT NOT NULL CHECK(length(preview)<=350),
        kept INTEGER NOT NULL CHECK(kept IN (0,1)),
        continuable INTEGER NOT NULL CHECK(continuable IN (0,1)),
        approved INTEGER NOT NULL CHECK(approved IN (0,1)),
        size INTEGER NOT NULL CHECK(size>=0),
        repair INTEGER NOT NULL CHECK(repair IN (0,1)),
        CHECK((phase='settled')=(pending='')),
        CHECK((terminal='')=(attempt='')),
        CHECK(NOT continuable OR (approved AND terminal='Result' AND card>0)),
        UNIQUE(guild_id,number)
    ) STRICT""",
    ),
    (
        """ALTER TABLE tasks ADD COLUMN deleting TEXT NOT NULL DEFAULT ''
           CHECK(deleting='' OR (phase='settled' AND NOT kept AND NOT continuable))""",
        "ALTER TABLE counters ADD COLUMN checked INTEGER NOT NULL DEFAULT 0 CHECK(checked>=0)",
    ),
    None,  # v4: settings.load on the first complete READY, even with zero guilds.
    None,  # v5: projects, on attaching the task store after settings.load.
)


async def disk[T](fn: Callable[..., T], *args: Any) -> T:
    return await joined(asyncio.create_task(asyncio.to_thread(fn, *args)))


def check(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid task archive")


@contextmanager
def directory(parent: int, name: str) -> Iterator[int]:
    fd = os.open(name, _DIR, dir_fd=parent)
    try:
        info = os.fstat(fd)
        check(
            info.st_uid == os.getuid()
            and not info.st_mode & 0o077
            and info.st_dev == os.fstat(parent).st_dev
        )
        yield fd
    finally:
        os.close(fd)


def positive(value: object) -> bool:
    return type(value) is int and 0 < value < 2**63


@dataclass(frozen=True, slots=True)
class Saved:
    """Stable round plus, until commit, one tentative attempt. No prompt or dialog."""

    guild_id: int
    job_id: str
    number: int
    channel: int
    used: int
    version: int = 1
    card: int = 0
    thread: int = 0
    result: int = 0
    round: int = 0
    attempt: str = ""
    pending: str = ""
    phase: str = "posting"
    terminal: str = ""
    preview: str = field(default="", repr=False)
    kept: bool = False
    continuable: bool = False
    approved: bool = False
    size: int = 0
    repair: bool = False
    deleting: str = ""
    project: Project | None = None

    @property
    def buttons(self) -> bool:
        return self.continuable if self.project else self.success or self.kept

    @property
    def success(self) -> bool:
        return self.terminal == "Result"

    @property
    def notice(self) -> str:
        if self.project:
            return self.project.notice
        if self.success:
            return (
                "Kept"
                if self.kept
                else f"Files and memory are kept until <t:{self.used + WEEK}:D>"
            )
        if not self.round and self.terminal in {"Rejected", "Not started"}:
            return self.job_id
        return f"{self.job_id} · " + (
            "Kept on the host" if self.kept else "kept on the host for 7 days"
        )

    def validate(self, name: str) -> None:
        check(self.version == 1 and type(self.version) is int)
        check(bool(_JOB.fullmatch(name)) and self.job_id == name)
        check(
            all(
                positive(v)
                for v in (self.guild_id, self.channel, self.number, self.used)
            )
        )
        check(
            all(
                type(v) is int and 0 <= v < 2**63
                for v in (self.card, self.thread, self.result, self.size, self.round)
            )
        )
        check(
            self.round <= 20
            and self.thread in (0, self.card)
            and self.used < 253402300800
        )
        check(
            all(
                type(v) is bool
                for v in (self.kept, self.continuable, self.approved, self.repair)
            )
        )
        if self.project:
            self.project.validate(self.number, self.job_id)
            check(not self.kept and not self.deleting)
            check(not self.continuable or self.project.verified)
        if self.deleting:
            check(
                bool(re.fullmatch("[0-9]{1,20}:[0-9]{1,20}(:inputs)?", self.deleting))
                and not self.kept
                and not self.continuable
                and self.phase == "settled"
            )
        check(type(self.preview) is str and len(self.preview) <= 350)
        self.preview.encode()
        check(
            self.terminal
            in (
                "",
                "Result",
                "Rejected",
                "Not started",
                "Cancelled",
                "Ended",
                "Interrupted",
            )
        )
        check(self.phase in ("posting", "waiting", "running", "settled"))
        check(
            self.pending == ""
            if self.phase == "settled"
            else bool(_ATTEMPT.fullmatch(self.pending))
        )
        check(
            bool(_ATTEMPT.fullmatch(self.attempt))
            if self.terminal
            else self.attempt == ""
        )
        check(bool(self.terminal) or self.phase != "settled")
        check(
            not self.continuable or (self.success and self.approved and bool(self.card))
        )
        check(
            bool(self.card)
            or (
                self.phase in ("posting", "settled")
                and not self.result
                and not self.continuable
            )
        )

    @classmethod
    def read(cls, row: sqlite3.Row) -> Saved:
        values = dict(row)
        for key in ("kept", "continuable", "approved", "repair"):
            check(values[key] in (0, 1))
            values[key] = bool(values[key])
        if values["project"] is not None:
            values["project"] = Project(**json.loads(values["project"]))
        job = cls(**values)
        job.validate(job.job_id)
        return job

    def recover(self) -> Saved:
        if self.phase == "settled":
            return self
        if self.phase != "running" and self.attempt:
            return replace(self, phase="settled", pending="", repair=True)
        uncertain = (
            self.phase == "waiting"
            and not self.attempt
            and bool(self.project and self.project.tree)
        )
        ran = self.phase == "running" or uncertain
        return replace(
            self,
            phase="settled",
            attempt=self.pending,
            pending="",
            round=self.round + int(bool(self.attempt)),
            terminal="Interrupted" if ran else "Not started",
            preview=LOOK
            if uncertain
            else INTERRUPTED
            if ran
            else "Not started: the bot restarted.",
            approved=ran,
            continuable=False,
            result=0,
            used=int(time.time()),
            repair=True,
        )


def persist(db: sqlite3.Connection, job: Saved) -> None:
    data = asdict(job)
    if job.project:
        data["project"] = json.dumps(data["project"])
    # The counters never move backwards, including out-of-order card posts.
    if job.phase == "posting" and not job.attempt and not job.card:
        db.execute(
            "INSERT INTO counters(guild_id,next) VALUES (?,?) ON CONFLICT(guild_id) DO UPDATE SET next=max(next,excluded.next)",
            (job.guild_id, job.number + 1),
        )
        names = ",".join(data)
        params = ",".join(":" + key for key in data)
        db.execute(f"INSERT INTO tasks ({names}) VALUES ({params})", data)
    else:
        updates = ",".join(f"{key}=:{key}" for key in data)
        changed = db.execute(
            f"UPDATE tasks SET {updates} WHERE job_id=:job_id AND guild_id=:guild_id AND number=:number",
            data,
        )
        check(changed.rowcount == 1)


class Reservations(set[str]):
    """Loop-only. Startup may overlap a previous board closing or an expiry check."""

    def __init__(self) -> None:
        super().__init__()
        self.changed = asyncio.Event()

    def discard(self, key: str) -> None:
        super().discard(key)
        self.changed.set()
        self.changed.clear()

    async def wait_idle(self, key: str) -> None:
        while key in self:
            await self.changed.wait()


class TaskStore:
    def __init__(self, root: Path):
        self.root = root
        self.fd = -1
        self.database: Database
        self.valid = False
        self.owns_database = False
        self.saved: dict[str, Saved] = {}
        self.busy = Reservations()
        self.next: dict[int, int] = {}
        self.checked = 0

    @classmethod
    async def open(cls, root: Path, data: Path) -> TaskStore:
        check(not data.is_relative_to(root / "jobs"))
        database = await Database.open(data, MIGRATIONS)
        try:
            store = await cls.attach(root, database)
        except BaseException:
            await database.aclose()
            raise
        store.owns_database = True
        return store

    @classmethod
    async def attach(cls, root: Path, database: Database) -> TaskStore:
        store = cls(root)
        store.database = database
        try:
            await disk(store._lock)
            Config.PROJECTS = await disk(register, root)
            await database.transaction(store._load)
            for job in store.saved.values():
                if job.project and job.continuable:
                    try:
                        await disk(job.project.open, root)
                    except Exception as exc:
                        log_unexpected(logger, "Project unavailable", exc=exc)
            store.valid = True
        except BaseException:
            await store.aclose()
            raise
        return store

    def _lock(self) -> None:
        jobs = self.root / "jobs"
        jobs.mkdir(mode=0o700, exist_ok=True)
        self.fd = os.open(jobs, _DIR)
        info = os.fstat(self.fd)
        check(
            info.st_uid == os.getuid()
            and not info.st_mode & 0o077
            and not os.path.lexists(jobs / ".env")
        )
        fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _load(self, db: sqlite3.Connection) -> None:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version < 5:
            # Standalone stores can open before READY. Never skip the v4 import.
            if not any(
                r["name"] == "project" for r in db.execute("PRAGMA table_info(tasks)")
            ):
                db.execute(
                    "ALTER TABLE tasks ADD COLUMN project TEXT CHECK(project IS NULL OR (NOT kept AND deleting=''))"
                )
            if version == 4:
                db.execute("PRAGMA user_version=5")
        db.execute("SELECT project FROM tasks LIMIT 0")
        self.next = dict(db.execute("SELECT guild_id,next FROM counters"))
        self.checked = db.execute(
            "SELECT coalesce(max(checked),0) FROM counters"
        ).fetchone()[0]
        names = set(os.listdir(self.fd))
        for row in db.execute("SELECT * FROM tasks").fetchall():
            original = Saved.read(row)
            check(self.next[original.guild_id] > original.number)
            key = original.job_id
            names.discard(key)
            if original.deleting:
                self.saved[key] = original
                continue
            job = original.recover()
            try:
                with directory(self.fd, key) as fd:
                    if original != job:
                        os.utime(fd)
                    if job.continuable:
                        with directory(fd, "work"), directory(fd, "session"):
                            pass
            except (OSError, ValueError) as exc:
                log_unexpected(logger, "Task directory unavailable", exc=exc)
                job = replace(
                    job, continuable=False, repair=job.repair or job.continuable
                )
            if original != job:
                persist(db, job)
            self.saved[key] = job
        if names:
            logger.info("Untouched unknown Pi entries: %d", len(names))
        if not self.checked:
            self.checked = min((s.used for s in self.saved.values()), default=0)
        self.warn_size()

    def issue(self, guild_id: int) -> int | None:
        if not self.valid:
            return None
        number = self.next.get(guild_id, 1)
        self.next[guild_id] = number + 1
        return number

    async def create(self, workspace: PiWorkspace, job: Saved) -> None:
        check(workspace.root == self.root / "jobs" / job.job_id)
        job.validate(job.job_id)
        await disk(workspace.create)
        await self.save(job)

    async def save(self, job: Saved) -> None:
        check(self.valid and job.job_id in self.busy)
        job.validate(job.job_id)
        old = self.saved.get(job.job_id)
        check(not job.deleting and not (old and old.deleting))
        if old and old.project:
            check(
                bool(
                    job.project
                    and replace(job.project, tree=old.project.tree) == old.project
                )
            )

        def write(db: sqlite3.Connection) -> None:
            with directory(self.fd, job.job_id) as fd:
                if (
                    not old
                    or job.phase == "running"
                    or job.used != old.used
                    or job.kept != old.kept
                    or (job.phase == "settled" and old.phase != "settled")
                ):
                    os.utime(fd)
                persist(db, job)

        await self.database.transaction(write)
        self.saved[job.job_id] = job

    async def checkpoint(self, now: int) -> None:
        await self.database.transaction(
            lambda db: db.execute("UPDATE counters SET checked=?", (now,)).rowcount
        )
        self.checked = now

    async def mark(self, job: Saved, identity: str) -> Saved:
        marked = replace(job, deleting=identity, continuable=False)
        marked.validate(job.job_id)
        check(job.job_id in self.busy and not job.kept and not job.deleting)

        def write(db: sqlite3.Connection) -> None:
            row = db.execute(
                "SELECT * FROM tasks WHERE job_id=?", (job.job_id,)
            ).fetchone()
            check(row is not None and Saved.read(row) == job)
            persist(db, marked)

        await self.database.transaction(write)
        self.saved[job.job_id] = marked
        return marked

    async def removed(self, job: Saved) -> None:
        check(job.job_id in self.busy and bool(job.deleting))

        def remove(db: sqlite3.Connection) -> None:
            changed = db.execute(
                "DELETE FROM tasks WHERE job_id=? AND deleting=? AND NOT kept AND project IS NULL",
                (job.job_id, job.deleting),
            )
            check(changed.rowcount == 1)

        await self.database.transaction(remove)
        del self.saved[job.job_id]

    @property
    def large(self) -> bool:
        return sum(s.size for s in self.saved.values()) > WARNING_BYTES

    def warn_size(self) -> None:
        if self.large:
            logger.warning("Pi task storage exceeds 10 GB")

    async def aclose(self) -> None:
        try:
            self.valid = False
            if self.owns_database:
                self.owns_database = False
                await self.database.aclose()
        finally:
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
