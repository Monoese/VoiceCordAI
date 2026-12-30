"""Expire only settled, idle tasks. A committed deletion can never be continued."""

import asyncio
import fcntl
import os
import stat
import sys
import time
from collections.abc import Callable
from contextlib import ExitStack

from src.bot.tasks.task_store import WEEK, Saved, TaskStore, check, directory, disk
from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
HOUR = 3600
DAY = 24 * HOUR


def mount_id(fd: int) -> int:
    # Linux bind mounts can share st_dev with their parent. No procfs means
    # no cleanup, not permission to traverse an unknown mount.
    if sys.platform == "linux":
        with open(f"/proc/self/fdinfo/{fd}", encoding="ascii") as metadata:
            for line in metadata:
                if line.startswith("mnt_id:"):
                    return int(line.split()[1])
        raise ValueError("Missing mount identity")
    return os.fstat(fd).st_dev


def _entry(parent: int, name: str) -> os.stat_result:
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    check(info.st_uid == os.getuid() and info.st_dev == os.fstat(parent).st_dev)
    return info


def _tree(fd: int, *, remove: bool) -> None:
    """Never resolve a child path or chmod a tree that we cannot inspect."""
    for name in os.listdir(fd):
        info = _entry(fd, name)
        if stat.S_ISDIR(info.st_mode):
            child = os.open(
                name, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY, dir_fd=fd
            )
            try:
                check(
                    os.path.samestat(info, os.fstat(child))
                    and mount_id(child) == mount_id(fd)
                )
                _tree(child, remove=remove)
                if remove:
                    check(os.path.samestat(info, _entry(fd, name)))
                    os.rmdir(name, dir_fd=fd)
            finally:
                os.close(child)
        elif remove:
            check(os.path.samestat(info, _entry(fd, name)))
            os.unlink(name, dir_fd=fd)


def _same_root(store: TaskStore) -> None:
    jobs = (store.root / "jobs").lstat()
    check(
        os.path.samestat(jobs, os.fstat(store.fd))
        and jobs.st_uid == os.getuid()
        and not jobs.st_mode & 0o077
    )


def _identity(fd: int) -> str:
    info = os.fstat(fd)
    return f"{info.st_dev}:{info.st_ino}"


def _due(fd: int, job: Saved, now: float) -> bool:
    entries = set(os.listdir(fd))
    expected = {"work", "session"}
    if job.deleting.endswith(":inputs") or (not job.deleting and "inputs" in entries):
        expected.add("inputs")
    check(entries <= expected if job.deleting else entries == expected)
    modified = os.fstat(fd).st_mtime
    if modified > now:
        return False
    # A missing top-level directory means our own deletion advanced root mtime.
    latest = max(job.used, modified if entries == expected else 0)
    if "inputs" in entries:
        with directory(fd, "inputs"):
            pass
    if "work" in entries:
        with directory(fd, "work"):
            pass
    if "session" in entries:
        with directory(fd, "session") as session:
            files = os.listdir(session)
            check(len(files) <= 1)
            for name in files:
                check(name.endswith("_" + job.job_id + ".jsonl"))
                info = _entry(session, name)
                check(stat.S_ISREG(info.st_mode))
                latest = max(latest, info.st_mtime)
    return latest + WEEK <= now


def inspect_task(
    stack: ExitStack, store: TaskStore, job: Saved, now: float
) -> int | None:
    job.validate(job.job_id)
    check(job.project is None)
    _same_root(store)
    try:
        fd = stack.enter_context(directory(store.fd, job.job_id))
    except FileNotFoundError:
        if job.deleting:
            return -1
        raise
    check(mount_id(fd) == mount_id(store.fd))
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if job.deleting:
        check(_identity(fd) == job.deleting.removesuffix(":inputs"))
    check(job.job_id in os.listdir(store.fd))
    if not _due(fd, job, now):
        return None
    _tree(fd, remove=False)
    if not _due(fd, job, now):
        return None
    return fd


def purge(store: TaskStore, fd: int, job: Saved, now: float) -> None:
    _same_root(store)
    check(job.deleting.removesuffix(":inputs") == _identity(fd) and not job.kept)
    check(os.path.samestat(os.fstat(fd), _entry(store.fd, job.job_id)))
    check(job.job_id in os.listdir(store.fd) and _due(fd, job, now))
    check(job.project is None)
    _tree(fd, remove=True)
    check(os.path.samestat(os.fstat(fd), _entry(store.fd, job.job_id)))
    os.rmdir(job.job_id, dir_fd=store.fd)
    os.fsync(store.fd)


class Expiry:
    """Run hourly under the jobs lock; never cancel a deletion halfway through."""

    def __init__(
        self,
        store: TaskStore,
        retire: Callable[[Saved], None],
        *,
        wall: Callable[[], float] = time.time,
        steady: Callable[[], float] = time.monotonic,
    ):
        self.store = store
        self.retire = retire
        self.wall = wall
        self.steady = steady
        self.started = steady()
        self.start_time = wall()
        self.stopping = asyncio.Event()

    async def run(self) -> None:
        while not self.stopping.is_set():
            try:
                await self.scan()
            except Exception as exc:
                log_unexpected(logger, "Task expiry deferred", exc=exc)
            try:
                async with asyncio.timeout(HOUR):
                    await self.stopping.wait()
            except TimeoutError:
                pass

    async def scan(self) -> None:
        if not self.store.valid or not self.store.saved:
            return
        elapsed = self.steady() - self.started
        # Don't count a wall-clock jump as elapsed time. A long offline gap
        # cannot be distinguished from a bad clock at boot: quarantine it.
        now = min(self.wall(), self.start_time + elapsed)
        gap = self.store.checked and now - self.store.checked - elapsed > DAY
        if gap and elapsed < DAY:
            logger.warning("Pi task expiry paused after clock gap")
            return
        candidates = [
            job
            for job in self.store.saved.values()
            if not job.project and job.job_id not in self.store.busy
        ]
        if not candidates:
            return
        if not gap and now > self.store.checked:
            await self.store.checkpoint(int(now))
        for job in candidates:
            key = job.job_id
            if self.stopping.is_set():
                return
            if (
                self.store.saved.get(key) is not job
                or key in self.store.busy
                or job.kept
                or job.phase != "settled"
                or job.used + WEEK > now
            ):
                continue
            self.store.busy.add(key)
            try:
                await self.remove(job, now)
            except Exception as exc:
                log_unexpected(logger, "Task expiry deferred", exc=exc)
            finally:
                self.store.busy.discard(key)
            if gap and key not in self.store.saved:
                return
        if gap:
            await self.store.checkpoint(int(now))

    async def remove(self, job: Saved, now: float) -> None:
        with ExitStack() as stack:
            fd = await disk(inspect_task, stack, self.store, job, now)
            if fd is None:
                return
            if fd == -1:
                await self.store.removed(job)
                return
            if not job.deleting:
                identity = await disk(_identity, fd)
                if "inputs" in await disk(os.listdir, fd):
                    identity += ":inputs"
                job = await self.store.mark(job, identity)
            self.retire(job)
            await disk(purge, self.store, fd, job, now)
            await self.store.removed(job)
