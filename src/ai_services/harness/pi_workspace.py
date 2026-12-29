"""One task's locked directory across Pi processes. File operations run off-loop."""

import fcntl
import os
import re
import shutil
import stat
import threading
import time
from pathlib import Path

from src.utils.logger import get_logger
from src.utils.safe_log import log_unexpected

logger = get_logger(__name__)
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_swept: set[Path] = set()
_guard = threading.Lock()


class MemoryLost(Exception):
    """Never let Pi create a replacement session for a follow-up."""


def _read_file(directory: int, name: str, limit: int) -> bytes:
    if name in ("", ".", "..") or "/" in name or "\\" in name or not name.isprintable():
        raise ValueError("Expected one file name")
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Not a plain file")
        if info.st_size > limit:
            raise OverflowError
        with os.fdopen(fd, "rb", buffering=0, closefd=False) as file:
            data = file.read(limit + 1)
        if len(data) > limit:
            raise OverflowError
        return data
    finally:
        os.close(fd)


def _remove_job(path: Path) -> None:
    try:
        shutil.rmtree(path)
    except PermissionError:
        # Restore directory access only inside this disposable tree. Never
        # follow a symlink left behind by a tool into the host filesystem.
        if path.is_symlink():
            raise
        os.chmod(path, 0o700)
        for root, dirs, _ in os.walk(path):
            for name in dirs:
                directory = Path(root, name)
                if not directory.is_symlink():
                    os.chmod(directory, 0o700)
        shutil.rmtree(path)


def _sweep(jobs: Path) -> None:
    with _guard:
        if jobs in _swept:
            return
        before = time.time() - 60
        for path in jobs.iterdir():
            if not re.fullmatch("[0-9a-f]{12}", path.name):
                continue
            try:
                fd = os.open(path, _DIR)
                try:
                    info = os.fstat(fd)
                    if info.st_uid != os.getuid() or info.st_mtime >= before:
                        continue
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if os.path.samestat(info, path.lstat()):
                        _remove_job(path)
                finally:
                    os.close(fd)
            except (BlockingIOError, FileNotFoundError, NotADirectoryError):
                continue
            except OSError as exc:
                log_unexpected(logger, "Pi workspace sweep failed", exc=exc)
        _swept.add(jobs)


class PiWorkspace:
    """The job or sleeper owns this lease. A process only borrows it."""

    def __init__(self, workdir: Path, job_id: str):
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", job_id):
            raise ValueError("Invalid job id")
        self.job_id = job_id
        self.root = workdir / "jobs" / job_id
        self.work = self.root / "work"
        self.session = self.root / "session"
        self.file: Path | None = None
        self._identity: os.stat_result | None = None
        self._root: int | None = None
        self._work: int | None = None

    def _create(self) -> None:
        jobs = self.root.parent
        jobs.mkdir(mode=0o700, exist_ok=True)
        info = jobs.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or os.path.lexists(jobs / ".env")
        ):
            raise PermissionError
        _sweep(jobs)
        self.root.mkdir(mode=0o700)
        try:
            self._root = os.open(self.root, _DIR)
            fcntl.flock(self._root, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.root.rmdir()
            raise
        self.work.mkdir(mode=0o700)
        self._work = os.open(self.work, _DIR)
        self.session.mkdir(mode=0o700)

    def _verify(self) -> None:
        try:
            if (
                self._root is None
                or self._work is None
                or not os.path.samestat(os.fstat(self._root), self.root.lstat())
                or not os.path.samestat(os.fstat(self._work), self.work.lstat())
                or not stat.S_ISDIR(self.session.lstat().st_mode)
            ):
                raise MemoryLost
            if self.file is None:
                (self.file,) = self.session.glob(f"*_{self.job_id}.jsonl")
            info = self.file.lstat()
            if (
                info.st_uid != os.getuid()
                or info.st_nlink != 1
                or not stat.S_ISREG(info.st_mode)
                or not info.st_size
                or (
                    self._identity is not None
                    and not os.path.samestat(info, self._identity)
                )
            ):
                raise MemoryLost
            self._identity = info
        except (OSError, ValueError) as exc:
            raise MemoryLost from exc

    def prepare(self) -> tuple[str, ...]:
        storage = ("--session-dir", str(self.session))
        if self._root is None and self.file is None:
            self._create()
            return *storage, "--session-id", self.job_id
        self._verify()
        return *storage, "--session", str(self.file)

    def read_file(self, name: str, limit: int) -> bytes:
        if self._work is None:
            raise FileNotFoundError
        return _read_file(self._work, name, limit)

    def measure(self) -> int:
        self._verify()

        def fail(error: OSError) -> None:
            raise error

        return sum(
            os.stat(name, dir_fd=fd, follow_symlinks=False).st_size
            for _, dirs, files, fd in os.fwalk(self.root, onerror=fail)
            for name in (*dirs, *files)
        )

    def delete(self) -> None:
        if self._root is None:
            return
        try:
            if self._work is not None:
                os.close(self._work)
                self._work = None
            if os.path.samestat(os.fstat(self._root), self.root.lstat()):
                _remove_job(self.root)
        except FileNotFoundError:
            pass
        finally:
            os.close(self._root)
            self._root = None
