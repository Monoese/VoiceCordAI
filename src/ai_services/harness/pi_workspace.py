"""One task directory. Only active rounds hold directory descriptors."""

import fcntl
import os
import re
import stat
from pathlib import Path

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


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


class PiWorkspace:
    """Create explicitly before posting; never recreate missing memory on wake."""

    def __init__(self, workdir: Path, job_id: str, *, reopen: bool = False):
        if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", job_id):
            raise ValueError("Invalid job id")
        self.job_id = job_id
        self.root = workdir / "jobs" / job_id
        self.work = self.root / "work"
        self.session = self.root / "session"
        self.file: Path | None = None
        self._reopen = reopen
        self._root: int | None = None
        self._work: int | None = None

    def _acquire(self) -> None:
        self._root = os.open(self.root, _DIR)
        fcntl.flock(self._root, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self._work = os.open(self.work, _DIR)
        self._check_dirs()

    def _check_dirs(self) -> None:
        assert self._root is not None and self._work is not None
        for path, fd in (
            (self.root, self._root),
            (self.work, self._work),
            (self.session, None),
        ):
            info = path.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o077
                or (fd is not None and not os.path.samestat(info, os.fstat(fd)))
            ):
                raise MemoryLost

    def create(self) -> None:
        jobs = self.root.parent
        jobs.mkdir(mode=0o700, exist_ok=True)
        info = jobs.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or os.path.lexists(jobs / ".env")
            or self._reopen
        ):
            raise PermissionError
        self.root.mkdir(mode=0o700)
        self.work.mkdir(mode=0o700)
        self.session.mkdir(mode=0o700)
        self._acquire()
        assert self._root is not None
        os.fsync(self._root)

    def _verify(self) -> None:
        try:
            self._check_dirs()
            (file,) = self.session.glob(f"*_{self.job_id}.jsonl")
            info = file.lstat()
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_nlink != 1
                or not info.st_size
            ):
                raise MemoryLost
            self.file = file
        except (OSError, ValueError) as exc:
            raise MemoryLost from exc

    def prepare(self) -> tuple[str, ...]:
        storage = ("--session-dir", str(self.session))
        if not self._reopen:
            if self._root is None:
                self.create()
            self._check_dirs()
            self._reopen = True
            return *storage, "--session-id", self.job_id
        if self._root is None:
            try:
                self._acquire()
            except (FileNotFoundError, NotADirectoryError) as exc:
                raise MemoryLost from exc
        self._verify()
        return *storage, "--session", str(self.file)

    def read_file(self, name: str, limit: int) -> bytes:
        if self._work is None:
            raise FileNotFoundError
        return _read_file(self._work, name, limit)

    def measure(self) -> int:
        self._verify()
        return self.bytes_used()

    def bytes_used(self) -> int:
        def fail(error: OSError) -> None:
            raise error

        return sum(
            os.stat(name, dir_fd=fd, follow_symlinks=False).st_size
            for _, dirs, files, fd in os.fwalk(self.root, onerror=fail)
            for name in (*dirs, *files)
        )

    def release(self) -> None:
        for fd in (self._work, self._root):
            if fd is not None:
                os.close(fd)
        self._work = self._root = None
