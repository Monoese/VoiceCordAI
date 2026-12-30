"""One task directory. Only active rounds hold directory descriptors."""

import fcntl
import json
import os
import re
import stat
from pathlib import Path

from src.ai_services.harness.pi_projects import Project, ProjectError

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
        self.project: Project | None = None
        self.workdir = workdir
        self.root = workdir / "jobs" / job_id
        self.work = self.root / "work"
        self.session = self.root / "session"
        self.file: Path | None = None
        self._reopen = reopen
        self._root: int | None = None
        self._work: int | None = None

    @property
    def cwd(self) -> Path:
        return self.workdir / self.project.relative if self.project else self.work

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
            if self.project:
                with open(
                    file,
                    "rb",
                    opener=lambda p, flags: os.open(
                        p, flags | os.O_NOFOLLOW | os.O_NONBLOCK
                    ),
                ) as stream:
                    if not os.path.samestat(info, os.fstat(stream.fileno())):
                        raise MemoryLost
                    line = stream.readline(65536)
                    if len(line) == 65536:
                        raise MemoryLost
                    header = json.loads(line)
                if not (
                    isinstance(header, dict)
                    and header.get("type") == "session"
                    and header.get("id") == self.job_id
                    and header.get("cwd") == str(self.cwd)
                ):
                    raise MemoryLost
            self.file = file
        except (OSError, ValueError, RecursionError) as exc:
            raise MemoryLost from exc

    def lock_inputs(self) -> int:
        """Acquire the same lease as prepare(), without starting a session."""
        if self._root is None:
            if self._reopen:
                try:
                    self._acquire()
                except (FileNotFoundError, NotADirectoryError) as exc:
                    raise MemoryLost from exc
                self._verify()
            else:
                self.create()
        self._check_dirs()
        assert self._root is not None
        try:
            os.mkdir("inputs", 0o700, dir_fd=self._root)
        except FileExistsError:
            pass
        fd = os.open("inputs", _DIR, dir_fd=self._root)
        info = os.fstat(fd)
        if (
            info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_dev != os.fstat(self._root).st_dev
        ):
            os.close(fd)
            raise PermissionError
        return fd

    def prepare(self) -> tuple[str, ...]:
        if self.project:
            try:
                self.project.open(self.workdir)
            except (OSError, ValueError, ProjectError) as exc:
                raise ProjectError() from exc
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

    def bytes_used(self, root: Path | None = None) -> int:
        def fail(error: OSError) -> None:
            raise error

        return sum(
            os.stat(name, dir_fd=fd, follow_symlinks=False).st_size
            for _, dirs, files, fd in os.fwalk(root or self.root, onerror=fail)
            for name in (*dirs, *files)
        )

    def release(self) -> None:
        for fd in (self._work, self._root):
            if fd is not None:
                os.close(fd)
        self._work = self._root = None


class PiInputs:
    """An attempt owns only the names it created. Never reopen them by path."""

    def __init__(self, workspace: PiWorkspace, attempt: str):
        if not re.fullmatch("[a-f0-9]{32}", attempt):
            raise ValueError("Invalid attempt")
        self.workspace = workspace
        self.path = workspace.root.absolute() / "inputs" / attempt
        self._parent: int | None = None
        self._fd: int | None = None
        self._written: dict[str, os.stat_result] = {}

    def open(self) -> None:
        self._parent = self.workspace.lock_inputs()
        os.mkdir(self.path.name, 0o700, dir_fd=self._parent)
        self._fd = os.open(self.path.name, _DIR, dir_fd=self._parent)

    def write(self, name: str, data: bytes) -> None:
        assert self._fd is not None
        if not re.fullmatch(r"[\w][\w.-]{0,119}", name, re.ASCII):
            raise ValueError("Invalid input name")
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=self._fd,
        )
        try:
            self._written[name] = os.fstat(fd)
            remaining = memoryview(data)
            while remaining:
                count = os.write(fd, remaining)
                if not count:
                    raise OSError("Short write")
                remaining = remaining[count:]
            os.fsync(fd)
        finally:
            os.close(fd)

    def _same(self, name: str) -> bool:
        assert self._fd is not None
        info = os.stat(name, dir_fd=self._fd, follow_symlinks=False)
        return info.st_nlink == 1 and os.path.samestat(info, self._written[name])

    def verify(self) -> None:
        assert self._fd is not None and self._parent is not None
        for path, fd in ((self.path.parent, self._parent), (self.path, self._fd)):
            if not os.path.samestat(path.lstat(), os.fstat(fd)):
                raise PermissionError

        if not all(self._same(name) for name in self._written):
            raise PermissionError

    def close(self, keep: bool) -> None:
        try:
            if not keep and self._fd is not None and self._parent is not None:
                self.verify()
                for name in self._written:
                    os.unlink(name, dir_fd=self._fd)
                os.rmdir(self.path.name, dir_fd=self._parent)
        finally:
            for fd in (self._fd, self._parent):
                if fd is not None:
                    os.close(fd)
            self._fd = self._parent = None
