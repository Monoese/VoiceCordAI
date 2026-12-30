"""Owner-registered Git checkouts. No repair, cleanup or implicit recreation."""

import hashlib
import os
import re
import signal
import subprocess
import threading
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from src.config.config import Config
from src.exceptions import ConfigurationError
from src.utils.logger import get_logger

logger = get_logger(__name__)
_NAME = re.compile("[a-z0-9-]{1,32}")
TIMEOUT = 15
CHECK_HOST = "Project, worktree or branch changed or unavailable. Check the host."
LOOK = "Worktree creation needs a look on the host."


class ProjectError(Exception):
    def __init__(self, notice: str = CHECK_HOST):
        self.notice = notice
        super().__init__()


class CreationUnknown(ProjectError):
    """Git may already have created the checkout or branch."""


@cache
def _lock(common: Path) -> threading.Lock:
    return threading.Lock()


def _git(root: Path, *args: str, timeout: float | None = None) -> bytes:
    # Do not pass user Git environment overrides, helpers or config to Git.
    env = Config.pi_child_env()
    with subprocess.Popen(
        [
            "git",
            "--no-lazy-fetch",
            "--no-optional-locks",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-c",
            "submodule.recurse=false",
            "-c",
            "credential.helper=",
            "-c",
            "protocol.allow=never",
            "-c",
            "gc.auto=0",
            "-c",
            "maintenance.auto=false",
            "-c",
            "core.attributesFile=/dev/null",
            *args,
        ],
        cwd=root,
        env={
            "PATH": env["PATH"],
            "HOME": env["HOME"],
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
        },
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            output, _ = child.communicate(timeout=timeout or TIMEOUT)
            if child.returncode:
                raise ProjectError()
        except (subprocess.TimeoutExpired, OSError, ProjectError) as exc:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise ProjectError("Git timed out on the host.") from None
            raise
        return output


def _identity(*paths: Path) -> str:
    key = hashlib.sha256()
    for path in paths:
        info = path.lstat()
        if (
            path.resolve(strict=True) != path
            or not path.is_dir()
            or info.st_uid != os.getuid()
        ):
            raise ProjectError()
        key.update(os.fsencode(path) + f"\0{info.st_dev}:{info.st_ino}\0".encode())
    return key.hexdigest()


def _paths(root: Path) -> tuple[Path, Path]:
    top, git, common = _git(
        root,
        "rev-parse",
        "--path-format=absolute",
        "--show-toplevel",
        "--git-dir",
        "--git-common-dir",
    ).splitlines()
    if Path(os.fsdecode(top)) != root:
        raise ProjectError()
    return Path(os.fsdecode(git)), Path(os.fsdecode(common))


def _repository(root: Path, work: Path) -> tuple[Path, str]:
    if not root.is_absolute() or root.is_symlink() or (root / ".git").is_symlink():
        raise ProjectError("Expected an absolute repository root without links.")
    root = root.resolve(strict=True)
    if root.is_relative_to(work) or work.is_relative_to(root):
        raise ProjectError("Repository and PI_WORKDIR must not overlap.")
    if not (root / ".git").exists():
        raise ProjectError("Expected a non-bare repository root.")
    git, common = _paths(root)
    if common.is_relative_to(work) or work.is_relative_to(common):
        raise ProjectError("Git directory and PI_WORKDIR must not overlap.")
    identity = _identity(root, git, common)
    if (common / "worktrees").is_symlink():
        raise ProjectError()
    keys = (
        _git(root, "config", "--local", "--no-includes", "--name-only", "--list", "-z")
        .lower()
        .split(b"\0")
    )
    for key in keys:
        if key.startswith(
            (
                b"include.",
                b"includeif.",
                b"core.worktree",
                b"extensions.worktreeconfig",
                b"core.sparsecheckout",
            )
        ):
            raise ProjectError(
                "Local Git includes or custom worktree settings are unsupported."
            )
        if key.startswith((b"filter.", b"lfs.")):
            raise ProjectError("Git filters and LFS are unsupported.")
        if key.startswith(b"submodule."):
            raise ProjectError("Git submodules are unsupported.")
        if key.endswith((b".promisor", b".partialclonefilter", b".partialclone")):
            raise ProjectError("Partial clones are unsupported.")
    if (common / "shallow").exists() or any(
        (common / "objects/pack").glob("*.promisor")
    ):
        raise ProjectError("Shallow or partial clones are unsupported.")
    attrs = common / "info/attributes"
    if attrs.exists() and (
        attrs.is_symlink() or not attrs.is_file() or b"filter" in attrs.read_bytes()
    ):
        raise ProjectError("Git filters and LFS are unsupported.")
    return common, identity


def _check_base(root: Path, base: str) -> None:
    if not re.fullmatch("[a-f0-9]{40}([a-f0-9]{24})?", base):
        raise ProjectError()
    for line in _git(root, "ls-tree", "-rz", base).split(b"\0"):
        if line.startswith(b"160000 ") or line.endswith(b"\t.gitmodules"):
            raise ProjectError("Git submodules are unsupported.")
        if line.endswith((b"\t.gitattributes", b"/.gitattributes")):
            oid = line.split(b"\t", 1)[0].split()[-1].decode("ascii")
            if b"filter" in _git(root, "cat-file", "blob", oid):
                raise ProjectError("Git filters and LFS are unsupported.")


def _head(root: Path) -> str:
    base = _git(root, "rev-parse", "--verify", "HEAD^{commit}").strip().decode("ascii")
    _check_base(root, base)
    return base


def register(work: Path) -> dict[str, tuple[Path, Path, str]]:
    projects = {}
    items = [
        item.strip().partition("=")
        for item in Config.PI_PROJECTS.split(",")
        if item.strip()
    ]
    names = Counter(name.strip() for name, _, _ in items)
    for i, (name, _, value) in enumerate(items, 1):
        name = name.strip()
        try:
            if names[name] != 1 or not _NAME.fullmatch(name):
                raise ProjectError("Invalid or duplicate project name.")
            root = Path(value.strip())
            common, identity = _repository(root, work)
            root = root.resolve(strict=True)
            _head(root)
            projects[name] = (root, common, identity)
        except ProjectError as exc:
            logger.warning("PI_PROJECTS entry %d ignored: %s", i, exc.notice)
        except (ConfigurationError, OSError, ValueError, RuntimeError):
            logger.warning("PI_PROJECTS entry %d ignored: cannot verify repository.", i)
    return projects


def _status(root: Path) -> int | None:
    try:
        return _git(
            root, "status", "--porcelain=v1", "--no-renames", "-z", "-uall", timeout=5
        ).count(b"\0")
    except (ProjectError, OSError):
        return None


@dataclass(frozen=True, slots=True)
class Project:
    name: str
    repository: str
    base: str
    branch: str
    relative: str
    dirty: bool | None
    # Empty until add is imminent, '?' while add might have run, then a verified identity.
    tree: str = ""

    @property
    def label(self) -> str:
        return f"#{self.name} · {self.base[:12]}"

    @property
    def notice(self) -> str:
        return f"{self.label} · {self.branch} · Kept on the host"

    @property
    def verified(self) -> bool:
        return len(self.tree) == 64

    def validate(self, number: int, job_id: str) -> None:
        leaf = f"{number}-{job_id}"
        if not (
            _NAME.fullmatch(self.name)
            and re.fullmatch("[a-f0-9]{64}", self.repository)
            and re.fullmatch("[a-f0-9]{40}([a-f0-9]{24})?", self.base)
            and self.branch == "pi/" + leaf
            and self.relative == f"worktrees/{self.name}/{leaf}"
            and (self.dirty is None or type(self.dirty) is bool)
            and (self.tree in ("", "?") or re.fullmatch("[a-f0-9]{64}", self.tree))
        ):
            raise ValueError("Invalid project record")

    @classmethod
    def plan(cls, name: str, work: Path, number: int, job_id: str) -> "Project":
        root, common, identity = Config.PROJECTS[name]
        with _lock(common):
            if _repository(root, work) != (common, identity):
                raise ProjectError()
            base = _head(root)
            count = _status(root)
            leaf = f"{number}-{job_id}"
            return cls(
                name,
                identity,
                base,
                "pi/" + leaf,
                f"worktrees/{name}/{leaf}",
                None if count is None else bool(count),
            )

    def _verify(self, root: Path, common: Path, path: Path) -> str:
        _identity(path)
        if (path / ".git").is_symlink() or not (path / ".git").is_file():
            raise ProjectError()
        git, shared = _paths(path)
        if shared != common or git.parent != common / "worktrees":
            raise ProjectError()
        identity = _identity(path, git)
        if self.tree != "?" and identity != self.tree:
            raise ProjectError()
        ref = f"refs/heads/{self.branch}".encode()
        if _git(path, "symbolic-ref", "HEAD").rstrip() != ref:
            raise ProjectError()
        head = _git(path, "rev-parse", "--verify", "HEAD^{commit}").strip()
        records = _git(root, "worktree", "list", "--porcelain", "-z").split(b"\0\0")
        matches = [
            r.split(b"\0")
            for r in records
            if r.startswith(b"worktree " + os.fsencode(path) + b"\0")
        ]
        if (
            len(matches) != 1
            or len(matches[0]) != 3
            or matches[0][1] != b"HEAD " + head
            or matches[0][2] != b"branch " + ref
            or sum(b"branch " + ref in r.split(b"\0") for r in records) != 1
        ):
            raise ProjectError()
        if self.tree == "?" and head != self.base.encode():
            raise ProjectError()
        return identity

    def open(self, work: Path, create: bool = False) -> "Project":
        entry = Config.PROJECTS.get(self.name)
        if (
            not entry
            or self.repository != entry[2]
            or (self.tree == "?") != create
            or not self.tree
        ):
            raise ProjectError()
        root, common, identity = entry
        path = work / self.relative
        with _lock(common):
            if _repository(root, work) != (common, identity):
                raise ProjectError()
            if create:
                _identity(work)
                _check_base(root, self.base)
                for parent in (path.parent.parent, path.parent):
                    parent.mkdir(mode=0o700, exist_ok=True)
                    _identity(parent)
                    if parent.stat().st_mode & 0o077:
                        raise ProjectError()
                if os.path.lexists(path) or _git(root, "branch", "--list", self.branch):
                    raise ProjectError("Worktree directory or branch already exists.")
                try:
                    _git(
                        root,
                        "worktree",
                        "add",
                        "--no-track",
                        "-b",
                        self.branch,
                        str(path),
                        self.base,
                        timeout=60,
                    )
                    return replace(self, tree=self._verify(root, common, path))
                except (OSError, ValueError, ProjectError):
                    raise CreationUnknown(LOOK) from None
            self._verify(root, common, path)
            return self

    def summary(self, work: Path) -> str:
        self.open(work)
        path = work / self.relative
        with _lock(Config.PROJECTS[self.name][1]):
            count = _status(path)
            try:
                commits = str(
                    int(_git(path, "rev-list", "--count", self.base + "..HEAD"))
                )
            except (OSError, ProjectError, ValueError):
                commits = "unknown"
            files = str(count) if count is not None else "unknown"
            return f"{commits} new commits · {files} uncommitted files"
