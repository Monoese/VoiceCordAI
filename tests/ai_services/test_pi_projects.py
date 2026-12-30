"""Host Git checks. All repositories are disposable local fixtures."""

import concurrent.futures
import os
import subprocess
import time
from dataclasses import replace

import pytest

from src.ai_services.harness import pi_projects
from src.ai_services.harness.pi_projects import Project, ProjectError, register
from src.config.config import Config
from tests.support.projects import git, repository


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    repo = repository(tmp_path / "trusted repo")
    work = tmp_path / "pi"
    work.mkdir()
    monkeypatch.setattr(Config, "PI_PROJECTS", f"app={repo},alias={repo}")
    return repo, work


def plan(work, name="app", key="abcdef012345"):
    return replace(Project.plan(name, work, 1, key), tree="?")


def test_config_isolation(checkout, monkeypatch, caplog):
    repo, work = checkout
    marker = work / "ran"
    hook = repo / ".git/hooks/post-checkout"
    hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    hook.chmod(0o700)
    git(repo, "config", "core.fsmonitor", str(hook))
    outside = repository(work.parent / "elsewhere")
    user = work / ".gitconfig"
    user.write_text(f'[includeIf "gitdir:{repo}/"]\n path = {work}/included\n')
    (work / "included").write_text(
        f'[core]\n worktree = {outside}\n[filter "evil"]\n smudge = {hook}\n'
    )
    hostile = {
        "HOME": str(work),
        "PATH": os.environ["PATH"],
        "GIT_DIR": str(outside / ".git"),
        "GIT_WORK_TREE": str(outside),
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.worktree",
        "GIT_CONFIG_VALUE_0": str(outside),
        "GIT_CONFIG_GLOBAL": str(user),
    }
    monkeypatch.setattr(Config, "pi_child_env", lambda: hostile)
    Config.PROJECTS = register(work)
    assert set(Config.PROJECTS) == {"app", "alias"}
    project = plan(work).open(work, True)
    assert not marker.exists()
    assert project.branch in git(repo, "branch", "--list")
    assert project.branch not in git(outside, "branch", "--list")
    assert str(repo) not in caplog.text
    git(repo, "config", "includeIf.gitdir:/**.path", str(user))
    assert not register(work) and "includes" in caplog.text


@pytest.mark.parametrize(
    "case,word",
    [
        ("bare", "non-bare"),
        ("submodule", "submodules"),
        ("filter", "filters"),
        ("lfs", "LFS"),
        ("partial", "Partial"),
        ("nested", "overlap"),
        ("parent", "overlap"),
        ("duplicate", "duplicate"),
        ("name", "Invalid"),
        ("relative", "absolute"),
        ("linked", "links"),
        ("unborn", "unavailable"),
    ],
)
def test_unsupported(checkout, monkeypatch, case, word, caplog):
    repo, work = checkout
    if case == "bare":
        repo = repo / ".git"
    if case == "submodule":
        git(
            repo,
            "update-index",
            "--add",
            "--cacheinfo",
            "160000",
            git(repo, "rev-parse", "HEAD"),
            "sub",
        )
        git(repo, "commit", "-qm", "submodule")
    if case == "filter":
        git(repo, "config", "filter.example.smudge", "false")
    if case == "lfs":
        (repo / "sub").mkdir()
        (repo / "sub/.gitattributes").write_text("*.dat filter=lfs diff=lfs -text")
        git(repo, "add", ".")
        git(repo, "commit", "-qm", "LFS")
    if case == "partial":
        git(repo, "config", "remote.origin.promisor", "true")
    if case == "nested":
        repo = repo.rename(work / "nested")
    if case == "parent":
        work = repo / "state"
    if case == "relative":
        repo = "relative"
    if case == "linked":
        link = work.parent / "link"
        link.symlink_to(repo)
        repo = link
    if case == "unborn":
        git(repo, "switch", "--orphan", "empty")
    value = f"app={repo}"
    if case == "duplicate":
        value += "," + value
    if case == "name":
        value = f"../evil={repo}"
    monkeypatch.setattr(Config, "PI_PROJECTS", value)
    assert not register(work)
    assert word in caplog.text and str(work.parent) not in caplog.text


@pytest.mark.parametrize("same_alias", [True, False])
def test_parallel_guilds_share_common_lock(checkout, monkeypatch, same_alias):
    repo, work = checkout
    Config.PROJECTS = register(work)
    first = plan(work)
    second = plan(work, "app" if same_alias else "alias", "abcdef012346")
    original = subprocess.Popen
    active = 0

    def guarded(*args, **kwargs):
        nonlocal active
        active += 1
        try:
            assert active == 1
            time.sleep(0.001)
            return original(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(subprocess, "Popen", guarded)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        trees = list(pool.map(lambda p: p.open(work, True), [first, second]))
    assert len({p.relative for p in trees}) == 2
    assert git(repo, "branch", "--show-current") == "main"


@pytest.mark.parametrize("case", ["branch", "directory", "link"])
def test_conflict_is_not_cleaned(checkout, case):
    repo, work = checkout
    Config.PROJECTS = register(work)
    project = plan(work)
    path = work / project.relative
    path.parent.mkdir(parents=True, mode=0o700)
    path.parent.parent.chmod(0o700)
    if case == "branch":
        git(repo, "branch", project.branch)
    elif case == "directory":
        path.mkdir()
    else:
        path.symlink_to(repo)
    with pytest.raises(ProjectError):
        project.open(work, True)
    if case == "branch":
        assert project.branch in git(repo, "branch", "--list") and not path.exists()
    else:
        assert path.exists() and project.branch not in git(repo, "branch", "--list")


def test_timeout_kills_and_reaps_git(checkout, monkeypatch):
    repo, work = checkout
    script = work / "git"
    script.write_text("#!/bin/sh\nsleep 2 &\nwait\n")
    script.chmod(0o700)
    monkeypatch.setattr(
        Config, "pi_child_env", lambda: {"PATH": f"{work}:/bin", "HOME": str(work)}
    )
    children = []
    popen = subprocess.Popen

    def launch(*a, **kw):
        children.append(popen(*a, **kw))
        return children[-1]

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(pi_projects, "TIMEOUT", 0.1)
    assert not register(work)
    assert children[0].returncode == -9


def test_unknown_dirty_state_is_not_clean(checkout, monkeypatch):
    _, work = checkout
    Config.PROJECTS = register(work)
    original = subprocess.Popen

    def timeout(*args, **kwargs):
        if "status" in args[0]:
            raise ProjectError()
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", timeout)
    project = plan(work).open(work, True)
    assert project.dirty is None and "unknown" in project.summary(work)
