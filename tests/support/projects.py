"""Local repositories. Never inherit the developer's Git settings."""

import os
import subprocess


def git(path, *args):
    return (
        subprocess.check_output(
            ["git", *args],
            cwd=path,
            env={
                "HOME": str(path),
                "PATH": os.environ["PATH"],
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0",
            },
        )
        .decode()
        .strip()
    )


def repository(path):
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "user.name", "Example")
    git(path, "config", "user.email", "bot@example.invalid")
    (path / "file").write_text("initial")
    git(path, "add", ".")
    git(path, "commit", "-qm", "first")
    return path
