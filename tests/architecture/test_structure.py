"""Offline architecture ratchets: AST and filesystem checks only, no network.

Ratchet constants only ever go down. When a change shrinks a metric, lower the
constant in the same commit; never raise one to make a change pass.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
GS = ROOT / "src/bot/session/guild_session.py"

GS_MAX_LOC = 2169
GS_MAX_METHODS = 80
TESTS_PRIVATE_MAX = 814

TEST_MODULE_IMPORT = re.compile(r"^tests(\.\w+)*\.test_\w+$")
PHASE_NAMED = re.compile(r"^test_(wave|phase)\d*")
_RECEIVERS = {"self", "cls", "mcs"}


def _test_sources() -> list[Path]:
    return sorted(p for p in TESTS.rglob("*.py") if "__pycache__" not in p.parts)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_guild_session_size_ratchet():
    source = GS.read_text(encoding="utf-8")
    loc = len(source.splitlines())
    cls = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "GuildSession"
    )
    methods = sum(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in cls.body
    )
    assert loc <= GS_MAX_LOC, (
        f"guild_session.py grew to {loc} lines (max {GS_MAX_LOC}); "
        "put new behaviour in a collaborator under src/bot/session/"
    )
    assert methods <= GS_MAX_METHODS, (
        f"GuildSession grew to {methods} methods (max {GS_MAX_METHODS}); "
        "put new behaviour in a collaborator under src/bot/session/"
    )


def _imported_test_modules(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if TEST_MODULE_IMPORT.match(alias.name) or alias.name.startswith("test_"):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            module = node.module
            if TEST_MODULE_IMPORT.match(module) or module.split(".")[0].startswith("test_"):
                found.append(module)
            elif module == "tests" or module.startswith("tests."):
                found.extend(
                    f"{module}.{alias.name}"
                    for alias in node.names
                    if alias.name.startswith("test_")
                )
    return found


def test_no_cross_test_module_imports():
    offenders = [
        f"{_rel(path)}: {module}"
        for path in _test_sources()
        for module in _imported_test_modules(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not offenders, (
        "Test modules must not import other test_*.py modules; move shared helpers "
        "into tests/support/:\n" + "\n".join(offenders)
    )


def test_no_phase_named_test_files():
    offenders = [_rel(p) for p in _test_sources() if PHASE_NAMED.match(p.name)]
    assert not offenders, f"Name test files by behaviour, not by phase/wave: {offenders}"


def _private_accesses(tree: ast.AST) -> int:
    """Count `obj._x` (non-dunder) not on self/cls/super(); mirrors Ruff SLF001."""
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        attr = node.attr
        if not attr.startswith("_") or (attr.startswith("__") and attr.endswith("__")):
            continue
        base = node.value
        if isinstance(base, ast.Name) and base.id in _RECEIVERS:
            continue
        if (
            isinstance(base, ast.Call)
            and isinstance(base.func, ast.Name)
            and base.func.id == "super"
        ):
            continue
        count += 1
    return count


def test_tests_private_access_ratchet():
    total = sum(
        _private_accesses(ast.parse(path.read_text(encoding="utf-8")))
        for path in _test_sources()
    )
    assert total <= TESTS_PRIVATE_MAX, (
        f"tests/** private-member accesses rose to {total} (max {TESTS_PRIVATE_MAX}); "
        "use public API or tests/support/probe.py instead of reaching into internals"
    )
