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

GS_MAX_LOC = 2129
GS_MAX_METHODS = 80
TESTS_PRIVATE_MAX = 811
SESSION_GETATTR_MAX = 35

TEST_MODULE_IMPORT = re.compile(r"^tests(\.\w+)*\.test_\w+$")
PHASE_NAMED = re.compile(r"^test_(wave|phase)\d*")
_RECEIVERS = {"self", "cls", "mcs"}


def _test_sources() -> list[Path]:
    return sorted(p for p in TESTS.rglob("*.py") if "__pycache__" not in p.parts)


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def test_bot_session_getattr_ratchet():
    count = sum(
        1
        for path in GS.parent.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "getattr"
    )
    assert count <= SESSION_GETATTR_MAX, (
        f"session getattr calls rose to {count} (max {SESSION_GETATTR_MAX}). "
        "Declare internal capabilities on the protocol or ABC."
    )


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


# --- Privacy-logging gate (AGENTS.md invariant 2) ---------------------------------

PRIVACY_SCOPE = ("src/bot", "src/ai_services")
# Keyed by (relative_path, enclosing_function_qualname). Expected to stay empty;
# any entry needs a one-line justification comment.
PRIVACY_ALLOWLIST: set[tuple[str, str]] = set()

_LOG_METHODS = {"debug", "info", "warning", "warn", "error", "critical", "log", "exception"}
_TEXT_BUILTINS = {"repr", "str", "format"}


def _is_logger(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return "log" in node.id.lower()
    if isinstance(node, ast.Attribute):
        return "log" in node.attr.lower()
    return False


def _is_exception_annotation(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    elif isinstance(node, ast.BinOp):  # `X | None`
        return _is_exception_annotation(node.left) or _is_exception_annotation(node.right)
    elif isinstance(node, ast.Subscript):  # `Optional[X]`
        return _is_exception_annotation(node.slice)
    else:
        return False
    return name.endswith(("Error", "Exception"))


def _is_exception_call(node: ast.AST | None) -> bool:
    """`<task/future>.exception()`, which returns the raised exception object."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "exception"
        and not node.args
        and not _is_logger(node.func.value)
    )


class _PrivacyChecker(ast.NodeVisitor):
    """Flags exception text reaching logs/strings; only the type name is allowed."""

    def __init__(self) -> None:
        self.violations: list[tuple[str, int, str]] = []
        self._scope: list[str] = []
        self._tainted: list[frozenset[str]] = [frozenset()]

    def _report(self, node: ast.AST, rule: str) -> None:
        qualname = ".".join(self._scope) or "<module>"
        self.violations.append((qualname, getattr(node, "lineno", 0), rule))

    def _is_exc(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id in self._tainted[-1]

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        args = node.args
        params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
        tainted = {p.arg for p in params if p and _is_exception_annotation(p.annotation)}
        for sub in ast.walk(node):
            if isinstance(sub, ast.NamedExpr) and _is_exception_call(sub.value):
                tainted.add(sub.target.id)
            elif isinstance(sub, ast.Assign) and _is_exception_call(sub.value):
                tainted.update(t.id for t in sub.targets if isinstance(t, ast.Name))
        self._scope.append(node.name)
        self._tainted.append(self._tainted[-1] | tainted)
        self.generic_visit(node)
        self._tainted.pop()
        self._scope.pop()

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._tainted.append(self._tainted[-1] | ({node.name} if node.name else set()))
        self.generic_visit(node)
        self._tainted.pop()

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if any(kw.arg == "exc_info" for kw in node.keywords):
            self._report(node, "exc_info=")
        if isinstance(func, ast.Attribute) and func.attr == "exception" and _is_logger(func.value):
            self._report(node, "logger.exception()")
        if isinstance(func, ast.Name) and func.id in _TEXT_BUILTINS:
            if node.args and self._is_exc(node.args[0]):
                self._report(node, f"{func.id}(exc)")
        if isinstance(func, ast.Attribute):
            if func.attr in _LOG_METHODS and _is_logger(func.value):
                if any(self._is_exc(arg) for arg in node.args):
                    self._report(node, "exception passed to logger")
            elif func.attr == "format":
                values = [*node.args, *(kw.value for kw in node.keywords)]
                if any(self._is_exc(v) for v in values):
                    self._report(node, "str.format(exc)")
        self.generic_visit(node)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        if self._is_exc(node.value):
            self._report(node, "f-string of exc")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Mod) and isinstance(node.left, (ast.Constant, ast.JoinedStr)):
            right = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            if any(self._is_exc(value) for value in right):
                self._report(node, "% formatting of exc")
        self.generic_visit(node)


def _privacy_violations(source: str, rel: str = "<inline>") -> list[str]:
    checker = _PrivacyChecker()
    checker.visit(ast.parse(source))
    return [
        f"{rel}:{line} {qualname}: {rule}"
        for qualname, line, rule in checker.violations
        if (rel, qualname) not in PRIVACY_ALLOWLIST
    ]


def _privacy_sources() -> list[Path]:
    return sorted(
        p
        for scope in PRIVACY_SCOPE
        for p in (ROOT / scope).rglob("*.py")
        if "__pycache__" not in p.parts
    )


def test_privacy_logging_gate():
    offenders = [
        violation
        for path in _privacy_sources()
        for violation in _privacy_violations(path.read_text(encoding="utf-8"), _rel(path))
    ]
    assert not offenders, (
        "Never log exception text in src/bot/** or src/ai_services/**; use "
        "src.utils.safe_log.log_unexpected(logger, msg, *args, exc=exc):\n"
        + "\n".join(offenders)
    )


def test_privacy_allowlist_entries_still_exist():
    known = {
        (_rel(path), qualname)
        for path in _privacy_sources()
        for qualname, _, _ in _all_privacy_hits(path)
    }
    stale = PRIVACY_ALLOWLIST - known
    assert not stale, f"Remove stale PRIVACY_ALLOWLIST entries: {sorted(stale)}"


def _all_privacy_hits(path: Path) -> list[tuple[str, int, str]]:
    checker = _PrivacyChecker()
    checker.visit(ast.parse(path.read_text(encoding="utf-8")))
    return checker.violations


_PRIVACY_BAD_SOURCE = '''
import logging
logger = logging.getLogger(__name__)

def f(task, fut):
    try:
        pass
    except Exception as e:
        logger.error("x", exc_info=True)           # 1 exc_info=
        logger.exception("x")                      # 2 logger.exception()
        repr(e)                                    # 3 repr(exc)
        str(e)                                     # 4 str(exc)
        format(e)                                  # 5 format(exc)
        f"{e}"                                     # 6 f-string
        f"{e!r}"                                   # 7 f-string
        "x %s" % e                                 # 8 % formatting
        "x %s %s" % (1, e)                         # 9 % formatting
        logger.warning("x %s", e)                  # 10 exception passed to logger
        logging.error("x %s", e)                   # 11 exception passed to logger
        "{}".format(e)                             # 12 str.format(exc)
    if (err := task.exception()) is not None:
        logger.error("x: %r", err)                 # 13 exception passed to logger
    exc = fut.exception()
    logger.info("x", exc)                          # 14 exception passed to logger

class C:
    def report(self, exc: ValueError | None):
        self._logger.error("x %s", exc)            # 15 exception passed to logger
'''

_PRIVACY_GOOD_SOURCE = '''
import logging
from src.utils.safe_log import log_unexpected
logger = logging.getLogger(__name__)

def f(task):
    try:
        pass
    except Exception as e:
        logger.warning("x (%s)", type(e).__name__)
        logger.warning("x %s %s %s", e.message, e.status_code, e.code)
        log_unexpected(logger, "x", exc=e)
        raise RuntimeError("wrapped") from e
    if not task.cancelled() and task.exception() is not None:
        logger.error("task failed")
    e = "not an exception"
    logger.info("%s", e)
'''


def test_privacy_gate_detects_violations():
    hits = _privacy_violations(_PRIVACY_BAD_SOURCE)
    assert len(hits) == 15, "\n".join(hits)
    rules = {hit.split(": ", 1)[1] for hit in hits}
    assert rules == {
        "exc_info=",
        "logger.exception()",
        "repr(exc)",
        "str(exc)",
        "format(exc)",
        "f-string of exc",
        "% formatting of exc",
        "exception passed to logger",
        "str.format(exc)",
    }


def test_privacy_gate_allows_sanctioned_forms():
    assert _privacy_violations(_PRIVACY_GOOD_SOURCE) == []


# --- Provider identity lives in the registry (ProviderSpec) -----------------------

PROVIDER_LITERAL = re.compile(r"(?<![\w./-])(openai|gemini)(-live)?(?![\w.-])")
PROVIDER_LITERAL_EXEMPT_DIRS = ("src/ai_services/", "src/config/")
PROVIDER_LITERAL_ALLOWLIST = {
    # THIRD_PARTY_LOGGERS names library loggers ("openai"), not provider identity.
    "src/utils/logger.py",
}


def _docstring_nodes(tree: ast.AST) -> set[int]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                found.add(id(body[0].value))
    return found


def _provider_literals(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    docstrings = _docstring_nodes(tree)
    return sorted(
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and PROVIDER_LITERAL.search(node.value)
    )


def _provider_literal_sources() -> list[Path]:
    return sorted(
        p
        for p in (ROOT / "src").rglob("*.py")
        if "__pycache__" not in p.parts
        and not _rel(p).startswith(PROVIDER_LITERAL_EXEMPT_DIRS)
    )


def test_no_provider_name_literals_outside_ai_services_and_config():
    offenders = [
        f"{_rel(path)}:{line} {value!r}"
        for path in _provider_literal_sources()
        if _rel(path) not in PROVIDER_LITERAL_ALLOWLIST
        for line, value in _provider_literals(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "Provider names belong to src/ai_services/registry.py; read ProviderSpec "
        "fields (vendor_label, key_env, mode, ...) instead:\n" + "\n".join(offenders)
    )


def test_provider_literal_allowlist_entries_still_match():
    stale = {
        rel
        for rel in PROVIDER_LITERAL_ALLOWLIST
        if not _provider_literals((ROOT / rel).read_text(encoding="utf-8"))
    }
    assert not stale, f"Remove stale PROVIDER_LITERAL_ALLOWLIST entries: {sorted(stale)}"


def test_provider_literal_ban_detects_branches():
    source = '''
"""Docstrings may mention openai and gemini-live."""
def f(name):
    if name.startswith("gemini"):
        return "openai-live"
    return ["gpt-realtime", "src/openai.py", "x openai y", "OpenAI", "gemini_api"]
'''
    assert [value for _, value in _provider_literals(source)] == [
        "gemini",
        "openai-live",
        "x openai y",
    ]
