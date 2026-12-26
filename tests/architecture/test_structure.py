"""Offline architecture ratchets, from the source and one import of the app.

Ratchet constants only ever go down. When a change shrinks a metric, lower the
constant in the same commit; never raise one to make a change pass.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "tests"
GS = ROOT / "src/bot/session/guild_session.py"

GS_MAX_LOC = 458
GS_MAX_METHODS = 31
TESTS_PRIVATE_MAX = 128
SESSION_GETATTR_MAX = 26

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
        for path in GS.parents[1].rglob("*.py")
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
                if TEST_MODULE_IMPORT.match(alias.name) or alias.name.startswith(
                    "test_"
                ):
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            module = node.module
            if TEST_MODULE_IMPORT.match(module) or module.split(".")[0].startswith(
                "test_"
            ):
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
        for module in _imported_test_modules(
            ast.parse(path.read_text(encoding="utf-8"))
        )
    ]
    assert not offenders, (
        "Test modules must not import other test_*.py modules; move shared helpers "
        "into tests/support/:\n" + "\n".join(offenders)
    )


def test_no_phase_named_test_files():
    offenders = [_rel(p) for p in _test_sources() if PHASE_NAMED.match(p.name)]
    assert not offenders, (
        f"Name test files by behaviour, not by phase/wave: {offenders}"
    )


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

PRIVACY_SCOPE = ("src/bot", "src/ai_services", "src/audio", "src/core", "main.py")
# Keyed by (relative_path, enclosing_function_qualname). Expected to stay empty;
# any entry needs a one-line justification comment.
PRIVACY_ALLOWLIST: set[tuple[str, str]] = {
    # Both checks raise only our own fixed text and package versions, which the
    # operator needs.
    ("main.py", "_voice_preflight"),
}

_LOG_METHODS = {
    "debug",
    "info",
    "warning",
    "warn",
    "error",
    "critical",
    "log",
    "exception",
}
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
        return _is_exception_annotation(node.left) or _is_exception_annotation(
            node.right
        )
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
        params = [
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            args.vararg,
            args.kwarg,
        ]
        tainted = {
            p.arg for p in params if p and _is_exception_annotation(p.annotation)
        }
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
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "exception"
            and _is_logger(func.value)
        ):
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
        if isinstance(node.op, ast.Mod) and isinstance(
            node.left, (ast.Constant, ast.JoinedStr)
        ):
            right = (
                node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            )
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
        for p in (
            [ROOT / scope] if scope.endswith(".py") else (ROOT / scope).rglob("*.py")
        )
        if "__pycache__" not in p.parts
    )


def test_privacy_logging_gate():
    offenders = [
        violation
        for path in _privacy_sources()
        for violation in _privacy_violations(
            path.read_text(encoding="utf-8"), _rel(path)
        )
    ]
    assert not offenders, (
        "Never log exception text; use "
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


_PRIVACY_BAD_SOURCE = """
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
"""

_PRIVACY_GOOD_SOURCE = """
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
"""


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
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
            ):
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
    assert not stale, (
        f"Remove stale PROVIDER_LITERAL_ALLOWLIST entries: {sorted(stale)}"
    )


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


def _task_imports(source: str) -> list[int]:
    """Ban SDK/adapter dependencies, even behind aliases or type-only branches."""
    violations = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            # Task code must not use relative imports or dynamic loaders.
            if node.level:
                violations.append(node.lineno)
                continue
            targets = [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id
                in {"getattr", "__import__", "import_module", "eval", "exec"}
                or isinstance(node.func, ast.Attribute)
                and node.func.attr in {"import_module", "__import__"}
            ):
                violations.append(node.lineno)
            continue
        else:
            continue
        if any(
            t in {"src", "src.ai_services"} or t == root or t.startswith(root + ".")
            for t in targets
            for root in (
                "src.ai_services.providers",
                "openai",
                "google",
                "anthropic",
                "mistralai",
                "importlib",
                "builtins",
            )
        ):
            violations.append(node.lineno)
    return violations


def test_neutral_task_boundary():
    for name in ("task_gateway.py", "task_cards.py", "task_board.py"):
        assert not _task_imports((GS.parent / name).read_text())
    for bad in (
        "import src.ai_services.providers.openai_live as live",
        "from src.ai_services import providers as p",
        "import src.ai_services as services; services.providers",
        "from src import ai_services; ai_services.providers",
        "from ...ai_services import providers",
        "if TYPE_CHECKING:\n    import google.genai",
        "import openai as api",
        "from google import genai",
        "from importlib import import_module as load",
        "__import__('openai')",
        "getattr(x, 'tool')",
    ):
        assert _task_imports(bad), bad
    assert not _task_imports("from src.ai_services.interface import TaskWindowSession")


# --- Layering: lower layers never import higher ones --------------------------------

SRC = ROOT / "src"
LAYERS = {
    "src.exceptions": 0,
    "src.config": 0,
    "src.utils": 0,
    "src.core": 0,
    "src.audio": 1,
    "src.ai_services": 2,
    "src.bot": 3,
}
# Extra rules on top of the layer order: package -> the only src packages it may import.
LAYER_ONLY_IMPORTS = {
    "src.core": {"src.exceptions", "src.core"},
    "src.config": {"src.exceptions", "src.config"},
}


def _package(module: str) -> str | None:
    parts = module.split(".")
    if parts[0] != "src" or len(parts) < 2:
        return None
    package = ".".join(parts[:2])
    return package if package in LAYERS else None


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _src_imports(source: str, module: str, is_package: bool) -> list[tuple[int, str]]:
    """Every absolute `src.*` module this source imports, including function-level ones."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.extend(
                (node.lineno, a.name) for a in node.names if a.name.startswith("src.")
            )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = module.split(".")
                if not is_package:
                    base = base[:-1]
                base = base[: len(base) - (node.level - 1)]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            if target == "src":
                found.extend((node.lineno, f"src.{a.name}") for a in node.names)
            elif target.startswith("src."):
                found.append((node.lineno, target))
    return found


def _layering_violations(
    source: str, module: str, is_package: bool = False
) -> list[str]:
    own = _package(module)
    if own is None:
        return []
    allowed_only = LAYER_ONLY_IMPORTS.get(own)
    violations = []
    for line, target in _src_imports(source, module, is_package):
        target_pkg = _package(target)
        if target_pkg is None:
            violations.append(f"{module}:{line} imports unmapped {target}")
        elif LAYERS[target_pkg] > LAYERS[own]:
            violations.append(
                f"{module}:{line} (layer {LAYERS[own]}) imports {target} "
                f"(layer {LAYERS[target_pkg]})"
            )
        elif allowed_only is not None and target_pkg not in allowed_only:
            violations.append(
                f"{module}:{line} may import only {sorted(allowed_only)}: {target}"
            )
    return violations


def test_layering():
    offenders = [
        violation
        for path in sorted(SRC.rglob("*.py"))
        if "__pycache__" not in path.parts
        for violation in _layering_violations(
            path.read_text(encoding="utf-8"),
            _module_name(path),
            path.name == "__init__.py",
        )
    ]
    assert not offenders, (
        "Layers (low -> high): exceptions/config/utils/core -> audio -> ai_services -> bot. "
        "Move shared types down into src/core instead of importing upwards:\n"
        + "\n".join(offenders)
    )


def test_layering_detects_violations():
    source = (
        "from src.bot.state import BotState\n"
        "import src.ai_services.events\n"
        "from src.core.consent import ConsentRegistry\n"
        "def f():\n"
        "    from src.bot import state\n"
    )
    assert len(_layering_violations(source, "src.audio.ingress")) == 3
    assert _layering_violations("from ..bot import state\n", "src.audio.ingress")
    assert _layering_violations("from src.utils.logger import x\n", "src.core.consent")
    assert _layering_violations("from src.utils.logger import x\n", "src.config.config")
    assert _layering_violations("from src.audio import x\n", "src.utils.logger")
    assert not _layering_violations("from .state_validator import V\n", "src.bot.state")


# --- `*_locked` means the caller holds GuildSession._action_lock --------------------

SESSION_DIR = ROOT / "src/bot/session"


def _asserts_lock_held(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = func.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
    ):
        body = body[1:]
    if not body or not isinstance(body[0], ast.Assert):
        return False
    test = body[0].test
    return (
        isinstance(test, ast.Call)
        and isinstance(test.func, ast.Attribute)
        and test.func.attr == "locked"
        and not test.args
    )


def _unasserted_locked_methods(source: str) -> list[tuple[int, str]]:
    return [
        (node.lineno, node.name)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.endswith("_locked")
        and not _asserts_lock_held(node)
    ]


def test_locked_methods_assert_lock():
    offenders = [
        f"{_rel(path)}:{line} {name}"
        for path in sorted(SESSION_DIR.rglob("*.py"))
        if "__pycache__" not in path.parts
        for line, name in _unasserted_locked_methods(path.read_text(encoding="utf-8"))
    ]
    assert not offenders, (
        "Every *_locked method must assert the session lock via self._action_lock or self._deps.lock. "
        "rename it if it is meant to run without the lock:\n" + "\n".join(offenders)
    )


def test_locked_assert_check_detects_missing_assert():
    source = '''
class S:
    async def a_locked(self):
        """Doc."""
        assert self._action_lock.locked(), "a_locked requires _action_lock"
    def b_locked(self):
        return 1
    def c_locked(self):
        assert self.ready
'''
    assert [name for _, name in _unasserted_locked_methods(source)] == [
        "b_locked",
        "c_locked",
    ]


def test_startup_loads_no_unused_heavy_libraries():
    """SciPy and scikit-learn cost 85 MB, and each vendor SDK up to 50 MB."""
    script = (
        "import sys, main; print([m for m in ('scipy', 'sklearn', 'openwakeword', "
        "'openai', 'google.genai') if m in sys.modules])"
    )
    env = os.environ | {"DISCORD_TOKEN": "test", "PYTHON_DOTENV_DISABLED": "1"}
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"
