# SPDX-License-Identifier: MIT
"""Only the native selector may import ``llama_cpp`` at run time."""

from __future__ import annotations

import ast
import logging
from pathlib import Path

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_ROOTS = ("src", "scripts/eval")
_SELECTOR = "src/docsummarizer/native.py"
_TYPE_CHECKING = frozenset({"TYPE_CHECKING", "typing.TYPE_CHECKING"})
_IMPORT_CALLS = frozenset({"importlib.import_module", "import_module", "__import__"})

# Files whose runtime ``llama_cpp`` imports have not moved to ``load_llama_cpp()``
# yet. Both move in the change that routes the GUI start-up through the selector
# and replaces ``gpu_offload_supported()``; that change empties this set, and a
# cleaned file left in it fails the scan as surely as a new offender does.
_AWAITING_ROUTING = frozenset(
    {
        "src/docsummarizer/model_manager.py",
        "src/docsummarizer/ui/app.py",
    }
)


def _is_llama_module(name: str | None) -> bool:
    return name is not None and (name == "llama_cpp" or name.startswith("llama_cpp."))


def _imports_llama(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(_is_llama_module(alias.name) for alias in node.names)
    if isinstance(node, ast.ImportFrom):
        return node.level == 0 and _is_llama_module(node.module)
    if isinstance(node, ast.Call) and ast.unparse(node.func) in _IMPORT_CALLS and node.args:
        # A computed name is not counted: a child process re-importing a module
        # its parent loaded through the selector inherits the selected set.
        first = node.args[0]
        return isinstance(first, ast.Constant) and str(first.value).startswith("llama_cpp")
    return False


def _llama_import_lines(node: ast.AST) -> list[int]:
    if isinstance(node, ast.If) and ast.unparse(node.test) in _TYPE_CHECKING:
        children: list[ast.AST] = list(node.orelse)
    else:
        children = list(ast.iter_child_nodes(node))
    own = [node.lineno] if isinstance(node, ast.stmt | ast.expr) and _imports_llama(node) else []
    return own + [line for child in children for line in _llama_import_lines(child)]


def _scan(repo: Path, roots: tuple[str, ...]) -> tuple[list[str], dict[str, list[int]]]:
    scanned = sorted(
        path.relative_to(repo).as_posix() for root in roots for path in (repo / root).rglob("*.py")
    )
    offenders: dict[str, list[int]] = {}
    for name in scanned:
        if name == _SELECTOR:
            continue
        lines = _llama_import_lines(ast.parse((repo / name).read_text(encoding="utf-8")))
        if lines:
            offenders[name] = lines
    return scanned, offenders


def test_only_native_imports_llama_cpp() -> None:
    """An import outside ``native.py`` loads a library the CPU and crash checks never saw.

    Catches a new ``import llama_cpp`` / ``from llama_cpp…`` /
    ``import_module("llama_cpp…")`` anywhere under ``src`` or ``scripts/eval``
    outside ``if TYPE_CHECKING:``, and a file in ``_AWAITING_ROUTING`` that no
    longer imports it (the set must then shrink).
    """
    scanned, offenders = _scan(_REPO, _ROOTS)
    _LOG.info("files scanned: %d", len(scanned))
    for name, lines in offenders.items():
        for line in lines:
            _LOG.info("runtime llama_cpp import: %s:%d", name, line)
    assert scanned
    assert "src/docsummarizer/non_thinking.py" in scanned
    assert "src/docsummarizer/non_thinking.py" not in offenders
    assert set(offenders) == _AWAITING_ROUTING
