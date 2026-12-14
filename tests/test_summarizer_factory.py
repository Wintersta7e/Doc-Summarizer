# SPDX-License-Identifier: MIT
"""Tests for the one place the native model is built: ``summarizer_factory``.

What the model is loaded with is pinned in ``test_model_runtime.py``; here the
factory's refusal of a record without header facts, and a scan proving no
other code constructs ``Summarizer`` itself.
"""

from __future__ import annotations

import ast
import logging
import sys
import types
from pathlib import Path

import pytest

from docsummarizer.hardware import plan_from_layers
from docsummarizer.model_manager import build_model_record, summarizer_factory

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_SCANNED_ROOTS = ("src", "scripts")
_FACTORY = "summarizer_factory"


def test_factory_refuses_record_without_facts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing file has no header facts, so it is never handed to the runtime."""
    built: list[dict[str, object]] = []

    def llama(**options: object) -> object:
        built.append(options)
        return object()

    pkg = types.ModuleType("llama_cpp")
    monkeypatch.setattr(pkg, "Llama", llama, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", pkg)
    record = build_model_record(tmp_path / "missing.gguf", None)
    plan = plan_from_layers(0, 3, request="off", reason="user_off")

    with pytest.raises(ValueError, match="model file missing"):
        _ = summarizer_factory(record, plan, 8192)
    assert built == []


def _constructions(tree: ast.AST) -> list[tuple[int, str | None]]:
    """Each ``Summarizer(...)`` call with the function it sits in (``None`` at module level)."""
    found: list[tuple[int, str | None]] = []

    def walk(node: ast.AST, owner: str | None) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef) else owner
            )
            if isinstance(child, ast.Call):
                func = child.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if name == "Summarizer":
                    found.append((child.lineno, owner))
            walk(child, inner)

    walk(tree, None)
    return found


def test_no_summarizer_construction_outside_factory() -> None:
    """Catches a front end that builds the model itself, bypassing the plan.

    ``object.__new__(Summarizer)`` shells are not constructions and do not count.
    """
    files = sorted(path for root in _SCANNED_ROOTS for path in (_REPO / root).rglob("*.py"))
    _LOG.info("files scanned: %d", len(files))
    assert files, "no source files found to scan"
    outside: list[str] = []
    inside = 0
    for path in files:
        for line, owner in _constructions(ast.parse(path.read_text(encoding="utf-8"))):
            if owner == _FACTORY:
                inside += 1
            else:
                outside.append(f"{path.relative_to(_REPO)}:{line} in {owner}")
    assert outside == []
    assert inside == 1
