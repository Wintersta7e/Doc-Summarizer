# SPDX-License-Identifier: MIT
"""One thread default: every constructor and the bridge take it from ``default_threads``."""

from __future__ import annotations

import ast
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from docsummarizer import hardware
from docsummarizer.ui.bridge import ConsoleBridge

if TYPE_CHECKING:
    import pytest

_LOG = logging.getLogger(__name__)
_SRC = Path(__file__).resolve().parents[1] / "src" / "docsummarizer"
_COUNT_WORDS = ("cpu", "core", "logical", "physical", "thread")
# Where halving a CPU count is the rule itself: the default's own formula and
# the physical-core fallback for a machine that does not report its cores.
_EXEMPT = frozenset({("hardware.py", "default_threads"), ("hardware.py", "_cpu_physical")})
_OLD_FLOOR = 4

# 8 hyper-threaded performance cores and 16 efficiency cores.
HYBRID_8P_16E: hardware._CpuRam = {
    "cpu_logical": 32,
    "cpu_physical": 24,
    "cpu_performance": 8,
    "ram_total": 32 * 2**30,
    "ram_available": 16 * 2**30,
}
# 2 cores, 4 threads.
SMALL_2C_4T: hardware._CpuRam = {
    "cpu_logical": 4,
    "cpu_physical": 2,
    "cpu_performance": 2,
    "ram_total": 8 * 2**30,
    "ram_available": 4 * 2**30,
}


def _names(node: ast.AST) -> list[str]:
    return [
        inner.id if isinstance(inner, ast.Name) else inner.attr
        for inner in ast.walk(node)
        if isinstance(inner, ast.Name | ast.Attribute)
    ]


def _counts_cpus(node: ast.AST) -> bool:
    return any(word in name.lower() for name in _names(node) for word in _COUNT_WORDS)


def _halves_a_count(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.FloorDiv)
        and isinstance(node.right, ast.Constant)
        and node.right.value == 2
        and _counts_cpus(node.left)
    )


def _floors_a_count(node: ast.expr) -> bool:
    """``max(4, …)``, or ``max(<CPU constant>, …)``: a thread floor of its own."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args):
        return False
    first = node.args[0]
    named = isinstance(first, ast.Name) and first.id.isupper() and _counts_cpus(first)
    floor = isinstance(first, ast.Constant) and first.value == _OLD_FLOOR
    return node.func.id == "max" and (named or floor)


def _hits(path: Path) -> tuple[list[str], list[str]]:
    name = path.relative_to(_SRC).as_posix()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    exempt = {
        id(inner)
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef) and (name, function.name) in _EXEMPT
        for inner in ast.walk(function)
    }
    nodes = [
        node for node in ast.walk(tree) if isinstance(node, ast.expr) and id(node) not in exempt
    ]
    halved = [f"{name}:{node.lineno}" for node in nodes if _halves_a_count(node)]
    floored = [f"{name}:{node.lineno}" for node in nodes if _floors_a_count(node)]
    return halved, floored


def test_no_halved_cpu_count_in_src() -> None:
    """No module computes its own thread default.

    Catches a reinstated ``max(4, cpu_count // 2)`` (or a named floor such as
    ``max(_MIN_DEFAULT_THREADS, cores // 2)``) in any module.
    """
    files = sorted(_SRC.rglob("*.py"))
    _LOG.info("files scanned: %d", len(files))
    halved: list[str] = []
    floored: list[str] = []
    for path in files:
        found_halved, found_floored = _hits(path)
        halved += found_halved
        floored += found_floored
    for hit in halved + floored:
        _LOG.info("thread default outside default_threads: %s", hit)
    assert files
    assert halved == []
    assert floored == []


def test_auto_threads_is_default_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge's automatic thread count is the hardware module's default.

    Catches a bridge that halves the logical CPUs itself (16 here, not 8).
    """
    monkeypatch.setattr(hardware, "_detect_cpu_ram", lambda: HYBRID_8P_16E)

    bridge = ConsoleBridge(synchronous=True)

    assert bridge.property("autoThreads") == 8
    assert bridge.property("threads") == 8
    assert bridge.property("cpuCount") == 32


def test_interim_constructors_use_default_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both plan constructors take the default from ``default_threads``; a number passes.

    Catches a constructor that keeps ``max(4, cpu_count // 2)`` (12 here, not 8).
    """
    monkeypatch.setattr(hardware, "_detect_cpu_ram", lambda: HYBRID_8P_16E)
    monkeypatch.setattr(os, "cpu_count", lambda: 24)

    assert hardware.plan_from_layers(0, None, request="off", reason="user_off").n_threads == 8
    assert hardware.plan_from_request("off", None, offload_supported=False).n_threads == 8
    assert hardware.plan_from_layers(0, 3, request="off", reason="user_off").n_threads == 3
