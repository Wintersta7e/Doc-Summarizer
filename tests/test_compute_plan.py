# SPDX-License-Identifier: MIT
"""The compute plan: one value carrying threads and GPU offload to the model."""

from __future__ import annotations

import ast
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from docsummarizer import hardware
from docsummarizer.hardware import (
    ComputePlan,
    plan_from_layers,
    plan_from_request,
)
from tests.test_thread_defaults import HYBRID_8P_16E, SMALL_2C_4T

_LOG = logging.getLogger(__name__)

_HARDWARE = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "hardware.py"


def test_equality_is_load_identity() -> None:
    """Catches a plan comparing layer counts: a reload key would then churn on free VRAM."""
    base = plan_from_layers(-1, 6, request="auto", reason="gpu_full")
    shifted = replace(
        base, n_gpu_layers=20, n_threads=3, n_threads_batch=3, main_gpu=-1, reason="x"
    )
    assert shifted == base
    assert hash(shifted) == hash(base)
    assert replace(base, request="off") != base
    assert replace(base, guard_suspended=True) != base
    assert replace(base, session_fallback="cpu") != base


def test_cpu_plan_triple() -> None:
    plan = plan_from_layers(0, 3, request="off", reason="user_off")
    assert plan.n_gpu_layers == 0
    assert plan.main_gpu == -1
    assert plan.n_threads == 3
    assert plan.n_threads_batch == 3
    assert plan_from_layers(-1, 3, request="auto", reason="gpu_full").main_gpu == 0


def test_threads_default_and_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    """No thread count = ``default_threads``; ``0`` and a number pass through.

    Catches a constructor that keeps its own halving.
    """
    monkeypatch.setattr(hardware, "_detect_cpu_ram", lambda: HYBRID_8P_16E)
    assert plan_from_layers(0, None, request="off", reason="user_off").n_threads == 8
    monkeypatch.setattr(hardware, "_detect_cpu_ram", lambda: SMALL_2C_4T)
    assert plan_from_layers(0, None, request="off", reason="user_off").n_threads == 2
    assert plan_from_layers(0, 0, request="off", reason="user_off").n_threads == 0
    assert plan_from_layers(0, 3, request="off", reason="user_off").n_threads == 3


@pytest.mark.parametrize(
    ("request_", "supported", "layers", "reason"),
    [
        ("off", True, 0, "user_off"),
        ("require", False, -1, "gpu_full"),
        ("auto", True, -1, "gpu_full"),
        ("auto", False, 0, "gpu_runtime_unavailable"),
    ],
    ids=["off", "require", "auto-offload", "auto-cpu-only"],
)
def test_plan_from_request_mapping(
    request_: str, *, supported: bool, layers: int, reason: str
) -> None:
    plan: ComputePlan = plan_from_request(request_, 5, offload_supported=supported)
    assert (plan.n_gpu_layers, plan.reason, plan.request, plan.n_threads) == (
        layers,
        reason,
        request_,
        5,
    )


def test_plan_from_request_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="sometimes"):
        _ = plan_from_request("sometimes", None, offload_supported=True)


def _imported_names(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        return [module] + [f"{module}.{alias.name}" for alias in node.names]
    return []


def test_hardware_imports_no_llama() -> None:
    """Catches llama_cpp imported, or model_manager/settings imported at run time (a cycle)."""
    tree = ast.parse(_HARDWARE.read_text(encoding="utf-8"))
    nodes = list(ast.walk(tree))
    modules = [name for node in nodes for name in _imported_names(node)]
    type_only = {
        id(inner)
        for node in nodes
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Name)
        and node.test.id == "TYPE_CHECKING"
        for child in node.body
        for inner in ast.walk(child)
    }
    runtime = [
        name for node in nodes if id(node) not in type_only for name in _imported_names(node)
    ]
    _LOG.info("hardware.py imports: %s %s; at run time: %s", len(modules), modules, len(runtime))
    assert modules
    assert runtime
    assert not [name for name in modules if name.split(".")[0] == "llama_cpp"]
    cyclic = ("docsummarizer.model_manager", "docsummarizer.settings")
    assert not [name for name in runtime if name.startswith(cyclic)]
