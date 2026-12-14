# SPDX-License-Identifier: MIT
"""The context window: its floor, how a model's window is resolved, and the eval split pass."""

from __future__ import annotations

import ast
import logging
import sys
import types
from pathlib import Path

import pytest

from docsummarizer.gguf import N_CTX_FLOOR
from docsummarizer.hardware import plan_from_layers
from docsummarizer.model_manager import (
    LOCAL_N_CTX,
    build_model_record,
    local_n_ctx,
    resolve_n_ctx,
    summarizer_factory,
)
from eval import cases
from tests.gguf_writer import write_model_gguf

_LOG = logging.getLogger(__name__)
_CASES = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "cases.py"


@pytest.mark.parametrize(
    ("model_n_ctx", "ceiling", "expected"),
    [
        (8192, 6144, 6144),
        (8192, 2048, 4096),
        (8192, 65536, 8192),
        (32768, 16384, 16384),
        (8192, None, 8192),
    ],
)
def test_resolve_n_ctx_rows(model_n_ctx: int, ceiling: int | None, expected: int) -> None:
    """The memory ceiling caps the model's window, and the floor wins over a lower ceiling."""
    assert resolve_n_ctx(model_n_ctx, ceiling) == expected


@pytest.mark.parametrize(("trained", "expected"), [(None, 8192), (131072, 8192), (2048, 2048)])
def test_local_n_ctx_rows(trained: int | None, expected: int) -> None:
    """A local file's window is its trained one, capped at ``LOCAL_N_CTX``."""
    assert LOCAL_N_CTX == 8192
    assert local_n_ctx(trained) == expected


def test_summarizer_refuses_n_ctx_below_floor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Below the floor the constructor raises before it builds the model; at the floor it builds.

    Mutation caught: the check after the model is built, or missing.
    """
    built: list[object] = []

    class _Llama:
        def __init__(self, **options: object) -> None:
            built.append(options["n_ctx"])

    runtime = types.ModuleType("llama_cpp")
    monkeypatch.setattr(runtime, "Llama", _Llama, raising=False)
    monkeypatch.setitem(sys.modules, "llama_cpp", runtime)
    record = build_model_record(write_model_gguf(tmp_path / "model.gguf"), None)
    plan = plan_from_layers(0, 4, request="off", reason="user_off")

    with pytest.raises(ValueError, match="below the floor"):
        _ = summarizer_factory(record, plan, 2048)
    assert built == []
    _ = summarizer_factory(record, plan, N_CTX_FLOOR)
    assert built == [N_CTX_FLOOR]


def test_split_pass_runs_at_the_floor() -> None:
    """The eval's split pass runs at the app's context floor, bound by name.

    Mutation caught: a literal context size that drifts from the floor.
    """
    assert cases.SPLIT_N_CTX == N_CTX_FLOOR
    tree = ast.parse(_CASES.read_text(encoding="utf-8"))
    values = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign | ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "SPLIT_N_CTX"
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        )
    ]
    _LOG.info("SPLIT_N_CTX assignments: %s", [ast.unparse(v) for v in values if v is not None])
    assert len(values) == 1
    assert isinstance(values[0], ast.Name), "SPLIT_N_CTX is not bound to a name"
    assert values[0].id == "N_CTX_FLOOR"
