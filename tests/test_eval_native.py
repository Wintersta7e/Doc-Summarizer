# SPDX-License-Identifier: MIT
"""The evaluation runner loads llama through the app's library-set selector."""

from __future__ import annotations

import logging
import types
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import hardware, native
from docsummarizer.native import ERROR_IMPORT_FAILED, NativeLoadError, NativeSelection
from eval import run
from tests.gguf_writer import write_model_gguf
from tests.test_eval_runner import _SMOKE_DOCS, _compare_file, _corpus, _gguf

if TYPE_CHECKING:
    from collections.abc import Iterator

_LOG = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _fresh_native() -> Iterator[None]:
    """Each test starts as a fresh process would: no library set selected yet."""
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None
    yield
    native._reset_native_state()
    hardware._reset_process_state()
    run._NATIVE_RUN.selection = None


class _StopError(Exception):
    """Ends a run at the point a test watches."""


def _selection(lib_dir: Path) -> NativeSelection:
    return NativeSelection(
        set="cpu",
        reason="vulkan-probe-crashed",
        lib_dir=lib_dir,
        version="0.3.35",
        modules=(),
        gpu_device_count=0,
        env_set=(),
        gpu_offload=False,
    )


def _recorded(monkeypatch: pytest.MonkeyPatch, events: list[object]) -> None:
    """Record each selection (with its root) and each module load, in order."""
    module = types.ModuleType("llama_cpp")

    def select(set_root: Path | None = None) -> NativeSelection:
        events.append(("select", set_root))
        return _selection(set_root or Path("lib"))

    def load() -> types.ModuleType:
        events.append("load")
        return module

    monkeypatch.setattr(native, "select_native", select)
    monkeypatch.setattr(native, "load_llama_cpp", load)


def _never_select(set_root: Path | None = None) -> NoReturn:
    pytest.fail(f"selected a library set from {set_root}")


def test_runner_passes_native_root_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Catches a runner that loads llama before selecting, or selects again per use."""
    events: list[object] = []
    _recorded(monkeypatch, events)
    argv = ["--checks", "inspect", "--native-root", str(tmp_path)]
    args = run.build_parser().parse_args(argv, run.EvalArgs())
    assert args.native_root == tmp_path
    for _ in range(2):
        _ = run._llama(args)
    assert events == [("select", tmp_path), "load", "load"]


def test_no_llama_commands_never_select(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a command that reads results files yet loads llama to do it."""
    monkeypatch.setattr(native, "select_native", _never_select)
    results = _compare_file(tmp_path / "b.jsonl")
    code = run.main(["--eval-dir", str(tmp_path), "--compare", str(results), str(results)])
    _LOG.info("%s", capsys.readouterr().out)
    assert code == 0


def test_model_load_selects_before_construction(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both model-load paths select the set before the summarizer is built."""
    events: list[object] = []
    _recorded(monkeypatch, events)

    def build(*_args: object, **_kwargs: object) -> NoReturn:
        events.append("build")
        raise _StopError

    monkeypatch.setattr(run, "build_summarizer", build)
    model = _gguf(tmp_path)
    eval_dir = _corpus(tmp_path / "eval", _SMOKE_DOCS)
    root = tmp_path / "native"
    loads = (
        ["--checks", "runstats"],
        ["--tier", "smoke", "--case", "zh-lit-m", "--n-ctx", "4096"],
    )
    for argv in loads:
        events.clear()
        run._NATIVE_RUN.selection = None
        common = ["--eval-dir", str(eval_dir), "--model", str(model), "--native-root", str(root)]
        with pytest.raises(_StopError):
            _ = run.main([*common, *argv])
        assert events == [("select", root), "load", "build"], argv


def test_inspect_render_on_native_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A set that cannot load leaves the template unchecked; the inspection still runs."""

    def refuse(set_root: Path | None = None) -> NoReturn:
        _LOG.info("refusing %s", set_root)
        raise NativeLoadError(ERROR_IMPORT_FAILED)

    monkeypatch.setattr(native, "select_native", refuse)
    model = write_model_gguf(tmp_path / "unlisted.gguf", chat_template="shape:ok")
    code = run.main(["--eval-dir", str(tmp_path), "--checks", "inspect", "--model", str(model)])
    out = capsys.readouterr().out
    _LOG.info("%s", out)
    assert "render: not checked (llama_cpp not installed)" in out
    assert "catalog: not a catalog file" in out
    assert code == 0
