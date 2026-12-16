# SPDX-License-Identifier: MIT
"""The packaged app's self-test: its report, and its dispatch before Qt."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast

from docsummarizer import native, selftest

if TYPE_CHECKING:
    import pytest

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]
_FULL_TABLE = {"SSE42": True, "AVX2": True, "FMA3": True, "F16C": True, "BMI2": True}


def _fake_native(monkeypatch: pytest.MonkeyPatch, lib_dir: Path, version: str = "0.3.35") -> None:
    selection = native.NativeSelection(
        set=native.SET_CPU,
        reason=native.REASON_CPU_LACKS_AVX2,
        lib_dir=lib_dir,
        version=version,
        modules=(lib_dir / "libllama.so", Path("/usr/lib/libvulkan.so.1")),
        gpu_device_count=0,
        env_set=(),
        gpu_offload=False,
    )
    module = cast("ModuleType", cast("object", SimpleNamespace(__version__=version)))
    monkeypatch.setattr(native, "select_native", lambda: selection)
    monkeypatch.setattr(native, "load_llama_cpp", lambda: module)
    monkeypatch.setattr(native, "numpy_cpu_table", lambda: _FULL_TABLE)
    monkeypatch.setenv(selftest.LLAMA_CPP_ENV, "0.3.35")
    monkeypatch.setenv(selftest.APP_VERSION_ENV, importlib.metadata.version("docsummarizer"))


def _report(path: Path) -> dict[str, dict[str, dict[str, object]]]:
    text = path.read_text(encoding="utf-8")
    _LOG.info("report: %s", text)
    return cast("dict[str, dict[str, dict[str, object]]]", json.loads(text))


def test_self_test_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a failing check not failing the run, or the report not written after one.

    Mutation: a ``cpu_table`` check that accepts any table passes numpy 2.2's
    table without ``BMI2``.
    """
    _fake_native(monkeypatch, tmp_path / "lib")
    report = tmp_path / "ok" / "report.json"
    assert selftest.main(report) == 0
    checks = _report(report)["checks"]
    assert sorted(checks) == sorted(
        ["native", "llama_cpp", "app_version", "language", "modules", "cpu_table"]
    )
    assert all(check["ok"] is True for check in checks.values())
    assert checks["language"]["language"] == "German"
    assert checks["modules"]["failures"] == []
    assert "docsummarizer.selftest" in cast("list[str]", checks["modules"]["found"])
    assert checks["native"]["foreign"] == 0
    assert checks["cpu_table"]["keys"] == list(_FULL_TABLE)

    monkeypatch.setenv(selftest.LLAMA_CPP_ENV, "0.3.34")
    wrong = tmp_path / "wrong.json"
    assert selftest.main(wrong) == 1
    assert _report(wrong)["checks"]["llama_cpp"]["ok"] is False
    monkeypatch.delenv(selftest.LLAMA_CPP_ENV)
    unset = tmp_path / "unset.json"
    assert selftest.main(unset) == 1
    assert "expected value not supplied" in str(_report(unset)["checks"]["llama_cpp"]["error"])
    monkeypatch.setenv(selftest.LLAMA_CPP_ENV, "0.3.35")

    no_bmi2 = {key: value for key, value in _FULL_TABLE.items() if key != "BMI2"}
    monkeypatch.setattr(native, "numpy_cpu_table", lambda: no_bmi2)
    old_numpy = tmp_path / "old-numpy.json"
    assert selftest.main(old_numpy) == 1
    assert _report(old_numpy)["checks"]["cpu_table"]["ok"] is False
    monkeypatch.setattr(native, "numpy_cpu_table", lambda: _FULL_TABLE)

    real_import = importlib.import_module

    def broken(name: str, package: str | None = None) -> ModuleType:
        if name == "docsummarizer.gguf":
            message = "stand-in import failure"
            raise ImportError(message)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", broken)
    one_broken = tmp_path / "broken.json"
    assert selftest.main(one_broken) == 1
    modules = _report(one_broken)["checks"]["modules"]
    assert modules["failures"] == [{"module": "docsummarizer.gguf", "error": "ImportError"}]


def test_native_check_counts_foreign_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a ggml library mapped from outside the set dir passing the self-test."""
    _fake_native(monkeypatch, tmp_path / "lib")
    selection = native.select_native()
    stray = dataclasses.replace(selection, modules=(*selection.modules, tmp_path / "libggml.so.0"))
    monkeypatch.setattr(native, "select_native", lambda: stray)
    report = tmp_path / "report.json"
    assert selftest.main(report) == 1
    check = _report(report)["checks"]["native"]
    assert check["ok"] is False
    assert check["foreign"] == 1


def test_raising_check_fails_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches one check's exception stopping the report or failing the other checks."""
    _fake_native(monkeypatch, tmp_path / "lib")

    def refuse() -> native.NativeSelection:
        raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)

    monkeypatch.setattr(native, "select_native", refuse)
    report = tmp_path / "report.json"
    assert selftest.main(report) == 1
    checks = _report(report)["checks"]
    assert checks["native"] == {"ok": False, "error": "NativeLoadError: import-failed"}
    assert [name for name, check in checks.items() if check["ok"] is not True] == ["native"]


def test_dispatch_runs_before_qt(tmp_path: Path) -> None:
    """AC-P1-2-14: the self-test runs before ``run.py`` imports Qt.

    Mutation: moving the dispatch below the Qt import makes the child fail on
    the blocked ``PySide6`` import with no report written.
    """
    report = tmp_path / "r.json"
    child = (
        "import sys, runpy; sys.modules['PySide6'] = None; "
        "runpy.run_path('run.py', run_name='__main__')"
    )
    result = subprocess.run(
        [sys.executable, "-c", child],
        cwd=_REPO,
        env={**os.environ, selftest.SELF_TEST_ENV: str(report)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    _LOG.info("exit %s; stderr: %s", result.returncode, result.stderr)
    assert result.returncode in {0, 1}
    assert "PySide6" not in result.stderr
    assert set(_report(report)) == {"ok", "checks"}
