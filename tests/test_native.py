# SPDX-License-Identifier: MIT
"""The native library selector: CPU features, the override, the probe sentinel and the guard."""

from __future__ import annotations

import importlib
import json
import logging
import sys
import typing
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer import hardware, native
from docsummarizer.native import LIB_REASONS, NATIVE_SET_ENV, NativeLoadError, NativeSelection
from docsummarizer.paths import app_data_dir
from tests.test_gpu_guard import _dead_identity

if TYPE_CHECKING:
    from collections.abc import Iterator

_LOG = logging.getLogger(__name__)
_ALL_FEATURES = {"SSE42": True, "AVX2": True, "FMA3": True, "F16C": True, "BMI2": True}


@pytest.fixture(autouse=True)
def _fresh_state() -> Iterator[None]:
    native._reset_native_state()
    hardware._reset_process_state()
    yield
    native._reset_native_state()
    hardware._reset_process_state()


def _fresh(monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty config dir, no override and no state read: a fresh launch."""
    native._reset_native_state()
    hardware._reset_process_state()
    monkeypatch.delenv(NATIVE_SET_ENV, raising=False)
    config = app_data_dir("config")
    for path in config.iterdir():
        path.unlink()
    return config


def _features(monkeypatch: pytest.MonkeyPatch, value: tuple[bool, bool] | None) -> None:
    monkeypatch.setattr(native, "_cpu_features", lambda: value)


def _write(path: Path, identity: tuple[int, float]) -> Path:
    _ = path.write_text(json.dumps({"pid": identity[0], "create_time": identity[1]}), "utf-8")
    return path


def _sentinel(config: Path, identity: tuple[int, float], pid: int | None = None) -> Path:
    return _write(config / f"native-probe-{identity[0] if pid is None else pid}.pending", identity)


def _outcome() -> tuple[str, str]:
    decision = native._decide()
    return decision.set, decision.reason


def test_vocabularies_match_constants() -> None:
    """Catches a ``REASON_*`` constant missing from ``LibReason`` (or an extra one)."""
    reasons = {
        native.REASON_CPU_LACKS_AVX2,
        native.REASON_CPU_FEATURES_UNKNOWN,
        native.REASON_OVERRIDE,
        native.REASON_VULKAN_PROBE_CRASHED,
        native.REASON_GPU_GUARD,
        native.REASON_PROBE_UNWRITABLE,
        native.REASON_VULKAN_LOAD_FAILED,
        native.REASON_VULKAN,
        native.REASON_SOURCE,
    }
    errors = {
        native.ERROR_CPU_LACKS_SSE42,
        native.ERROR_VULKAN_IMPORT_FAILED,
        native.ERROR_AUDIT_FOREIGN_MODULE,
        native.ERROR_IMPORT_FAILED,
        native.ERROR_STAGED_VERSION_MISMATCH,
    }
    load_reasons = typing.get_args(native.NativeLoadReason)
    _LOG.info("reasons: %d, errors: %d", len(LIB_REASONS), len(load_reasons))
    assert LIB_REASONS
    assert load_reasons
    sets = (native.SET_VULKAN, native.SET_CPU, native.SET_LEGACY, native.SET_SOURCE)
    assert typing.get_args(native.LibSet) == sets
    assert set(LIB_REASONS) == reasons
    assert len(LIB_REASONS) == len(reasons)
    assert set(load_reasons) == errors
    hints = typing.get_type_hints(NativeSelection)
    assert hints["set"] is native.LibSet
    assert hints["reason"] is native.LibReason


def test_parse_cpuinfo_flags() -> None:
    full = "processor\t: 0\nflags\t\t: fpu sse4_2 avx2 fma f16c bmi2 lm\nflags\t: none\n"
    assert native._parse_cpuinfo_flags(full) == _ALL_FEATURES
    no_fma = native._parse_cpuinfo_flags("flags\t\t: sse4_2 avx2 f16c bmi2\n")
    assert no_fma == {**_ALL_FEATURES, "FMA3": False}
    assert native._parse_cpuinfo_flags("processor\t: 0\nflagsome: avx2\n") is None


def test_resolve_features() -> None:
    def unread(_: str) -> bool | None:
        return None

    def all_present(_: str) -> bool | None:
        return True

    assert native._resolve_features(_ALL_FEATURES, unread) == (True, True)
    no_avx2 = {key: value for key, value in _ALL_FEATURES.items() if key != "AVX2"}
    assert native._resolve_features(no_avx2, unread) is None
    assert native._resolve_features({}, all_present) == (True, True)
    assert native._resolve_features(None, all_present) == (True, True)
    assert native._resolve_features({**_ALL_FEATURES, "F16C": False}, unread) == (True, False)
    assert native._resolve_features({**_ALL_FEATURES, "SSE42": False}, unread) == (False, True)


def test_cpu_table_beats_zero_pf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the PF/cpuinfo source read first (``§2:104`` as written).

    An older Windows reports 0 for SSE4.2 and AVX2 through the system call
    although the CPU has both; numpy's table must decide.
    """
    _ = _fresh(monkeypatch)
    monkeypatch.setattr(native, "numpy_cpu_table", lambda: _ALL_FEATURES)

    def zero_pf(name: str) -> bool | None:
        return name not in {"SSE42", "AVX2"}

    monkeypatch.setattr(native, "_fallback_feature", zero_pf)
    assert _outcome() == ("vulkan", "vulkan")
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    assert _outcome() == ("cpu", "override")


def test_cpu_table_without_bmi2_key_not_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the PF/cpuinfo source read first (``§2:104`` as written).

    An older numpy has no BMI2 key and the system call cannot tell: that is
    the residual risk of C, never a reason for L.
    """
    _ = _fresh(monkeypatch)
    table = {key: value for key, value in _ALL_FEATURES.items() if key != "BMI2"}
    asked: list[str] = []

    def fallback(name: str) -> bool | None:
        asked.append(name)
        return None

    monkeypatch.setattr(native, "numpy_cpu_table", lambda: table)
    monkeypatch.setattr(native, "_fallback_feature", fallback)
    assert _outcome() == ("vulkan", "vulkan")
    assert asked == ["BMI2"]


def test_numpy_baseline_error_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the PF/cpuinfo source read first (``§2:104`` as written).

    numpy refusing to import on its baseline means ``llama_cpp`` cannot import
    either, so the selector refuses rather than taking L.
    """
    _ = _fresh(monkeypatch)
    real = importlib.import_module

    def baseline_error(name: str, package: str | None = None) -> ModuleType:
        if name == "numpy._core._multiarray_umath":
            raise RuntimeError(name)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", baseline_error)
    with pytest.raises(NativeLoadError) as caught:
        _ = native._decide()
    assert caught.value.reason == "cpu-lacks-sse42"
    assert str(caught.value) == "cpu-lacks-sse42"


def test_numpy_cpu_table_real_and_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    table = native.numpy_cpu_table()
    assert table is not None
    _LOG.info("numpy cpu table: %s", {key: table.get(key) for key in native._CPU_FEATURES})
    assert {"SSE42", "AVX2", "FMA3", "F16C"} <= set(table)
    real = importlib.import_module

    def no_table(name: str, package: str | None = None) -> ModuleType:
        if name == "numpy._core._multiarray_umath":
            return ModuleType(name)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", no_table)
    assert native.numpy_cpu_table() is None

    def no_numpy(name: str, _package: str | None = None) -> ModuleType:
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(importlib, "import_module", no_numpy)
    assert native.numpy_cpu_table() is None


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/cpuinfo")
def test_fallback_feature_reads_cpuinfo(monkeypatch: pytest.MonkeyPatch) -> None:
    flags = native._parse_cpuinfo_flags(Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    assert flags is not None
    assert native._fallback_feature("SSE42") is flags["SSE42"]
    assert native._fallback_feature("AVX512") is None

    def unreadable(self: Path, *_: object, **_kwargs: object) -> str:
        raise PermissionError(self)

    monkeypatch.setattr(Path, "read_text", unreadable)
    assert native._fallback_feature("SSE42") is None


def test_fallback_feature_per_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a wrong ``IsProcessorFeaturePresent`` code or FMA3/F16C asked of Windows."""
    asked: list[int] = []

    def windows_feature(code: int) -> bool | None:
        asked.append(code)
        return True

    monkeypatch.setattr(native, "_windows_feature", windows_feature)
    monkeypatch.setattr(sys, "platform", "win32")
    found = {name: native._fallback_feature(name) for name in native._CPU_FEATURES}
    assert found == {"SSE42": True, "AVX2": True, "FMA3": None, "F16C": None, "BMI2": True}
    assert asked == [38, 40, 60]
    monkeypatch.setattr(sys, "platform", "darwin")
    assert native._fallback_feature("SSE42") is None


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="calls IsProcessorFeaturePresent")
def test_windows_feature_real() -> None:
    assert native._windows_feature(38) is True
    assert native._cpu_features() is not None


def _cpu_rows(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    """Rows 1-3: no SSE4.2 refuses, then L, then the override's C or L."""
    _ = _fresh(monkeypatch)
    _features(monkeypatch, (False, False))
    with pytest.raises(NativeLoadError, match="cpu-lacks-sse42"):
        _ = native._decide()

    _features(monkeypatch, None)
    assert _outcome() == ("legacy", "cpu-features-unknown")
    _features(monkeypatch, (True, False))
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    assert _outcome() == ("legacy", "cpu-lacks-avx2")

    _features(monkeypatch, (True, True))
    monkeypatch.setenv(NATIVE_SET_ENV, "legacy")
    assert _outcome() == ("legacy", "override")
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    assert _outcome() == ("cpu", "override")
    return {1, 2, 3}


def _crash_rows(monkeypatch: pytest.MonkeyPatch, dead: tuple[int, float]) -> set[int]:
    """Rows 4-5: a dead, malformed or foreign-shaped sentinel, then a guard trip."""
    _ = _sentinel(_fresh(monkeypatch), dead)
    assert _outcome() == ("cpu", "vulkan-probe-crashed")
    _ = _sentinel(_fresh(monkeypatch), hardware.process_identity(), pid=1)
    assert _outcome() == ("vulkan", "vulkan")
    _ = (_fresh(monkeypatch) / "native-probe-7.pending").write_text("{", "utf-8")
    assert _outcome() == ("cpu", "vulkan-probe-crashed")
    _ = (_fresh(monkeypatch) / "native-probe-8.pending").write_text('{"pid": "x"}', "utf-8")
    assert _outcome() == ("cpu", "vulkan-probe-crashed")

    marker = {"pid": dead[0], "create_time": dead[1], "device": "Card A"}
    _ = (_fresh(monkeypatch) / f"gpu-inflight-{dead[0]}.json").write_text(json.dumps(marker))
    assert _outcome() == ("cpu", "gpu-guard")
    return {4, 5}


def _unwritable_row(monkeypatch: pytest.MonkeyPatch) -> set[int]:
    """Row 6: the sentinel cannot be written, and no temp file is left."""
    config = _fresh(monkeypatch)

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError(self.name, target.name)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", refuse)
        assert _outcome() == ("cpu", "probe-unwritable")
    assert list(config.iterdir()) == []
    with monkeypatch.context() as patch:
        patch.setattr(native, "_config_dir", lambda: None)
        assert _outcome() == ("cpu", "probe-unwritable")
    return {6}


def _try_vulkan(monkeypatch: pytest.MonkeyPatch, dead: tuple[int, float]) -> None:
    """No row holds: V, with this process's sentinel written."""
    config = _fresh(monkeypatch)
    decision = native._decide()
    assert (decision.set, decision.reason, decision.override_ignored) == ("vulkan", "vulkan", False)
    assert decision.sentinel is not None
    assert [path.name for path in config.iterdir()] == [decision.sentinel.name]
    held = cast("dict[str, object]", json.loads(decision.sentinel.read_text("utf-8")))
    assert (held["pid"], held["create_time"]) == hardware.process_identity()

    _ = _sentinel(_fresh(monkeypatch), dead)
    monkeypatch.setenv(NATIVE_SET_ENV, "vulkan")
    assert _outcome() == ("vulkan", "override")
    _ = _fresh(monkeypatch)
    monkeypatch.setenv(NATIVE_SET_ENV, "bogus")
    decision = native._decide()
    assert (decision.set, decision.reason, decision.override_ignored) == ("vulkan", "vulkan", True)


def test_decide_rows_1_to_6(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a row out of order, an override beating rows 1-2 or a live sentinel read as dead."""
    dead = _dead_identity()
    rows = _cpu_rows(monkeypatch) | _crash_rows(monkeypatch, dead) | _unwritable_row(monkeypatch)
    _try_vulkan(monkeypatch, dead)
    _LOG.info("rows exercised: %d", len(rows))
    assert rows == {1, 2, 3, 4, 5, 6}


def test_rearm_deletes_dead_keeps_live(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = _fresh(monkeypatch)
    dead = _sentinel(config, _dead_identity())
    live = _sentinel(config, hardware.process_identity())
    with caplog.at_level(logging.INFO):
        native.rearm_vulkan_probe()
        native.rearm_vulkan_probe()
    assert sorted(config.iterdir()) == [live]
    assert not dead.exists()
    infos = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Vulkan probe")]
    assert infos == [
        "Vulkan probe re-armed: 1 crash sentinel(s) deleted",
        "Vulkan probe re-armed: 0 crash sentinel(s) deleted",
    ]


def test_rearm_survives_an_undeletable_sentinel(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _fresh(monkeypatch)
    dead = _sentinel(config, _dead_identity())

    def refuse(self: Path, *, missing_ok: bool = False) -> None:
        raise PermissionError(self.name, missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", refuse)
        native.rearm_vulkan_probe()
    assert dead.exists()
    monkeypatch.setattr(native, "_config_dir", lambda: None)
    native.rearm_vulkan_probe()
    assert dead.exists()


def test_config_dir_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(subpath: str) -> Path:
        raise PermissionError(subpath)

    monkeypatch.setattr(native, "app_data_dir", unavailable)
    assert native._config_dir() is None
