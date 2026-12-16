# SPDX-License-Identifier: MIT
"""The native library selector: CPU features, the override, the probe sentinel and the guard."""

from __future__ import annotations

import ctypes
import ctypes.util
import importlib
import importlib.metadata
import json
import logging
import os
import sys
import typing
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast, final

import pytest

from docsummarizer import hardware, logger, native
from docsummarizer.native import (
    LIB_REASONS,
    LLAMA_LIB_NAME,
    NATIVE_LOG_PREFIX,
    NATIVE_SET_ENV,
    NativeLoadError,
    NativeSelection,
    load_llama_cpp,
    select_native,
)
from docsummarizer.paths import app_data_dir
from tests.test_gpu_guard import _dead_identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_LOG = logging.getLogger(__name__)
_ALL_FEATURES = {"SSE42": True, "AVX2": True, "FMA3": True, "F16C": True, "BMI2": True}
_LIB_PATH = "LLAMA_CPP_LIB_PATH"
# The longest loader or ggml text a log line carries.
_CAPPED = 512
# The variables the native line names when set, in its order.
_NATIVE_ENV = [
    _LIB_PATH,
    "MTMD_CPP_LIB",
    "CUDA_PATH",
    "HIP_PATH",
    "GGML_VK_VISIBLE_DEVICES",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    NATIVE_SET_ENV,
]


@pytest.fixture(autouse=True)
def _fresh_state() -> Iterator[None]:
    native._reset_native_state()
    hardware._reset_process_state()
    yield
    native._reset_native_state()
    hardware._reset_process_state()


@pytest.fixture(autouse=True)
def _no_native_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """None of the native variables set; whatever the selector sets is undone after."""
    for name in _NATIVE_ENV:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def _fresh(monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty config dir, no override and no state read: a fresh launch."""
    native._reset_native_state()
    hardware._reset_process_state()
    monkeypatch.delenv(NATIVE_SET_ENV, raising=False)
    monkeypatch.delenv(_LIB_PATH, raising=False)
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


@final
class _Runtime:
    """Recording stand-ins for the selector's library, import and enumeration seams."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
        self.root = root
        self.source_lib = root.parent / "site" / "llama_cpp" / "lib"
        self.loads: list[Path] = []
        self.imports = 0
        self.counts: list[Path] = []
        self.fail_load: set[str] = set()
        self.import_error: Exception | None = None
        self.count_error: Exception | None = None
        self.installed: str | None = "0.3.35"
        self.extra_maps: list[Path] = []
        fake = SimpleNamespace(
            __version__="0.3.35",
            __file__=str(self.source_lib.parent / "__init__.py"),
            llama_supports_gpu_offload=lambda: True,
        )
        self.module = cast("ModuleType", cast("object", fake))
        monkeypatch.setattr(native, "_load_library", self.load)
        monkeypatch.setattr(native, "_import_llama_cpp", self.import_llama)
        monkeypatch.setattr(native, "_count_gpu_devices", self.count)
        monkeypatch.setattr(native, "_loaded_module_paths", self.maps)
        monkeypatch.setattr(native, "_installed_version", lambda: self.installed)

    def calls(self) -> tuple[int, int, int]:
        return len(self.loads), self.imports, len(self.counts)

    def load(self, path: Path) -> object:
        self.loads.append(path)
        if path.parent.name in self.fail_load:
            raise OSError(path.name)
        return object()

    def import_llama(self) -> ModuleType:
        self.imports += 1
        if self.import_error is not None:
            raise self.import_error
        return self.module

    def count(self, lib_dir: Path) -> int:
        self.counts.append(lib_dir)
        if self.count_error is not None:
            raise self.count_error
        return 2

    def maps(self) -> list[Path]:
        lib_dir = Path(os.environ.get(_LIB_PATH, str(self.source_lib)))
        return [lib_dir / "libllama.so", lib_dir / "libggml.so.0", *self.extra_maps]


@pytest.fixture
def runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Runtime:
    """A staged root whose version record matches the installed fake."""
    root = tmp_path / "native"
    for name in ("lib_vulkan", "lib", "lib_legacy"):
        (root / name).mkdir(parents=True)
    _ = (root / "native-version.txt").write_text("0.3.35\n", "utf-8")
    _features(monkeypatch, (True, True))
    return _Runtime(monkeypatch, root)


def _picked(set_root: Path | None) -> tuple[str, str]:
    selection = select_native(set_root)
    return selection.set, selection.reason


def _sentinels(config: Path) -> list[Path]:
    return sorted(config.glob("native-probe-*.pending"))


def _native_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    return [
        cast("dict[str, object]", json.loads(r.getMessage().removeprefix(NATIVE_LOG_PREFIX)))
        for r in caplog.records
        if r.getMessage().startswith(NATIVE_LOG_PREFIX)
    ]


def _select_rows_1_to_6(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, dead: tuple[int, float]
) -> set[int]:
    root = runtime.root
    _ = _fresh(monkeypatch)
    _features(monkeypatch, (False, False))
    with pytest.raises(NativeLoadError, match="cpu-lacks-sse42"):
        _ = select_native(root)
    _ = _fresh(monkeypatch)
    _features(monkeypatch, None)
    assert _picked(root) == ("legacy", "cpu-features-unknown")
    assert select_native().lib_dir == root / "lib_legacy"
    _features(monkeypatch, (True, True))
    _ = _fresh(monkeypatch)
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    assert _picked(root) == ("cpu", "override")
    _ = _sentinel(_fresh(monkeypatch), dead)
    assert _picked(root) == ("cpu", "vulkan-probe-crashed")
    marker = {"pid": dead[0], "create_time": dead[1], "device": "Card A"}
    _ = (_fresh(monkeypatch) / f"gpu-inflight-{dead[0]}.json").write_text(json.dumps(marker))
    assert _picked(root) == ("cpu", "gpu-guard")
    _ = _fresh(monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(native, "_config_dir", lambda: None)
        assert _picked(root) == ("cpu", "probe-unwritable")
    return {1, 2, 3, 4, 5, 6}


def _select_rows_7_8(monkeypatch: pytest.MonkeyPatch, runtime: _Runtime) -> set[int]:
    root = runtime.root
    config = _fresh(monkeypatch)
    runtime.fail_load = {"lib_vulkan"}
    runtime.loads.clear()
    selection = select_native(root)
    assert (selection.set, selection.reason, selection.gpu_device_count) == (
        "cpu",
        "vulkan-load-failed",
        0,
    )
    assert runtime.loads == [root / "lib_vulkan" / LLAMA_LIB_NAME, root / "lib" / LLAMA_LIB_NAME]
    assert (selection.lib_dir, os.environ[_LIB_PATH]) == (root / "lib", str(root / "lib"))
    assert _sentinels(config) == []
    runtime.fail_load = set()
    config = _fresh(monkeypatch)
    selection = select_native(root)
    assert (selection.set, selection.reason, selection.gpu_device_count) == ("vulkan", "vulkan", 2)
    assert runtime.counts[-1] == selection.lib_dir == root / "lib_vulkan"
    vulkan = root / "lib_vulkan"
    assert selection.modules == (vulkan / "libllama.so", vulkan / "libggml.so.0")
    assert _sentinels(config) == []
    return {7, 8}


def _select_failures(monkeypatch: pytest.MonkeyPatch, runtime: _Runtime) -> None:
    root = runtime.root
    config = _fresh(monkeypatch)
    runtime.import_error = ImportError("llama_cpp")
    with pytest.raises(NativeLoadError, match="vulkan-import-failed"):
        _ = select_native(root)
    _LOG.info("sentinel kept: %s", bool(_sentinels(config)))
    assert len(_sentinels(config)) == 1
    config = _fresh(monkeypatch)
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    runtime.loads.clear()
    with pytest.raises(NativeLoadError, match="import-failed"):
        _ = select_native(root)
    assert runtime.loads == [root / "lib" / LLAMA_LIB_NAME]
    runtime.import_error = None
    config = _fresh(monkeypatch)
    runtime.count_error = AttributeError("ggml_backend_dev_count")
    with pytest.raises(NativeLoadError, match="vulkan-import-failed"):
        _ = select_native(root)
    assert len(_sentinels(config)) == 1
    runtime.count_error = None
    _ = _fresh(monkeypatch)
    monkeypatch.setenv(NATIVE_SET_ENV, "legacy")
    runtime.fail_load = {"lib_legacy"}
    imports = runtime.imports
    with pytest.raises(NativeLoadError, match="import-failed"):
        _ = select_native(root)
    assert runtime.imports == imports
    runtime.fail_load = set()


def _frozen_mode(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    _ = _fresh(monkeypatch)
    bundle = runtime.root.parent / "bundle"
    inherited = str(runtime.root.parent / "inherited")
    monkeypatch.setenv(_LIB_PATH, inherited)
    caplog.clear()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "frozen", True, raising=False)
        patch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
        assert _picked(None) == ("vulkan", "vulkan")
    assert select_native().lib_dir == bundle / "llama_cpp" / "lib_vulkan"
    assert os.environ[_LIB_PATH] == str(bundle / "llama_cpp" / "lib_vulkan")
    assert [line["lib_path_overwritten"] for line in _native_lines(caplog)] == [True]


def _source_mode(
    monkeypatch: pytest.MonkeyPatch,
    runtime: _Runtime,
    dead: tuple[int, float],
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = _fresh(monkeypatch)
    inherited = runtime.root.parent / "custom-lib"
    monkeypatch.setenv(_LIB_PATH, str(inherited))
    monkeypatch.setenv(NATIVE_SET_ENV, "legacy")
    runtime.loads.clear()
    selection = select_native()
    assert (selection.set, selection.reason, selection.lib_dir) == ("source", "source", inherited)
    assert (os.environ[_LIB_PATH], runtime.loads) == (str(inherited), [])
    assert selection.env_set == (_LIB_PATH, NATIVE_SET_ENV)
    config = _fresh(monkeypatch)
    marker = {"pid": dead[0], "create_time": dead[1], "device": "Card A"}
    _ = (config / f"gpu-inflight-{dead[0]}.json").write_text(json.dumps(marker))
    runtime.count_error = OSError("libggml.so.0")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        selection = select_native()
    runtime.count_error = None
    assert (selection.set, selection.reason) == ("source", "gpu-guard")
    assert (selection.lib_dir, selection.gpu_device_count) == (runtime.source_lib, 0)
    assert "native-selection enumeration failed: OSError: libggml.so.0" in caplog.text


def test_decision_table_all_rows(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    """Catches a crashed-probe sentinel deleted too early or a second set tried in one process."""
    dead = _dead_identity()
    rows = _select_rows_1_to_6(monkeypatch, runtime, dead) | _select_rows_7_8(monkeypatch, runtime)
    _select_failures(monkeypatch, runtime)
    _frozen_mode(monkeypatch, runtime, caplog)
    _source_mode(monkeypatch, runtime, dead, caplog)
    _LOG.info("rows exercised: %d", len(rows))
    assert rows == {1, 2, 3, 4, 5, 6, 7, 8}


def test_staged_version_mismatch_refused(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    """Catches a staged set loaded under another llama-cpp-python's Python layer (R30)."""
    record = runtime.root / "native-version.txt"
    config = app_data_dir("config")
    warnings: list[str] = []
    for case in ("older", "none", "missing", "empty", "directory"):
        _ = _fresh(monkeypatch)
        runtime.installed = {"older": "0.3.34", "none": None}.get(case, "0.3.35")
        record.unlink(missing_ok=True)
        if case == "directory":
            record.mkdir()
        elif case != "missing":
            _ = record.write_text("" if case == "empty" else "0.3.35\n", "utf-8")
        caplog.clear()
        with pytest.raises(NativeLoadError, match="staged-version-mismatch"):
            _ = select_native(runtime.root)
        warnings += [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert runtime.calls() == (0, 0, 0)
        assert _sentinels(config) == []
    _LOG.info("staged refusals: %s", warnings)
    assert len(set(warnings)) == len(warnings) == 5


def test_audit_refuses_foreign_module(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, tmp_path: Path
) -> None:
    """Catches a ggml library from another directory passing as the chosen set's."""
    elsewhere = tmp_path / "elsewhere"
    runtime.extra_maps = [elsewhere / "libggml-base.so.0"]
    with pytest.raises(NativeLoadError, match="audit-foreign-module"):
        _ = select_native(runtime.root)
    _ = _fresh(monkeypatch)
    runtime.extra_maps = [elsewhere / "vulkan-1.dll", elsewhere / "libgomp.so.1"]
    selection = select_native(runtime.root)
    assert selection.modules[-1] == elsewhere / "vulkan-1.dll"
    assert len(selection.modules) == 3


def test_native_line_names_not_values(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    """Catches an environment value (a path, a device list) written into the app log."""
    for name in _NATIVE_ENV:
        monkeypatch.setenv(name, "VALUE-MUST-NOT-APPEAR")
    with caplog.at_level(logging.INFO):
        selection = select_native(runtime.root)
    lines = _native_lines(caplog)
    assert len(lines) == 1
    assert lines[0] == {
        "set": "vulkan",
        "reason": "vulkan",
        "version": "0.3.35",
        "lib_dir": str(runtime.root / "lib_vulkan"),
        "module_count": 2,
        "modules": [str(path) for path in selection.modules],
        "gpu_device_count": 2,
        "gpu_offload": True,
        "env_set": _NATIVE_ENV,
        "lib_path_overwritten": True,
        "override_ignored": True,
        "error": None,
    }
    assert "VALUE-MUST-NOT-APPEAR" not in caplog.text


def _failure_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]


def test_native_line_carries_loader_error(
    monkeypatch: pytest.MonkeyPatch,
    runtime: _Runtime,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """AC-P1-2-5: catches a load failure logged by its reason without the loader's own text."""
    procedure = "[WinError 127] The specified procedure could not be found"

    def load(path: Path) -> object:
        if path.parent.name == "lib_vulkan":
            raise OSError(procedure)
        return runtime.load(path)

    monkeypatch.setattr(native, "_load_library", load)
    with caplog.at_level(logging.INFO):
        assert _picked(runtime.root) == ("cpu", "vulkan-load-failed")
    assert [line["error"] for line in _native_lines(caplog)] == [f"OSError: {procedure}"]

    _ = _fresh(monkeypatch)
    monkeypatch.setenv(NATIVE_SET_ENV, "cpu")
    runtime.import_error = ImportError("missing symbol")
    caplog.clear()
    with pytest.raises(NativeLoadError, match="import-failed"):
        _ = select_native(runtime.root)
    failed = "native-selection failed: import-failed error=ImportError: missing symbol"
    assert _failure_lines(caplog) == [failed]

    _ = _fresh(monkeypatch)
    runtime.import_error = None
    elsewhere = tmp_path / "elsewhere"
    runtime.extra_maps = [elsewhere / "libggml-base.so.0", elsewhere / "libllama.so"]
    caplog.clear()
    with pytest.raises(NativeLoadError, match="audit-foreign-module"):
        _ = select_native(runtime.root)
    foreign = ", ".join(str(path) for path in runtime.extra_maps)
    assert _failure_lines(caplog) == [
        f"native-selection failed: audit-foreign-module path={foreign}"
    ]

    _ = _fresh(monkeypatch)
    runtime.extra_maps = []
    runtime.count_error = AttributeError("ggml_backend_dev_count\n" + "y" * 600)
    caplog.clear()
    assert select_native().gpu_device_count == 0
    prefix = "native-selection enumeration failed: "
    error = ("AttributeError: ggml_backend_dev_count\\n" + "y" * 600)[:_CAPPED]
    enumeration = [r.getMessage() for r in caplog.records if r.getMessage().startswith(prefix)]
    assert enumeration == [prefix + error]


def _ggml_records(
    forward: Callable[[int, bytes | None, int | None], None],
    caplog: pytest.LogCaptureFixture,
    level: int,
    text: bytes | None,
) -> list[tuple[int, str]]:
    caplog.clear()
    forward(level, text, None)
    return [(r.levelno, r.getMessage()) for r in caplog.records]


def test_ggml_log_forwarding(
    monkeypatch: pytest.MonkeyPatch, runtime: _Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    """AC-P1-2-5: catches llama.cpp text forging app-log lines, or its errors dropped.

    Mutations: forwarding unescaped text adds two lines for the forged record;
    the binding's own level table (4 is INFO there) drops the error.
    """
    installs: list[tuple[object, int]] = []

    def log_set(callback: object, _user_data: object) -> None:
        installs.append((callback, len(runtime.counts)))

    callback_type = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)
    monkeypatch.setattr(runtime.module, "llama_log_callback", callback_type, raising=False)
    monkeypatch.setattr(runtime.module, "llama_log_set", log_set, raising=False)
    caplog.clear()
    _ = select_native(runtime.root)
    assert "ggml log forwarding unavailable" not in caplog.text
    assert [counted for _, counted in installs] == [0]
    forward = cast("Callable[[int, bytes | None, int | None], None]", installs[0][0])

    handler = logger.get_logger().handlers[0]
    assert isinstance(handler, logging.FileHandler)
    log_file = Path(handler.baseFilename)
    before = log_file.read_bytes().count(b"\n")
    forged = b"x\n2026-01-01 00:00:00 | INFO     | forged"
    records = _ggml_records(forward, caplog, 4, forged)
    assert log_file.read_bytes().count(b"\n") == before + 1
    assert records == [(logging.ERROR, "ggml: x\\n2026-01-01 00:00:00 | INFO     | forged")]

    assert _ggml_records(forward, caplog, 2, b"info\n") == []
    assert _ggml_records(forward, caplog, 1, b"debug\n") == []
    assert _ggml_records(forward, caplog, 3, b"warn\n") == [(logging.WARNING, "ggml: warn")]
    _ = _ggml_records(forward, caplog, 4, b"error\n")
    assert _ggml_records(forward, caplog, 5, b"more\n") == [(logging.ERROR, "ggml (cont): more")]
    _ = _ggml_records(forward, caplog, 2, b"info\n")
    assert _ggml_records(forward, caplog, 5, b"more\n") == []
    long = _ggml_records(forward, caplog, 3, b"a" * 600)
    assert long == [(logging.WARNING, "ggml: " + "a" * _CAPPED)]
    assert _ggml_records(forward, caplog, 3, b"\x1b[31m") == [(logging.WARNING, "ggml: \\x1b[31m")]
    # A C string ends at NUL, so \x01 is the lowest control ggml can send.
    controls = _ggml_records(forward, caplog, 3, "a\rb\tc\x01d\x1fe\x7ff é".encode())
    assert controls == [(logging.WARNING, "ggml: a\\rb\\tc\\x01d\\x1fe\\x7ff é")]
    assert _ggml_records(forward, caplog, 3, b"\n") == []
    assert _ggml_records(forward, caplog, 3, None) == []

    def unwritable(_message: str) -> None:
        raise OSError(_message)

    unraisable: list[object] = []
    with monkeypatch.context() as patch:
        patch.setattr(sys, "unraisablehook", unraisable.append)
        patch.setattr(native, "log_error", unwritable)
        assert _ggml_records(forward, caplog, 4, b"lost\n") == []
    assert unraisable == []

    _ = _fresh(monkeypatch)
    monkeypatch.delattr(runtime.module, "llama_log_set")
    caplog.clear()
    assert _picked(runtime.root) == ("vulkan", "vulkan")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == ["ggml log forwarding unavailable"]
    assert len(installs) == 1


def test_cached_and_never_retried(
    monkeypatch: pytest.MonkeyPatch,
    runtime: _Runtime,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Catches a second set loaded after a failure, or a root switched mid-process."""
    first = select_native(runtime.root)
    assert select_native(runtime.root) is first
    assert select_native() is first
    assert load_llama_cpp() is runtime.module
    with pytest.raises(ValueError, match="already selected"):
        _ = select_native(tmp_path / "other")

    _ = _fresh(monkeypatch)
    runtime.import_error = ImportError("llama_cpp")
    with pytest.raises(NativeLoadError) as failed:
        _ = select_native(runtime.root)
    calls = runtime.calls()
    with pytest.raises(NativeLoadError) as again:
        _ = load_llama_cpp()
    assert again.value is failed.value
    assert runtime.calls() == calls
    with pytest.raises(ValueError, match="already selected"):
        _ = select_native(tmp_path / "other")
    failures = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert failures == [
        "native-selection failed: vulkan-import-failed error=ImportError: llama_cpp"
    ]

    _ = _fresh(monkeypatch)
    runtime.import_error = None
    source = select_native()
    assert source.set == "source"
    with pytest.raises(ValueError, match="already selected"):
        _ = select_native(runtime.root)


@final
class _Devices:
    """ggml's device API over a CPU, a GPU, an integrated GPU and an accelerator."""

    types = (0, 1, 2, 3)

    def count(self) -> int:
        return len(self.types)

    def kind(self, index: int) -> int:
        return self.types[index]

    def name(self, index: int) -> str:
        return f"Device {index}"

    def description(self, index: int) -> str:
        return f"Card {index}"

    def memory(self, index: int) -> tuple[int, int]:
        return index, 2 * index

    def device_id(self, index: int) -> str | None:
        return None if index else "0000:01:00.0"


def test_gpu_count_matches_hardware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Catches the selector counting device types the hardware report leaves out."""
    devices = _Devices()

    def bind(_: Path) -> hardware.DeviceApi:
        return devices

    monkeypatch.setattr(hardware, "ggml_devices", bind)
    report = hardware.detect_hardware(
        lib_set="vulkan",
        lib_reason="vulkan",
        lib_dir=tmp_path,
        gpu_device_count=1,
        device_api=bind,
    )
    assert native._count_gpu_devices(tmp_path) == len(report.gpus) == 2


def test_parse_proc_maps() -> None:
    maps = (
        "55d0c0000000-55d0c0001000 r--p 00000000 08:01 131 /usr/bin/python3.12\n"
        "7f0000000000-7f0000001000 r-xp 00001000 08:01 200 /opt/set/libggml.so.0\n"
        "7f0000001000-7f0000002000 r--p 00002000 08:01 200 /opt/set/libggml.so.0\n"
        "7f0000002000-7f0000003000 rw-p 00000000 00:00 0 \n"
        "7f0000003000-7f0000004000 rw-p 00000000 00:00 0                  [heap]\n"
        "7f0000004000-7f0000005000 r--p 00000000 08:01 300 /opt/a set/libllama.so\n"
    )
    assert native._parse_proc_maps(maps) == [
        Path("/usr/bin/python3.12"),
        Path("/opt/set/libggml.so.0"),
        Path("/opt/a set/libllama.so"),
    ]


def test_seams_reach_the_system(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(OSError, match="missing"):
        _ = native._load_library(tmp_path / "missing" / LLAMA_LIB_NAME)
    asked: list[str] = []

    def import_module(name: str, _package: str | None = None) -> ModuleType:
        asked.append(name)
        return ModuleType(name)

    monkeypatch.setattr(importlib, "import_module", import_module)
    assert native._import_llama_cpp().__name__ == "llama_cpp"
    assert asked == ["llama_cpp"]

    def not_installed(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", not_installed)
    assert native._installed_version() is None

    def installed(name: str) -> str:
        return f"{name} 0.3.35"

    monkeypatch.setattr(importlib.metadata, "version", installed)
    assert native._installed_version() == "llama-cpp-python 0.3.35"
    monkeypatch.setattr(sys, "platform", "darwin")
    assert native._loaded_module_paths() == []


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc/self/maps")
def test_linux_maps_real() -> None:
    name = ctypes.util.find_library("m")
    if name is None:
        pytest.skip("no libm to map")
    _ = ctypes.CDLL(name)
    assert any(path.name.startswith("libm") for path in native._loaded_module_paths())


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="enumerates this process's modules")
def test_windows_seams_real() -> None:
    assert native._cpu_features() is not None
    names = [path.name.lower() for path in native._loaded_module_paths()]
    _LOG.info("modules: %d", len(names))
    assert any(name.startswith("python3") and name.endswith(".dll") for name in names)
