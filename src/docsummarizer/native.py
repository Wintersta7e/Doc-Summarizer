# SPDX-License-Identifier: MIT
"""The llama.cpp library set, chosen before ``llama_cpp`` is imported.

This is the only module that imports ``llama_cpp``, by name and inside a
function, never at module level. A built app ships three library sets: V
(Vulkan), C (CPU, AVX2) and L (SSE4.2). One is chosen from the CPU's features,
an override, a per-process probe sentinel and the GPU crash guard, and only
that one is ever loaded in a process.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
import threading
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

from docsummarizer import __version__, hardware
from docsummarizer.logger import log_info
from docsummarizer.paths import app_data_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

LibSet = Literal["vulkan", "cpu", "legacy", "source"]
LibReason = Literal[
    "cpu-lacks-avx2",
    "cpu-features-unknown",
    "override",
    "vulkan-probe-crashed",
    "gpu-guard",
    "probe-unwritable",
    "vulkan-load-failed",
    "vulkan",
    "source",
]
NativeLoadReason = Literal[
    "cpu-lacks-sse42",
    "vulkan-import-failed",
    "audit-foreign-module",
    "import-failed",
    "staged-version-mismatch",
]
LIB_REASONS: tuple[LibReason, ...] = typing.get_args(LibReason)

SET_VULKAN: Final[LibSet] = "vulkan"
SET_CPU: Final[LibSet] = "cpu"
SET_LEGACY: Final[LibSet] = "legacy"
SET_SOURCE: Final[LibSet] = "source"

REASON_CPU_LACKS_AVX2: Final[LibReason] = "cpu-lacks-avx2"
REASON_CPU_FEATURES_UNKNOWN: Final[LibReason] = "cpu-features-unknown"
REASON_OVERRIDE: Final[LibReason] = "override"
REASON_VULKAN_PROBE_CRASHED: Final[LibReason] = "vulkan-probe-crashed"
REASON_GPU_GUARD: Final[LibReason] = "gpu-guard"
REASON_PROBE_UNWRITABLE: Final[LibReason] = "probe-unwritable"
REASON_VULKAN_LOAD_FAILED: Final[LibReason] = "vulkan-load-failed"
REASON_VULKAN: Final[LibReason] = "vulkan"
REASON_SOURCE: Final[LibReason] = "source"

ERROR_CPU_LACKS_SSE42: Final[NativeLoadReason] = "cpu-lacks-sse42"
ERROR_VULKAN_IMPORT_FAILED: Final[NativeLoadReason] = "vulkan-import-failed"
ERROR_AUDIT_FOREIGN_MODULE: Final[NativeLoadReason] = "audit-foreign-module"
ERROR_IMPORT_FAILED: Final[NativeLoadReason] = "import-failed"
ERROR_STAGED_VERSION_MISMATCH: Final[NativeLoadReason] = "staged-version-mismatch"

# The directory of each set, under the bundle's or a staged root's llama_cpp dir.
SET_DIRS: Final[dict[LibSet, str]] = {
    SET_VULKAN: "lib_vulkan",
    SET_CPU: "lib",
    SET_LEGACY: "lib_legacy",
}
VERSION_RECORD: Final = "native-version.txt"
NATIVE_SET_ENV: Final = "DOCSUMMARIZER_NATIVE_SET"
NATIVE_LOG_PREFIX: Final = "native-selection "
LLAMA_LIB_NAME: Final = "llama.dll" if sys.platform == "win32" else "libllama.so"

# The values the override may name; anything else is ignored.
_OVERRIDES: Final[dict[str, LibSet]] = {name: name for name in SET_DIRS}


class NativeLoadError(RuntimeError):
    """No library set can be loaded in this process.

    Attributes:
        reason: Why, one of the ``ERROR_*`` values.
    """

    def __init__(self, reason: NativeLoadReason) -> None:
        """Record the reason, which is also the message."""
        super().__init__(reason)
        self.reason: NativeLoadReason = reason


@dataclass(frozen=True)
class NativeSelection:
    """The library set this process loaded and what it found there.

    Attributes:
        set: The set loaded.
        reason: Why that set.
        lib_dir: The directory it was loaded from.
        version: The loaded llama-cpp-python version.
        modules: The ggml, llama and Vulkan modules mapped after the load.
        gpu_device_count: The GPUs the set enumerated; 0 for a CPU set.
        env_set: The names of the native environment variables that were set.
        gpu_offload: Whether the loaded library can offload to a GPU.
    """

    set: LibSet
    reason: LibReason
    lib_dir: Path
    version: str
    modules: tuple[Path, ...]
    gpu_device_count: int
    env_set: tuple[str, ...]
    gpu_offload: bool


# CPU features, by numpy's names for them.
_CPU_FEATURES: Final = ("SSE42", "AVX2", "FMA3", "F16C", "BMI2")
_AVX2_CLASS: Final = ("FMA3", "F16C", "BMI2")
_CPUINFO_FLAGS: Final = {
    "sse4_2": "SSE42",
    "avx2": "AVX2",
    "fma": "FMA3",
    "f16c": "F16C",
    "bmi2": "BMI2",
}
# IsProcessorFeaturePresent's codes (winnt.h); FMA3 and F16C have none.
_PROCESSOR_FEATURES: Final = {"SSE42": 38, "AVX2": 40, "BMI2": 60}


def numpy_cpu_table() -> Mapping[str, bool] | None:
    """The CPU features numpy measured at import, by feature name.

    Returns:
        numpy's table, or ``None`` when numpy or its table is unavailable.

    Raises:
        NativeLoadError: numpy refused to import because the CPU lacks its
            baseline (``cpu-lacks-sse42``): no library set can load then, since
            ``llama_cpp`` imports numpy itself.
    """
    try:
        module = importlib.import_module("numpy._core._multiarray_umath")
    except RuntimeError as exc:
        raise NativeLoadError(ERROR_CPU_LACKS_SSE42) from exc
    except ImportError:
        return None
    table = cast("object", getattr(module, "__cpu_features__", None))
    if not isinstance(table, dict):
        return None
    return cast("Mapping[str, bool]", table)


def _parse_cpuinfo_flags(text: str) -> dict[str, bool] | None:
    """The five features from ``/proc/cpuinfo``'s first ``flags`` line."""
    for line in text.splitlines():
        key, colon, value = line.partition(":")
        if colon and key.strip() == "flags":
            flags = set(value.split())
            return {name: flag in flags for flag, name in _CPUINFO_FLAGS.items()}
    return None


def _windows_feature(code: int) -> bool | None:
    """True when Windows reports the feature; a 0 is not proof of absence."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    present = cast("int", kernel32.IsProcessorFeaturePresent(code))
    return True if present else None


def _fallback_feature(name: str) -> bool | None:
    """One feature from the operating system, for a name numpy's table lacks."""
    if sys.platform == "win32":
        code = _PROCESSOR_FEATURES.get(name)
        return None if code is None else _windows_feature(code)
    if sys.platform != "linux":
        return None
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    flags = _parse_cpuinfo_flags(text)
    return None if flags is None else flags.get(name)


def _resolve_features(
    table: Mapping[str, bool] | None, fallback: Callable[[str], bool | None]
) -> tuple[bool, bool] | None:
    """SSE4.2 and the AVX2 class, numpy's table first and per feature.

    Returns:
        ``(sse42, avx2 class)``, or ``None`` when SSE4.2 or AVX2 is unread. An
        unread FMA3, F16C or BMI2 counts as present.
    """
    found = {
        name: table[name] if table is not None and name in table else fallback(name)
        for name in _CPU_FEATURES
    }
    sse42, avx2 = found["SSE42"], found["AVX2"]
    if sse42 is None or avx2 is None:
        return None
    return sse42, avx2 and all(found[name] is not False for name in _AVX2_CLASS)


def _cpu_features() -> tuple[bool, bool] | None:
    return _resolve_features(numpy_cpu_table(), _fallback_feature)


# The Vulkan probe sentinel: written before the V set loads, deleted once it
# loaded and enumerated. One whose process is gone means that load crashed.
_SENTINEL_PREFIX: Final = "native-probe-"
_SENTINEL_SUFFIX: Final = ".pending"


def _config_dir() -> Path | None:
    try:
        return app_data_dir("config")
    except OSError:
        return None


def _sentinel_dead(path: Path) -> bool:
    """Unreadable, malformed or from a process that is gone: the probe fails safe."""
    data = hardware.read_json_object(path)
    if data is None:
        return True
    pid, create_time = data.get("pid"), data.get("create_time")
    if not isinstance(pid, int) or not isinstance(create_time, (int, float)):
        return True
    return not hardware.process_alive(pid, create_time)


def _dead_sentinels(config: Path) -> list[Path]:
    pattern = f"{_SENTINEL_PREFIX}*{_SENTINEL_SUFFIX}"
    return [path for path in sorted(config.glob(pattern)) if _sentinel_dead(path)]


def _write_sentinel(config: Path | None) -> Path | None:
    """This process's sentinel; ``None`` when it cannot be written."""
    if config is None:
        return None
    pid, create_time = hardware.process_identity()
    path = config / f"{_SENTINEL_PREFIX}{pid}{_SENTINEL_SUFFIX}"
    try:
        hardware.write_json_atomic(path, {"pid": pid, "create_time": create_time})
    except OSError:
        return None
    return path


def rearm_vulkan_probe() -> None:
    """Let the next launch try the Vulkan set again after a probe crash.

    Deletes the sentinels of processes that are gone and keeps live ones.
    """
    config = _config_dir()
    deleted = 0
    for path in [] if config is None else _dead_sentinels(config):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            continue
        deleted += 1
    log_info(f"Vulkan probe re-armed: {deleted} crash sentinel(s) deleted")


def _app_version() -> str:
    return __version__


@dataclass(frozen=True)
class _Decision:
    set: LibSet
    reason: LibReason
    override_ignored: bool
    sentinel: Path | None


def _cpu_row(features: tuple[bool, bool] | None) -> LibReason | None:
    """Rows 1-2: no SSE4.2 refuses; unknown features or no AVX2 class take L."""
    if features is None:
        return REASON_CPU_FEATURES_UNKNOWN
    sse42, avx2 = features
    if not sse42:
        raise NativeLoadError(ERROR_CPU_LACKS_SSE42)
    return None if avx2 else REASON_CPU_LACKS_AVX2


def _gpu_row(config: Path | None) -> LibReason | None:
    """Rows 4-5: a crashed probe, then a suspended GPU, take C."""
    if config is not None and _dead_sentinels(config):
        return REASON_VULKAN_PROBE_CRASHED
    if hardware.gpu_guard_check(_app_version()).suspended:
        return REASON_GPU_GUARD
    return None


def _decide() -> _Decision:
    """The set for a bundled or staged root; the first row that holds wins.

    Raises:
        NativeLoadError: The CPU lacks SSE4.2.
    """
    raw = os.environ.get(NATIVE_SET_ENV, "")
    override = _OVERRIDES.get(raw)
    ignored = bool(raw) and override is None
    reason = _cpu_row(_cpu_features())
    if reason is not None:
        return _Decision(SET_LEGACY, reason, ignored, None)
    if override in {SET_CPU, SET_LEGACY}:
        return _Decision(override, REASON_OVERRIDE, ignored, None)
    config = _config_dir()
    reason = None if override == SET_VULKAN else _gpu_row(config)
    if reason is None:
        sentinel = _write_sentinel(config)
        if sentinel is not None:
            vulkan_reason = REASON_VULKAN if override is None else REASON_OVERRIDE
            return _Decision(SET_VULKAN, vulkan_reason, ignored, sentinel)
        reason = REASON_PROBE_UNWRITABLE
    return _Decision(SET_CPU, reason, ignored, None)


@dataclass
class _NativeState:
    """The process's one selection, or its one failure, under one lock."""

    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    selection: NativeSelection | None = None
    error: NativeLoadError | None = None
    root: Path | None = None
    module: ModuleType | None = None

    def reset(self) -> None:
        """Forget the selection, as a fresh process would."""
        with self.lock:
            self.selection = None
            self.error = None
            self.root = None
            self.module = None


_STATE = _NativeState()
# Test support: every test that selects starts from a fresh process.
_reset_native_state = _STATE.reset
