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
import importlib.metadata
import json
import os
import sys
import threading
import typing
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol, cast

from docsummarizer import __version__, hardware
from docsummarizer.logger import log_error, log_info, log_warning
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
        detail: What the failure line adds to the reason (the loader's error,
            the foreign paths), escaped; empty when there is nothing to add.
    """

    def __init__(self, reason: NativeLoadReason, detail: str = "") -> None:
        """Record the reason, which is also the message, and the detail."""
        super().__init__(reason)
        self.reason: NativeLoadReason = reason
        self.detail: str = detail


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


# The environment variables that steer llama.cpp's loading; the native line
# names the ones that are set, never their values.
_LIB_PATH_ENV: Final = "LLAMA_CPP_LIB_PATH"
_NATIVE_ENV: Final = (
    _LIB_PATH_ENV,
    "MTMD_CPP_LIB",
    "CUDA_PATH",
    "HIP_PATH",
    "GGML_VK_VISIBLE_DEVICES",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    NATIVE_SET_ENV,
)
# ggml's device types that are GPUs (discrete, integrated), as hardware counts them.
_GPU_DEVICE_TYPES: Final = (1, 2)
_AUDITED_PREFIXES: Final = ("ggml", "llama", "libggml", "libllama", "vulkan", "libvulkan")
_OWNED_PREFIXES: Final = ("ggml", "llama", "libggml", "libllama")
_MAPS_FIELDS: Final = 6
_FIRST_MODULE_GUESS: Final = 1024


class _LlamaModule(Protocol):
    """The parts of ``llama_cpp`` the selector reads."""

    __version__: str
    __file__: str | None

    def llama_supports_gpu_offload(self) -> bool:
        """Whether the loaded library can offload to a GPU."""
        ...


def _load_library(path: Path) -> object:
    return ctypes.CDLL(str(path))


def _import_llama_cpp() -> ModuleType:
    return importlib.import_module("llama_cpp")


def _count_gpu_devices(lib_dir: Path) -> int:
    api = hardware.ggml_devices(lib_dir)
    return sum(1 for index in range(api.count()) if api.kind(index) in _GPU_DEVICE_TYPES)


def _parse_proc_maps(text: str) -> list[Path]:
    """The files mapped into a process, once each, from ``/proc/<pid>/maps``."""
    seen: dict[str, None] = {}
    for line in text.splitlines():
        fields = line.split(maxsplit=_MAPS_FIELDS - 1)
        if len(fields) == _MAPS_FIELDS and fields[-1].startswith("/"):
            seen[fields[-1]] = None
    return [Path(name) for name in seen]


def _windows_module_paths() -> list[Path]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    enum_modules = kernel32.K32EnumProcessModules
    enum_modules.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        wintypes.LPDWORD,
    ]
    enum_modules.restype = wintypes.BOOL
    file_name = kernel32.GetModuleFileNameW
    file_name.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    file_name.restype = wintypes.DWORD
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    process = cast("int", kernel32.GetCurrentProcess())
    needed = wintypes.DWORD(0)
    count = _FIRST_MODULE_GUESS
    while True:
        handles = (wintypes.HMODULE * count)()
        listed = cast(
            "int", enum_modules(process, handles, ctypes.sizeof(handles), ctypes.byref(needed))
        )
        if not listed:
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(handles):
            break
        count = needed.value // ctypes.sizeof(wintypes.HMODULE)
    buffer = ctypes.create_unicode_buffer(32768)
    # The condition fills the buffer before the path is read from it.
    return [
        Path(cast("str", buffer.value))
        for index in range(needed.value // ctypes.sizeof(wintypes.HMODULE))
        if cast("int", file_name(cast("int | None", handles[index]), buffer, len(buffer)))
    ]


def _loaded_module_paths() -> list[Path]:
    if sys.platform == "win32":
        return _windows_module_paths()
    if sys.platform != "linux":
        return []
    return _parse_proc_maps(Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace"))


def _installed_version() -> str | None:
    try:
        return importlib.metadata.version("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError:
        return None


# Loader and ggml text is written escaped, so it can never start a new log line.
_C0_ESCAPES: Final = {
    **{code: f"\\x{code:02x}" for code in (*range(0x20), 0x7F)},
    ord("\n"): "\\n",
    ord("\r"): "\\r",
    ord("\t"): "\\t",
}
_TEXT_CAP: Final = 512
# ggml.h's log levels; the binding's own table in llama_cpp/_logger.py is stale.
_GGML_WARN: Final = 3
_GGML_ERROR: Final = 4
_GGML_CONT: Final = 5


def _escape_c0(text: str) -> str:
    r"""``text`` with every C0 control and DEL escaped (``\n``, ``\r``, ``\t``, ``\xNN``)."""
    return text.translate(_C0_ESCAPES)


def _error_text(exc: BaseException) -> str:
    """An exception as ``<type>: <message>``, escaped and capped for one log line."""
    return _escape_c0(f"{type(exc).__name__}: {exc}")[:_TEXT_CAP]


class _GgmlLogApi(Protocol):
    """The binding's log hook, present from llama-cpp-python 0.3."""

    def llama_log_callback(
        self, function: Callable[[int, bytes | None, object], None], /
    ) -> object:
        """Wrap ``function`` as a C callback."""
        ...

    def llama_log_set(self, callback: object, user_data: ctypes.c_void_p, /) -> None:
        """Make ``callback`` ggml's log sink."""
        ...


@dataclass
class _GgmlLog:
    """The installed C callback, kept alive while ggml holds it, and the last forwarded level."""

    callback: object = None
    level: int = 0


_GGML = _GgmlLog()


def _forward_record(level: int, text: bytes | None) -> None:
    if level == _GGML_CONT:
        level, prefix = _GGML.level, "ggml (cont): "
    else:
        _GGML.level, prefix = level, "ggml: "
    body = _escape_c0((text or b"").decode("utf-8", "replace").removesuffix("\n"))[:_TEXT_CAP]
    if not body:
        return
    if level == _GGML_WARN:
        log_warning(prefix + body)
    elif level == _GGML_ERROR:
        log_error(prefix + body)


def _forward_ggml(level: int, text: bytes | None, _user_data: object) -> None:
    """The log sink handed to ggml: WARN and ERROR records and their continuations."""
    try:
        _forward_record(level, text)
    except Exception:
        # An exception cannot cross back into the C caller; the record is lost.
        return


def _install_ggml_log(module: ModuleType) -> bool:
    """Send ggml's log to the app log instead of the binding's stderr printer."""
    if not (hasattr(module, "llama_log_set") and hasattr(module, "llama_log_callback")):
        log_warning("ggml log forwarding unavailable")
        return False
    api = cast("_GgmlLogApi", cast("object", module))
    _GGML.callback = api.llama_log_callback(_forward_ggml)
    _GGML.level = 0
    api.llama_log_set(_GGML.callback, ctypes.c_void_p(0))
    return True


@dataclass
class _NativeState:
    """The process's one selection and its module, or its one failure, under one lock."""

    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    loaded: tuple[NativeSelection, ModuleType] | None = None
    error: NativeLoadError | None = None
    root: Path | None = None

    def reset(self) -> None:
        """Forget the selection, as a fresh process would."""
        with self.lock:
            self.loaded = None
            self.error = None
            self.root = None


_STATE = _NativeState()
# Test support: every test that selects starts from a fresh process.
_reset_native_state = _STATE.reset


@dataclass(frozen=True)
class _Chosen:
    """What a mode decided, before the audit and the native line."""

    set: LibSet
    reason: LibReason
    lib_dir: Path
    module: ModuleType
    gpu_device_count: int
    lib_path_overwritten: bool = False
    override_ignored: bool = False
    # The V preload's error, escaped, when C was taken for it (row 7).
    error: str | None = None


def _import_or_fail(reason: NativeLoadReason) -> ModuleType:
    """Import ``llama_cpp`` and take over its log; whatever the import raises becomes ``reason``."""
    try:
        module = _import_llama_cpp()
    except Exception as exc:
        raise NativeLoadError(reason, f"error={_error_text(exc)}") from exc
    _ = _install_ggml_log(module)
    return module


def _point_lib_path(lib_dir: Path, inherited: str | None) -> bool:
    """Point llama_cpp at ``lib_dir``; whether a different inherited value was replaced."""
    os.environ[_LIB_PATH_ENV] = str(lib_dir)
    return inherited is not None and inherited != str(lib_dir)


def _check_staged_version(root: Path) -> None:
    """Refuse a staged root built for another llama-cpp-python than the installed one."""
    try:
        staged: str | None = (root / VERSION_RECORD).read_text(encoding="utf-8").strip()
        problem = "is empty" if not staged else None
    except FileNotFoundError:
        staged, problem = None, "is missing"
    except OSError as exc:
        staged, problem = None, f"is unreadable ({type(exc).__name__})"
    installed = _installed_version()
    if problem is None and staged != installed:
        problem = f"says {staged}, installed is {installed}"
    if problem is not None:
        log_warning(f"Staged {VERSION_RECORD} {problem}")
        raise NativeLoadError(ERROR_STAGED_VERSION_MISMATCH)


def _load_cpu_set(lib_dir: Path) -> ModuleType:
    """Preload and import a CPU set; either failing is ``import-failed``."""
    try:
        _ = _load_library(lib_dir / LLAMA_LIB_NAME)
    except OSError as exc:
        raise NativeLoadError(ERROR_IMPORT_FAILED, f"error={_error_text(exc)}") from exc
    return _import_or_fail(ERROR_IMPORT_FAILED)


def _load_vulkan(lib_dir: Path, sentinel: Path) -> tuple[ModuleType, int] | str:
    """Preload, import and enumerate the V set; the loader's error when the preload fails (row 7).

    Raises:
        NativeLoadError: The import or the enumeration failed after the preload
            (``vulkan-import-failed``); the sentinel stays, so the next launch
            takes C.
    """
    try:
        _ = _load_library(lib_dir / LLAMA_LIB_NAME)
    except OSError as exc:
        sentinel.unlink(missing_ok=True)
        return _error_text(exc)
    module = _import_or_fail(ERROR_VULKAN_IMPORT_FAILED)
    try:
        count = _count_gpu_devices(lib_dir)
    except (OSError, AttributeError) as exc:
        detail = f"error={_error_text(exc)}"
        raise NativeLoadError(ERROR_VULKAN_IMPORT_FAILED, detail) from exc
    sentinel.unlink(missing_ok=True)
    return module, count


def _choose_set(root: Path) -> _Chosen:
    """Frozen and staged mode: decide, then load only the chosen set (rows 1-8)."""
    decision = _decide()
    inherited = os.environ.get(_LIB_PATH_ENV)
    chosen_set, reason = decision.set, decision.reason
    if chosen_set == SET_VULKAN and decision.sentinel is not None:
        lib_dir = root / SET_DIRS[SET_VULKAN]
        overwritten = _point_lib_path(lib_dir, inherited)
        loaded = _load_vulkan(lib_dir, decision.sentinel)
        if not isinstance(loaded, str):
            module, count = loaded
            return _Chosen(
                chosen_set,
                reason,
                lib_dir,
                module,
                count,
                lib_path_overwritten=overwritten,
                override_ignored=decision.override_ignored,
            )
        chosen_set, reason, error = SET_CPU, REASON_VULKAN_LOAD_FAILED, loaded
    else:
        error = None
    lib_dir = root / SET_DIRS[chosen_set]
    overwritten = _point_lib_path(lib_dir, inherited)
    return _Chosen(
        chosen_set,
        reason,
        lib_dir,
        _load_cpu_set(lib_dir),
        0,
        lib_path_overwritten=overwritten,
        override_ignored=decision.override_ignored,
        error=error,
    )


def _choose_source() -> _Chosen:
    """Source mode: the installed package as it loads itself, after the guard."""
    suspended = hardware.gpu_guard_check(_app_version()).suspended
    module = _import_or_fail(ERROR_IMPORT_FAILED)
    inherited = os.environ.get(_LIB_PATH_ENV)
    if inherited is not None:
        lib_dir = Path(inherited)
    else:
        lib_dir = Path(cast("_LlamaModule", cast("object", module)).__file__ or ".").parent / "lib"
    try:
        count = _count_gpu_devices(lib_dir)
    except (OSError, AttributeError) as exc:
        log_warning(f"native-selection enumeration failed: {_error_text(exc)}")
        count = 0
    reason = REASON_GPU_GUARD if suspended else REASON_SOURCE
    return _Chosen(SET_SOURCE, reason, lib_dir, module, count)


def _normalized(path: Path) -> Path:
    return Path(os.path.normcase(path.resolve()))


def _audit(lib_dir: Path) -> tuple[Path, ...]:
    """The ggml, llama and Vulkan modules mapped; a ggml or llama one elsewhere refuses."""
    home = _normalized(lib_dir)
    modules = tuple(
        path for path in _loaded_module_paths() if path.name.lower().startswith(_AUDITED_PREFIXES)
    )
    foreign = [
        path
        for path in modules
        if path.name.lower().startswith(_OWNED_PREFIXES)
        and not _normalized(path).is_relative_to(home)
    ]
    if foreign:
        paths = ", ".join(_escape_c0(str(path)) for path in foreign)
        raise NativeLoadError(ERROR_AUDIT_FOREIGN_MODULE, f"path={paths}")
    return modules


def _select(set_root: Path | None) -> tuple[NativeSelection, ModuleType]:
    if set_root is not None:
        _check_staged_version(set_root)
        chosen = _choose_set(set_root)
    elif getattr(sys, "frozen", False):
        chosen = _choose_set(Path(cast("str", getattr(sys, "_MEIPASS", ""))) / "llama_cpp")
    else:
        chosen = _choose_source()
    api = cast("_LlamaModule", cast("object", chosen.module))
    selection = NativeSelection(
        set=chosen.set,
        reason=chosen.reason,
        lib_dir=chosen.lib_dir,
        version=api.__version__,
        modules=_audit(chosen.lib_dir),
        gpu_device_count=chosen.gpu_device_count,
        env_set=tuple(name for name in _NATIVE_ENV if name in os.environ),
        gpu_offload=bool(api.llama_supports_gpu_offload()),
    )
    record = {
        "set": selection.set,
        "reason": selection.reason,
        "version": selection.version,
        "lib_dir": str(selection.lib_dir),
        "module_count": len(selection.modules),
        "modules": [str(path) for path in selection.modules],
        "gpu_device_count": selection.gpu_device_count,
        "gpu_offload": selection.gpu_offload,
        "env_set": list(selection.env_set),
        "lib_path_overwritten": chosen.lib_path_overwritten,
        "override_ignored": chosen.override_ignored,
        "error": chosen.error,
    }
    log_info(NATIVE_LOG_PREFIX + json.dumps(record, sort_keys=True))
    return selection, chosen.module


def _selected(set_root: Path | None) -> tuple[NativeSelection, ModuleType]:
    with _STATE.lock:
        cached = _STATE.loaded is not None or _STATE.error is not None
        if cached and set_root is not None and set_root != _STATE.root:
            message = f"library set already selected from {_STATE.root}, not {set_root}"
            raise ValueError(message)
        if _STATE.error is not None:
            raise _STATE.error
        if _STATE.loaded is not None:
            return _STATE.loaded
        _STATE.root = set_root
        try:
            _STATE.loaded = _select(set_root)
        except NativeLoadError as exc:
            detail = f" {exc.detail}" if exc.detail else ""
            log_error(f"native-selection failed: {exc.reason}{detail}")
            _STATE.error = exc
            raise
        return _STATE.loaded


def select_native(set_root: Path | None = None) -> NativeSelection:
    """Choose, load and audit this process's llama.cpp library set, once.

    A bundled app picks among its own sets; ``set_root`` picks among staged
    sets there; otherwise the installed package loads as it is. The first
    call's result, or its failure, is the answer for the rest of the process:
    a set that started loading is never swapped for another.

    Args:
        set_root: A staged root holding the set directories and the version
            record; ``None`` for the bundle or the installed package.

    Returns:
        The selection, logged once as the native line.

    Raises:
        NativeLoadError: No set could be loaded; raised again on every call.
        ValueError: ``set_root`` differs from the root already selected from.
    """
    return _selected(set_root)[0]


def load_llama_cpp() -> ModuleType:
    """The ``llama_cpp`` module of this process's library set.

    Returns:
        The module ``select_native`` imported.

    Raises:
        NativeLoadError: No set could be loaded.
    """
    return _selected(None)[1]
