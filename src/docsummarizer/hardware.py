# SPDX-License-Identifier: MIT
"""Hardware facts and performance defaults.

Every thread count and GPU layer count the model is built with comes from a
``ComputePlan`` made here, so the loader, the CLI and the dev runner never
compute them separately. Nothing here imports the llama.cpp runtime: a caller
that needs to know whether the runtime can offload passes that fact in.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import re
import struct
import sys
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Final,
    Generic,
    Literal,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    final,
    get_args,
)

from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.logger import get_logger, log_info, log_warning
from docsummarizer.paths import app_data_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from docsummarizer.gguf import GgufFacts

# Why a plan has its shape, in the order the planner checks them: the first
# that holds decides. The interface maps each code to its explanation.
PlanReason = Literal[
    "user_off",
    "guard_suspended",
    "fallback_load",
    "fallback_inference",
    "gpu_runtime_unavailable",
    "no_discrete_gpu",
    "model_unrated",
    "gpu_too_small",
    "gpu_partial",
    "gpu_full",
]
PLAN_REASONS: tuple[str, ...] = get_args(PlanReason)
REASON_USER_OFF: Final[PlanReason] = "user_off"
REASON_GUARD_SUSPENDED: Final[PlanReason] = "guard_suspended"
REASON_FALLBACK_LOAD: Final[PlanReason] = "fallback_load"
REASON_FALLBACK_INFERENCE: Final[PlanReason] = "fallback_inference"
REASON_GPU_RUNTIME_UNAVAILABLE: Final[PlanReason] = "gpu_runtime_unavailable"
REASON_NO_DISCRETE_GPU: Final[PlanReason] = "no_discrete_gpu"
REASON_MODEL_UNRATED: Final[PlanReason] = "model_unrated"
REASON_GPU_TOO_SMALL: Final[PlanReason] = "gpu_too_small"
REASON_GPU_PARTIAL: Final[PlanReason] = "gpu_partial"
REASON_GPU_FULL: Final[PlanReason] = "gpu_full"

# GPU kinds, from ggml's device types.
KIND_DISCRETE = "discrete"
KIND_INTEGRATED = "integrated"
_GGML_TYPE_GPU = 1
_GGML_TYPE_IGPU = 2
_KIND_BY_GGML_TYPE = {_GGML_TYPE_GPU: KIND_DISCRETE, _GGML_TYPE_IGPU: KIND_INTEGRATED}


def _ggml_library_names(platform: str) -> tuple[str, str]:
    """The ggml libraries llama_cpp maps: the device registry, then the device calls.

    On Linux these are the SONAME files ``libllama.so`` links against, so binding
    them reuses the loaded copies: a staged set holds no unversioned name, and an
    installed wheel's unversioned files are separate copies of the same library.
    """
    if platform == "win32":
        return "ggml.dll", "ggml-base.dll"
    if platform == "darwin":
        return "libggml.dylib", "libggml-base.dylib"
    return "libggml.so.0", "libggml-base.so.0"


@dataclass(frozen=True)
class GpuDevice:
    """One GPU as ggml sees it.

    Attributes:
        index: ggml's device index.
        name: ggml's name for the device (``Vulkan0`` on the Vulkan backend).
        description: The card's own name, as its driver reports it.
        kind: ``KIND_DISCRETE`` or ``KIND_INTEGRATED``.
        vram_total: Bytes of device memory.
        vram_free: Bytes of device memory free when last read.
        device_id: The device's bus id, when ggml reports one.
    """

    index: int
    name: str
    description: str
    kind: str
    vram_total: int
    vram_free: int
    device_id: str | None


class DeviceApi(Protocol):
    """ggml's device enumeration, by device index."""

    def count(self) -> int:
        """Devices registered, the CPU included."""
        ...

    def kind(self, index: int) -> int:
        """Ggml's device type (0 CPU, 1 GPU, 2 integrated GPU, 3 accelerator)."""
        ...

    def name(self, index: int) -> str:
        """The device's name."""
        ...

    def description(self, index: int) -> str:
        """The card's own name."""
        ...

    def memory(self, index: int) -> tuple[int, int]:
        """Free and total bytes of device memory."""
        ...

    def device_id(self, index: int) -> str | None:
        """The device's bus id, or ``None``."""
        ...


@final
class _DevProps(ctypes.Structure):
    """``ggml_backend_dev_props``; ``description`` only fixes the offsets after it."""

    _fields_ = (
        ("name", ctypes.c_char_p),
        ("description", ctypes.c_char_p),
        ("memory_free", ctypes.c_size_t),
        ("memory_total", ctypes.c_size_t),
        ("type", ctypes.c_int),
        ("device_id", ctypes.c_char_p),
        ("caps", ctypes.c_bool * 4),
    )


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", errors="replace")


@final
class _GgmlDevices:
    """``DeviceApi`` over the ggml libraries the runtime already loaded."""

    def __init__(self, ggml: ctypes.CDLL, base: ctypes.CDLL) -> None:
        ggml.ggml_backend_dev_count.restype = ctypes.c_size_t
        ggml.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
        ggml.ggml_backend_dev_get.restype = ctypes.c_void_p
        base.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
        base.ggml_backend_dev_type.restype = ctypes.c_int
        base.ggml_backend_dev_name.argtypes = [ctypes.c_void_p]
        base.ggml_backend_dev_name.restype = ctypes.c_char_p
        base.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
        base.ggml_backend_dev_description.restype = ctypes.c_char_p
        base.ggml_backend_dev_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        base.ggml_backend_dev_memory.restype = None
        # Older ggml builds lack the props call; the device id is then unknown.
        self._has_props = hasattr(base, "ggml_backend_dev_get_props")
        if self._has_props:
            base.ggml_backend_dev_get_props.argtypes = [ctypes.c_void_p, ctypes.POINTER(_DevProps)]
            base.ggml_backend_dev_get_props.restype = None
        self._ggml = ggml
        self._base = base

    def _device(self, index: int) -> int | None:
        return cast("int | None", self._ggml.ggml_backend_dev_get(index))

    def count(self) -> int:
        return cast("int", self._ggml.ggml_backend_dev_count())

    def kind(self, index: int) -> int:
        return cast("int", self._base.ggml_backend_dev_type(self._device(index)))

    def name(self, index: int) -> str:
        raw = cast("bytes | None", self._base.ggml_backend_dev_name(self._device(index)))
        return _decode(raw or b"")

    def description(self, index: int) -> str:
        raw = cast("bytes | None", self._base.ggml_backend_dev_description(self._device(index)))
        return _decode(raw or b"")

    def memory(self, index: int) -> tuple[int, int]:
        free = ctypes.c_size_t(0)
        total = ctypes.c_size_t(0)
        self._base.ggml_backend_dev_memory(
            self._device(index), ctypes.byref(free), ctypes.byref(total)
        )
        return free.value, total.value

    def device_id(self, index: int) -> str | None:
        if not self._has_props:
            return None
        props = _DevProps()
        self._base.ggml_backend_dev_get_props(self._device(index), ctypes.byref(props))
        raw = cast("bytes | None", props.device_id)
        return None if raw is None else _decode(raw)


def ggml_devices(lib_dir: Path) -> DeviceApi:
    """Bind ggml's device API in the libraries the runtime loaded from ``lib_dir``.

    Call only after ``llama_cpp`` is imported, so these attach to the loaded
    libraries instead of loading a second copy.

    Raises:
        OSError: A library is missing.
        AttributeError: The library has no device API (an older ggml).
    """
    registry, device_calls = _ggml_library_names(sys.platform)
    ggml = ctypes.CDLL(str(lib_dir / registry))
    base = ctypes.CDLL(str(lib_dir / device_calls))
    return _GgmlDevices(ggml, base)


# Windows' own count of an adapter's dedicated memory in use. There the free
# memory ggml reports is the driver's budget for this process, which stays put
# when another process fills the card; the adapter-wide counter (the figure the
# task manager shows) moves with it.
class AdapterUsageApi(Protocol):
    """The OS's adapters and their dedicated-memory counter."""

    def adapters(self) -> Sequence[tuple[str, str]]:
        """Each adapter's description and its counter instance name."""
        ...

    def dedicated_usage(self, instance: str) -> int | None:
        """Bytes in use on the instance's adapter; ``None`` when it has no counter."""
        ...


_PDH_FMT_LARGE = 0x00000400
_COM_RELEASE = 2
_DXGI_GET_DESC1 = 10
_DXGI_ENUM_ADAPTERS1 = 12


@final
class _Guid(ctypes.Structure):
    _fields_ = (
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    )


# IID_IDXGIFactory1, {770aae78-f26f-4dba-a829-253c83d1b387}.
_IID_DXGI_FACTORY1 = (0x770AAE78, 0xF26F, 0x4DBA, (0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87))


@final
class _Luid(ctypes.Structure):
    _fields_ = (("low", ctypes.c_uint32), ("high", ctypes.c_int32))


@final
class _AdapterDesc1(ctypes.Structure):
    """``DXGI_ADAPTER_DESC1``."""

    _fields_ = (
        ("description", ctypes.c_wchar * 128),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("subsys_id", ctypes.c_uint32),
        ("revision", ctypes.c_uint32),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("luid", _Luid),
        ("flags", ctypes.c_uint32),
    )


@final
class _CounterValue(ctypes.Structure):
    """``PDH_FMT_COUNTERVALUE``, read as a 64-bit integer."""

    _fields_ = (("status", ctypes.c_uint32), ("large", ctypes.c_int64))


def _counter_instance(luid: _Luid) -> str:
    """The ``GPU Adapter Memory`` instance name of the adapter with ``luid``."""
    high, low = cast("int", luid.high), cast("int", luid.low)
    return f"luid_0x{high & 0xFFFFFFFF:08x}_0x{low:08x}_phys_0"


def _com_call(obj: int, slot: int, *args: object, argtypes: Sequence[type] = ()) -> int:
    """Call method ``slot`` of the COM object at ``obj``; returns its HRESULT.

    The app ships for 64-bit Windows only, where COM methods use the C calling
    convention, so a ``CFUNCTYPE`` prototype binds the vtable entry.
    """
    vtable = ctypes.c_void_p.from_address(obj).value or 0
    entry = ctypes.c_void_p.from_address(vtable + slot * ctypes.sizeof(ctypes.c_void_p))
    prototype = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    return cast("int", prototype(entry.value or 0)(obj, *args))


def _check(status: int, call: str) -> None:
    if status:
        msg = f"{call} failed ({status & 0xFFFFFFFF:#x})"
        raise OSError(msg)


@final
class _WindowsAdapters:
    """``AdapterUsageApi`` over DXGI's adapter list and PDH's adapter counter."""

    def adapters(self) -> list[tuple[str, str]]:
        dxgi = ctypes.WinDLL("dxgi")
        iid = _Guid(*_IID_DXGI_FACTORY1[:3], (ctypes.c_ubyte * 8)(*_IID_DXGI_FACTORY1[3]))
        factory = ctypes.c_void_p()
        status = cast("int", dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory)))
        _check(status, "CreateDXGIFactory1")
        found: list[tuple[str, str]] = []
        out = ctypes.c_void_p()
        try:
            enum_types = (ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
            while not _com_call(
                factory.value or 0,
                _DXGI_ENUM_ADAPTERS1,
                len(found),
                ctypes.byref(out),
                argtypes=enum_types,
            ):
                adapter = out.value or 0
                desc = _AdapterDesc1()
                status = _com_call(
                    adapter,
                    _DXGI_GET_DESC1,
                    ctypes.byref(desc),
                    argtypes=(ctypes.POINTER(_AdapterDesc1),),
                )
                _ = _com_call(adapter, _COM_RELEASE)
                _check(status, "GetDesc1")
                name, luid = cast("str", desc.description), cast("_Luid", desc.luid)
                found.append((name, _counter_instance(luid)))
        finally:
            _ = _com_call(factory.value or 0, _COM_RELEASE)
        return found

    def dedicated_usage(self, instance: str) -> int | None:
        pdh = ctypes.WinDLL("pdh")
        query = ctypes.c_void_p()
        _check(cast("int", pdh.PdhOpenQueryW(None, None, ctypes.byref(query))), "PdhOpenQueryW")
        try:
            counter = ctypes.c_void_p()
            value = _CounterValue()
            path = f"\\GPU Adapter Memory({instance})\\Dedicated Usage"
            read = not (
                cast("int", pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(counter)))
                or cast("int", pdh.PdhCollectQueryData(query))
                or cast(
                    "int",
                    pdh.PdhGetFormattedCounterValue(
                        counter, _PDH_FMT_LARGE, None, ctypes.byref(value)
                    ),
                )
                or cast("int", value.status)
            )
        finally:
            _ = cast("int", pdh.PdhCloseQuery(query))
        return cast("int", value.large) if read else None


def windows_adapter_usage() -> AdapterUsageApi | None:
    """Windows' adapter counter; ``None`` elsewhere, where ggml's figure stands."""
    return _WindowsAdapters() if sys.platform == "win32" else None


# llama.cpp's split mode for "the whole model on one device".
LLAMA_SPLIT_MODE_NONE = 0

_ALL_LAYERS = -1
_MIN_DEFAULT_THREADS = 4

# The graphics modes a load can ask for. The first two are the saved setting's
# values (settings cannot be imported here: it imports the summarizer, which
# imports this module); "require" is a per-run request, never saved.
REQUEST_AUTO = "auto"
REQUEST_OFF = "off"
REQUEST_REQUIRE = "require"

# SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (u32), Size (u32), then
# for a processor core PROCESSOR_RELATIONSHIP's Flags (u8) and EfficiencyClass (u8).
_RECORD_HEADER = struct.Struct("<II")
_RELATION_PROCESSOR_CORE = 0
_EFFICIENCY_CLASS_OFFSET = 9
_ERROR_INSUFFICIENT_BUFFER = 122


@dataclass(frozen=True)
class HardwareReport:
    """What this machine offers a model load.

    Attributes:
        cpu_logical: Logical CPUs.
        cpu_physical: Physical cores (half the logical CPUs when unknown).
        cpu_performance: Performance cores; equals ``cpu_physical`` on a CPU
            without efficiency cores.
        ram_total: Bytes of installed RAM.
        ram_available: Bytes of RAM available when the report was read.
        lib_set: The native library set the runtime was loaded from.
        lib_reason: Why that set was chosen.
        gpus: The GPUs ggml offers, in device-index order.
        device_api: The binding the GPUs were read through; ``refresh``
            re-reads free memory with it.
        adapter_usage: The OS's adapter counter that caps a discrete GPU's
            free memory, or ``None`` where ggml's figure stands alone.
    """

    cpu_logical: int
    cpu_physical: int
    cpu_performance: int
    ram_total: int
    ram_available: int
    lib_set: str
    lib_reason: str
    gpus: tuple[GpuDevice, ...]
    device_api: DeviceApi | None = field(default=None, compare=False, repr=False)
    adapter_usage: AdapterUsageApi | None = field(default=None, compare=False, repr=False)


class _CpuRam(TypedDict):
    cpu_logical: int
    cpu_physical: int
    cpu_performance: int
    ram_total: int
    ram_available: int


@dataclass(frozen=True)
class GuardState:
    """Whether a crash inside a GPU call turned the GPU off for this app version.

    Attributes:
        suspended: Whether the GPU is off.
        device: The device the crash happened on, when suspended.
    """

    suspended: bool
    device: str | None


@dataclass
class _ProcessState:
    """What this module reads once per process, under one lock."""

    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    report: HardwareReport | None = None
    guard: GuardState | None = None
    # Set, without the lock, once the adapter counter could not be used.
    counter_fallback_logged: bool = False

    def reset(self) -> None:
        """Forget everything read this process."""
        with self.lock:
            self.report = None
            self.guard = None
            self.counter_fallback_logged = False


_STATE = _ProcessState()
# Test support: every test that reads the hardware starts from a fresh process.
_reset_process_state = _STATE.reset


def _cpu_physical(logical: int, reported: int | None) -> int:
    """Physical cores as reported, else half the logical CPUs, at least one."""
    if reported is not None:
        return reported
    return max(1, logical // 2)


def _windows_performance_cores(buf: bytes) -> int | None:
    """Count the cores of the highest efficiency class in Windows' core records.

    Args:
        buf: ``GetLogicalProcessorInformationEx``'s records, back to back.

    Returns:
        The number of cores in the highest class, or ``None`` with no core record.
    """
    classes: list[int] = []
    offset = 0
    while offset + _RECORD_HEADER.size <= len(buf):
        relationship, size = cast("tuple[int, int]", _RECORD_HEADER.unpack_from(buf, offset))
        if size == 0 or offset + size > len(buf):
            break
        if relationship == _RELATION_PROCESSOR_CORE and size > _EFFICIENCY_CLASS_OFFSET:
            classes.append(buf[offset + _EFFICIENCY_CLASS_OFFSET])
        offset += size
    if not classes:
        return None
    return classes.count(max(classes))


def _read_windows_core_records() -> bytes | None:
    """Read Windows' processor-core records; ``None`` on any failure."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel32.GetLogicalProcessorInformationEx
        length = ctypes.c_uint32(0)
        sized = cast("int", query(_RELATION_PROCESSOR_CORE, None, ctypes.byref(length)))
        if sized or ctypes.get_last_error() != _ERROR_INSUFFICIENT_BUFFER:
            return None
        buf = ctypes.create_string_buffer(length.value)
        if not cast("int", query(_RELATION_PROCESSOR_CORE, buf, ctypes.byref(length))):
            return None
        return buf.raw[: length.value]
    except (OSError, AttributeError):
        return None


def _parse_cpu_list(text: str) -> list[int]:
    """Expand the kernel's CPU list format (``"0-7,16"``)."""
    cpus: list[int] = []
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        cpus.extend(range(int(first), int(last or first) + 1))
    return cpus


def _linux_performance_cores(sysfs: Path) -> int | None:
    """Count the physical cores in Linux's hybrid performance-core list.

    Args:
        sysfs: The sysfs root (``/sys``).

    Returns:
        Distinct (package, core) pairs among ``cpu_core``'s CPUs, or ``None``
        when the list is absent (not a hybrid CPU) or unreadable.
    """
    try:
        cpus = _parse_cpu_list(
            (sysfs / "devices" / "cpu_core" / "cpus").read_text(encoding="utf-8")
        )
        cores: set[tuple[int, int]] = set()
        for cpu in cpus:
            topology = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
            package = int((topology / "physical_package_id").read_text(encoding="utf-8"))
            core = int((topology / "core_id").read_text(encoding="utf-8"))
            cores.add((package, core))
    except (OSError, ValueError):
        return None
    return len(cores)


def _performance_cores(platform: str, physical: int) -> int:
    """Performance cores as the OS reports them, else the physical cores."""
    found: int | None = None
    if platform == "win32":
        records = _read_windows_core_records()
        found = None if records is None else _windows_performance_cores(records)
    elif platform == "linux":
        found = _linux_performance_cores(Path("/sys"))
    return max(1, physical if found is None else found)


def _detect_cpu_ram() -> _CpuRam:
    """Read the CPU counts and the RAM figures."""
    import psutil

    logical = os.cpu_count() or 1
    physical = _cpu_physical(logical, psutil.cpu_count(logical=False))
    memory = psutil.virtual_memory()
    return {
        "cpu_logical": logical,
        "cpu_physical": physical,
        "cpu_performance": _performance_cores(sys.platform, physical),
        "ram_total": cast("int", memory.total),
        "ram_available": cast("int", memory.available),
    }


def _ram_available() -> int:
    import psutil

    return cast("int", psutil.virtual_memory().available)


def _adapter_usage(source: AdapterUsageApi, description: str) -> int | None:
    """Dedicated bytes in use on the one adapter named ``description`` that has a counter.

    The OS may list one card twice, only one entry with a counter instance.
    Not exactly one reading, or a failed read, gives ``None``, logged once.
    """
    try:
        readings = [
            used
            for name, instance in source.adapters()
            if name == description and (used := source.dedicated_usage(instance)) is not None
        ]
    except (OSError, AttributeError) as exc:
        problem = f"unreadable ({type(exc).__name__})"
    else:
        if len(readings) == 1:
            return readings[0]
        problem = f"found on {len(readings)} adapters"
    if not _STATE.counter_fallback_logged:
        _STATE.counter_fallback_logged = True
        log_warning(f"GPU adapter memory counter {problem}; using the driver's free memory")
    return None


def _cap_free(gpu: GpuDevice, source: AdapterUsageApi | None) -> GpuDevice:
    """``gpu`` with its free memory capped by what the adapter counter leaves.

    The counter counts this process's allocations too, so a read is right only
    once the previous model is freed: a reload closes it before it refreshes.
    """
    if source is None or gpu.kind != KIND_DISCRETE:
        return gpu
    used = _adapter_usage(source, gpu.description)
    if used is None:
        return gpu
    return replace(gpu, vram_free=min(gpu.vram_free, gpu.vram_total - used))


def _read_gpus(api: DeviceApi, source: AdapterUsageApi | None) -> tuple[GpuDevice, ...]:
    """The GPUs and integrated GPUs among ggml's devices, in index order."""
    gpus: list[GpuDevice] = []
    for index in range(api.count()):
        kind = _KIND_BY_GGML_TYPE.get(api.kind(index))
        if kind is None:
            continue
        free, total = api.memory(index)
        gpu = GpuDevice(
            index=index,
            name=api.name(index),
            description=api.description(index),
            kind=kind,
            vram_total=total,
            vram_free=free,
            device_id=api.device_id(index),
        )
        gpus.append(_cap_free(gpu, source))
    return tuple(gpus)


def _startup_line(report: HardwareReport) -> str:
    gpus = "; ".join(
        f"GPU {g.index} {g.description or g.name} ({g.kind}, "
        f"{g.vram_total} B total, {g.vram_free} B free)"
        for g in report.gpus
    )
    return (
        f"Hardware: library set {report.lib_set} ({report.lib_reason}); "
        f"{gpus or 'no GPU'}; CPU {report.cpu_logical} logical, "
        f"{report.cpu_physical} physical, {report.cpu_performance} performance; "
        f"RAM {report.ram_total} B total"
    )


def detect_hardware(
    *,
    lib_set: str,
    lib_reason: str,
    lib_dir: Path,
    gpu_device_count: int,
    device_api: Callable[[Path], DeviceApi] = ggml_devices,
) -> HardwareReport:
    """Read the machine once per process; later calls return that report.

    Call after the chosen library set's ``llama_cpp`` import, so the device
    binding attaches to the libraries already loaded.

    Args:
        lib_set: The native library set the runtime was loaded from.
        lib_reason: Why that set was chosen.
        lib_dir: The directory holding that set's ggml libraries.
        gpu_device_count: GPU devices the runtime reported; ``0`` skips the
            device binding entirely.
        device_api: Binds ggml's device API in ``lib_dir``.

    Returns:
        The report, the same object for the rest of the process.
    """
    with _STATE.lock:
        if _STATE.report is not None:
            return _STATE.report
        api: DeviceApi | None = None
        source: AdapterUsageApi | None = None
        gpus: tuple[GpuDevice, ...] = ()
        if gpu_device_count > 0:
            source = windows_adapter_usage()
            try:
                api = device_api(lib_dir)
                gpus = _read_gpus(api, source)
            except (OSError, AttributeError) as exc:
                log_warning(f"GPU devices unreadable ({type(exc).__name__}); using the CPU")
                api, source, gpus = None, None, ()
        report = HardwareReport(
            **_detect_cpu_ram(),
            lib_set=lib_set,
            lib_reason=lib_reason,
            gpus=gpus,
            device_api=api,
            adapter_usage=source,
        )
        _STATE.report = report
    log_info(_startup_line(report))
    return report


def refresh(report: HardwareReport) -> HardwareReport:
    """Re-read free RAM and each GPU's free memory; everything else is kept."""
    gpus = report.gpus
    api = report.device_api
    if api is not None:
        gpus = tuple(
            _cap_free(replace(g, vram_free=api.memory(g.index)[0]), report.adapter_usage)
            for g in gpus
        )
    return replace(report, ram_available=_ram_available(), gpus=gpus)


def detect_cpu() -> HardwareReport:
    """The CPU and RAM half of the machine, read now, with no library and no GPU.

    Not cached and no native call: the GUI reads it before the library set is
    chosen. Its CPU figures equal ``detect_hardware``'s.
    """
    return HardwareReport(**_detect_cpu_ram(), lib_set="", lib_reason="", gpus=())


def default_threads(report: HardwareReport) -> int:
    """The thread count a load uses when the user set none.

    Every performance core, and at least four threads where the machine has
    that many physical cores, never an efficiency core beyond that.
    """
    return max(report.cpu_performance, min(_MIN_DEFAULT_THREADS, report.cpu_physical))


def effective_threads(report: HardwareReport, threads: int | None) -> int:
    """The thread count a load uses: the user's, clamped, or the default.

    Args:
        report: The machine.
        threads: The user's setting; ``None`` = the default.

    Returns:
        A count between 1 and the logical CPUs.
    """
    if threads is None:
        return default_threads(report)
    return min(max(threads, 1), report.cpu_logical)


@dataclass(frozen=True, kw_only=True)
class ComputePlan:
    """How one model load uses the machine.

    Equality and hash cover only what the user asked for (``request``) and the
    session's overrides, never the layer or thread numbers derived from it: a
    reload asked for twice is the same load even when free VRAM moved a layer.

    Attributes:
        device: The GPU the plan places layers on; ``None`` on CPU.
        n_gpu_layers: llama.cpp's ``n_gpu_layers`` (``-1`` all, ``0`` none).
        layers_on_gpu: Layers placed on the GPU, when known.
        layers_total: The model's layer count, when known.
        main_gpu: llama.cpp's ``main_gpu`` (``-1`` on CPU).
        flash_attn: Whether flash attention is requested.
        n_threads: CPU threads for generation (``0`` = llama.cpp decides).
        n_threads_batch: CPU threads for prompt processing.
        ram_need: Bytes of RAM the load is expected to take, when known.
        reason: Why the plan has this shape, a stable code.
        request: The graphics mode the user asked for.
        guard_suspended: Whether the GPU crash guard turned the GPU off.
        session_fallback: A fallback chosen for this session, if any.
    """

    device: GpuDevice | None = field(default=None, compare=False)
    n_gpu_layers: int = field(compare=False)
    layers_on_gpu: int = field(default=0, compare=False)
    layers_total: int = field(default=0, compare=False)
    main_gpu: int = field(compare=False)
    flash_attn: bool = field(default=True, compare=False)
    n_threads: int = field(compare=False)
    n_threads_batch: int = field(compare=False)
    ram_need: int = field(default=0, compare=False)
    reason: PlanReason = field(compare=False)
    request: str
    guard_suspended: bool = False
    session_fallback: PlanReason | None = None


def plan_from_layers(
    n_gpu_layers: int, n_threads: int | None, *, request: str, reason: PlanReason
) -> ComputePlan:
    """Build a plan from a known layer count and thread count.

    Args:
        n_gpu_layers: Layers to offload (``-1`` all, ``0`` CPU only).
        n_threads: CPU threads; ``None`` = ``default_threads`` of this
            machine; ``0`` = llama.cpp decides.
        request: The graphics mode the user asked for.
        reason: Why the plan has this shape.

    Returns:
        The plan.
    """
    if n_threads is None:
        n_threads = default_threads(detect_cpu())
    return ComputePlan(
        n_gpu_layers=n_gpu_layers,
        main_gpu=-1 if n_gpu_layers == 0 else 0,
        n_threads=n_threads,
        n_threads_batch=n_threads,
        reason=reason,
        request=request,
    )


def plan_from_request(
    request: str, n_threads: int | None, *, offload_supported: bool
) -> ComputePlan:
    """Map a graphics mode to a plan: every layer on the GPU, or none.

    Args:
        request: ``"off"``, ``"auto"`` or ``"require"``.
        n_threads: CPU threads, as for ``plan_from_layers``.
        offload_supported: Whether the installed runtime can offload to a GPU.

    Returns:
        The plan.

    Raises:
        ValueError: The request is none of the three modes.
    """
    if request == "off":
        return plan_from_layers(0, n_threads, request=request, reason=REASON_USER_OFF)
    if request == "require" or (request == "auto" and offload_supported):
        return plan_from_layers(_ALL_LAYERS, n_threads, request=request, reason=REASON_GPU_FULL)
    if request == "auto":
        return plan_from_layers(
            0, n_threads, request=request, reason=REASON_GPU_RUNTIME_UNAVAILABLE
        )
    msg = f"unknown graphics mode: {request!r}"
    raise ValueError(msg)


# The memory model. Integer bytes throughout, each product taken before its
# floor division, so an estimate is the same on every machine.
_MIB = 2**20
_GIB = 2**30
# The logits buffer of one micro-batch (512 tokens, f32), plus a residual that
# covers the measured compute buffer on CPU, partial and full offload.
_UBATCH_TOKENS = 512
_F32_BYTES = 4
_COMPUTE_RESIDUAL = 32 * _MIB
# Free VRAM left unplanned: llama.cpp's own default fit margin.
_VRAM_MARGIN = _GIB
# The app itself: Python, Qt and the runtime's per-batch score array.
_APP_BYTES = 512 * _MIB
_CTX_STEP = 1024


def _compute_bytes(facts: GgufFacts) -> int:
    return facts.n_vocab * _UBATCH_TOKENS * _F32_BYTES + _COMPUTE_RESIDUAL


def _weight_bytes(facts: GgufFacts, layers: int) -> int:
    """Weights of ``layers`` repeating layers (the output tensor excluded)."""
    return (layers * (facts.file_bytes - facts.output_tensor_bytes)) // facts.n_layer


def _layer_state_bytes(facts: GgufFacts, n_ctx: int, layers: int) -> int:
    """KV cache and recurrent state of ``layers`` layers; 0 for an unrated model."""
    attention = facts.attention_layers
    kv = facts.kv_bytes_per_token_per_layer
    state = facts.recurrent_state_bytes_per_layer
    if attention is None or kv is None or state is None:
        return 0
    n_layer = facts.n_layer
    return (layers * (kv * n_ctx * attention + state * (n_layer - attention))) // n_layer


def _gpu_need(facts: GgufFacts, n_ctx: int, layers: int) -> int:
    """Device bytes for ``layers`` offloaded layers, the output layer counted first.

    llama.cpp offloads the output layer before any repeating layer, so one
    layer is the output alone and ``n_layer + 1`` is the whole model.
    """
    if layers == 0:
        return 0
    repeating = min(layers - 1, facts.n_layer)
    return (
        _compute_bytes(facts)
        + facts.output_tensor_bytes
        + _weight_bytes(facts, repeating)
        + _layer_state_bytes(facts, n_ctx, repeating)
    )


def _layers_fit(facts: GgufFacts, n_ctx: int, vram_free: int) -> int:
    """The most layers whose need fits in free VRAM less the margin; 0 when none.

    Call for a rated model only: an unrated one gets the CPU plan.
    """
    budget = vram_free - _VRAM_MARGIN
    fitting = [
        layers for layers in range(facts.n_layer + 2) if _gpu_need(facts, n_ctx, layers) <= budget
    ]
    return max(fitting, default=0)


def ram_need(facts: GgufFacts, n_ctx: int, layers_on_gpu: int) -> int:
    """Bytes of RAM a load is expected to take; errs high, since it backs a warning.

    Args:
        facts: The model file's header facts.
        n_ctx: The context length.
        layers_on_gpu: Layers offloaded, the output layer counted first.

    Returns:
        CPU-resident weights, their repacked copy, the CPU layers' KV cache
        and state (0 for an unrated model), the compute buffer and the app.
    """
    repeating = max(0, min(layers_on_gpu - 1, facts.n_layer))
    on_gpu = (facts.output_tensor_bytes if layers_on_gpu >= 1 else 0) + _weight_bytes(
        facts, repeating
    )
    on_cpu = facts.file_bytes - on_gpu
    return (
        on_cpu
        + max(0, on_cpu - facts.output_tensor_bytes)
        + _layer_state_bytes(facts, n_ctx, facts.n_layer - repeating)
        + _compute_bytes(facts)
        + _APP_BYTES
    )


def max_ctx(facts: GgufFacts, budget_bytes: int) -> int | None:
    """The largest context, a multiple of 1,024, whose CPU-plan RAM fits the budget.

    Computed on the CPU plan, where a load can always fall back.

    Args:
        facts: The model file's header facts.
        budget_bytes: The RAM the load may use (the machine's total).

    Returns:
        The ceiling, or ``None`` for a model whose KV cache is unknown or zero.
    """
    attention = facts.attention_layers
    kv = facts.kv_bytes_per_token_per_layer
    if attention is None or kv is None or facts.recurrent_state_bytes_per_layer is None:
        return None
    slope = kv * attention
    if slope == 0:
        return None
    base = ram_need(facts, 0, 0)
    return max(0, (budget_bytes - base) // slope // _CTX_STEP * _CTX_STEP)


def ram_is_low(plan: ComputePlan, report: HardwareReport) -> bool:
    """Whether a plan's RAM estimate exceeds the free or the installed RAM."""
    return plan.ram_need > report.ram_available or plan.ram_need > report.ram_total


class GpuUnavailableError(RuntimeError):
    """A load that requires the GPU would run on the CPU.

    Attributes:
        reason: The code of the reason-table row that chose the CPU.
    """

    def __init__(self, reason: PlanReason) -> None:
        """Carry the row's reason code."""
        super().__init__(f"no GPU plan: {reason}")
        self.reason: PlanReason = reason


def _gpu_runtime_ok(report: HardwareReport) -> bool:
    """Whether the loaded library set can offload: Vulkan, or a source build with GPUs."""
    return report.lib_set == "vulkan" or (report.lib_set == "source" and bool(report.gpus))


def _default_devices(gpus: tuple[GpuDevice, ...]) -> list[GpuDevice]:
    """llama.cpp's default device list: discrete GPUs, a repeated bus id skipped."""
    devices: list[GpuDevice] = []
    seen: set[str] = set()
    for gpu in gpus:
        if gpu.kind != KIND_DISCRETE or gpu.device_id in seen:
            continue
        if gpu.device_id is not None:
            seen.add(gpu.device_id)
        devices.append(gpu)
    return devices


def _is_rated(facts: GgufFacts) -> bool:
    return None not in (
        facts.attention_layers,
        facts.kv_bytes_per_token_per_layer,
        facts.recurrent_state_bytes_per_layer,
    )


def preview_plan(
    report: HardwareReport,
    *,
    request: str,
    guard_suspended: bool,
    session_fallback: PlanReason | None,
) -> tuple[GpuDevice | None, PlanReason | None]:
    """The rows of the plan table that need no model: the device, or why the CPU.

    The user's choice, the crash guard, a session fallback, the runtime, then
    the device, in that order; ``plan_compute`` reads the model's rows after.

    Args:
        report: The machine.
        request: ``"auto"``, ``"off"`` or ``"require"``.
        guard_suspended: Whether the crash guard turned the GPU off.
        session_fallback: The fallback this session chose, if any; it counts
            only under ``"auto"``.

    Returns:
        ``(None, reason)`` when a row decides the CPU, else the most-free
        discrete GPU and ``None``.
    """
    chosen = max(_default_devices(report.gpus), key=lambda gpu: gpu.vram_free, default=None)
    fallback = session_fallback if request == REQUEST_AUTO else None
    rows: tuple[tuple[bool, PlanReason], ...] = (
        (request == REQUEST_OFF, REASON_USER_OFF),
        (guard_suspended, REASON_GUARD_SUSPENDED),
        (fallback == REASON_FALLBACK_LOAD, REASON_FALLBACK_LOAD),
        (fallback == REASON_FALLBACK_INFERENCE, REASON_FALLBACK_INFERENCE),
        (not _gpu_runtime_ok(report), REASON_GPU_RUNTIME_UNAVAILABLE),
        (chosen is None, REASON_NO_DISCRETE_GPU),
    )
    reason: PlanReason | None = next((code for holds, code in rows if holds), None)
    return (None, reason) if reason is not None else (chosen, None)


def plan_compute(
    report: HardwareReport,
    facts: GgufFacts,
    *,
    n_ctx: int,
    request: str,
    threads: int | None,
    guard_suspended: bool,
    session_fallback: PlanReason | None,
) -> ComputePlan:
    """Plan the device, the GPU layers and the threads of one load.

    The first reason whose condition holds decides: the user's choice, the
    crash guard, a session fallback, the runtime, the device, the model, then
    how many layers fit the most-free discrete GPU.

    Args:
        report: The machine, refreshed after the previous model closed.
        facts: The model file's header facts.
        n_ctx: The context length.
        request: ``"auto"``, ``"off"`` or ``"require"``.
        threads: The user's thread setting; ``None`` = the default.
        guard_suspended: Whether the crash guard turned the GPU off.
        session_fallback: The fallback this session chose, if any.

    Returns:
        The plan; the CPU plan has no device, no GPU layers and ``main_gpu`` -1.

    Raises:
        GpuUnavailableError: ``request`` is ``"require"`` and the plan would
            run on the CPU.
    """
    chosen, early = preview_plan(
        report, request=request, guard_suspended=guard_suspended, session_fallback=session_fallback
    )
    rated = _is_rated(facts)
    fit = 0 if chosen is None or not rated else _layers_fit(facts, n_ctx, chosen.vram_free)
    fact_rows: tuple[tuple[bool, PlanReason], ...] = (
        (not rated, REASON_MODEL_UNRATED),
        (fit == 0, REASON_GPU_TOO_SMALL),
    )
    late: PlanReason | None = next((reason for holds, reason in fact_rows if holds), None)
    cpu_reason = early or late
    if cpu_reason is not None and request == REQUEST_REQUIRE:
        raise GpuUnavailableError(cpu_reason)
    device = None if cpu_reason is not None else chosen
    on_gpu = 0 if device is None else fit
    total = facts.n_layer + 1
    thread_count = effective_threads(report, threads)
    return ComputePlan(
        device=device,
        n_gpu_layers=_ALL_LAYERS if on_gpu == total else on_gpu,
        layers_on_gpu=on_gpu,
        layers_total=total,
        main_gpu=-1 if device is None else _default_devices(report.gpus).index(device),
        flash_attn=True,
        n_threads=thread_count,
        n_threads_batch=thread_count,
        ram_need=ram_need(facts, n_ctx, on_gpu),
        reason=cpu_reason or (REASON_GPU_FULL if on_gpu == total else REASON_GPU_PARTIAL),
        request=request,
        guard_suspended=guard_suspended,
        session_fallback=session_fallback,
    )


# The GPU crash guard. A GPU call writes a per-process in-flight marker and
# removes it when the call returns or raises; a marker whose process is gone
# means that process died inside a GPU call.
_MARKER_PREFIX = "gpu-inflight-"


def process_identity() -> tuple[int, float]:
    """This process's pid and start time, which together never repeat."""
    import psutil

    return os.getpid(), psutil.Process().create_time()


def process_alive(pid: int, create_time: float) -> bool:
    """Whether the process that had this pid and start time still runs.

    A reused pid has another start time, so it reads as gone. A process this
    user may not inspect is not proven gone, so it reads as alive.
    """
    import psutil

    try:
        return psutil.Process(pid).create_time() == create_time
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _config_dir() -> Path | None:
    """The app's config directory; ``None`` (with a warning) when unavailable."""
    try:
        return app_data_dir("config")
    except OSError as exc:
        log_warning(f"Config directory unavailable ({type(exc).__name__}); GPU crash guard off")
        return None


def _marker_path(config: Path, pid: int) -> Path:
    return config / f"{_MARKER_PREFIX}{pid}.json"


def write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON through a temp file and a rename, so no reader sees half a file.

    Raises:
        OSError: The file could not be written; no temp file is left behind.
    """
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")
    os.close(handle)
    temp = Path(name)
    try:
        _ = temp.write_text(json.dumps(payload), encoding="utf-8")
        _ = temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _write_marker(device: GpuDevice) -> Path | None:
    """Write this process's in-flight marker; ``None`` when it cannot be written."""
    config = _config_dir()
    if config is None:
        return None
    pid, create_time = process_identity()
    marker = _marker_path(config, pid)
    try:
        write_json_atomic(marker, {"pid": pid, "create_time": create_time, "device": device.name})
    except OSError as exc:
        log_warning(f"GPU in-flight marker not written ({type(exc).__name__}); call unguarded")
        return None
    return marker


@contextmanager
def gpu_call_guard(plan: ComputePlan) -> Generator[None, None, None]:
    """Mark a GPU call in flight for its duration; a CPU plan writes nothing.

    A marker that cannot be written leaves the call unguarded rather than
    blocking the GPU.

    Yields:
        Nothing; the marker exists until the block exits, by return or raise.
    """
    marker = None if plan.device is None else _write_marker(plan.device)
    try:
        yield
    finally:
        if marker is not None:
            try:
                marker.unlink(missing_ok=True)
            except OSError as exc:
                log_warning(
                    f"GPU in-flight marker not removed ({type(exc).__name__}); "
                    "the next launch may suspend the GPU"
                )


def clear_inflight_marker() -> None:
    """Remove this process's in-flight marker; never raises and never logs.

    Safe in an interrupt handler: it touches no runtime object.
    """
    with contextlib.suppress(OSError):
        _marker_path(app_data_dir("config"), os.getpid()).unlink(missing_ok=True)


_GUARD_FILE = "gpu-guard.json"
_NOT_SUSPENDED = GuardState(suspended=False, device=None)


def read_json_object(path: Path) -> dict[str, object] | None:
    """A JSON object file's contents; ``None`` (with a warning) for anything else."""
    try:
        data = cast("object", json.loads(path.read_bytes()))
    except (OSError, ValueError) as exc:
        log_warning(f"{path.name} unreadable ({type(exc).__name__}); ignored")
        return None
    if not isinstance(data, dict):
        log_warning(f"{path.name} is not a JSON object; ignored")
        return None
    return cast("dict[str, object]", data)


def _dead_marker_devices(config: Path) -> tuple[list[Path], list[str | None]]:
    """The in-flight markers whose process is gone, and the devices they name.

    A marker without an integer pid and a numeric start time is left in place.
    """
    markers: list[Path] = []
    devices: list[str | None] = []
    for marker in sorted(config.glob(f"{_MARKER_PREFIX}*.json")):
        data = read_json_object(marker)
        if data is None:
            continue
        pid, create_time, device = data.get("pid"), data.get("create_time"), data.get("device")
        if not isinstance(pid, int) or not isinstance(create_time, (int, float)):
            log_warning(f"{marker.name} has no process identity; left in place")
            continue
        if not process_alive(pid, create_time):
            markers.append(marker)
            devices.append(device if isinstance(device, str) else None)
    return markers, devices


def _check_guard(app_version: str) -> GuardState:
    config = _config_dir()
    if config is None:
        return _NOT_SUSPENDED
    guard_file = config / _GUARD_FILE
    data = (read_json_object(guard_file) if guard_file.exists() else None) or {}
    stored = data.get("device")
    state = _NOT_SUSPENDED
    if data.get("suspended_for") == app_version:
        state = GuardState(suspended=True, device=stored if isinstance(stored, str) else None)
    markers, devices = _dead_marker_devices(config)
    if not markers:
        return state
    tripped = GuardState(suspended=True, device=devices[0])
    try:
        write_json_atomic(guard_file, {"suspended_for": app_version, "device": tripped.device})
    except OSError as exc:
        log_warning(f"GPU guard trip not recorded ({type(exc).__name__}); markers kept")
        return tripped
    for marker in markers:
        with contextlib.suppress(OSError):
            marker.unlink(missing_ok=True)
    log_info(
        f"GPU guard tripped: a process died inside a GPU call on {tripped.device}; "
        f"GPU off for version {app_version}"
    )
    return tripped


def gpu_guard_check(app_version: str) -> GuardState:
    """Whether a crash inside a GPU call turned the GPU off, read once per process.

    A dead process's in-flight marker suspends the GPU for ``app_version``; a
    suspension recorded for another version no longer applies and is left
    as it is.

    Args:
        app_version: The running app's version.

    Returns:
        The guard state, the same for the rest of the process unless
        ``resume_gpu`` clears it.
    """
    with _STATE.lock:
        if _STATE.guard is None:
            _STATE.guard = _check_guard(app_version)
        return _STATE.guard


def resume_gpu(report: HardwareReport, *, rearm: Callable[[], None]) -> bool:
    """Turn the GPU back on after a guard trip, at the user's request.

    Args:
        report: The machine as this process loaded it.
        rearm: Re-arms the GPU library probe for the next launch.

    Returns:
        Whether a restart is needed before the GPU can be used: ``True``
        unless this process already offers a discrete GPU.
    """
    config = _config_dir()
    if config is not None:
        try:
            write_json_atomic(config / _GUARD_FILE, {"suspended_for": None, "device": None})
        except OSError as exc:
            log_warning(f"GPU guard reset not recorded ({type(exc).__name__})")
    rearm()
    with _STATE.lock:
        _STATE.guard = _NOT_SUSPENDED
    restart = not any(gpu.kind == KIND_DISCRETE for gpu in report.gpus)
    log_info(f"GPU resumed by the user; restart needed: {restart}")
    return restart


# Building a model: the load sequence around the summarizer factory.
LoadFailureKind = Literal["load-failed", "out-of-memory"]


class BuiltSummarizer(Protocol):
    """What the build needs of a constructed summarizer."""

    def warm_up(self) -> None:
        """Run one content-free completion, so the first summary starts warm."""
        ...

    def close(self) -> None:
        """Release the native model."""
        ...


S = TypeVar("S", bound=BuiltSummarizer)
R = TypeVar("R")


@dataclass(frozen=True)
class Loaded(Generic[S]):
    """A built summarizer and the plan it was built with.

    Attributes:
        summarizer: The summarizer.
        plan: The plan built: the one asked for, or the CPU plan after a fallback.
        fallback_reason: Why the GPU build failed, when the CPU plan replaced it.
    """

    summarizer: S
    plan: ComputePlan
    fallback_reason: str | None


class LoadFailedError(RuntimeError):
    """A build on the CPU failed; nothing is left to fall back to.

    Attributes:
        kind: ``"out-of-memory"`` when memory was the cause, else ``"load-failed"``.
        message: The failure, as the error's type and text.
    """

    def __init__(self, kind: LoadFailureKind, message: str) -> None:
        """Carry the failure's kind and text."""
        super().__init__(message)
        self.kind: LoadFailureKind = kind
        self.message: str = message


def _log_build(plan: ComputePlan, n_ctx: int, ceiling: int | None) -> None:
    device = "CPU" if plan.device is None else plan.device.name
    log_info(
        f"Model built on {device}: layers {plan.layers_on_gpu}/{plan.layers_total}, "
        f"threads {plan.n_threads}, flash attention {'on' if plan.flash_attn else 'off'}, "
        f"n_ctx {n_ctx}, ram_need {plan.ram_need}, "
        f"ceiling {'none' if ceiling is None else ceiling}, reason {plan.reason}"
    )


def _build_cpu(
    factory: Callable[[R, ComputePlan, int], S],
    record: R,
    n_ctx: int,
    plan: ComputePlan,
    ceiling: int | None,
) -> S:
    """Construct on the CPU: no marker, no warm-up; a failure says whether memory caused it."""
    available = _ram_available()
    try:
        summarizer = factory(record, plan, n_ctx)
    except IncompatibleModelError:
        raise  # a refused file is not a failed build
    except Exception as exc:
        out_of_memory = isinstance(exc, MemoryError) or plan.ram_need > available
        kind: LoadFailureKind = "out-of-memory" if out_of_memory else "load-failed"
        message = f"{type(exc).__name__}: {exc}"
        # The traceback goes to the log file only; the error raised below
        # carries none of it, so the failed load's memory is freed with it.
        logger = get_logger()
        logger.debug("Building the model on the CPU failed", exc_info=True)
    else:
        _log_build(plan, n_ctx, ceiling)
        return summarizer
    raise LoadFailedError(kind, message)


def build_summarizer(
    factory: Callable[[R, ComputePlan, int], S],
    record: R,
    *,
    n_ctx: int,
    plan: ComputePlan,
    allow_fallback: bool,
    on_preparing: Callable[[], None],
    plan_cpu: Callable[[], ComputePlan],
    ceiling: int | None,
) -> Loaded[S]:
    """Build a summarizer as ``factory(record, plan, n_ctx)``, with the load sequence around it.

    A GPU plan builds inside the crash guard's marker, then warms up. When
    that fails and a fallback is allowed, the CPU plan is built once, only
    after the failure is no longer being handled: the failed load's memory
    stays allocated while its exception is alive.

    Args:
        factory: Constructs a summarizer for a model record and a plan.
        record: The model to build.
        n_ctx: The context length.
        plan: The plan to build with.
        allow_fallback: Whether a failed GPU build falls back to the CPU.
        on_preparing: Called before the warm-up of a GPU build.
        plan_cpu: Returns the CPU plan to fall back to.
        ceiling: The model's context ceiling for this machine, for the log.

    Returns:
        The summarizer, the plan it was built with, and why the GPU build
        failed when the CPU plan replaced it.

    Raises:
        LoadFailedError: The CPU build failed.
        IncompatibleModelError: The factory refused the file, on either plan;
            it is raised as it is, with no fallback.
    """
    if plan.device is None:
        summarizer = _build_cpu(factory, record, n_ctx, plan, ceiling)
        return Loaded(summarizer=summarizer, plan=plan, fallback_reason=None)
    half_built: S | None = None
    try:
        with gpu_call_guard(plan):
            half_built = factory(record, plan, n_ctx)
            on_preparing()
            half_built.warm_up()
    except IncompatibleModelError:
        raise  # refused before any weight loaded: the CPU would refuse it too
    except Exception as exc:
        if not allow_fallback:
            if half_built is not None:
                half_built.close()
            raise
        failure = f"{type(exc).__name__}: {exc}"
    else:
        _log_build(plan, n_ctx, ceiling)
        return Loaded(summarizer=half_built, plan=plan, fallback_reason=None)
    if half_built is not None:
        half_built.close()
    log_warning(f"GPU build on {plan.device.name} failed ({failure}); building on the CPU")
    cpu_plan = plan_cpu()
    summarizer = _build_cpu(factory, record, n_ctx, cpu_plan, ceiling)
    return Loaded(summarizer=summarizer, plan=cpu_plan, fallback_reason=failure)


# llama-cpp-python's text for a failed decode; codes below -1 are fatal errors.
_DECODE_FAILURE = re.compile(r"llama_decode returned (-?\d+)")
_LAST_NON_FATAL_DECODE = -1


def is_gpu_fatal_decode(exc: BaseException) -> bool:
    """Whether an inference error is a fatal decode failure, not a full context or a Stop.

    Args:
        exc: The error a completion raised.

    Returns:
        ``True`` for ``RuntimeError("llama_decode returned N")`` with ``N`` below -1.
    """
    if not isinstance(exc, RuntimeError):
        return False
    match = _DECODE_FAILURE.fullmatch(str(exc))
    return match is not None and int(match.group(1)) < _LAST_NON_FATAL_DECODE


class TierEntry(Protocol):
    """What the tier recommendation reads of a catalog entry (GiB, 2**30 bytes)."""

    @property
    def id(self) -> str:
        """The entry's id."""
        ...

    @property
    def min_ram_gb(self) -> float:
        """RAM the entry needs."""
        ...

    @property
    def min_vram_gb(self) -> float | None:
        """Graphics memory a GPU tier needs; ``None`` for a processor tier."""
        ...

    @property
    def retired(self) -> bool:
        """Whether the entry is no longer offered."""
        ...


@dataclass(frozen=True)
class TierRecommendation:
    """The model a machine should start with.

    Attributes:
        entry_id: The recommended entry's id.
        below_minimum: Whether the machine is below every entry's RAM.
        device: The discrete GPU with the most memory; ``None`` without one.
    """

    entry_id: str
    below_minimum: bool
    device: str | None


def recommend_tier(
    report: HardwareReport,
    entries: Sequence[TierEntry],
    request: str,
    *,
    guard_suspended: bool,
) -> TierRecommendation:
    """Recommend a catalog entry from the machine's total RAM and graphics memory.

    Totals decide, never free memory: what is free is a load-time question.
    A GPU tier needs a usable GPU runtime, a discrete card with its graphics
    memory and the RAM its load uses; otherwise the largest processor tier
    the RAM holds wins, else the smallest one.

    Args:
        report: The machine.
        entries: The catalog entries, in catalog order; retired ones are skipped.
        request: The graphics mode: ``"auto"``, ``"off"`` or ``"require"``.
        guard_suspended: Whether the GPU crash guard turned the GPU off.

    Returns:
        The entry, whether the machine is below every entry, and the card compared.

    Raises:
        ValueError: No live processor tier exists.
    """
    live = [entry for entry in entries if not entry.retired]
    cpu_tiers = [entry for entry in live if entry.min_vram_gb is None]
    if not cpu_tiers:
        msg = "the catalog has no processor tier"
        raise ValueError(msg)
    ram_gib = report.ram_total / _GIB
    discrete = [gpu for gpu in report.gpus if gpu.kind == KIND_DISCRETE]
    card = max(discrete, key=lambda gpu: gpu.vram_total, default=None)
    device = None if card is None else card.name
    gpu_usable = request == REQUEST_AUTO and not guard_suspended and _gpu_runtime_ok(report)
    if card is not None and gpu_usable:
        vram_gib = card.vram_total / _GIB
        gpu_tiers = [
            entry
            for entry in live
            if entry.min_vram_gb is not None
            and vram_gib >= entry.min_vram_gb
            and ram_gib >= entry.min_ram_gb
        ]
        if gpu_tiers:
            best = max(gpu_tiers, key=lambda entry: entry.min_vram_gb or 0.0)
            return TierRecommendation(entry_id=best.id, below_minimum=False, device=device)
    fitting = [entry for entry in cpu_tiers if entry.min_ram_gb <= ram_gib]
    if fitting:
        best = max(fitting, key=lambda entry: entry.min_ram_gb)
        return TierRecommendation(entry_id=best.id, below_minimum=False, device=device)
    smallest = min(cpu_tiers, key=lambda entry: entry.min_ram_gb)
    return TierRecommendation(entry_id=smallest.id, below_minimum=True, device=device)
