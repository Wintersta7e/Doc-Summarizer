# SPDX-License-Identifier: MIT
"""Hardware facts and performance defaults.

Every thread count and GPU layer count the model is built with comes from a
``ComputePlan`` made here, so the loader, the CLI and the dev runner never
compute them separately. Nothing here imports the llama.cpp runtime: a caller
that needs to know whether the runtime can offload passes that fact in.
"""

from __future__ import annotations

import ctypes
import os
import struct
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, cast

# llama.cpp's split mode for "the whole model on one device".
LLAMA_SPLIT_MODE_NONE = 0

_ALL_LAYERS = -1
_MIN_DEFAULT_THREADS = 4
_FALLBACK_CPU_COUNT = 8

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
    """

    cpu_logical: int
    cpu_physical: int
    cpu_performance: int
    ram_total: int
    ram_available: int
    lib_set: str
    lib_reason: str


class _CpuRam(TypedDict):
    cpu_logical: int
    cpu_physical: int
    cpu_performance: int
    ram_total: int
    ram_available: int


@dataclass
class _ProcessState:
    """What this module reads once per process, under one lock."""

    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    report: HardwareReport | None = None

    def reset(self) -> None:
        """Forget everything read this process."""
        with self.lock:
            self.report = None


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
        split_mode: llama.cpp's ``split_mode``.
        flash_attn: Whether flash attention is requested.
        n_threads: CPU threads for generation (``0`` = llama.cpp decides).
        n_threads_batch: CPU threads for prompt processing.
        ram_need: Bytes of RAM the load is expected to take, when known.
        reason: Why the plan has this shape, a stable code.
        request: The graphics mode the user asked for.
        guard_suspended: Whether the memory guard is off for this session.
        session_fallback: A fallback chosen for this session, if any.
    """

    device: object | None = field(default=None, compare=False)
    n_gpu_layers: int = field(compare=False)
    layers_on_gpu: int = field(default=0, compare=False)
    layers_total: int = field(default=0, compare=False)
    main_gpu: int = field(compare=False)
    split_mode: int = field(default=LLAMA_SPLIT_MODE_NONE, compare=False)
    flash_attn: bool = field(default=True, compare=False)
    n_threads: int = field(compare=False)
    n_threads_batch: int = field(compare=False)
    ram_need: int = field(default=0, compare=False)
    reason: str = field(compare=False)
    request: str
    guard_suspended: bool = False
    session_fallback: str | None = None


def plan_from_layers(
    n_gpu_layers: int, n_threads: int | None, *, request: str, reason: str
) -> ComputePlan:
    """Build a plan from a known layer count and thread count.

    Args:
        n_gpu_layers: Layers to offload (``-1`` all, ``0`` CPU only).
        n_threads: CPU threads; ``None`` = half the cores, at least four;
            ``0`` = llama.cpp decides.
        request: The graphics mode the user asked for.
        reason: Why the plan has this shape.

    Returns:
        The plan.
    """
    if n_threads is None:
        cores = os.cpu_count() or _FALLBACK_CPU_COUNT
        n_threads = max(_MIN_DEFAULT_THREADS, cores // 2)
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
        return plan_from_layers(0, n_threads, request=request, reason="user_off")
    if request == "require" or (request == "auto" and offload_supported):
        return plan_from_layers(_ALL_LAYERS, n_threads, request=request, reason="gpu_full")
    if request == "auto":
        return plan_from_layers(0, n_threads, request=request, reason="gpu_runtime_unavailable")
    msg = f"unknown graphics mode: {request!r}"
    raise ValueError(msg)
