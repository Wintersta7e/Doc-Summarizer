# SPDX-License-Identifier: MIT
"""The hardware module: detection, threads, the memory model and the plan."""

from __future__ import annotations

import ctypes
import dataclasses
import importlib
import importlib.machinery
import logging
import os
import re
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast, final, get_type_hints

import pytest

from docsummarizer import hardware, settings
from docsummarizer.gguf import GgufFacts, IncompatibleModelError, inspect_gguf
from docsummarizer.hardware import DeviceApi, GpuDevice, HardwareReport
from docsummarizer.model_manager import DEFAULT_MODEL, ModelConfig
from docsummarizer.paths import app_data_dir
from tests.gguf_writer import write_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

_LOG = logging.getLogger(__name__)

_GIB = 2**30
_RECORD = 16
# Taken before conftest stubs it for every test.
_REAL_ADAPTER_USAGE = hardware.windows_adapter_usage


@pytest.fixture(autouse=True)
def _fresh_process_state() -> Iterator[None]:
    hardware._reset_process_state()
    yield
    hardware._reset_process_state()


def _report(
    *, cpu_logical: int = 16, cpu_physical: int = 8, cpu_performance: int = 8
) -> HardwareReport:
    return HardwareReport(
        cpu_logical=cpu_logical,
        cpu_physical=cpu_physical,
        cpu_performance=cpu_performance,
        ram_total=32 * _GIB,
        ram_available=16 * _GIB,
        lib_set="cpu",
        lib_reason="no-gpu",
        gpus=(),
    )


def _detect(
    *, gpu_device_count: int = 0, device_api: Callable[[Path], DeviceApi] | None = None
) -> HardwareReport:
    if device_api is None:
        return hardware.detect_hardware(
            lib_set="cpu", lib_reason="no-gpu", lib_dir=Path(), gpu_device_count=gpu_device_count
        )
    return hardware.detect_hardware(
        lib_set="vulkan",
        lib_reason="probe-ok",
        lib_dir=Path(),
        gpu_device_count=gpu_device_count,
        device_api=device_api,
    )


def _core_record(efficiency_class: int, relationship: int = 0) -> bytes:
    head = struct.pack("<IIBB", relationship, _RECORD, 0, efficiency_class)
    return head + bytes(_RECORD - len(head))


def test_windows_efficiency_class_records() -> None:
    hybrid = b"".join([_core_record(1)] * 8 + [_core_record(0)] * 16)
    uniform = b"".join([_core_record(0)] * 6)
    mixed = _core_record(1) + _core_record(2, relationship=2) + _core_record(0)
    stopped = _core_record(1) + struct.pack("<II", 0, 0) + _core_record(1) * 4
    for name, buf in (
        ("hybrid", hybrid),
        ("uniform", uniform),
        ("mixed", mixed),
        ("stopped", stopped),
    ):
        _LOG.info("%s buffer: %s bytes, %s records", name, len(buf), len(buf) // _RECORD)
    assert hardware._windows_performance_cores(hybrid) == 8
    assert hardware._windows_performance_cores(uniform) == 6
    # The non-core record carries the highest class byte, yet only cores count.
    assert hardware._windows_performance_cores(mixed) == 1
    assert hardware._windows_performance_cores(stopped) == 1
    assert hardware._windows_performance_cores(_core_record(1)[:12]) is None
    assert hardware._windows_performance_cores(b"") is None


class _CArg(Protocol):
    _obj: ctypes.c_uint32


def _fake_kernel32(
    data: bytes, *, first_result: int = 0, second_result: int = 1
) -> Callable[..., object]:
    """A `WinDLL` stand-in: answers the size query, then fills the buffer."""

    def query(relationship: int, buf: ctypes.Array[ctypes.c_char] | None, length: object) -> int:
        assert relationship == 0
        if buf is None:
            cast("_CArg", length)._obj.value = len(data)
            return first_result
        _ = ctypes.memmove(buf, data, len(data))
        return second_result

    def win_dll(name: str, *, use_last_error: bool) -> SimpleNamespace:
        assert (name, use_last_error) == ("kernel32", True)
        return SimpleNamespace(GetLogicalProcessorInformationEx=query)

    return win_dll


def test_windows_core_records_read_through_two_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the buffer sized wrong or the size query's error not checked."""
    data = _core_record(1) * 3
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 122, raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", _fake_kernel32(data), raising=False)
    assert hardware._read_windows_core_records() == data
    monkeypatch.setattr(ctypes, "WinDLL", _fake_kernel32(data, second_result=0), raising=False)
    assert hardware._read_windows_core_records() is None
    monkeypatch.setattr(ctypes, "WinDLL", _fake_kernel32(data, first_result=1), raising=False)
    assert hardware._read_windows_core_records() is None
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(ctypes, "WinDLL", _fake_kernel32(data), raising=False)
    assert hardware._read_windows_core_records() is None

    def no_dll(name: str, *, use_last_error: bool) -> object:
        raise OSError(name, use_last_error)

    monkeypatch.setattr(ctypes, "WinDLL", no_dll, raising=False)
    assert hardware._read_windows_core_records() is None


def _write_topology(sysfs: Path, cpus: str | None, pairs: dict[int, tuple[str, str]]) -> None:
    if cpus is not None:
        core_dir = sysfs / "devices" / "cpu_core"
        core_dir.mkdir(parents=True)
        _ = (core_dir / "cpus").write_text(cpus + "\n", encoding="utf-8")
    for cpu, (package, core) in pairs.items():
        topo = sysfs / "devices" / "system" / "cpu" / f"cpu{cpu}" / "topology"
        topo.mkdir(parents=True)
        _ = (topo / "physical_package_id").write_text(package + "\n", encoding="utf-8")
        _ = (topo / "core_id").write_text(core + "\n", encoding="utf-8")


def test_linux_cpu_core_collapses_to_physical(tmp_path: Path) -> None:
    pairs = {cpu: ("0", str(cpu // 2)) for cpu in range(16)}
    hybrid = tmp_path / "hybrid"
    _write_topology(hybrid, "0-15", pairs)
    assert hardware._linux_performance_cores(hybrid) == 8
    listed = tmp_path / "listed"
    _write_topology(listed, "0-3,8,10", pairs)
    assert hardware._linux_performance_cores(listed) == 4
    uniform = tmp_path / "uniform"
    _write_topology(uniform, None, pairs)
    assert hardware._linux_performance_cores(uniform) is None
    broken = tmp_path / "broken"
    _write_topology(broken, "0-15", {**pairs, 5: ("0", "x")})
    assert hardware._linux_performance_cores(broken) is None
    missing = tmp_path / "missing"
    _write_topology(missing, "0-15", {cpu: pairs[cpu] for cpu in range(15)})
    assert hardware._linux_performance_cores(missing) is None


def _patch_psutil(
    monkeypatch: pytest.MonkeyPatch, *, physical: int | None, total: int, available: int
) -> None:
    def cpu_count(*, logical: bool = True) -> int | None:
        assert not logical
        return physical

    monkeypatch.setattr("psutil.cpu_count", cpu_count)
    monkeypatch.setattr(
        "psutil.virtual_memory", lambda: SimpleNamespace(total=total, available=available)
    )


def _physical_cores_only(_platform: str, physical: int) -> int:
    return physical


def _eight_performance_cores(_platform: str, _physical: int) -> int:
    return 8


def test_detect_cpu_and_ram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    _patch_psutil(monkeypatch, physical=16, total=64 * _GIB, available=40 * _GIB)
    monkeypatch.setattr(hardware, "_performance_cores", _eight_performance_cores)
    assert hardware._detect_cpu_ram() == {
        "cpu_logical": 24,
        "cpu_physical": 16,
        "cpu_performance": 8,
        "ram_total": 64 * _GIB,
        "ram_available": 40 * _GIB,
    }
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    _patch_psutil(monkeypatch, physical=None, total=8 * _GIB, available=_GIB)
    assert hardware._detect_cpu_ram()["cpu_physical"] == 8
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    detected = hardware._detect_cpu_ram()
    assert (detected["cpu_logical"], detected["cpu_physical"]) == (1, 1)


def test_performance_cores_per_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a platform's reader ignored, or a reader's None not falling back."""
    found: dict[str, int | None] = {"win": 6, "linux": 4}

    def windows(_buf: bytes) -> int | None:
        return found["win"]

    def linux(_sysfs: Path) -> int | None:
        return found["linux"]

    monkeypatch.setattr(hardware, "_read_windows_core_records", lambda: b"records")
    monkeypatch.setattr(hardware, "_windows_performance_cores", windows)
    monkeypatch.setattr(hardware, "_linux_performance_cores", linux)
    assert hardware._performance_cores("win32", 12) == 6
    assert hardware._performance_cores("linux", 12) == 4
    assert hardware._performance_cores("darwin", 12) == 12
    found.update(win=None, linux=None)
    assert hardware._performance_cores("win32", 12) == 12
    assert hardware._performance_cores("linux", 12) == 12
    monkeypatch.setattr(hardware, "_read_windows_core_records", lambda: None)
    found["win"] = 6
    assert hardware._performance_cores("win32", 12) == 12
    found["linux"] = 0
    assert hardware._performance_cores("linux", 12) == 1


@pytest.mark.parametrize(
    ("logical", "physical", "performance", "expected"),
    [
        (32, 24, 8, 8),
        (16, 8, 8, 8),
        (8, 4, 4, 4),
        (4, 2, 2, 2),
        (12, 10, 2, 4),
    ],
    ids=["8P+16E", "8C-16T", "4C-8T", "2C-4T", "2P+8E"],
)
def test_default_threads_table(
    logical: int, physical: int, performance: int, expected: int
) -> None:
    """Mutation caught: `min(4, …)` dropped, or performance cores ignored."""
    report = _report(cpu_logical=logical, cpu_physical=physical, cpu_performance=performance)
    assert hardware.default_threads(report) == expected


def test_default_threads_with_physical_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    _patch_psutil(monkeypatch, physical=None, total=16 * _GIB, available=8 * _GIB)
    monkeypatch.setattr(hardware, "_performance_cores", _physical_cores_only)
    assert hardware.default_threads(_detect()) == 8 == max(1, 16 // 2)


def test_effective_threads_clamps() -> None:
    report = _report(cpu_logical=16, cpu_physical=8, cpu_performance=8)
    assert hardware.effective_threads(report, None) == hardware.default_threads(report)
    assert hardware.effective_threads(report, 0) == 1
    assert hardware.effective_threads(report, -3) == 1
    assert hardware.effective_threads(report, 6) == 6
    assert hardware.effective_threads(report, 16 + 5) == 16


def test_request_values_mirror_settings() -> None:
    assert hardware.REQUEST_AUTO == settings.GPU_MODE_AUTO
    assert hardware.REQUEST_OFF == settings.GPU_MODE_OFF
    assert hardware.REQUEST_REQUIRE not in settings.GPU_MODES


class _FakeDevices:
    """A `DeviceApi` over a list of `(ggml type, name, free, total, device_id)`."""

    def __init__(self, devices: list[tuple[int, str, int, int, str | None]]) -> None:
        self.devices: list[tuple[int, str, int, int, str | None]] = devices

    def count(self) -> int:
        return len(self.devices)

    def kind(self, index: int) -> int:
        return self.devices[index][0]

    def name(self, index: int) -> str:
        return self.devices[index][1]

    def description(self, index: int) -> str:
        return f"{self.devices[index][1]} card"

    def memory(self, index: int) -> tuple[int, int]:
        return self.devices[index][2], self.devices[index][3]

    def device_id(self, index: int) -> str | None:
        return self.devices[index][4]


class _Factory:
    """A `ggml_devices` stand-in that counts its calls."""

    def __init__(self, api: DeviceApi | Exception) -> None:
        self.api: DeviceApi | Exception = api
        self.calls: int = 0

    def __call__(self, lib_dir: Path) -> DeviceApi:
        assert isinstance(lib_dir, Path)
        self.calls += 1
        if isinstance(self.api, Exception):
            raise self.api
        return self.api


_FOUR_TYPES: list[tuple[int, str, int, int, str | None]] = [
    (0, "CPU", 30 * _GIB, 32 * _GIB, None),
    (1, "Discrete Card", 7 * _GIB, 8 * _GIB, "0000:01:00.0"),
    (2, "Integrated Graphics", 2 * _GIB, 4 * _GIB, None),
    (3, "Accelerator", _GIB, _GIB, None),
]


def test_device_fields() -> None:
    """Mutation caught: a field dropped or reordered, or ``description`` gone again."""
    assert [f.name for f in dataclasses.fields(GpuDevice)] == [
        "index",
        "name",
        "description",
        "kind",
        "vram_total",
        "vram_free",
        "device_id",
    ]
    assert "description" in dir(DeviceApi)


def test_ggml_types_map_to_kinds() -> None:
    api = _FakeDevices(_FOUR_TYPES)
    report = _detect(gpu_device_count=2, device_api=_Factory(api))
    assert report.gpus == (
        GpuDevice(
            index=1,
            name="Discrete Card",
            description="Discrete Card card",
            kind=hardware.KIND_DISCRETE,
            vram_total=8 * _GIB,
            vram_free=7 * _GIB,
            device_id="0000:01:00.0",
        ),
        GpuDevice(
            index=2,
            name="Integrated Graphics",
            description="Integrated Graphics card",
            kind=hardware.KIND_INTEGRATED,
            vram_total=4 * _GIB,
            vram_free=2 * _GIB,
            device_id=None,
        ),
    )
    assert report.device_api is api


def test_zero_device_count_makes_no_device_call() -> None:
    factory = _Factory(_FakeDevices(_FOUR_TYPES))
    report = _detect(gpu_device_count=0, device_api=factory)
    assert report.gpus == ()
    assert report.device_api is None
    assert factory.calls == 0


def test_binding_error_degrades_to_no_gpus(caplog: pytest.LogCaptureFixture) -> None:
    factory = _Factory(OSError("libggml.so: cannot open shared object file"))
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        report = _detect(gpu_device_count=1, device_api=factory)
    assert report.gpus == ()
    assert report.device_api is None
    assert factory.calls == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "OSError" in warnings[0]


def test_detect_is_cached_per_process() -> None:
    first = _detect()
    again = _detect(gpu_device_count=1, device_api=_Factory(_FakeDevices(_FOUR_TYPES)))
    assert again is first
    hardware._reset_process_state()
    fresh = _detect()
    assert fresh is not first


def test_refresh_rereads_only_free_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    _patch_psutil(monkeypatch, physical=8, total=32 * _GIB, available=20 * _GIB)
    monkeypatch.setattr(hardware, "_performance_cores", _physical_cores_only)
    api = _FakeDevices(list(_FOUR_TYPES))
    report = _detect(gpu_device_count=2, device_api=_Factory(api))
    api.devices[1] = (1, "Discrete Card", 3 * _GIB, 8 * _GIB, "0000:01:00.0")
    api.devices[2] = (2, "Integrated Graphics", _GIB, 4 * _GIB, None)
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    _patch_psutil(monkeypatch, physical=2, total=64 * _GIB, available=5 * _GIB)
    fresh = hardware.refresh(report)
    assert fresh.ram_available == 5 * _GIB
    assert [g.vram_free for g in fresh.gpus] == [3 * _GIB, _GIB]
    assert (
        dataclasses.replace(
            fresh,
            ram_available=report.ram_available,
            gpus=tuple(
                dataclasses.replace(g, vram_free=old.vram_free)
                for g, old in zip(fresh.gpus, report.gpus, strict=True)
            ),
        )
        == report
    )
    assert fresh.device_api is api
    cpu_only = _report()
    assert hardware.refresh(cpu_only).gpus == ()


_CARD = "Discrete Card card"
# A 12 GiB card ggml calls 11 GiB free whatever else runs: the driver's budget.
_CROWDED: list[tuple[int, str, int, int, str | None]] = [
    (0, "CPU", 30 * _GIB, 32 * _GIB, None),
    (1, "Discrete Card", 11 * _GIB, 12 * _GIB, "0000:01:00.0"),
    (2, "Integrated Graphics", 2 * _GIB, 4 * _GIB, None),
]


class _FakeAdapters:
    """An `AdapterUsageApi` over `(description, instance)` pairs and each readable instance."""

    def __init__(self, listed: list[tuple[str, str]], usage: dict[str, int]) -> None:
        self.listed: list[tuple[str, str]] = listed
        self.usage: dict[str, int] = usage
        self.error: Exception | None = None

    def adapters(self) -> list[tuple[str, str]]:
        if self.error is not None:
            raise self.error
        return self.listed

    def dedicated_usage(self, instance: str) -> int | None:
        return self.usage.get(instance)


def _detect_crowded(
    monkeypatch: pytest.MonkeyPatch, source: hardware.AdapterUsageApi | None
) -> tuple[HardwareReport, _FakeDevices]:
    monkeypatch.setattr(hardware, "windows_adapter_usage", lambda: source)
    api = _FakeDevices(list(_CROWDED))
    return _detect(gpu_device_count=2, device_api=_Factory(api)), api


def _auto_plan(report: HardwareReport) -> hardware.ComputePlan:
    return hardware.plan_compute(
        report,
        _QWEN3,
        n_ctx=_N_CTX,
        request=hardware.REQUEST_AUTO,
        threads=None,
        guard_suspended=False,
        session_fallback=None,
    )


def test_adapter_counter_caps_free_vram_so_the_plan_shrinks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Catches ggml's unmoving budget used alone while another process holds 9 GiB of 12.

    The card is listed twice, only one entry with a counter; the integrated GPU's
    counter must not touch its figure.
    """
    source = _FakeAdapters(
        [(_CARD, "luid_a"), (_CARD, "luid_b"), ("Integrated Graphics card", "luid_c")],
        {"luid_a": 9 * _GIB, "luid_c": 3 * _GIB},
    )
    report, _ = _detect_crowded(monkeypatch, source)
    assert [g.vram_free for g in report.gpus] == [3 * _GIB, 2 * _GIB]
    assert report.adapter_usage is source
    plan = _auto_plan(report)
    assert plan.reason == hardware.REASON_GPU_PARTIAL
    assert 0 < plan.layers_on_gpu < plan.layers_total


def test_without_the_counter_ggml_free_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    report, _ = _detect_crowded(monkeypatch, None)
    assert [g.vram_free for g in report.gpus] == [11 * _GIB, 2 * _GIB]
    assert report.adapter_usage is None
    assert _auto_plan(report).reason == hardware.REASON_GPU_FULL


def test_refresh_rereads_the_adapter_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the counter read once at startup, or ggml's lower figure ignored."""
    source = _FakeAdapters([(_CARD, "luid_a")], {"luid_a": 9 * _GIB})
    report, api = _detect_crowded(monkeypatch, source)
    assert report.gpus[0].vram_free == 3 * _GIB
    source.usage["luid_a"] = 512 * _MIB
    assert hardware.refresh(report).gpus[0].vram_free == 11 * _GIB
    source.usage["luid_a"] = 10 * _GIB
    assert hardware.refresh(report).gpus[0].vram_free == 2 * _GIB
    api.devices[1] = (1, "Discrete Card", _GIB, 12 * _GIB, "0000:01:00.0")
    assert hardware.refresh(report).gpus[0].vram_free == _GIB


@pytest.mark.parametrize(
    ("usage", "error", "problem"),
    [
        ({"luid_a": _GIB, "luid_b": _GIB}, None, "found on 2 adapters"),
        ({}, None, "found on 0 adapters"),
        ({"luid_a": _GIB}, OSError("counter"), "unreadable (OSError)"),
    ],
    ids=["two", "none", "failed"],
)
def test_counter_not_exactly_one_falls_back_logged_once(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    usage: dict[str, int],
    error: Exception | None,
    problem: str,
) -> None:
    """Catches a guess between two adapters, a failed read raising, or a log line per plan."""
    source = _FakeAdapters(
        [(_CARD, "luid_a"), (_CARD, "luid_b"), ("Other card", "luid_c")],
        {**usage, "luid_c": _GIB},
    )
    source.error = error
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        report, _ = _detect_crowded(monkeypatch, source)
        fresh = hardware.refresh(hardware.refresh(report))
        hardware._reset_process_state()
        _ = _detect_crowded(monkeypatch, source)
    assert [g.vram_free for g in fresh.gpus] == [11 * _GIB, 2 * _GIB]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings == [f"GPU adapter memory counter {problem}; using the driver's free memory"] * 2


def test_binding_error_drops_the_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "windows_adapter_usage", lambda: _FakeAdapters([], {}))
    report = _detect(gpu_device_count=1, device_api=_Factory(OSError("no device library")))
    assert report.adapter_usage is None


def test_adapter_counter_is_read_on_windows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert _REAL_ADAPTER_USAGE() is None
    monkeypatch.setattr(sys, "platform", "win32")
    assert isinstance(_REAL_ADAPTER_USAGE(), hardware._WindowsAdapters)


class _VoidRef(Protocol):
    _obj: ctypes.c_void_p


class _ValueRef(Protocol):
    _obj: hardware._CounterValue


class _GuidRef(Protocol):
    _obj: hardware._Guid


class _FakePdh:
    """A PDH library stand-in: each call answers its status; the query's closes are counted."""

    def __init__(self, statuses: tuple[int, int, int, int], counter_status: int) -> None:
        self.statuses: tuple[int, int, int, int] = statuses
        self.counter_status: int = counter_status
        self.paths: list[str] = []
        self.closed: list[int | None] = []

    def library(self) -> SimpleNamespace:
        def open_query(source: None, user: None, query: object) -> int:
            assert (source, user) == (None, None)
            cast("_VoidRef", query)._obj.value = 7
            return self.statuses[0]

        def add_counter(query: ctypes.c_void_p, path: str, user: None, counter: object) -> int:
            assert (query.value, user) == (7, None)
            self.paths.append(path)
            cast("_VoidRef", counter)._obj.value = 9
            return self.statuses[1]

        def collect(query: ctypes.c_void_p) -> int:
            assert query.value == 7
            return self.statuses[2]

        def formatted(counter: ctypes.c_void_p, fmt: int, kind: None, value: object) -> int:
            assert (counter.value, fmt, kind) == (9, 0x400, None)
            cast("_ValueRef", value)._obj.status = self.counter_status
            cast("_ValueRef", value)._obj.large = 9_158_062_080
            return self.statuses[3]

        def close(query: ctypes.c_void_p) -> int:
            self.closed.append(query.value)
            return 0

        return SimpleNamespace(
            PdhOpenQueryW=open_query,
            PdhAddEnglishCounterW=add_counter,
            PdhCollectQueryData=collect,
            PdhGetFormattedCounterValue=formatted,
            PdhCloseQuery=close,
        )


@pytest.mark.parametrize(
    ("statuses", "counter_status", "expected"),
    [
        ((0, 0, 0, 0), 0, 9_158_062_080),
        ((0, 1, 0, 0), 0, None),
        ((0, 0, 1, 0), 0, None),
        ((0, 0, 0, 1), 0, None),
        ((0, 0, 0, 0), 1, None),
    ],
    ids=["read", "no-instance", "collect", "format", "counter-status"],
)
def test_pdh_reads_dedicated_usage(
    monkeypatch: pytest.MonkeyPatch,
    statuses: tuple[int, int, int, int],
    counter_status: int,
    expected: int | None,
) -> None:
    """Catches the wrong counter path, a failed step read as a figure, or the query left open."""
    pdh = _FakePdh(statuses, counter_status)
    names: list[str] = []

    def win_dll(name: str) -> SimpleNamespace:
        names.append(name)
        return pdh.library()

    monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)
    usage = hardware._WindowsAdapters().dedicated_usage("luid_0x00000000_0x00012d06_phys_0")
    assert usage == expected
    assert names == ["pdh"]
    assert pdh.paths == ["\\GPU Adapter Memory(luid_0x00000000_0x00012d06_phys_0)\\Dedicated Usage"]
    assert pdh.closed == [7]


def test_pdh_open_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    pdh = _FakePdh((5, 0, 0, 0), 0)

    def win_dll(name: str) -> SimpleNamespace:
        assert name == "pdh"
        return pdh.library()

    monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)
    with pytest.raises(OSError, match=r"PdhOpenQueryW failed \(0x5\)"):
        _ = hardware._WindowsAdapters().dedicated_usage("luid_x")
    assert pdh.closed == []


_RELEASE = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p)
_ENUM = ctypes.CFUNCTYPE(
    ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
)
_DESC = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(hardware._AdapterDesc1))
_DXGI_ERROR_NOT_FOUND = 0x887A0002 - 2**32


class _FakeCom:
    """A COM object in memory: a pointer to a vtable of C function addresses."""

    def __init__(self, methods: Mapping[int, int]) -> None:
        self.vtable: ctypes.Array[ctypes.c_void_p] = (ctypes.c_void_p * 13)()
        for slot, address in methods.items():
            self.vtable[slot] = address
        self.head: ctypes.c_void_p = ctypes.c_void_p(ctypes.addressof(self.vtable))

    @property
    def address(self) -> int:
        return ctypes.addressof(self.head)


class _FakeDxgi:
    """A DXGI stand-in: a factory listing `(description, luid low, luid high)` adapters."""

    def __init__(
        self, cards: list[tuple[str, int, int]], *, create: int = 0, desc: int = 0
    ) -> None:
        self.released: list[str] = []
        self.iids: list[bytes] = []
        self.create: int = create
        # The C callbacks, alive as long as the fake.
        self.callbacks: list[object] = []
        self.adapters: list[_FakeCom] = [
            _FakeCom({2: self._release(name), 10: self._desc(name, low, high, desc)})
            for name, low, high in cards
        ]
        self.factory: _FakeCom = _FakeCom({2: self._release("factory"), 12: self._enum()})

    def _release(self, name: str) -> int:
        def release(_this: int) -> int:
            self.released.append(name)
            return 0

        callback = _RELEASE(release)
        self.callbacks.append(callback)
        return ctypes.cast(callback, ctypes.c_void_p).value or 0

    def _desc(self, name: str, low: int, high: int, status: int) -> int:
        def get_desc1(_this: int, out: ctypes._Pointer[hardware._AdapterDesc1]) -> int:
            out.contents.description = name
            luid = cast("hardware._Luid", out.contents.luid)
            luid.low = low
            luid.high = high
            return status

        callback = _DESC(get_desc1)
        self.callbacks.append(callback)
        return ctypes.cast(callback, ctypes.c_void_p).value or 0

    def _enum(self) -> int:
        def enum_adapters1(_this: int, index: int, out: ctypes._Pointer[ctypes.c_void_p]) -> int:
            if index >= len(self.adapters):
                return _DXGI_ERROR_NOT_FOUND
            out[0] = self.adapters[index].address
            return 0

        callback = _ENUM(enum_adapters1)
        self.callbacks.append(callback)
        return ctypes.cast(callback, ctypes.c_void_p).value or 0

    def library(self) -> SimpleNamespace:
        def create_factory(iid: object, out: object) -> int:
            self.iids.append(bytes(cast("_GuidRef", iid)._obj))
            cast("_VoidRef", out)._obj.value = self.factory.address
            return self.create

        return SimpleNamespace(CreateDXGIFactory1=create_factory)


def _dxgi(monkeypatch: pytest.MonkeyPatch, fake: _FakeDxgi) -> None:
    def win_dll(name: str) -> SimpleNamespace:
        assert name == "dxgi"
        return fake.library()

    monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)


def test_dxgi_lists_adapters_with_counter_instances(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the wrong factory IID, a LUID half misformatted, or an object not released."""
    fake = _FakeDxgi([("Card A", 0x12D06, 0), ("Card A", 0x63C2F, -1)])
    _dxgi(monkeypatch, fake)
    assert hardware._WindowsAdapters().adapters() == [
        ("Card A", "luid_0x00000000_0x00012d06_phys_0"),
        ("Card A", "luid_0xffffffff_0x00063c2f_phys_0"),
    ]
    assert fake.iids == [bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387")]
    assert fake.released == ["Card A", "Card A", "factory"]


def test_dxgi_failures_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    no_factory = _FakeDxgi([("Card A", 1, 0)], create=-1)
    _dxgi(monkeypatch, no_factory)
    with pytest.raises(OSError, match=r"CreateDXGIFactory1 failed \(0xffffffff\)"):
        _ = hardware._WindowsAdapters().adapters()
    assert no_factory.released == []
    no_desc = _FakeDxgi([("Card A", 1, 0)], desc=1)
    _dxgi(monkeypatch, no_desc)
    with pytest.raises(OSError, match=r"GetDesc1 failed \(0x1\)"):
        _ = hardware._WindowsAdapters().adapters()
    assert no_desc.released == ["Card A", "factory"]


def test_startup_line_lists_report(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 24)
    _patch_psutil(monkeypatch, physical=16, total=64 * _GIB, available=40 * _GIB)
    monkeypatch.setattr(hardware, "_performance_cores", _eight_performance_cores)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        _ = _detect(gpu_device_count=2, device_api=_Factory(_FakeDevices(_FOUR_TYPES)))
        _ = _detect()
    lines = [r.getMessage() for r in caplog.records if r.name == "DocSummarizer"]
    _LOG.info("startup lines: %s", lines)
    assert len(lines) == 1
    for part in (
        "vulkan",
        "probe-ok",
        "Discrete Card",
        "discrete",
        "Integrated Graphics",
        "integrated",
        "24 logical",
        "16 physical",
        "8 performance",
        str(64 * _GIB),
        str(8 * _GIB),
        str(7 * _GIB),
    ):
        assert part in lines[0], part


@final
class _IndexedCard:
    """One discrete card that ggml names by backend index, as Vulkan does."""

    def __init__(self, description: str) -> None:
        self._description: str = description

    def count(self) -> int:
        return 1

    def kind(self, index: int) -> int:
        assert index == 0
        return 1

    def name(self, index: int) -> str:
        assert index == 0
        return "Vulkan0"

    def description(self, index: int) -> str:
        assert index == 0
        return self._description

    def memory(self, index: int) -> tuple[int, int]:
        assert index == 0
        return 6 * _GIB, 8 * _GIB

    def device_id(self, index: int) -> str | None:
        assert index == 0
        return None


def indexed_card(description: str) -> GpuDevice:
    """The card as the hardware report reads it from ggml."""
    (card,) = hardware._read_gpus(_IndexedCard(description), None)
    return card


@pytest.mark.parametrize(
    ("description", "shown"), [("Example GPU 1234", "Example GPU 1234"), ("", "Vulkan0")]
)
def test_startup_line_names_card_by_description(
    caplog: pytest.LogCaptureFixture, description: str, shown: str
) -> None:
    """The log names the card the user owns, not ggml's backend index.

    Mutation caught: the line printing ``name`` (``Vulkan0``) over the
    description, or an empty description printed instead of the name.
    """
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        _ = _detect(gpu_device_count=1, device_api=_Factory(_IndexedCard(description)))
    (line,) = [r.getMessage() for r in caplog.records if r.name == "DocSummarizer"]
    _LOG.info("startup line: %s", line)
    assert f"GPU 0 {shown} (discrete" in line


class _Ref(Protocol):
    _obj: ctypes.c_size_t


class _PropsView(Protocol):
    device_id: bytes | None


class _PropsRef(Protocol):
    _obj: _PropsView


def _fake_ggml(*, props: bool) -> tuple[SimpleNamespace, SimpleNamespace]:
    """A `libggml` / `libggml-base` pair holding two devices."""
    devices = [(0, b"CPU", 10, 20, None), (1, b"Card \xff", 5, 8, b"0000:03:00.0")]

    def dev_count() -> int:
        return len(devices)

    def dev_get(index: int) -> int:
        return 1000 + index

    def dev_type(dev: int) -> int:
        return devices[dev - 1000][0]

    def dev_name(dev: int) -> bytes:
        return devices[dev - 1000][1]

    def dev_description(dev: int) -> bytes:
        return b"Model " + devices[dev - 1000][1]

    def dev_memory(dev: int, free: object, total: object) -> None:
        cast("_Ref", free)._obj.value = devices[dev - 1000][2]
        cast("_Ref", total)._obj.value = devices[dev - 1000][3]

    def dev_get_props(dev: int, out: object) -> None:
        cast("_PropsRef", out)._obj.device_id = devices[dev - 1000][4]

    ggml = SimpleNamespace(ggml_backend_dev_count=dev_count, ggml_backend_dev_get=dev_get)
    base = SimpleNamespace(
        ggml_backend_dev_type=dev_type,
        ggml_backend_dev_name=dev_name,
        ggml_backend_dev_description=dev_description,
        ggml_backend_dev_memory=dev_memory,
    )
    if props:
        base.ggml_backend_dev_get_props = dev_get_props
    return ggml, base


def _bound(lib: SimpleNamespace, function: str, attribute: str) -> object:
    """What the binding set on a fake library function (``restype``, ``argtypes``)."""
    bound = cast("object", getattr(lib, f"ggml_backend_dev_{function}"))
    return cast("object", getattr(bound, attribute))


def test_ggml_devices_against_fake_cdll(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Catches a wrong ctypes type, an undecoded name, or a missing props symbol not degrading."""
    opened: list[str] = []

    def install(*, props: bool) -> tuple[SimpleNamespace, SimpleNamespace]:
        ggml, base = _fake_ggml(props=props)

        def cdll(path: str) -> SimpleNamespace:
            opened.append(Path(path).name)
            return base if "base" in Path(path).name else ggml

        monkeypatch.setattr(ctypes, "CDLL", cdll)
        return ggml, base

    ggml, base = install(props=True)
    api = hardware.ggml_devices(tmp_path)
    _LOG.info("opened: %s", opened)
    assert sorted(opened) == sorted(hardware._ggml_library_names(sys.platform))
    assert _bound(ggml, "count", "restype") is ctypes.c_size_t
    assert _bound(ggml, "get", "argtypes") == [ctypes.c_size_t]
    assert _bound(ggml, "get", "restype") is ctypes.c_void_p
    assert _bound(base, "type", "restype") is ctypes.c_int
    assert _bound(base, "name", "restype") is ctypes.c_char_p
    assert _bound(base, "description", "argtypes") == [ctypes.c_void_p]
    assert _bound(base, "description", "restype") is ctypes.c_char_p
    assert _bound(base, "memory", "argtypes") == [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    assert _bound(base, "memory", "restype") is None
    assert api.count() == 2
    assert [api.kind(i) for i in range(2)] == [0, 1]
    assert api.name(1) == "Card �"
    assert api.description(1) == "Model Card �"
    assert api.memory(1) == (5, 8)
    assert api.device_id(0) is None
    assert api.device_id(1) == "0000:03:00.0"

    _ = install(props=False)
    assert hardware.ggml_devices(tmp_path).device_id(1) is None

    def missing(path: str) -> SimpleNamespace:
        raise OSError(path)

    monkeypatch.setattr(ctypes, "CDLL", missing)
    library = hardware._ggml_library_names(sys.platform)[0]
    with pytest.raises(OSError, match=re.escape(library)):
        _ = hardware.ggml_devices(tmp_path)

    ggml, base = _fake_ggml(props=True)
    del ggml.ggml_backend_dev_count

    def no_count(path: str) -> SimpleNamespace:
        return base if "base" in Path(path).name else ggml

    monkeypatch.setattr(ctypes, "CDLL", no_count)
    with pytest.raises(AttributeError, match="ggml_backend_dev_count"):
        _ = hardware.ggml_devices(tmp_path)


@pytest.mark.parametrize(
    ("platform", "names"),
    [
        ("win32", ("ggml.dll", "ggml-base.dll")),
        ("darwin", ("libggml.dylib", "libggml-base.dylib")),
        ("linux", ("libggml.so.0", "libggml-base.so.0")),
    ],
)
def test_ggml_library_names_per_platform(platform: str, names: tuple[str, str]) -> None:
    """Catches macOS given the Linux names: the binding fails and its GPU is never seen."""
    assert hardware._ggml_library_names(platform) == names


def test_ggml_devices_binds_linux_soname_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Catches the unversioned Linux names: a staged set holds only the SONAME files.

    In an installed wheel the unversioned names are separate files, so binding them
    maps a second ggml beside the one ``libllama.so`` loaded.
    """
    for name in ("libggml.so.0", "libggml-base.so.0", "libllama.so"):
        _ = (tmp_path / name).write_bytes(b"")
    ggml, base = _fake_ggml(props=True)
    opened: list[str] = []

    def cdll(path: str) -> SimpleNamespace:
        if not Path(path).is_file():
            raise OSError(path)
        opened.append(Path(path).name)
        return base if "base" in Path(path).name else ggml

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", cdll)
    api = hardware.ggml_devices(tmp_path)
    _LOG.info("opened: %s", opened)
    assert opened == ["libggml.so.0", "libggml-base.so.0"]
    assert api.count() == 2


def test_ggml_devices_binds_installed_library() -> None:
    # The path finder sees only the installed package, never a stand-in another
    # test put in sys.modules or on sys.meta_path.
    spec = importlib.machinery.PathFinder.find_spec("llama_cpp")
    if spec is None or spec.origin is None:
        pytest.skip("llama-cpp-python is not installed")
    llama_cpp = importlib.import_module("llama_cpp")
    assert getattr(llama_cpp, "__file__", None) == spec.origin
    lib_dir = Path(spec.origin).parent / "lib"
    probe = ctypes.CDLL(str(lib_dir / hardware._ggml_library_names(sys.platform)[0]))
    if not hasattr(probe, "ggml_backend_dev_count"):
        pytest.skip("llama-cpp-python without the ggml device API")
    api = hardware.ggml_devices(lib_dir)
    devices = [(i, api.kind(i), api.name(i)) for i in range(api.count())]
    _LOG.info("ggml devices: %s %s", api.count(), devices)
    assert api.count() >= 1
    assert 0 in [kind for _, kind, _ in devices]


_MIB = 2**20
_BOS, _EOS = "<s>", "</s>"
# Qwen3-4B's header facts (the worked figures the layer fit was checked against).
_QWEN3 = GgufFacts(
    architecture="qwen3",
    name=None,
    license=None,
    file_bytes=2_497_281_120,
    n_layer=36,
    n_vocab=151_936,
    trained_ctx=262_144,
    output_tensor_bytes=319_065_600,
    attention_layers=36,
    kv_bytes_per_token_per_layer=4_096,
    recurrent_state_bytes_per_layer=0,
    chat_template=None,
    bos_token=_BOS,
    eos_token=_EOS,
    eos_token_id=None,
)
_UNRATED = dataclasses.replace(
    _QWEN3,
    architecture="other",
    attention_layers=None,
    kv_bytes_per_token_per_layer=None,
    recurrent_state_bytes_per_layer=None,
)


def test_layer_fit_matches_worked_figures() -> None:
    """Mutation caught: the output layer not counted first, or the 1 GiB margin dropped."""
    fits = [hardware._layers_fit(_QWEN3, 8192, int(0.9 * g * _GIB)) for g in (16, 6, 4, 2)]
    assert fits == [37, 37, 23, 3]
    assert hardware._layers_fit(_QWEN3, 8192, 1_657 * _MIB) == 0
    assert hardware._layers_fit(_QWEN3, 8192, 1_658 * _MIB) == 1
    assert hardware._gpu_need(_QWEN3, 8192, 0) == 0


def test_ram_need_formula() -> None:
    assert hardware.ram_need(_QWEN3, 8192, 0) == 6_765_046_464
    assert hardware.ram_need(_QWEN3, 8192, 23) == 2_726_454_348
    assert hardware.ram_need(_QWEN3, 8192, 37) == 881_590_272
    fb, wo = _QWEN3.file_bytes, _QWEN3.output_tensor_bytes
    compute = _QWEN3.n_vocab * 512 * 4 + 32 * _MIB
    assert hardware.ram_need(_UNRATED, 8192, 0) == 2 * fb - wo + compute + 512 * _MIB


def test_max_ctx_is_the_largest_fitting_multiple() -> None:
    budgets = [8 * _GIB - 635 * _MIB, 16 * _GIB, 6 * _GIB]
    ceilings = [hardware.max_ctx(_QWEN3, b) for b in budgets]
    assert ceilings == [15_360, 77_824, 5_120]
    for budget, ceiling in zip(budgets, ceilings, strict=True):
        assert ceiling is not None
        assert hardware.ram_need(_QWEN3, ceiling, 0) <= budget
        assert budget < hardware.ram_need(_QWEN3, ceiling + 1024, 0)
    assert hardware.max_ctx(_UNRATED, 16 * _GIB) is None
    no_attention = dataclasses.replace(_QWEN3, kv_bytes_per_token_per_layer=0)
    assert hardware.max_ctx(no_attention, 16 * _GIB) is None
    assert hardware.max_ctx(_QWEN3, hardware.ram_need(_QWEN3, 0, 0) - 1) == 0


def test_hybrid_state_counts_once_per_recurrent_layer(tmp_path: Path) -> None:
    path = write_gguf(
        tmp_path / "hybrid.gguf",
        kv={
            "general.architecture": "qwen35",
            "qwen35.block_count": 32,
            "qwen35.embedding_length": 8,
            "qwen35.attention.head_count": 2,
            "qwen35.full_attention_interval": 4,
            "qwen35.ssm.conv_kernel": 4,
            "qwen35.ssm.inner_size": 4096,
            "qwen35.ssm.group_count": 16,
            "qwen35.ssm.state_size": 128,
            "tokenizer.ggml.tokens": [f"t{index}" for index in range(16)],
        },
        tensors=[("token_embd.weight", [8, 16], 0, 512)],
    )
    facts = inspect_gguf(path)
    assert facts.recurrent_state_bytes_per_layer == 2_195_456
    stateless = dataclasses.replace(facts, recurrent_state_bytes_per_layer=0)
    full = facts.n_layer + 1
    deltas = [
        hardware._gpu_need(facts, n_ctx, full) - hardware._gpu_need(stateless, n_ctx, full)
        for n_ctx in (512, 8192, 32768)
    ]
    _LOG.info("recurrent state at full offload: %s", deltas)
    assert deltas == [int(50.25 * _MIB)] * 3


def test_ram_is_low() -> None:
    report = dataclasses.replace(_report(), ram_total=32 * _GIB, ram_available=16 * _GIB)
    plan = hardware.plan_from_layers(0, 4, request="off", reason="user_off")
    assert hardware.ram_is_low(dataclasses.replace(plan, ram_need=20 * _GIB), report)
    oversold = dataclasses.replace(report, ram_available=40 * _GIB)
    assert hardware.ram_is_low(dataclasses.replace(plan, ram_need=35 * _GIB), oversold)
    assert not hardware.ram_is_low(dataclasses.replace(plan, ram_need=10 * _GIB), report)


def _gpu(
    index: int, kind: str, free: int, total: int = 16 * _GIB, device_id: str | None = None
) -> GpuDevice:
    return GpuDevice(
        index=index,
        name=f"gpu{index}",
        description="",
        kind=kind,
        vram_total=total,
        vram_free=free,
        device_id=device_id,
    )


_DISCRETE, _INTEGRATED = hardware.KIND_DISCRETE, hardware.KIND_INTEGRATED
_BIG = _gpu(0, _DISCRETE, int(0.9 * 16 * _GIB))
_N_CTX = 8192


class _Row(NamedTuple):
    """One row of the reason table: the inputs, then the plan they must give."""

    name: str
    reason: str
    layers: int = 0
    device: int | None = None
    lib_set: str = "vulkan"
    gpus: tuple[GpuDevice, ...] = (_BIG,)
    facts: GgufFacts = _QWEN3
    request: str = "auto"
    guard: bool = False
    fallback: hardware.PlanReason | None = None


_PLAN_ROWS = [
    _Row("no-gpu", "no_discrete_gpu", gpus=()),
    _Row("integrated-only", "no_discrete_gpu", gpus=(_gpu(0, _INTEGRATED, 16 * _GIB),)),
    _Row("full", "gpu_full", -1, 0),
    _Row("partial", "gpu_partial", 23, 0, gpus=(_gpu(0, _DISCRETE, int(0.9 * 4 * _GIB)),)),
    _Row("too-small", "gpu_too_small", gpus=(_gpu(0, _DISCRETE, _GIB),)),
    _Row("off", "user_off", request="off"),
    _Row("guard", "guard_suspended", guard=True),
    _Row("fallback-load", "fallback_load", fallback="fallback_load"),
    _Row("fallback-inference", "fallback_inference", fallback="fallback_inference"),
    _Row("set-c", "gpu_runtime_unavailable", lib_set="cpu"),
    _Row("legacy", "gpu_runtime_unavailable", lib_set="legacy"),
    _Row("source-gpu", "gpu_full", -1, 0, lib_set="source"),
    _Row("source-no-gpu", "gpu_runtime_unavailable", lib_set="source", gpus=()),
    _Row("unrated", "model_unrated", facts=_UNRATED),
]


def _plan_report(row: _Row) -> HardwareReport:
    return dataclasses.replace(_report(), lib_set=row.lib_set, gpus=row.gpus)


def _plan(row: _Row, *, threads: int | None = None) -> hardware.ComputePlan:
    return hardware.plan_compute(
        _plan_report(row),
        row.facts,
        n_ctx=_N_CTX,
        request=row.request,
        threads=threads,
        guard_suspended=row.guard,
        session_fallback=row.fallback,
    )


@pytest.mark.parametrize("row", _PLAN_ROWS, ids=[row.name for row in _PLAN_ROWS])
def test_plan_table(row: _Row) -> None:
    _LOG.info("reason table rows: %s", len(_PLAN_ROWS))
    plan = _plan(row)
    device = None if plan.device is None else plan.device.index
    assert (plan.reason, plan.n_gpu_layers, device) == (row.reason, row.layers, row.device)


def test_two_discrete_gpus_pick_most_free() -> None:
    gpus = (
        _gpu(0, _DISCRETE, 6 * _GIB, device_id="a"),
        _gpu(1, _INTEGRATED, 14 * _GIB),
        _gpu(2, _DISCRETE, 12 * _GIB, device_id="b"),
    )
    plan = _plan(_Row("two", "gpu_full", gpus=gpus))
    assert plan.device is not None
    assert (plan.device.index, plan.main_gpu) == (2, 1)
    repeated = (gpus[0], _gpu(1, _DISCRETE, 7 * _GIB, device_id="a"), gpus[2])
    plan = _plan(_Row("repeated", "gpu_full", gpus=repeated))
    assert plan.device is not None
    assert (plan.device.index, plan.main_gpu) == (2, 1)
    unknown_ids = (_gpu(0, _DISCRETE, 6 * _GIB), _gpu(1, _DISCRETE, 12 * _GIB))
    assert _plan(_Row("no-ids", "gpu_full", gpus=unknown_ids)).main_gpu == 1
    tie = (_gpu(0, _DISCRETE, 12 * _GIB), _gpu(1, _DISCRETE, 12 * _GIB))
    assert _plan(_Row("tie", "gpu_full", gpus=tie)).main_gpu == 0


def test_require_raises_each_cpu_reason() -> None:
    rows = [
        _Row("guard", "guard_suspended", guard=True),
        _Row("set-c", "gpu_runtime_unavailable", lib_set="cpu"),
        _Row("source-no-gpu", "gpu_runtime_unavailable", lib_set="source", gpus=()),
        _Row("integrated", "no_discrete_gpu", gpus=(_gpu(0, _INTEGRATED, 16 * _GIB),)),
        _Row("unrated", "model_unrated", facts=_UNRATED),
        _Row("too-small", "gpu_too_small", gpus=(_gpu(0, _DISCRETE, _GIB),)),
    ]
    for row in rows:
        with pytest.raises(hardware.GpuUnavailableError) as caught:
            _ = _plan(row._replace(request="require"))
        assert caught.value.reason == row.reason
    fallback = _Row("fallback", "gpu_full", request="require", fallback="fallback_load")
    plan = _plan(fallback)
    assert (plan.reason, plan.n_gpu_layers) == ("gpu_full", -1)


def test_reason_precedence_follows_table_order() -> None:
    integrated = (_gpu(0, _INTEGRATED, 16 * _GIB),)
    rows = [
        _Row("off-first", "user_off", request="off", guard=True, lib_set="cpu"),
        _Row(
            "guard-second", "guard_suspended", guard=True, fallback="fallback_load", lib_set="cpu"
        ),
        _Row("fallback-third", "fallback_inference", fallback="fallback_inference", lib_set="cpu"),
        _Row("runtime-fourth", "gpu_runtime_unavailable", lib_set="cpu", facts=_UNRATED),
        _Row("discrete-fifth", "no_discrete_gpu", gpus=integrated, facts=_UNRATED),
    ]
    assert [_plan(row).reason for row in rows] == [row.reason for row in rows]


_MODEL_FREE_REASONS = frozenset(
    {
        "user_off",
        "guard_suspended",
        "fallback_load",
        "fallback_inference",
        "gpu_runtime_unavailable",
        "no_discrete_gpu",
    }
)


@pytest.mark.parametrize("row", _PLAN_ROWS, ids=[row.name for row in _PLAN_ROWS])
def test_preview_plan_rows(row: _Row) -> None:
    """Rows that need no model decide before one is read; otherwise the GPU is named.

    Catches a preview that skips a row (a fallback shown as a GPU plan) or
    disagrees with the plan a load makes.
    """
    device, reason = hardware.preview_plan(
        _plan_report(row),
        request=row.request,
        guard_suspended=row.guard,
        session_fallback=row.fallback,
    )
    if row.reason in _MODEL_FREE_REASONS:
        assert (device, reason) == (None, row.reason)
    else:
        assert (device, reason) == (row.gpus[0], None)


def test_preview_plan_picks_most_free_discrete_and_gates_fallback() -> None:
    """The most-free discrete GPU, never an integrated one; a fallback only under auto.

    Catches a preview that takes the first GPU, counts an integrated GPU, or
    applies a session fallback to an explicit request.
    """
    gpus = (
        _gpu(0, _DISCRETE, 2 * _GIB),
        _gpu(1, _DISCRETE, 8 * _GIB),
        _gpu(2, _INTEGRATED, 15 * _GIB),
    )
    report = dataclasses.replace(_report(), lib_set="vulkan", gpus=gpus)

    def preview(request: str) -> tuple[GpuDevice | None, hardware.PlanReason | None]:
        return hardware.preview_plan(
            report, request=request, guard_suspended=False, session_fallback="fallback_load"
        )

    assert preview("auto") == (None, "fallback_load")
    assert preview("require") == (gpus[1], None)


def test_cpu_plan_and_flash_attention() -> None:
    assert hardware.LLAMA_SPLIT_MODE_NONE == 0
    for row in _PLAN_ROWS:
        plan = _plan(row, threads=6)
        if plan.n_gpu_layers == 0:
            assert (plan.n_gpu_layers, plan.main_gpu, plan.layers_on_gpu) == (0, -1, 0)
            assert plan.device is None
        assert plan.flash_attn is True
        threads = hardware.effective_threads(_plan_report(row), 6)
        assert plan.n_threads == plan.n_threads_batch == threads
        assert plan.ram_need == hardware.ram_need(row.facts, _N_CTX, plan.layers_on_gpu)
        assert plan.layers_total == row.facts.n_layer + 1
    automatic = _plan(_PLAN_ROWS[0])
    assert automatic.n_threads == hardware.default_threads(_plan_report(_PLAN_ROWS[0]))


def test_plan_equality_is_load_identity() -> None:
    small = _Row("small", "gpu_partial", gpus=(_gpu(0, _DISCRETE, int(0.9 * 4 * _GIB)),))
    full, partial = _plan(_PLAN_ROWS[2]), _plan(small)
    assert (full.n_gpu_layers, partial.n_gpu_layers) == (-1, 23)
    assert full == partial
    assert _plan(small._replace(request="off")) != full
    assert _plan(small._replace(guard=True)) != full
    assert _plan(small._replace(fallback="fallback_load")) != full


def test_plan_reasons_are_one_vocabulary() -> None:
    """Mutation caught: a code dropped from or added beside the `Literal`, or a field left `str`."""
    namespace = cast("Mapping[str, object]", vars(hardware))
    codes = [value for key, value in namespace.items() if key.startswith("REASON_")]
    _LOG.info("reason constants: %s %s", len(codes), codes)
    assert codes
    assert tuple(codes) == hardware.PLAN_REASONS
    produced = {_plan(row).reason for row in _PLAN_ROWS}
    assert produced <= set(hardware.PLAN_REASONS)
    hints = cast("dict[str, object]", get_type_hints(hardware.ComputePlan))
    assert hints["reason"] == hardware.PlanReason
    assert hints["session_fallback"] == hardware.PlanReason | None


def test_compute_plan_has_no_split_mode() -> None:
    """Mutation caught: the field re-added."""
    names = {f.name for f in dataclasses.fields(hardware.ComputePlan)}
    _LOG.info("ComputePlan fields: %s %s", len(names), sorted(names))
    assert names
    assert "split_mode" not in names


class _Summarizer:
    """A built model that records its warm-up and close into the build's call list."""

    def __init__(self, calls: list[str], warm_error: Exception | None) -> None:
        self.calls: list[str] = calls
        self.warm_error: Exception | None = warm_error

    def warm_up(self) -> None:
        self.calls.append("warm_up")
        if self.warm_error is not None:
            raise self.warm_error

    def close(self) -> None:
        self.calls.append("close")


class _Built(NamedTuple):
    """What one factory call saw."""

    plan: hardware.ComputePlan
    markers: list[str]
    handling_nothing: bool


class _BuildFactory:
    """A summarizer factory whose first build can fail at construction or warm-up."""

    def __init__(
        self, *, construct_error: Exception | None = None, warm_error: Exception | None = None
    ) -> None:
        self.calls: list[str] = []
        self.built: list[_Built] = []
        self.construct_error: Exception | None = construct_error
        self.warm_error: Exception | None = warm_error

    def __call__(self, record: str, plan: hardware.ComputePlan, n_ctx: int) -> _Summarizer:
        assert (record, n_ctx) == ("record", _N_CTX)
        first = not self.built
        self.calls.append("factory")
        markers = sorted(p.name for p in app_data_dir("config").glob("gpu-inflight-*.json"))
        self.built.append(_Built(plan, markers, sys.exc_info() == (None, None, None)))
        if first and self.construct_error is not None:
            raise self.construct_error
        return _Summarizer(self.calls, self.warm_error if first else None)


_GPU_PLAN = _plan(_PLAN_ROWS[2])
_OFF_PLAN = _plan(_PLAN_ROWS[5])
_FALLBACK_PLAN = _plan(_PLAN_ROWS[2]._replace(fallback="fallback_load"))


def _build(
    factory: _BuildFactory,
    plan: hardware.ComputePlan,
    *,
    allow_fallback: bool = True,
    ceiling: int | None = 15_360,
) -> hardware.Loaded[_Summarizer]:
    def on_preparing() -> None:
        factory.calls.append("on_preparing")

    def plan_cpu() -> hardware.ComputePlan:
        factory.calls.append("plan_cpu")
        return _FALLBACK_PLAN

    return hardware.build_summarizer(
        factory,
        "record",
        n_ctx=_N_CTX,
        plan=plan,
        allow_fallback=allow_fallback,
        on_preparing=on_preparing,
        plan_cpu=plan_cpu,
        ceiling=ceiling,
    )


def _log_lines(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


def test_gpu_build_order() -> None:
    assert _GPU_PLAN.device is not None
    factory = _BuildFactory()
    loaded = _build(factory, _GPU_PLAN)
    assert factory.calls == ["factory", "on_preparing", "warm_up"]
    assert factory.built[0].markers == [f"gpu-inflight-{os.getpid()}.json"]
    assert list(app_data_dir("config").glob("gpu-inflight-*.json")) == []
    assert (loaded.plan, loaded.fallback_reason) == (_GPU_PLAN, None)
    assert loaded.summarizer.calls is factory.calls


def test_cpu_build_never_warms() -> None:
    assert _OFF_PLAN.device is None
    factory = _BuildFactory()
    loaded = _build(factory, _OFF_PLAN)
    assert factory.calls == ["factory"]
    assert factory.built[0].markers == []
    assert (loaded.plan, loaded.fallback_reason) == (_OFF_PLAN, None)


def test_fallback_after_construct_raises(caplog: pytest.LogCaptureFixture) -> None:
    """Mutation caught: the CPU build made while the GPU failure is still being handled."""
    factory = _BuildFactory(construct_error=RuntimeError("device lost"))
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        loaded = _build(factory, _GPU_PLAN)
    assert factory.calls == ["factory", "plan_cpu", "factory"]
    gpu, cpu = factory.built
    assert gpu.plan is _GPU_PLAN
    assert cpu.plan is _FALLBACK_PLAN
    assert cpu.handling_nothing
    assert cpu.markers == []
    assert loaded.plan.reason == "fallback_load"
    assert loaded.plan is _FALLBACK_PLAN
    assert loaded.fallback_reason == "RuntimeError: device lost"
    warnings = _log_lines(caplog, logging.WARNING)
    assert len(warnings) == 1
    assert "RuntimeError: device lost" in warnings[0]


def test_fallback_after_warm_up_raises_closes_first() -> None:
    """Mutation caught: the half-built model left open while the CPU one is built."""
    factory = _BuildFactory(warm_error=RuntimeError("shader compile failed"))
    loaded = _build(factory, _GPU_PLAN)
    assert factory.calls == ["factory", "on_preparing", "warm_up", "close", "plan_cpu", "factory"]
    assert factory.built[1].handling_nothing
    assert loaded.fallback_reason == "RuntimeError: shader compile failed"
    assert list(app_data_dir("config").glob("gpu-inflight-*.json")) == []


def test_require_propagates() -> None:
    error = RuntimeError("device lost")
    factory = _BuildFactory(construct_error=error)
    with pytest.raises(RuntimeError) as caught:
        _ = _build(factory, _GPU_PLAN, allow_fallback=False)
    assert caught.value is error
    assert factory.calls == ["factory"]
    warm_error = RuntimeError("shader compile failed")
    factory = _BuildFactory(warm_error=warm_error)
    with pytest.raises(RuntimeError) as caught:
        _ = _build(factory, _GPU_PLAN, allow_fallback=False)
    assert caught.value is warm_error
    assert factory.calls == ["factory", "on_preparing", "warm_up", "close"]
    assert list(app_data_dir("config").glob("gpu-inflight-*.json")) == []


@pytest.mark.parametrize("plan", [_GPU_PLAN, _OFF_PLAN], ids=["gpu", "cpu"])
@pytest.mark.parametrize(
    "end",
    [IncompatibleModelError("no_chat_template"), hardware.LoadCancelledError()],
    ids=["refused", "cancelled"],
)
def test_refusal_is_not_a_gpu_failure(plan: hardware.ComputePlan, end: Exception) -> None:
    """Mutation caught: a refusal, or a load called off, wrapped as a failure or retried."""
    factory = _BuildFactory(construct_error=end)
    with pytest.raises(type(end)) as caught:
        _ = _build(factory, plan)
    assert caught.value is end
    assert factory.calls == ["factory"]
    assert list(app_data_dir("config").glob("gpu-inflight-*.json")) == []


@pytest.mark.parametrize(
    ("error", "available", "kind"),
    [
        (MemoryError(), 64 * _GIB, "out-of-memory"),
        (ValueError("failed to load model"), _GIB, "out-of-memory"),
        (ValueError("failed to load model"), 64 * _GIB, "load-failed"),
    ],
    ids=["memory-error", "ram-need-above-available", "other"],
)
def test_cpu_failure_kinds(
    monkeypatch: pytest.MonkeyPatch, error: Exception, available: int, kind: str
) -> None:
    assert _GIB < _OFF_PLAN.ram_need < 64 * _GIB
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=available))
    factory = _BuildFactory(construct_error=error)
    with pytest.raises(hardware.LoadFailedError) as caught:
        _ = _build(factory, _OFF_PLAN)
    assert caught.value.kind == kind
    assert caught.value.message == f"{type(error).__name__}: {error}"
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


def test_cpu_failure_after_fallback_is_a_load_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("psutil.virtual_memory", lambda: SimpleNamespace(available=_GIB))
    factory = _BuildFactory(warm_error=RuntimeError("shader compile failed"))

    def failing(record: str, plan: hardware.ComputePlan, n_ctx: int) -> _Summarizer:
        if plan is _FALLBACK_PLAN:
            raise MemoryError
        return factory(record, plan, n_ctx)

    with pytest.raises(hardware.LoadFailedError) as caught:
        _ = hardware.build_summarizer(
            failing,
            "record",
            n_ctx=_N_CTX,
            plan=_GPU_PLAN,
            allow_fallback=True,
            on_preparing=lambda: None,
            plan_cpu=lambda: _FALLBACK_PLAN,
            ceiling=None,
        )
    assert caught.value.kind == "out-of-memory"
    assert caught.value.__context__ is None


def test_build_log_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        _ = _build(_BuildFactory(), _GPU_PLAN)
        _ = _build(_BuildFactory(), _OFF_PLAN, ceiling=None)
    gpu_line, cpu_line = _log_lines(caplog, logging.INFO)
    _LOG.info("build lines: %s | %s", gpu_line, cpu_line)
    assert _GPU_PLAN.device is not None
    for line, plan, device, ceiling in (
        (gpu_line, _GPU_PLAN, _GPU_PLAN.device.name, "15360"),
        (cpu_line, _OFF_PLAN, "CPU", "none"),
    ):
        assert device in line
        assert f"layers {plan.layers_on_gpu}/{plan.layers_total}" in line
        assert f"threads {plan.n_threads}" in line
        assert "flash attention on" in line
        assert f"n_ctx {_N_CTX}" in line
        assert f"ram_need {plan.ram_need}" in line
        assert f"ceiling {ceiling}" in line
        assert f"reason {plan.reason}" in line
    assert "layers 37/37" in gpu_line
    assert "layers 0/37" in cpu_line
    assert not [r for r in caplog.records if "GPU offload enabled" in r.getMessage()]


def test_is_gpu_fatal_decode() -> None:
    def decode(code: int) -> RuntimeError:
        return RuntimeError(f"llama_decode returned {code}")

    assert hardware.is_gpu_fatal_decode(decode(-3))
    assert hardware.is_gpu_fatal_decode(decode(-2))
    assert not [code for code in (1, 2, -1, 0) if hardware.is_gpu_fatal_decode(decode(code))]
    assert not hardware.is_gpu_fatal_decode(RuntimeError("llama_decode returned -3 (fatal)"))
    assert not hardware.is_gpu_fatal_decode(RuntimeError("out of memory"))
    assert not hardware.is_gpu_fatal_decode(ValueError("llama_decode returned -3"))


def _entry(
    entry_id: str, ram: float, vram: float | None = None, *, retired: bool = False
) -> ModelConfig:
    return dataclasses.replace(
        DEFAULT_MODEL, id=entry_id, min_ram_gb=ram, min_vram_gb=vram, retired=retired
    )


def _tier_report(
    ram_gib: float, gpus: tuple[GpuDevice, ...] = (), lib_set: str = "vulkan"
) -> HardwareReport:
    return dataclasses.replace(_report(), ram_total=int(ram_gib * _GIB), lib_set=lib_set, gpus=gpus)


def _recommend(
    report: HardwareReport,
    entries: list[ModelConfig],
    request: str = "auto",
    *,
    guard_suspended: bool = False,
) -> hardware.TierRecommendation:
    return hardware.recommend_tier(report, entries, request, guard_suspended=guard_suspended)


_SMALL, _LARGE = _entry("tier-small", 4.0), _entry("tier-large", 14.0)


def test_tier_recommendation_fields() -> None:
    """Mutation caught: `reasons` or a tier code constant re-added."""
    names = [f.name for f in dataclasses.fields(hardware.TierRecommendation)]
    _LOG.info("TierRecommendation fields: %s", names)
    assert names == ["entry_id", "below_minimum", "device"]
    attributes = list(vars(hardware))
    _LOG.info("hardware attributes: %s", len(attributes))
    assert attributes
    assert not [name for name in attributes if name.startswith("TIER_")]


def test_ram_rule_picks_largest_eligible() -> None:
    entries = [_SMALL, _entry("tier-mid", 8.0), _LARGE, _entry("tier-mid-later", 8.0)]
    picks = [_recommend(_tier_report(ram), entries) for ram in (16, 13.9, 8.0)]
    assert [(p.entry_id, p.below_minimum) for p in picks] == [
        ("tier-large", False),
        ("tier-mid", False),
        ("tier-mid", False),
    ]


def test_below_every_entry() -> None:
    entries = [_entry("tier-mid", 8.0), _SMALL, _LARGE, _entry("tier-small-later", 4.0)]
    pick = _recommend(_tier_report(2.0), entries)
    assert (pick.entry_id, pick.below_minimum, pick.device) == ("tier-small", True, None)


def test_gpu_tier_uses_total_not_free() -> None:
    """Mutation caught: free VRAM compared, or the card chosen by free VRAM."""
    card = _gpu(1, _DISCRETE, 2 * _GIB, total=16 * _GIB)
    roomier = _gpu(2, _DISCRETE, 7 * _GIB, total=8 * _GIB)
    report = _tier_report(
        32, gpus=(_gpu(0, _INTEGRATED, 20 * _GIB, total=24 * _GIB), roomier, card)
    )
    entries = [_SMALL, _LARGE, _entry("tier-gpu", 12.0, 14.0)]
    pick = _recommend(report, entries)
    assert (pick.entry_id, pick.below_minimum, pick.device) == ("tier-gpu", False, card.name)
    bigger = [*entries, _entry("tier-gpu-xl", 12.0, 15.0), _entry("tier-gpu-xl-later", 12.0, 15.0)]
    assert _recommend(report, bigger).entry_id == "tier-gpu-xl"


class _Blocked(NamedTuple):
    """One reason a GPU tier is not recommended, as the inputs that cause it."""

    name: str
    request: str = "auto"
    guard: bool = False
    lib_set: str = "vulkan"
    card: GpuDevice = _gpu(0, _DISCRETE, 16 * _GIB, total=16 * _GIB)
    gpu_min_ram: float = 12.0


_BLOCKED_ROWS = [
    _Blocked("off", request="off"),
    _Blocked("guard-suspended", guard=True),
    _Blocked("set-c", lib_set="cpu"),
    _Blocked("integrated-only", card=_gpu(0, _INTEGRATED, 16 * _GIB, total=16 * _GIB)),
    _Blocked("card-below-tier", card=_gpu(0, _DISCRETE, 8 * _GIB, total=8 * _GIB)),
    _Blocked("ram-below-gpu-tier", gpu_min_ram=24.0),
]


@pytest.mark.parametrize("row", _BLOCKED_ROWS, ids=[row.name for row in _BLOCKED_ROWS])
def test_gpu_tier_blocked(row: _Blocked) -> None:
    _LOG.info("blocked row: %s", row.name)
    entries = [_SMALL, _LARGE, _entry("tier-gpu", row.gpu_min_ram, 14.0)]
    report = _tier_report(16, gpus=(row.card,), lib_set=row.lib_set)
    pick = _recommend(report, entries, row.request, guard_suspended=row.guard)
    assert (pick.entry_id, pick.below_minimum) == ("tier-large", False)
    unblocked = _recommend(
        _tier_report(32, gpus=(_gpu(0, _DISCRETE, 0, total=16 * _GIB),)), entries
    )
    assert unblocked.entry_id == "tier-gpu"


def test_source_set_with_gpu_is_eligible() -> None:
    card = _gpu(0, _DISCRETE, 16 * _GIB, total=16 * _GIB)
    entries = [_SMALL, _LARGE, _entry("tier-gpu", 12.0, 14.0)]
    pick = _recommend(_tier_report(16, gpus=(card,), lib_set="source"), entries)
    assert (pick.entry_id, pick.device) == ("tier-gpu", card.name)
    assert _recommend(_tier_report(16, lib_set="source"), entries).entry_id == "tier-large"


def test_retired_never_recommended() -> None:
    retired = [
        _entry("retired-gpu", 1.0, 1.0, retired=True),
        _entry("retired-ram", 15.0, retired=True),
        _entry("retired-tiny", 1.0, retired=True),
    ]
    entries = [*retired, _SMALL, _LARGE]
    card = _gpu(0, _DISCRETE, 16 * _GIB, total=16 * _GIB)
    picks = [
        _recommend(_tier_report(16, gpus=(card,)), entries),
        _recommend(_tier_report(0.5), entries),
    ]
    assert [(p.entry_id, p.below_minimum) for p in picks] == [
        ("tier-large", False),
        ("tier-small", True),
    ]


def test_no_processor_tier_is_an_error() -> None:
    card = _gpu(0, _DISCRETE, 16 * _GIB, total=16 * _GIB)
    for entries in ([_entry("tier-gpu", 1.0, 1.0)], [_entry("retired", 1.0, retired=True)]):
        with pytest.raises(ValueError, match="no processor tier"):
            _ = _recommend(_tier_report(16, gpus=(card,)), entries)
