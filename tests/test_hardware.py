# SPDX-License-Identifier: MIT
"""The hardware module: detection, threads, the memory model and the plan."""

from __future__ import annotations

import ctypes
import logging
import os
import struct
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import pytest

from docsummarizer import hardware, settings
from docsummarizer.hardware import HardwareReport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

_LOG = logging.getLogger(__name__)

_GIB = 2**30
_RECORD = 16


@pytest.fixture(autouse=True)
def _fresh_process_state() -> Iterator[None]:
    hardware._reset_process_state()
    yield
    hardware._reset_process_state()


def _report(**over: int) -> HardwareReport:
    values = {
        "cpu_logical": 16,
        "cpu_physical": 8,
        "cpu_performance": 8,
        "ram_total": 32 * _GIB,
        "ram_available": 16 * _GIB,
    }
    values.update(over)
    return HardwareReport(**values, lib_set="cpu", lib_reason="no-gpu")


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
    report = HardwareReport(**hardware._detect_cpu_ram(), lib_set="cpu", lib_reason="no-gpu")
    assert hardware.default_threads(report) == 8 == max(1, 16 // 2)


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
