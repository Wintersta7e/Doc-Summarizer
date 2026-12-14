# SPDX-License-Identifier: MIT
"""The hardware module: detection, threads, the memory model and the plan."""

from __future__ import annotations

import ctypes
import dataclasses
import logging
import os
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import pytest

from docsummarizer import hardware, settings
from docsummarizer.hardware import DeviceApi, GpuDevice, HardwareReport

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_LOG = logging.getLogger(__name__)

_GIB = 2**30
_RECORD = 16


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


def test_removed_device_members_absent() -> None:
    """Mutation caught: a `description` field or binding re-added."""
    assert [f.name for f in dataclasses.fields(GpuDevice)] == [
        "index",
        "name",
        "kind",
        "vram_total",
        "vram_free",
        "device_id",
    ]
    assert "description" not in dir(DeviceApi)
    source = Path(hardware.__file__).read_text(encoding="utf-8")
    _LOG.info("hardware.py read: %s characters", len(source))
    assert len(source) > 0
    assert "ggml_backend_dev_description" not in source


def test_ggml_types_map_to_kinds() -> None:
    api = _FakeDevices(_FOUR_TYPES)
    report = _detect(gpu_device_count=2, device_api=_Factory(api))
    assert report.gpus == (
        GpuDevice(
            index=1,
            name="Discrete Card",
            kind=hardware.KIND_DISCRETE,
            vram_total=8 * _GIB,
            vram_free=7 * _GIB,
            device_id="0000:01:00.0",
        ),
        GpuDevice(
            index=2,
            name="Integrated Graphics",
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

    def dev_memory(dev: int, free: object, total: object) -> None:
        cast("_Ref", free)._obj.value = devices[dev - 1000][2]
        cast("_Ref", total)._obj.value = devices[dev - 1000][3]

    def dev_get_props(dev: int, out: object) -> None:
        cast("_PropsRef", out)._obj.device_id = devices[dev - 1000][4]

    ggml = SimpleNamespace(ggml_backend_dev_count=dev_count, ggml_backend_dev_get=dev_get)
    base = SimpleNamespace(
        ggml_backend_dev_type=dev_type,
        ggml_backend_dev_name=dev_name,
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
    windows = sys.platform == "win32"
    assert sorted(opened) == (
        ["ggml-base.dll", "ggml.dll"] if windows else ["libggml-base.so", "libggml.so"]
    )
    assert _bound(ggml, "count", "restype") is ctypes.c_size_t
    assert _bound(ggml, "get", "argtypes") == [ctypes.c_size_t]
    assert _bound(ggml, "get", "restype") is ctypes.c_void_p
    assert _bound(base, "type", "restype") is ctypes.c_int
    assert _bound(base, "name", "restype") is ctypes.c_char_p
    assert _bound(base, "memory", "argtypes") == [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    assert _bound(base, "memory", "restype") is None
    assert api.count() == 2
    assert [api.kind(i) for i in range(2)] == [0, 1]
    assert api.name(1) == "Card �"
    assert api.memory(1) == (5, 8)
    assert api.device_id(0) is None
    assert api.device_id(1) == "0000:03:00.0"

    _ = install(props=False)
    assert hardware.ggml_devices(tmp_path).device_id(1) is None

    def missing(path: str) -> SimpleNamespace:
        raise OSError(path)

    monkeypatch.setattr(ctypes, "CDLL", missing)
    with pytest.raises(OSError, match="libggml"):
        _ = hardware.ggml_devices(tmp_path)

    ggml, base = _fake_ggml(props=True)
    del ggml.ggml_backend_dev_count

    def no_count(path: str) -> SimpleNamespace:
        return base if "base" in Path(path).name else ggml

    monkeypatch.setattr(ctypes, "CDLL", no_count)
    with pytest.raises(AttributeError, match="ggml_backend_dev_count"):
        _ = hardware.ggml_devices(tmp_path)


def test_ggml_devices_binds_installed_library() -> None:
    llama_cpp = cast("ModuleType", pytest.importorskip("llama_cpp"))
    package_file = llama_cpp.__file__
    assert package_file is not None
    lib_dir = Path(package_file).parent / "lib"
    probe = ctypes.CDLL(str(lib_dir / ("ggml.dll" if sys.platform == "win32" else "libggml.so")))
    if not hasattr(probe, "ggml_backend_dev_count"):
        pytest.skip("llama-cpp-python without the ggml device API")
    api = hardware.ggml_devices(lib_dir)
    devices = [(i, api.kind(i), api.name(i)) for i in range(api.count())]
    _LOG.info("ggml devices: %s %s", api.count(), devices)
    assert api.count() >= 1
    assert 0 in [kind for _, kind, _ in devices]
