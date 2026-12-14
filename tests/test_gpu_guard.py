# SPDX-License-Identifier: MIT
"""The GPU crash guard: in-flight markers, the liveness rule, the guard check and resume."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer import hardware
from docsummarizer.paths import app_data_dir
from tests.test_hardware import _BIG, _QWEN3, _report

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _fresh_process_state() -> Iterator[None]:
    hardware._reset_process_state()
    yield
    hardware._reset_process_state()


def _plan(request: str = "auto") -> hardware.ComputePlan:
    report = dataclasses.replace(_report(), lib_set="vulkan", gpus=(_BIG,))
    return hardware.plan_compute(
        report,
        _QWEN3,
        n_ctx=8192,
        request=request,
        threads=None,
        guard_suspended=False,
        session_fallback=None,
    )


def _config() -> Path:
    return app_data_dir("config")


def _markers() -> list[Path]:
    return sorted(_config().glob("gpu-inflight-*.json"))


def _read(path: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(path.read_text(encoding="utf-8")))


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_gpu_call_writes_and_removes_its_marker() -> None:
    plan = _plan()
    assert plan.device is not None
    with hardware.gpu_call_guard(plan):
        markers = _markers()
        assert [m.name for m in markers] == [f"gpu-inflight-{os.getpid()}.json"]
        data = _read(markers[0])
        assert set(data) == {"pid", "create_time", "device"}
        assert data["device"] == plan.device.name
        assert hardware.process_alive(cast("int", data["pid"]), cast("float", data["create_time"]))
    assert _markers() == []
    fault = "driver fault"
    with pytest.raises(RuntimeError, match=fault), hardware.gpu_call_guard(plan):
        raise RuntimeError(fault)
    assert _markers() == []


def test_cpu_plan_writes_no_marker() -> None:
    plan = _plan("off")
    assert plan.device is None
    before = sorted(_config().iterdir())
    with hardware.gpu_call_guard(plan):
        assert sorted(_config().iterdir()) == before
    assert sorted(_config().iterdir()) == before


def test_unwritable_config_does_not_block_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    _ = blocker.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(hardware, "_config_dir", lambda: blocker / "config")
    ran: list[bool] = []
    with caplog.at_level(logging.INFO, logger="DocSummarizer"), hardware.gpu_call_guard(_plan()):
        ran.append(True)
    assert ran == [True]
    assert len(_warnings(caplog)) == 1


def test_missing_config_dir_does_not_block_gpu(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def unavailable(subpath: str) -> Path:
        raise PermissionError(subpath)

    monkeypatch.setattr(hardware, "app_data_dir", unavailable)
    ran: list[bool] = []
    with caplog.at_level(logging.INFO, logger="DocSummarizer"), hardware.gpu_call_guard(_plan()):
        ran.append(True)
    assert ran == [True]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "PermissionError" in warnings[0]


def test_marker_left_behind_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Catches a marker that outlives its call silently: the next launch would suspend the GPU."""

    def stuck(self: Path, *, missing_ok: bool = False) -> None:
        raise PermissionError(self.name, missing_ok)

    with caplog.at_level(logging.INFO, logger="DocSummarizer"), hardware.gpu_call_guard(_plan()):
        monkeypatch.setattr(Path, "unlink", stuck)
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "PermissionError" in warnings[0]


def test_process_alive_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    import psutil

    pid, create_time = hardware.process_identity()
    assert pid == os.getpid()
    assert hardware.process_alive(pid, create_time)
    assert not hardware.process_alive(pid, create_time - 1.0)
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
        child_time = psutil.Process(child.pid).create_time()
        assert hardware.process_alive(child.pid, child_time)
        child.kill()
        _ = child.wait()
    assert not hardware.process_alive(child.pid, child_time)

    def denied(pid: int) -> None:
        raise psutil.AccessDenied(pid)

    monkeypatch.setattr("psutil.Process", denied)
    assert hardware.process_alive(pid, create_time - 1.0)


def test_clear_inflight_marker(caplog: pytest.LogCaptureFixture) -> None:
    mine = hardware._marker_path(_config(), os.getpid())
    other = hardware._marker_path(_config(), os.getpid() + 1)
    for path in (mine, other):
        _ = path.write_text("{}", encoding="utf-8")
    with caplog.at_level(logging.DEBUG, logger="DocSummarizer"):
        hardware.clear_inflight_marker()
        assert not mine.exists()
        assert other.exists()
        hardware.clear_inflight_marker()
    assert caplog.records == []


def test_atomic_write_leaves_no_temp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "out" / "gpu-guard.json"
    target.parent.mkdir()
    payload: dict[str, object] = {"suspended_for": "9.9.9", "device": None}
    hardware._write_json_atomic(target, payload)
    assert [p.name for p in target.parent.iterdir()] == [target.name]
    assert _read(target) == payload

    def refuse(self: Path, target: Path) -> Path:
        raise PermissionError(self.name, target.name)

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(PermissionError):
        hardware._write_json_atomic(target, {"suspended_for": None, "device": None})
    assert [p.name for p in target.parent.iterdir()] == [target.name]
    assert _read(target) == payload


def test_reset_forgets_the_guard_state() -> None:
    hardware._STATE.guard = hardware.GuardState(suspended=True, device="gpu0")
    hardware._reset_process_state()
    assert hardware._STATE.guard is None


_GUARD_KEYS = {"suspended_for", "device"}
_MARKER_KEYS = {"pid", "create_time", "device"}


def _guard_file() -> Path:
    return _config() / "gpu-guard.json"


def _write(path: Path, payload: object) -> None:
    _ = path.write_text(json.dumps(payload), encoding="utf-8")


def _dead_identity() -> tuple[int, float]:
    """A process that ran and is gone: its pid and start time."""
    import psutil

    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"]) as child:
        create_time = psutil.Process(child.pid).create_time()
        child.kill()
        _ = child.wait()
    return child.pid, create_time


def _marker(pid: int, create_time: float, device: str = "Card A") -> Path:
    path = hardware._marker_path(_config(), pid)
    _write(path, {"pid": pid, "create_time": create_time, "device": device})
    return path


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


class _Counter:
    def __init__(self) -> None:
        self.calls: int = 0

    def __call__(self) -> None:
        self.calls += 1


def test_dead_marker_suspends_and_is_deleted(caplog: pytest.LogCaptureFixture) -> None:
    marker = _marker(*_dead_identity())
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        state = hardware.gpu_guard_check("9.9.9")
    assert state == hardware.GuardState(suspended=True, device="Card A")
    assert not marker.exists()
    assert _read(_guard_file()) == {"suspended_for": "9.9.9", "device": "Card A"}
    tripped = [line for line in _infos(caplog) if "GPU guard tripped" in line]
    assert len(tripped) == 1
    assert "Card A" in tripped[0]


def test_reused_pid_with_other_start_time_suspends() -> None:
    pid, create_time = hardware.process_identity()
    marker = _marker(pid, create_time - 1.0)
    assert hardware.gpu_guard_check("2.0.0").suspended
    assert not marker.exists()


def test_live_marker_is_left_alone() -> None:
    marker = _marker(*hardware.process_identity())
    assert hardware.gpu_guard_check("2.0.0") == hardware.GuardState(suspended=False, device=None)
    assert marker.exists()
    assert not _guard_file().exists()


def test_other_version_clears_without_writing() -> None:
    _write(_guard_file(), {"suspended_for": "1.0.0", "device": "X"})
    before = _guard_file().read_bytes()
    assert hardware.gpu_guard_check("2.0.0") == hardware.GuardState(suspended=False, device=None)
    assert _guard_file().read_bytes() == before


def test_same_version_stays_suspended() -> None:
    _write(_guard_file(), {"suspended_for": "2.0.0", "device": "X"})
    before = _guard_file().read_bytes()
    assert hardware.gpu_guard_check("2.0.0") == hardware.GuardState(suspended=True, device="X")
    assert _guard_file().read_bytes() == before


@pytest.mark.parametrize(
    "text", ["{nope", "[1]", "\udcff"], ids=["not-json", "not-object", "bad-utf8"]
)
def test_corrupt_guard_file_is_not_suspended(text: str, caplog: pytest.LogCaptureFixture) -> None:
    _ = _guard_file().write_bytes(text.encode("utf-8", errors="surrogateescape"))
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        assert not hardware.gpu_guard_check("2.0.0").suspended
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize(
    "payload",
    [[1], {"create_time": 1.0}, {"pid": 1, "create_time": "x"}],
    ids=["list", "no-pid", "str-time"],
)
def test_malformed_marker_is_left_with_a_warning(
    payload: object, caplog: pytest.LogCaptureFixture
) -> None:
    marker = hardware._marker_path(_config(), 1)
    _write(marker, payload)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        assert not hardware.gpu_guard_check("2.0.0").suspended
    assert marker.exists()
    assert len(_warnings(caplog)) == 1


def test_unrecordable_trip_keeps_markers(caplog: pytest.LogCaptureFixture) -> None:
    _guard_file().mkdir()
    marker = _marker(*_dead_identity())
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        state = hardware.gpu_guard_check("2.0.0")
    assert state == hardware.GuardState(suspended=True, device="Card A")
    assert marker.exists()
    warnings = _warnings(caplog)
    assert len(warnings) == 2
    assert "not recorded" in warnings[1]


def test_check_is_cached() -> None:
    assert not hardware.gpu_guard_check("2.0.0").suspended
    _write(_guard_file(), {"suspended_for": "2.0.0", "device": "X"})
    assert not hardware.gpu_guard_check("2.0.0").suspended
    hardware._reset_process_state()
    assert hardware.gpu_guard_check("2.0.0").suspended


def test_resume_on_set_c() -> None:
    _write(_guard_file(), {"suspended_for": "2.0.0", "device": "X"})
    assert hardware.gpu_guard_check("2.0.0").suspended
    counter = _Counter()
    assert hardware.resume_gpu(_report(), rearm=counter) is True
    assert counter.calls == 1
    assert _read(_guard_file()) == {"suspended_for": None, "device": None}
    assert hardware.gpu_guard_check("2.0.0").suspended is False
    with_gpu = dataclasses.replace(_report(), lib_set="vulkan", gpus=(_BIG,))
    assert hardware.resume_gpu(with_gpu, rearm=counter) is False
    assert counter.calls == 2


def test_guard_survives_a_missing_or_unwritable_config(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _guard_file().mkdir()
    counter = _Counter()
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        assert hardware.resume_gpu(_report(), rearm=counter) is True
    assert counter.calls == 1
    assert len(_warnings(caplog)) == 1
    caplog.clear()
    hardware._reset_process_state()
    monkeypatch.setattr(hardware, "_config_dir", lambda: None)
    assert hardware.gpu_guard_check("2.0.0") == hardware.GuardState(suspended=False, device=None)
    assert hardware.resume_gpu(_report(), rearm=counter) is True
    assert counter.calls == 2


def test_guard_files_hold_only_their_keys() -> None:
    """Catches any extra key, document content included, in the guard's files."""
    with hardware.gpu_call_guard(_plan()):
        assert set(_read(_markers()[0])) == _MARKER_KEYS
    _ = _marker(*_dead_identity())
    assert hardware.gpu_guard_check("2.0.0").suspended
    assert set(_read(_guard_file())) == _GUARD_KEYS
    _ = hardware.resume_gpu(_report(), rearm=_Counter())
    assert set(_read(_guard_file())) == _GUARD_KEYS
