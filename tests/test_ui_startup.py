# SPDX-License-Identifier: MIT
"""GUI start-up: a worker picks the library set and reads the hardware, then the model check."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QThreadPool
from PySide6.QtGui import QGuiApplication

from docsummarizer import hardware, native
from docsummarizer.ui import app as app_mod
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.model_manager import ModelRecord
    from tests.acquisition_support import ModelsRoot

# Captured at import, before the shared fixture swaps it for a fixed machine.
_REAL_PROBE = bridge_mod._native_report
_WAIT_S = 5.0
_GPU = hardware.GpuDevice(
    index=0,
    name="Test GPU A",
    description="",
    kind=hardware.KIND_DISCRETE,
    vram_total=8 * 2**30,
    vram_free=6 * 2**30,
    device_id=None,
)
_REPORT = hardware.HardwareReport(
    cpu_logical=8,
    cpu_physical=4,
    cpu_performance=4,
    ram_total=16 * 2**30,
    ram_available=8 * 2**30,
    lib_set=native.SET_SOURCE,
    lib_reason=native.REASON_SOURCE,
    gpus=(_GPU,),
)
_SELECTION = native.NativeSelection(
    set=native.SET_SOURCE,
    reason=native.REASON_SOURCE,
    lib_dir=Path("lib"),
    version="0.0.0",
    modules=(),
    gpu_device_count=1,
    env_set=(),
    gpu_offload=True,
)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _settle(done: Callable[[], bool]) -> None:
    """Run the pool and the GUI thread's queued signals until ``done`` or the deadline."""
    deadline = time.monotonic() + _WAIT_S
    while not done() and time.monotonic() < deadline:
        _ = QThreadPool.globalInstance().waitForDone(100)
        QCoreApplication.processEvents()
    _ = QThreadPool.globalInstance().waitForDone(1000)
    QCoreApplication.processEvents()


def test_gui_start_up_selects_native_off_gui_thread(
    monkeypatch: pytest.MonkeyPatch, qapp: QGuiApplication, models_root: ModelsRoot
) -> None:
    """The library set is chosen on a worker, and the model check waits for its report.

    Catches a selection on the GUI thread (a window frozen for the library
    load), a report read from another library than the one chosen, and ``main``
    checking the model before the report.
    """
    events: list[tuple[str, int]] = []
    reads: list[dict[str, object]] = []

    def select_native(_set_root: Path | None = None) -> native.NativeSelection:
        events.append(("select_native", threading.get_ident()))
        return _SELECTION

    def detect_hardware(**kwargs: object) -> hardware.HardwareReport:
        events.append(("detect_hardware", threading.get_ident()))
        reads.append(kwargs)
        return _REPORT

    def request_load(_self: ConsoleBridge, _target: ModelRecord | None, trigger: str) -> None:
        events.append((f"request_load {trigger}", threading.get_ident()))

    monkeypatch.setattr(bridge_mod, "_native_report", _REAL_PROBE)
    monkeypatch.setattr(native, "select_native", select_native)
    monkeypatch.setattr(hardware, "detect_hardware", detect_hardware)
    monkeypatch.setattr(ConsoleBridge, "request_load", request_load)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # launch installs its own

    _ = models_root.install_verified()  # a model for the check to find
    engine, bridge = app_mod.launch(qapp)
    try:
        _settle(lambda: len(events) == 3)
        main = threading.get_ident()
        assert [name for name, _ in events] == [
            "select_native",
            "detect_hardware",
            "request_load startup",
        ]
        assert events[0][1] != main
        assert events[2][1] == main
        assert reads == [
            {
                "lib_set": _SELECTION.set,
                "lib_reason": _SELECTION.reason,
                "lib_dir": _SELECTION.lib_dir,
                "gpu_device_count": 1,
            }
        ]
        assert bridge._report is _REPORT
    finally:
        shiboken6.delete(engine)
        bridge.shutdown()


@pytest.mark.usefixtures("qapp")
def test_native_load_error_posts_and_skips_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library that cannot load is reported once and starts no model check.

    Catches a start-up that loads a model anyway, one that lets the error reach
    the generic failure path, and one that drops the reason code.
    """
    warnings: list[str] = []
    checks: list[str] = []

    def select_native(_set_root: Path | None = None) -> native.NativeSelection:
        raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)

    monkeypatch.setattr(bridge_mod, "_native_report", _REAL_PROBE)
    monkeypatch.setattr(native, "select_native", select_native)
    monkeypatch.setattr(bridge_mod, "log_warning", warnings.append)

    def check_model(_self: ConsoleBridge) -> None:
        checks.append("checkModel")

    monkeypatch.setattr(ConsoleBridge, "checkModel", check_model)

    bridge = ConsoleBridge()
    bridge.start_up()
    _settle(lambda: bool(warnings))

    assert warnings == ["Issue engine-unavailable: reason=import-failed"]
    assert checks == []
    assert bridge._report is None
    assert bridge.property("statusText") == ""
