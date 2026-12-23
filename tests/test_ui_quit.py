# SPDX-License-Identifier: MIT
"""Closing the window ends the process, whatever still runs, and leaves no model open.

A child process runs the app's window and its real event loop: only there does
the quit come from the loop's own end, with nothing left to deliver a result.
What a load does once the app is closing is held step by step in this process.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PySide6.QtGui import QGuiApplication

from docsummarizer import acquisition, hardware
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests.acquisition_support import make_bridge
from tests.models_support import WAIT_S, GatedFactory, GatedModel, post_spy, wait_until
from tests.test_models_bridge import _A, _B, _three
from tests.test_native_crash import _launch
from tests.test_ui_flow import _shut_down
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.acquisition import FileStatus, TransferProgress
    from docsummarizer.model_manager import ModelConfig
    from tests.acquisition_support import ModelsRoot

_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[1]

# The app as it starts, on a fake machine and model. Once the case's work runs,
# the user closes the window. "load" ends its build only after the event loop
# did. "probe" and "listing" end only after the app's objects are gone, which is
# as late as a worker can end; "reading" never does. Python's own complaints go to
# stdout, so a traceback is one of the lines the test compares.
_DRIVER = """
import faulthandler, os, sys, threading, time
import shiboken6
from PySide6.QtCore import Q_ARG, QMetaObject, QTimer
from PySide6.QtGui import QGuiApplication
from docsummarizer import document_parser
from docsummarizer.ui import app as app_mod, bridge as bridge_mod
from tests.acquisition_support import default_twin, fake_report, install_verified
from tests.test_ui_bridge import _FakeSummarizer

print(os.getpid(), flush=True)
faulthandler.dump_traceback_later(40, exit=True)  # a quit that hangs is a failure
sys.stderr = sys.stdout
case = sys.argv[1]
started, loop_ended = threading.Event(), threading.Event()


def say(line):
    print(line, flush=True)


class Model(_FakeSummarizer):
    def close(self):
        super().close()
        say("model closed")


def build(record, plan, n_ctx):
    if case == "load":
        started.set()
        assert loop_ended.wait(30)
    say("model built")
    return Model()


def outlive(*_args, **_kwargs):
    worker = next(iter(bridge._active_workers))
    signals = worker.signals
    del worker
    started.set()
    while shiboken6.isValid(signals):
        time.sleep(0.005)
    say("worker outlived the app")
    raise SystemError


def stall(_path):
    started.set()
    threading.Event().wait()


def probe():
    if case == "probe":
        outlive()
    return fake_report(16 * 2**30)


bridge_mod.CATALOG = (default_twin(),)
if case != "listing":
    install_verified()
else:
    bridge_mod._list_folder = outlive
document_parser.extract = stall
app = QGuiApplication([])
app.aboutToQuit.connect(loop_ended.set)
bridge = bridge_mod.ConsoleBridge(summarizer_factory=build, hardware_probe=probe)
engine, _ = app_mod.create_engine(app, bridge=bridge)
window = engine.rootObjects()[0]


def close():
    if case == "dialog" and not started.is_set():
        if bridge.property("modelState") != "ready":
            return
        QMetaObject.invokeMethod(
            window, "runIssueAction", Q_ARG(str, "choose-file"), Q_ARG(str, "")
        )
        started.set()
        return
    if case == "reading" and not bridge._active_workers and not started.is_set():
        if bridge.property("modelState") == "ready":
            bridge.loadDocument("unread.txt")
        return
    if case == "dialog" and app.modalWindow() is None:
        return
    if started.is_set():
        timer.stop()
        window.close()


timer = QTimer()
timer.setInterval(10)
timer.timeout.connect(close)
timer.start()
bridge.start_up()
code = app.exec()
say("loop ended")
sys.exit(code)
"""


@pytest.mark.parametrize(
    ("case", "lines"),
    [
        ("load", ["model built", "model closed", "loop ended"]),
        ("dialog", ["model built", "model closed", "loop ended"]),
        ("reading", ["model built", "model closed", "loop ended"]),
        ("probe", ["loop ended", "worker outlived the app"]),
        ("listing", ["loop ended", "worker outlived the app"]),
    ],
)
def test_closing_the_window_ends_the_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, lines: list[str]
) -> None:
    """The model a load finishes during the quit is closed; late workers end without a traceback.

    A document whose read never ends holds nothing open. Mutation caught: a built
    model whose result nothing delivers once the event loop has ended; a worker
    that reports to an app that is gone; a document read in Qt's pool.
    """
    driver = tmp_path / "driver.py"
    _ = driver.write_text(_DRIVER, encoding="utf-8")
    path = os.pathsep.join([str(_ROOT / "src"), str(_ROOT)])
    monkeypatch.setenv("PYTHONPATH", path)

    _, out = _launch(driver, case, tmp_path, 0)

    _LOG.info("%s: %s", case, " -> ".join(out.splitlines()))
    assert out.splitlines() == lines


@pytest.fixture(scope="module")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _hold_step(
    step: str, monkeypatch: pytest.MonkeyPatch, factory: GatedFactory, awaited: threading.Event
) -> Callable[[], bool]:
    """Hold model A's load inside ``step`` until ``awaited``; the result tells when it is there."""
    reached = threading.Event()

    def hold(at: str) -> None:
        if step == at:
            reached.set()
            assert awaited.wait(WAIT_S)

    def gate(
        entry: ModelConfig | None,
        path: Path,
        models_dir: Path,
        *,
        on_verifying: Callable[[], None],
        on_progress: Callable[[TransferProgress], None],
    ) -> FileStatus:
        def held(progress: TransferProgress) -> None:
            hold("hash")
            on_progress(progress)

        status = acquisition.load_gate(
            entry, path, models_dir, on_verifying=on_verifying, on_progress=held
        )
        hold("hashed")
        return status

    def ram_is_low(_plan: hardware.ComputePlan, _report: hardware.HardwareReport) -> bool:
        hold("planned")
        return False

    def warm_up(model: GatedModel) -> None:
        model.log.append(f"warming {model.key}")
        hold("warm-up breaks")
        if step == "warm-up breaks":
            raise RuntimeError(step)

    monkeypatch.setattr(bridge_mod, "load_gate", gate)
    monkeypatch.setattr(hardware, "ram_is_low", ram_is_low)
    monkeypatch.setattr(GatedModel, "warm_up", warm_up)
    if step in {"built", "build breaks"}:
        factory.gates[_A] = awaited
    if step == "build breaks":
        factory.failing[_A] = RuntimeError(step)
    return lambda: reached.is_set() or (_A in factory.gates and bool(factory.builds))


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    ("step", "log"),
    [
        ("hash", []),
        ("hashed", []),
        ("planned", []),
        ("built", [f"build {_A}", f"close {_A}"]),
        ("build breaks", [f"build {_A}"]),
        ("warm-up breaks", [f"build {_A}", f"warming {_A}", f"close {_A}"]),
    ],
)
def test_a_closing_app_starts_no_further_step_of_a_load(
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    step: str,
    log: list[str],
) -> None:
    """The step under way is the last one, whether it works or breaks, and nobody hears of it.

    Mutation caught: a build begun after the hash, a warm-up after the build, a
    second build on the processor after the card failed; a hash read to its end.
    """
    entries = _three(models_root, unchecked=_A)
    factory, awaited = GatedFactory(), threading.Event()
    reached = _hold_step(step, monkeypatch, factory, awaited)
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    try:
        wait_until(reached, step)
        bridge.selectModel(_B)  # waits for the slot, and for good
        waited = bridge._pending is not None
        posts, saved = post_spy(bridge, monkeypatch), settings_path().read_bytes()
        caplog.clear()
        _shut_down(bridge, awaited)
    finally:
        awaited.set()

    _LOG.info("%s: %s", step, " -> ".join(factory.log))
    assert waited
    assert factory.log == log
    recorded = acquisition.sidecar_path(models_root.file(entries[_A])).exists()
    assert recorded == (step != "hash")
    assert list(app_data_dir("config").glob("gpu-inflight-*.json")) == []
    assert (bridge.load_phase, bridge.load_error, bridge._session_fallback) == ("idle", None, None)
    assert (posts, bridge._models.last_errors) == ([], {})
    assert settings_path().read_bytes() == saved
    told = [record for record in caplog.records if record.name == "DocSummarizer"]
    assert [r.getMessage() for r in told if r.levelno > logging.INFO or r.exc_info] == []
