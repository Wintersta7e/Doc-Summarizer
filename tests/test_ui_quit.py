# SPDX-License-Identifier: MIT
"""Closing the window ends the process, whatever still runs, and leaves no model open.

A child process runs the app's window and its real event loop: only there does
the quit come from the loop's own end, with nothing left to deliver a result.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from tests.test_native_crash import _launch

_LOG = logging.getLogger(__name__)
_ROOT = Path(__file__).resolve().parents[1]

# The app as it starts, on a fake machine and model. Once the case's work runs,
# the user closes the window. "load" ends its build only after the event loop
# did. "probe", "listing" and "reading" end only after the app's objects are
# gone, which is as late as a worker can end. Python's own complaints go to stdout,
# so a traceback is one of the lines the test compares.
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
    raise OSError if case == "reading" else SystemError


def probe():
    if case == "probe":
        outlive()
    return fake_report(16 * 2**30)


bridge_mod.CATALOG = (default_twin(),)
if case != "listing":
    install_verified()
else:
    bridge_mod._list_folder = outlive
document_parser.extract = outlive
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
        ("reading", ["model built", "model closed", "loop ended", "worker outlived the app"]),
        ("probe", ["loop ended", "worker outlived the app"]),
        ("listing", ["loop ended", "worker outlived the app"]),
    ],
)
def test_closing_the_window_ends_the_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str, lines: list[str]
) -> None:
    """The model a load finishes during the quit is closed; late workers end without a traceback.

    Mutation caught: a built model whose result nothing delivers once the event
    loop has ended; a worker that reports to an app that is gone.
    """
    driver = tmp_path / "driver.py"
    _ = driver.write_text(_DRIVER, encoding="utf-8")
    path = os.pathsep.join([str(_ROOT / "src"), str(_ROOT)])
    monkeypatch.setenv("PYTHONPATH", path)

    _, out = _launch(driver, case, tmp_path, 0)

    _LOG.info("%s: %s", case, " -> ".join(out.splitlines()))
    assert out.splitlines() == lines
