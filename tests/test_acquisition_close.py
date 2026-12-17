# SPDX-License-Identifier: MIT
"""Cancel and quit during a download return within seconds, the app's real window included.

A child process runs the app's engine and bridge against a loopback hub; the
parent times it, then resumes the part it left with the transfer itself.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from docsummarizer.acquisition import download, partial_path
from docsummarizer.model_files import resolve_models_dir
from tests.acquisition_fakes import FakeHub, entry_for, payload

_LOG = logging.getLogger(__name__)

_SRC = Path(__file__).resolve().parents[1] / "src"
_UNIT = 64 * 1024
_DATA = payload(8 * 2**20)
_ENTRY = entry_for(_DATA, id="close-model", repo_id="owner/close-model", filename="close.gguf")
# Seconds a cancel may take to show the part, and a quit to end the process.
_BOUND_S = 3.0
_CHILD_TIMEOUT_S = 20.0
_PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")

# The app as it starts, minus the machine probe: the engine, the bridge, one download.
# Once 64 KiB sit in the part it cancels (printing how long the part took to
# show, and its size then and a second later) or quits (printing the clock).
_DRIVER = """
import dataclasses, sys, time
from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication
from docsummarizer import acquisition
from docsummarizer.model_manager import CATALOG
from docsummarizer.ui import app as app_mod, bridge as bridge_mod

action, model_id, repo_id, filename, revision, sha256, size = sys.argv[1:]
entry = dataclasses.replace(
    CATALOG[0], id=model_id, repo_id=repo_id, filename=filename, revision=revision,
    sha256=sha256, size_bytes=int(size), retired=False,
)
bridge_mod.CATALOG = (entry,)
bridge_mod.DEFAULT_MODEL_ID = entry.id
app = QGuiApplication([])
engine, bridge = app_mod.create_engine(app)
part = acquisition.partial_path(entry, bridge._models_dir())
seen = {}

def say(line):
    print(line, flush=True)

def tick():
    if "cancelled" not in seen:
        if not part.is_file() or part.stat().st_size < 64 * 1024:
            return
        if action == "quit":
            say(f"QUIT {time.time():.3f}")
            timer.stop()
            app.quit()
            return
        seen["cancelled"] = time.monotonic()
        bridge.cancelDownload()
        return
    if "partial" not in seen:
        if bridge.property("downloadInfo")["state"] != "partial":
            return
        seen["partial"] = time.monotonic()
        seen["size"] = part.stat().st_size
        return
    if time.monotonic() - seen["partial"] >= 1.0:
        took = seen["partial"] - seen["cancelled"]
        say(f"PARTIAL {took:.3f} {seen['size']} {part.stat().st_size}")
        timer.stop()
        app.quit()

timer = QTimer()
timer.setInterval(20)
timer.timeout.connect(tick)
timer.start()
bridge.beginDownload(entry.id)
app.exec()
"""


def _run_driver(driver: Path, hub: FakeHub, action: str) -> tuple[str, float]:
    """Run the driver to its end; return its last line and the wall clock at its exit."""
    env = {k: v for k, v in os.environ.items() if k not in _PROXIES}
    env["HF_ENDPOINT"] = hub.url
    env["PYTHONPATH"] = str(_SRC)
    fields = (_ENTRY.id, _ENTRY.repo_id, _ENTRY.filename, _ENTRY.revision, _ENTRY.sha256)
    child = subprocess.Popen(
        [sys.executable, str(driver), action, *fields, str(_ENTRY.size_bytes)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        out, err = child.communicate(timeout=_CHILD_TIMEOUT_S)
    finally:
        if child.poll() is None:
            child.kill()
            _ = child.communicate()
    ended = time.time()
    lines = out.splitlines()
    assert child.returncode == 0, f"driver exited {child.returncode}: {err}"
    assert lines, f"driver printed nothing: {err}"
    return lines[-1], ended


@pytest.mark.windows
@pytest.mark.parametrize("server", ["throttled", "stalled"])
@pytest.mark.parametrize("action", ["cancel", "quit"])
def test_cancel_and_quit_are_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: str, action: str
) -> None:
    """Fails if the transfer runs on the global thread pool or the cancel waits for a stalled read.

    Cancel shows a part that no longer grows within 3 s; quit ends the
    process within 3 s. Either way the part resumes from where it stopped.
    Quit has two guards, each enough alone: the transfer's daemon thread, and
    the cancel ``shutdown`` sets; only a pooled job nothing cancels outlives it.
    """
    driver = tmp_path / "driver.py"
    _ = driver.write_text(_DRIVER, encoding="utf-8")
    part = partial_path(_ENTRY, resolve_models_dir(None))

    with FakeHub({f"{_ENTRY.repo_id}/{_ENTRY.filename}": _DATA}) as hub:
        if server == "throttled":
            hub.throttle = 0.25  # 256 KiB/s
        else:
            hub.stall_at = _UNIT
        last, ended = _run_driver(driver, hub, action)
        word, *numbers = last.split()
        if action == "cancel":
            took, before, after = float(numbers[0]), int(numbers[1]), int(numbers[2])
            _LOG.info("%s/cancel: partial in %.3f s, part %d then %d", server, took, before, after)
            assert word == "PARTIAL"
            assert took <= _BOUND_S
            assert before == after
        else:
            took = ended - float(numbers[0])
            _LOG.info("%s/quit: exited %.3f s after quit", server, took)
            assert word == "QUIT"
            assert took <= _BOUND_S
        size = part.stat().st_size
        hub.throttle = 0.0
        first = len(hub.requests)
        for name in _PROXIES:
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("HF_ENDPOINT", hub.url)
        dest = download(
            _ENTRY,
            resolve_models_dir(None),
            on_progress=lambda _p: None,
            should_cancel=lambda: False,
        )

    _LOG.info("resumed from %d bytes: %s", size, hub.requests[first][1].get("range"))
    assert size >= _UNIT
    assert hub.requests[first][1]["range"] == f"bytes={size}-"
    assert hashlib.sha256(dest.read_bytes()).hexdigest() == _ENTRY.sha256
