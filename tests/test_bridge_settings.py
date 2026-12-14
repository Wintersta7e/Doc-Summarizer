# SPDX-License-Identifier: MIT
"""The bridge's setters save only the field they change, and report a failed save."""

from __future__ import annotations

import json
import logging
from typing import cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer.settings import settings_path
from docsummarizer.ui.bridge import ConsoleBridge
from tests.gguf_writer import install_model
from tests.test_ui_bridge import _FakeSummarizer

_LOG = logging.getLogger(__name__)

# Keys this build does not know: a scalar, a list and an object.
_UNKNOWN: dict[str, object] = {
    "later_scalar": 7,
    "later_list": [1, "a"],
    "later_object": {"k": None},
}
# The file an earlier release wrote.
_V2_FILE: dict[str, object] = {
    "n_threads": 6,
    "use_gpu": True,
    "appearance": "Dark",
    "output_language": "French",
}


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _bridge() -> ConsoleBridge:
    return ConsoleBridge(
        summarizer_factory=lambda _record, _plan, _n_ctx: _FakeSummarizer(), synchronous=True
    )


def _write(data: dict[str, object]) -> None:
    _ = settings_path().write_text(json.dumps(data), encoding="utf-8")


def _on_disk() -> dict[str, object]:
    return cast("dict[str, object]", json.loads(settings_path().read_text(encoding="utf-8")))


@pytest.mark.usefixtures("qapp")
def test_setters_keep_unknown_keys() -> None:
    _write(dict(_UNKNOWN))
    bridge = _bridge()
    _ = install_model()
    bridge.checkModel()  # a loaded model, so a reload is armed
    bridge.setAppearance("Dark")
    bridge.setOutputLanguage("German")
    bridge.toggleGpu()
    bridge.setThreads(3)
    bridge.reloadModel()
    written = _on_disk()
    _LOG.info("setters: setAppearance setOutputLanguage toggleGpu setThreads+reloadModel")
    _LOG.info("written=%s", written)
    assert {key: written.get(key) for key in _UNKNOWN} == _UNKNOWN
    assert (written["appearance"], written["output_language"]) == ("Dark", "German")
    assert (written["gpu_mode"], written["n_threads"]) == ("off", 3)


@pytest.mark.usefixtures("qapp")
def test_second_bridge_does_not_revert() -> None:
    """Fails against a save of every field, where B writes back its stale appearance."""
    first = _bridge()
    second = _bridge()
    first.setAppearance("Dark")
    second.setOutputLanguage("French")
    written = _on_disk()
    assert (written["appearance"], written["output_language"]) == ("Dark", "French")


@pytest.mark.usefixtures("qapp")
def test_failed_save_not_flashed() -> None:
    settings_path().mkdir()
    bridge = _bridge()
    spy = QSignalSpy(bridge.savedFlash)
    bridge.setAppearance("Dark")
    assert spy.count() == 0
    assert bridge.property("appearance") == "Dark"  # applies this session only


@pytest.mark.usefixtures("qapp")
def test_upgrade_v2_file_through_setter() -> None:
    original = {**_V2_FILE, "later_scalar": 7}
    _write(original)
    bridge = _bridge()
    spy = QSignalSpy(bridge.savedFlash)
    bridge.setOutputLanguage("German")
    written = _on_disk()
    _LOG.info("read=%s written=%s", original, written)
    assert spy.count() == 1
    assert "use_gpu" not in written
    assert written["later_scalar"] == 7
    assert written["n_threads"] == 6
    assert written["output_language"] == "German"
