# SPDX-License-Identifier: MIT
"""The bridge's setters save only the field they change, and report a failed save."""

from __future__ import annotations

import functools
import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import hardware
from docsummarizer.settings import settings_path
from docsummarizer.ui.bridge import ConsoleBridge, SummaryEngine
from tests.acquisition_support import install_verified
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelRecord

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


@pytest.mark.usefixtures("qapp", "models_root")
def test_setters_keep_unknown_keys() -> None:
    """Each setter saves its own field; keys this build does not know stay as they were.

    Mutation caught: a setter that writes the whole settings object back.
    """
    _write(dict(_UNKNOWN))
    bridge = _bridge()
    _ = install_verified()
    bridge.checkModel()  # a loaded model, so the graphics change rebuilds it
    setters: list[tuple[str, Callable[[], None]]] = [
        ("setThreads", lambda: bridge.setThreads(3)),
        ("setGpuMode", lambda: bridge.setGpuMode("off")),
        ("setAppearance", lambda: bridge.setAppearance("Dark")),
        ("setOutputLanguage", lambda: bridge.setOutputLanguage("German")),
        ("setSummaryType", lambda: bridge.setSummaryType("brief")),
    ]
    for name, setter in setters:
        setter()
        written = _on_disk()
        _LOG.info("%s: written=%s", name, written)
        assert {key: written.get(key) for key in _UNKNOWN} == _UNKNOWN
    written = _on_disk()
    assert (written["appearance"], written["output_language"]) == ("Dark", "German")
    assert (written["gpu_mode"], written["n_threads"]) == ("off", 3)
    assert written["summary_type"] == "brief"


@pytest.mark.usefixtures("qapp")
def test_second_bridge_does_not_revert() -> None:
    """Fails against a save of every field, where B writes back its stale values."""
    first = _bridge()
    second = _bridge()
    first.setAppearance("Dark")
    second.setOutputLanguage("French")
    first.setThreads(2)
    second.setAppearance("Light")
    written = _on_disk()
    assert (written["appearance"], written["output_language"], written["n_threads"]) == (
        "Light",
        "French",
        2,
    )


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


@pytest.mark.usefixtures("qapp")
def test_set_threads_persists_without_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no model, a thread change is on disk at once and a new bridge reads it.

    Fails against the setter that persisted threads only on a reload. Mutation
    caught: the save deferred to the reload, or the clamp to the CPUs dropped.
    """
    eight_cpus = functools.partial(replace, hardware.detect_cpu(), cpu_logical=8)
    monkeypatch.setattr(hardware, "detect_cpu", eight_cpus)
    builds: list[ModelRecord] = []

    def factory(record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> SummaryEngine:
        builds.append(record)
        return _FakeSummarizer()

    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True)
    flashes = QSignalSpy(bridge.savedFlash)

    bridge.setThreads(5)
    assert _on_disk()["n_threads"] == 5
    assert flashes.count() == 1
    again = _bridge()
    assert (again.property("threads"), again.property("threadsAuto")) == (5, False)

    bridge.setThreads(0)
    assert _on_disk()["n_threads"] is None
    assert bridge.property("threadsAuto") is True

    bridge.setThreads(99)
    assert _on_disk()["n_threads"] == 8
    assert builds == []


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("setter", "value", "field", "shown"),
    [
        ("setThreads", 3, "n_threads", "threads"),
        ("setGpuMode", "off", "gpu_mode", "gpuMode"),
        ("setAppearance", "Light", "appearance", "appearance"),
        ("setOutputLanguage", "German", "output_language", "outputLanguage"),
        ("setSummaryType", "brief", "summary_type", "summaryType"),
    ],
)
def test_failed_save_posts_an_issue(
    monkeypatch: pytest.MonkeyPatch, setter: str, value: object, field: str, shown: str
) -> None:
    """A setting that cannot be saved says so once, without the flash.

    Mutation caught: the failed save dropped silently, or flashed as saved.
    """
    settings_path().mkdir()
    bridge = _bridge()
    issues: list[tuple[str, dict[str, object]]] = []

    def post_issue(kind: str, detail: Mapping[str, object]) -> None:
        issues.append((kind, dict(detail)))

    monkeypatch.setattr(bridge, "_post_issue", post_issue)
    flashes = QSignalSpy(bridge.savedFlash)
    cast("Callable[[object], None]", getattr(bridge, setter))(value)
    assert issues == [("settings-save-failed", {"field": field})]
    assert flashes.count() == 0
    assert bridge.property(shown) == value  # applies this session only


@pytest.mark.usefixtures("qapp")
def test_set_gpu_mode_persists_without_model() -> None:
    """With no model, a graphics-mode change is on disk at once and a new bridge reads it.

    Mutation caught: the save tied to a load, or a mode outside the known ones kept.
    """
    builds: list[ModelRecord] = []

    def factory(record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> SummaryEngine:
        builds.append(record)
        return _FakeSummarizer()

    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True)
    flashes = QSignalSpy(bridge.savedFlash)

    bridge.setGpuMode("off")
    assert (_on_disk()["gpu_mode"], flashes.count()) == ("off", 1)
    assert _bridge().property("gpuMode") == "off"

    bridge.setGpuMode("require")
    bridge.setGpuMode("x")
    assert (_on_disk()["gpu_mode"], bridge.property("gpuMode"), flashes.count()) == (
        "off",
        "off",
        1,
    )
    assert builds == []
