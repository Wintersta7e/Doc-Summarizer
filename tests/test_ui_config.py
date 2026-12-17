# SPDX-License-Identifier: MIT
"""Config's single column and its Performance section, through the production ``Main.qml``."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import (
    Q_ARG,
    QEventLoop,
    QMessageLogContext,
    QMetaObject,
    QPointF,
    Qt,
    QTimer,
    QtMsgType,
    QUrl,
    qInstallMessageHandler,
)
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QQmlEngine, QQmlExpression
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QTest

from docsummarizer import hardware, native
from docsummarizer.settings import Settings, load_settings, save_settings
from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_support import install_verified
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

# The screen's model loads through the gate: the default model is a verified few-byte twin.
pytestmark = pytest.mark.usefixtures("models_root")

_LOG = logging.getLogger(__name__)
_QML_DIR = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "ui" / "qml"
_SECTIONS = ("configModel", "configLanguage", "configPerformance", "configAppearance")
_MAX_TABS = 40
_DRAG_STEPS = 5
_DRAG_STEP_PX = 30
# A machine with a CPU library set and no GPU.
_REPORT = hardware.HardwareReport(
    cpu_logical=8,
    cpu_physical=4,
    cpu_performance=4,
    ram_total=16 * 2**30,
    ram_available=8 * 2**30,
    lib_set="cpu",
    lib_reason="test",
    gpus=(),
)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _spin(ms: int = 50) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


@contextlib.contextmanager
def _config(
    report: hardware.HardwareReport,
) -> Generator[tuple[QQuickWindow, ConsoleBridge, list[str]], None, None]:
    """The production window on the Config screen, a model loaded on ``report``'s machine.

    Yields:
        The window, its bridge and every QML warning logged while it was open.
    """
    _ = install_verified()  # no first-run overlay over the screen
    warnings: list[str] = []

    def collect(kind: QtMsgType, _context: QMessageLogContext, message: str) -> None:
        if kind != QtMsgType.QtDebugMsg:
            warnings.append(message)

    # Not only the probe reads the machine: the bridge's CPU half (the slider's
    # range, the automatic count), a plan's default threads and the free-RAM
    # re-read do too. Pin them all, or the drag measures the host's CPUs.
    patch = pytest.MonkeyPatch()
    patch.setattr(hardware, "detect_cpu", lambda: report)
    patch.setattr(hardware, "_ram_available", lambda: report.ram_available)
    previous = qInstallMessageHandler(collect)
    bridge = ConsoleBridge(
        summarizer_factory=lambda _record, _plan, _n_ctx: _FakeSummarizer(),
        synchronous=True,
        hardware_probe=lambda: report,
    )
    engine = QQmlApplicationEngine()
    try:
        bridge.start_up()
        assert bridge.property("cpuCount") == report.cpu_logical
        engine.addImportPath(str(_QML_DIR))
        engine.setInitialProperties({"bridge": bridge})
        engine.load(QUrl.fromLocalFile(str(_QML_DIR / "App" / "Main.qml")))
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        window.resize(1240, 1600)  # every card on screen, so the mouse reaches the slider
        assert window.setProperty("activeScreen", "config")
        _spin()
        yield window, bridge, warnings
    finally:
        # The engine (and its window) goes while the bridge its bindings read is alive.
        shiboken6.delete(engine)
        _ = qInstallMessageHandler(previous)
        patch.undo()


def _find(window: QQuickWindow, name: str) -> QQuickItem:
    stack = [window.contentItem()]
    while stack:
        item = stack.pop()
        if item.objectName() == name:
            return item
        stack.extend(item.childItems())
    msg = f"no item named {name}"
    raise AssertionError(msg)


def _visible(window: QQuickWindow, name: str) -> bool:
    return _find(window, name).isVisible()


def _accessible_name(item: QQuickItem) -> str:
    expr = QQmlExpression(QQmlEngine.contextForObject(item), item, "Accessible.name")
    value, undefined = cast("tuple[object, bool]", expr.evaluate())
    assert not undefined
    assert isinstance(value, str)
    return value


def _centre(item: QQuickItem, x: float) -> QPointF:
    return item.mapToScene(QPointF(x, item.height() / 2))


def _expand(window: QQuickWindow) -> None:
    advanced = _find(window, "performanceAdvanced")
    _ = QQmlExpression(
        QQmlEngine.contextForObject(advanced), advanced, "expanded = true"
    ).evaluate()
    _spin()


def _thread_saves(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ...]]:
    saves: list[tuple[str, ...]] = []

    def counting(settings: Settings, *fields: str) -> bool:
        if "n_threads" in fields:
            saves.append(fields)
        return save_settings(settings, *fields)

    monkeypatch.setattr("docsummarizer.ui.bridge.save_settings", counting)
    return saves


@pytest.mark.usefixtures("qapp")
def test_config_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config's sections, its Advanced toggle, its GPU notices and how the slider saves.

    Catches a per-tick ``setThreads``, an Advanced section that stays open,
    and a binding to a removed member.
    """
    crashed = replace(_REPORT, lib_reason=native.REASON_VULKAN_PROBE_CRASHED)
    with _config(crashed) as (window, _bridge, crashed_warnings):
        assert _visible(window, "gpuRearm") is True
    with _config(_REPORT) as (window, bridge, warnings):
        tops = [_find(window, name).mapToScene(QPointF(0, 0)).y() for name in _SECTIONS]
        _LOG.info("section tops=%s", tops)
        assert tops == sorted(tops)
        assert len(set(tops)) == len(_SECTIONS)

        _expand(window)
        assert window.setProperty("activeScreen", "summary")
        assert window.setProperty("activeScreen", "config")
        assert _find(window, "performanceAdvanced").property("expanded") is False

        assert _visible(window, "gpuRearm") is False
        assert _visible(window, "gpuPending") is False
        bridge._pending_switch = True
        bridge.computeChanged.emit()
        assert _visible(window, "gpuPending") is True
        bridge._pending_switch = False

        _ = QMetaObject.invokeMethod(_find(window, "graphicsMode"), "selected", Q_ARG(str, "off"))
        assert bridge.property("gpuMode") == "off"
        threads_mode = _find(window, "threadsMode")
        _ = QMetaObject.invokeMethod(threads_mode, "selected", Q_ARG(str, "custom"))
        assert bridge.property("threadsAuto") is False
        _ = QMetaObject.invokeMethod(threads_mode, "selected", Q_ARG(str, "automatic"))
        assert bridge.property("threadsAuto") is True
        _ = QMetaObject.invokeMethod(threads_mode, "selected", Q_ARG(str, "custom"))

        saves = _thread_saves(monkeypatch)
        _expand(window)
        slider = _find(window, "threadSlider")
        start = _centre(slider, 4).toPoint()
        QTest.mousePress(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
        for step in range(1, _DRAG_STEPS + 1):
            QTest.mouseMove(window, _centre(slider, 4 + step * _DRAG_STEP_PX).toPoint())
        end = _centre(slider, 4 + _DRAG_STEPS * _DRAG_STEP_PX).toPoint()
        QTest.mouseRelease(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end)
        _LOG.info("saves after the drag=%s", saves)
        assert len(saves) == 1
        dragged = load_settings().n_threads
        assert dragged is not None
        assert dragged > 1

        slider.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(window, Qt.Key.Key_Right)
        _LOG.info("saves after a key step=%s", saves)
        assert len(saves) == 2
        assert load_settings().n_threads == dragged + 1

    _LOG.info("QML warnings=%s", [*crashed_warnings, *warnings])
    assert [*crashed_warnings, *warnings] == []


def _focus_label(window: QQuickWindow) -> str:
    # The stubs promise an item; a window with nothing focused has none.
    focused = cast("QQuickItem | None", window.activeFocusItem())
    if focused is None:
        return ""
    if focused.objectName():
        return focused.objectName()
    # A segment of a segmented control: the control's name and the segment's.
    row = focused.parentItem().parentItem()
    return f"{row.objectName()}:{focused.property('name')}"


def _tab_through(window: QQuickWindow, start: QQuickItem) -> list[str]:
    start.forceActiveFocus(Qt.FocusReason.OtherFocusReason)
    reached: list[str] = []
    for _ in range(_MAX_TABS):
        QTest.keyClick(window, Qt.Key.Key_Tab)
        reached.append(_focus_label(window))
    return reached


@pytest.mark.usefixtures("qapp")
def test_config_controls_keyboard_reachable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every Performance control is reached by Tab, runs from Space and has a name.

    Catches a Config control built as a mouse-only item, and one with no
    accessible name.
    """
    resumed: list[str] = []

    def resume(_report: hardware.HardwareReport, *, rearm: Callable[[], None]) -> bool:
        del rearm
        resumed.append("resume")
        return True

    monkeypatch.setattr(hardware, "resume_gpu", resume)
    crashed = replace(_REPORT, lib_reason=native.REASON_VULKAN_PROBE_CRASHED)
    with _config(crashed) as (window, bridge, _warnings):
        bridge.setThreads(3)  # custom, so the slider takes focus
        _expand(window)
        screen = _find(window, "configScreen")
        reached = _tab_through(window, screen)
        wanted = {
            "performanceAdvanced",
            "gpuRearm",
            "threadSlider",
            "graphicsMode:Automatic",
            "graphicsMode:Off",
            "threadsMode:Automatic",
            "threadsMode:Custom",
        }
        found = sorted(wanted & set(reached))
        _LOG.info("config focus reached: %s", found)
        assert found
        assert set(found) == wanted

        advanced = _find(window, "performanceAdvanced")
        advanced.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(window, Qt.Key.Key_Space)
        assert advanced.property("expanded") is False

        _find(window, "gpuRearm").forceActiveFocus(Qt.FocusReason.TabFocusReason)
        QTest.keyClick(window, Qt.Key.Key_Space)
        assert resumed == ["resume"]

        named = ("performanceAdvanced", "gpuRearm", "threadSlider", "graphicsMode", "threadsMode")
        names = {name: _accessible_name(_find(window, name)) for name in named}
        _LOG.info("accessible names=%s", names)
        assert all(names.values())
