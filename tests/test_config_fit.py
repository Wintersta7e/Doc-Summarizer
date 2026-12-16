# SPDX-License-Identifier: MIT
"""The Config screen fits the smallest window, 1000x520, checked by ``tests.qml_fit``."""

from __future__ import annotations

import logging

import pytest
import shiboken6
from PySide6.QtCore import QEventLoop, QTimer, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlComponent, QQmlEngine
from PySide6.QtQuick import QQuickItem, QQuickWindow

from docsummarizer.ui.app import create_engine
from tests.qml_fit import fit_report

_LOG = logging.getLogger(__name__)
_WIDTH = 1000
_HEIGHT = 520


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _spin(ms: int = 50) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


def _named(root: QQuickItem, name: str) -> QQuickItem:
    stack = [root]
    while stack:
        item = stack.pop()
        if item.objectName() == name:
            return item
        stack.extend(item.childItems())
    msg = f"no item named {name}"
    raise AssertionError(msg)


def test_config_fits_1000x520(qapp: QGuiApplication) -> None:
    """Every Config control is on screen or reachable by scrolling, Advanced shut and open.

    ``Main.qml`` keeps its own minimum height (640); lowering it to 520 is the
    window shell's change, so this test lowers it on the instance only.

    Mutation caught: Config's ``Flickable`` with ``contentHeight: height`` (no
    scrolling): the cards below the fold become offenders.
    """
    engine, bridge = create_engine(qapp)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        assert window.setProperty("minimumHeight", _HEIGHT)
        window.resize(_WIDTH, _HEIGHT)
        assert window.setProperty("activeScreen", "config")
        _spin()
        assert (window.width(), window.height()) == (_WIDTH, _HEIGHT)
        screen = _named(window.contentItem(), "configScreen")
        advanced = _named(screen, "performanceAdvanced")
        for expanded in (False, True):
            assert advanced.setProperty("expanded", expanded)
            _spin()
            report = fit_report(window, screen)
            _LOG.info(
                "config fit (advanced %s): controls=%s containers=%s offenders=%s %s",
                "open" if expanded else "shut",
                report.controls,
                report.containers,
                len(report.offenders),
                report.offenders,
            )
            assert report.controls > 0
            assert report.containers > 0
            assert report.offenders == ()
    finally:
        # The engine (and its window) goes while the bridge its bindings read is alive.
        shiboken6.delete(engine)
        del bridge


# One control the window cannot show and no scroll area can bring into view, each.
_STRAY_CASES = {
    "below the window, outside any scroll area": (
        "MouseArea { objectName: 'stray'; y: 600; width: 10; height: 10 }"
    ),
    "past the end of its scroll area's content": (
        "Flickable { width: 100; height: 100; contentHeight: 200; "
        "MouseArea { objectName: 'stray'; y: 600; width: 10; height: 10 } }"
    ),
    "inside a scroll area that leaves the window": (
        "Flickable { objectName: 'stray'; y: 500; width: 100; height: 100; contentHeight: 200 }"
    ),
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("child", list(_STRAY_CASES.values()), ids=list(_STRAY_CASES))
def test_fit_report_flags_off_window_control(child: str) -> None:
    """A control or scroll area the user cannot reach at 1000x520 is an offender.

    Mutation caught, per case: dropping the "leaves the window → needs a scroll
    area" rule; dropping the "within the scroll area's content" containment;
    dropping the "scroll area within the window" rule. Each lets its stray item
    through with no offender.
    """
    engine = QQmlEngine()
    component = QQmlComponent(engine)
    source = (
        f"import QtQuick\nWindow {{ width: {_WIDTH}; height: {_HEIGHT}; visible: true\n{child} }}"
    )
    component.setData(source.encode(), QUrl())
    window = component.create()
    try:
        assert isinstance(window, QQuickWindow), component.errorString()
        _spin()
        report = fit_report(window)
        _LOG.info("stray fit: offenders=%s", report.offenders)
        assert len(report.offenders) == 1
        assert report.offenders[0].startswith("stray@")
    finally:
        shiboken6.delete(window)
        shiboken6.delete(engine)
