# SPDX-License-Identifier: MIT
"""Does a rendered QML tree fit its window? One predicate for every screen.

A control the window cannot show must be reachable by scrolling: it needs a
scroll area (``Flickable``) above it whose content is taller than the area and
holds the control. A scroll area itself must lie inside the window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from PySide6.QtCore import QRectF
from PySide6.QtQuick import QQuickItem, QQuickWindow

_CONTAINER = "QQuickFlickable"
_CONTROLS = ("QQuickControl", "QQuickMouseArea", "QQuickTextInput", "QQuickTextEdit")
# Layouts place items on fractional pixels; half a pixel is rounding, not overflow.
_SLACK = 0.5


@dataclass(frozen=True)
class FitReport:
    """What ``fit_report`` walked and what does not fit.

    Attributes:
        controls: Visible controls checked.
        containers: Visible scroll areas checked.
        offenders: One ``"<objectName or class>@x,y,w,h"`` (scene pixels) per misfit.
    """

    controls: int
    containers: int
    offenders: tuple[str, ...]


def _real(item: QQuickItem, name: str) -> float:
    value = cast("object", item.property(name))
    if not isinstance(value, (int, float)):
        msg = f"{name} of {item.objectName() or item.metaObject().className()} is {value!r}"
        raise TypeError(msg)
    return float(value)


def _within(inner: QRectF, outer: QRectF) -> bool:
    return (
        inner.left() >= outer.left() - _SLACK
        and inner.top() >= outer.top() - _SLACK
        and inner.right() <= outer.right() + _SLACK
        and inner.bottom() <= outer.bottom() + _SLACK
    )


def _own_rect(item: QQuickItem) -> QRectF:
    return QRectF(0.0, 0.0, item.width(), item.height())


def _scroller(item: QQuickItem) -> QQuickItem | None:
    """The nearest scroll area above ``item`` whose content is taller than it."""
    # The window's root item has no parent: the binding says QQuickItem, Qt says None.
    parent = cast("QQuickItem | None", item.parentItem())
    while parent is not None:
        if parent.inherits(_CONTAINER) and _real(parent, "contentHeight") > parent.height():
            return parent
        parent = parent.parentItem()
    return None


def _reachable(item: QQuickItem) -> bool:
    """A control off the window lies inside some scroll area's content."""
    scroller = _scroller(item)
    if scroller is None:
        return False
    content = cast("object", scroller.property("contentItem"))
    if not isinstance(content, QQuickItem):
        return False
    # The content item is contentWidth x contentHeight; an unset contentWidth (-1)
    # leaves it the scroll area's own width.
    return _within(item.mapRectToItem(content, _own_rect(item)), _own_rect(content))


def _offender(item: QQuickItem, rect: QRectF) -> str:
    name = item.objectName() or item.metaObject().className()
    return f"{name}@{rect.x():.0f},{rect.y():.0f},{rect.width():.0f},{rect.height():.0f}"


def fit_report(window: QQuickWindow, root: QQuickItem | None = None) -> FitReport:
    """Walk ``root`` (default: the window's content) and report what does not fit.

    Hidden items and their children are skipped; a zero-size item is not
    checked, but its children are.
    """
    window_rect = QRectF(0.0, 0.0, window.width(), window.height())
    controls = containers = 0
    offenders: list[str] = []
    stack = [root or window.contentItem()]
    while stack:
        item = stack.pop()
        if not item.isVisible():
            continue
        stack.extend(item.childItems())
        if item.width() <= 0 or item.height() <= 0:
            continue
        scene = item.mapRectToScene(_own_rect(item))
        if item.inherits(_CONTAINER):
            containers += 1
            if not _within(scene, window_rect):
                offenders.append(_offender(item, scene))
        elif any(item.inherits(kind) for kind in _CONTROLS):
            controls += 1
            if not _within(scene, window_rect) and not _reachable(item):
                offenders.append(_offender(item, scene))
    return FitReport(controls=controls, containers=containers, offenders=tuple(offenders))
