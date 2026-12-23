# SPDX-License-Identifier: MIT
"""The summary-language picker wears the screen's colours, its open list too, and keeps its keys."""

from __future__ import annotations

import collections
import logging
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtTest import QTest

from docsummarizer.settings import load_settings
from tests.acquisition_support import items_of, make_bridge, screen_view
from tests.models_support import FakeFactory, wait_until

if TYPE_CHECKING:
    from PySide6.QtQuick import QQuickItem, QQuickView

_LOG = logging.getLogger(__name__)
# Pixels left out all round: a border, or a neighbour's edge.
_EDGE = 3


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _fill(view: QQuickView, item: QQuickItem) -> str:
    """The colour most of ``item`` is drawn in: what its text sits on."""
    area = item.mapRectToScene(item.boundingRect()).toRect()
    area = area.adjusted(_EDGE, _EDGE, -_EDGE, -_EDGE)
    image = view.grabWindow()
    seen = collections.Counter(
        image.pixelColor(x, y).name()
        for x in range(area.left(), area.right())
        for y in range(area.top(), area.bottom())
    )
    return seen.most_common(1)[0][0]


def _entries(view: QQuickView) -> list[QQuickItem]:
    """The languages of the open list on show, top to bottom."""
    found = [
        item for item in items_of(view) if item.inherits("QQuickItemDelegate") and item.isVisible()
    ]
    return sorted(found, key=lambda item: item.y())


@pytest.mark.usefixtures("qapp", "models_root")
@pytest.mark.parametrize("dark", [True, False], ids=["dark", "light"])
def test_language_box_wears_the_theme_and_keeps_its_keys(*, dark: bool) -> None:
    """Box, list and the entry under the keys are drawn in the theme's own colours.

    Space opens the list, Down moves in it, Return takes the entry. Mutation
    caught: the style's own light grey box or list; an entry under the keys
    that looks like its neighbours; ink that does not go with its fill.
    """
    bridge = make_bridge(FakeFactory())
    names = cast("list[str]", bridge.property("outputLanguages"))
    with screen_view(bridge, "ConfigScreen.qml") as view:
        theme = view.engine().singletonInstance("App", "Theme")
        assert isinstance(theme, QObject)
        was = cast("bool", theme.property("dark"))
        assert theme.setProperty("dark", dark)
        try:
            tokens = {
                token: cast("QColor", theme.property(token)).name()
                for token in ("block", "accent", "ink", "inkOnAccent")
            }
            view.requestActivate()
            (box,) = [item for item in items_of(view) if item.objectName() == "languageBox"]
            box.forceActiveFocus(Qt.FocusReason.TabFocusReason)
            closed = _fill(view, box)

            QTest.keyClick(view, Qt.Key.Key_Space)
            wait_until(lambda: len(_entries(view)) > 2, "open")
            QTest.keyClick(view, Qt.Key.Key_Down)
            entries = _entries(view)
            fills = [_fill(view, entry) for entry in entries[:3]]
            inks = [
                cast("QColor", text.property("color")).name()
                for entry in entries[:3]
                for text in items_of(view, entry)
                if text.inherits("QQuickText")
            ]
            QTest.keyClick(view, Qt.Key.Key_Return)
            wait_until(lambda: not _entries(view), "closed")
        finally:
            _ = theme.setProperty("dark", was)

    _LOG.info("box %s, entries %s, inks %s, of %s", closed, fills, inks, tokens)
    assert closed == tokens["block"]
    assert fills == [tokens["block"], tokens["accent"], tokens["block"]]
    assert inks == [tokens["ink"], tokens["inkOnAccent"], tokens["ink"]]
    assert load_settings().output_language == names[1]
