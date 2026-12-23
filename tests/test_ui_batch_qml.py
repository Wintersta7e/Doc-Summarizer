# SPDX-License-Identifier: MIT
"""The Batch screen in the production window at its smallest size: what it says and what it asks."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import QObject, QUrl
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtQml import QQmlComponent, QQmlEngine
from PySide6.QtQuick import QQuickItem, QQuickWindow

from docsummarizer.ui.app import create_engine
from docsummarizer.ui.issues import failure_text
from tests.models_support import wait_until
from tests.test_ui_batch import _make, _ready, _rows
from tests.test_ui_bridge import _CountingSummarizer
from tests.test_ui_qml_flow import _APP_QML, _batch_screen, _items_under, _property

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from docsummarizer.ui.bridge import ConsoleBridge

_LOG = logging.getLogger(__name__)

pytestmark = pytest.mark.usefixtures("qapp")


def _row(
    status: str, reason: str = "", *, detail: str = "", seconds: float = 0.0, step: str = ""
) -> dict[str, object]:
    """A row as the bridge describes one."""
    return {
        "name": f"{status.lower()}.txt",
        "status": status,
        "reason": reason,
        "detail": detail,
        "seconds": seconds,
        "step": step,
    }


# One row for each status.
_EVERY_STATUS = (
    _row("DONE", "1 of 4 parts could not be summarized", seconds=12.3),
    _row("SKIPPED", "summary exists"),
    _row("FAILED", "The file is damaged", detail="bad xref"),
    _row("PROCESSING", step="2/4"),
    _row("STOPPED"),
    _row("QUEUED", "will replace the existing summary"),
)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@contextlib.contextmanager
def batch_window(bridge: ConsoleBridge) -> Generator[tuple[QQuickWindow, QQuickItem], None, None]:
    """The production window around ``bridge`` at 1000x520, on Batch.

    Yields:
        The window and its Batch screen; the engine goes while the bridge lives.
    """
    app = QGuiApplication.instance()
    assert isinstance(app, QGuiApplication)
    engine, _ = create_engine(app, bridge=bridge)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        window.resize(1000, 520)
        _ = window.setProperty("activeScreen", "batch")
        wait_until(lambda: window.contentItem().height() == 520, "laid out")
        _ = window.grabWindow()
        yield window, _batch_screen(window)
    finally:
        shiboken6.delete(engine)


def _show_rows(bridge: ConsoleBridge, rows: tuple[dict[str, object], ...]) -> None:
    bridge._batch_rows = [*rows]
    bridge.batchRowsChanged.emit()


def _row_items(window: QQuickWindow, screen: QQuickItem) -> list[QQuickItem]:
    """The rows on show, from the top down."""
    _ = window.grabWindow()
    rows = [item for item in _items_under(screen) if item.objectName() == "batchRow"]
    return sorted(rows, key=lambda item: item.y())


def _row_line(row: QQuickItem) -> str:
    (line,) = [item for item in _items_under(row) if item.objectName() == "batchRowReason"]
    assert line.isVisible()
    return _property(line, "text")


def _hover_text(row: QQuickItem) -> str:
    tip = row.findChild(QObject, "batchRowDetail")
    assert tip is not None
    return _property(tip, "text")


def test_failed_reason_shows_in_production_delegate(tmp_path: Path) -> None:
    """A failed row says why in plain words; the error's own message shows on hover alone.

    Mutation caught: a row that shows the message, or a failure with no reason.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    message = "fake failure that quotes the document"

    def fail(text: str) -> None:
        if text == "text of b.txt":
            raise RuntimeError(message)

    bridge, _ = _ready(_CountingSummarizer(fail))
    with batch_window(bridge) as (window, screen):
        bridge.batchProcess(str(src), str(tmp_path / "out"), {})
        assert [row["status"] for row in _rows(bridge)] == ["DONE", "FAILED", "DONE"]
        _, failed, _ = _row_items(window, screen)
        line, hover = _row_line(failed), _hover_text(failed)
        texts = [_property(item, "text") for item in _items_under(screen)]
    assert line == failure_text("RuntimeError")
    assert hover == f"{line}\n{message}"
    assert not [text for text in texts if message in text]


def test_every_row_says_what_became_of_its_file() -> None:
    """Each status has its own line, and none shows a count of tokens.

    Mutation caught: a time without its note, a stopped row that says nothing.
    """
    bridge, _ = _ready()
    with batch_window(bridge) as (window, screen):
        lines: dict[str, str] = {}
        texts: list[str] = []
        for row in _EVERY_STATUS:  # one at a time: a short list makes only the rows it shows
            _show_rows(bridge, (row,))
            (item,) = _row_items(window, screen)
            lines[str(row["status"])] = _row_line(item)
            texts += [
                _property(text, "text")
                for text in _items_under(screen)
                if text.inherits("QQuickText")
            ]
    _LOG.info("texts scanned: %d", len(texts))
    assert lines == {
        "DONE": "12.3 s · 1 of 4 parts could not be summarized",
        "SKIPPED": "summary exists",
        "FAILED": "The file is damaged",
        "PROCESSING": "Step 2/4",
        "STOPPED": "Stopped before it was finished",
        "QUEUED": "will replace the existing summary",
    }
    assert texts
    assert not [text for text in texts if "TOK" in text or "undefined" in text]


def test_status_chip_labels_every_status() -> None:
    """A chip says its status in words; one that stopped or was skipped is no waiting file."""
    engine = QQmlEngine()
    engine.addImportPath(str(_APP_QML.parent))
    component = QQmlComponent(engine, QUrl.fromLocalFile(str(_APP_QML / "StatusChip.qml")))
    shown: dict[str, tuple[str, str]] = {}
    for row in _EVERY_STATUS:
        status = str(row["status"])
        chip = component.createWithInitialProperties({"status": status, "meta": row["step"]})
        assert isinstance(chip, QQuickItem), component.errorString()
        words = [
            _property(item, "text")
            for item in _items_under(chip)
            if item.inherits("QQuickText") and item.property("text")
        ]
        shown[status] = (" ".join(words), cast("QColor", chip.property("hue")).name())
        shiboken6.delete(chip)
    _LOG.info("chips: %s", shown)
    assert {status: words for status, (words, _) in shown.items()} == {
        **{str(row["status"]): str(row["status"]) for row in _EVERY_STATUS},
        "PROCESSING": "SUMMARIZING… 2/4",
    }
    assert shown["QUEUED"][1] not in {shown["SKIPPED"][1], shown["STOPPED"][1]}


def test_a_row_that_changes_leaves_the_list_where_it_is() -> None:
    """Mutation caught: a list that jumps to its top at each step of the running file."""
    bridge, _ = _ready()
    rows = tuple({**_EVERY_STATUS[-1], "name": f"{n}.txt"} for n in range(40))
    with batch_window(bridge) as (window, screen):
        _show_rows(bridge, rows)
        _ = window.grabWindow()
        (view,) = [item for item in _items_under(screen) if item.inherits("QQuickListView")]
        assert view.setProperty("contentY", 900.0)
        _show_rows(bridge, (*rows[:-1], {**rows[-1], "status": "PROCESSING", "step": "1/4"}))
        _ = window.grabWindow()
        assert view.property("contentY") == 900.0
