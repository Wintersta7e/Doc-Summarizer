# SPDX-License-Identifier: MIT
"""The Save dialog of the production Summary screen, from the button to the file."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtQuick import QQuickWindow
from PySide6.QtTest import QTest

from docsummarizer.ui.app import create_engine
from tests.test_ui_flow import _documents, _issue, _kind, _scripted
from tests.test_ui_qml_flow import _button, _evaluate, _placed, _summary_screen

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from docsummarizer.ui.bridge import ConsoleBridge


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


class _Screen:
    """The Summary screen with ``first.txt`` summarized, and its Save dialog."""

    def __init__(self, window: QQuickWindow, bridge: ConsoleBridge, folder: Path) -> None:
        self.window: QQuickWindow = window
        self.bridge: ConsoleBridge = bridge
        self.folder: Path = folder

    def qml(self, expression: str) -> object:
        """The value of ``expression`` among the screen file's ids."""
        return _evaluate(_summary_screen(self.window).childItems()[0], expression)

    def press_save(self) -> str:
        """Click Save Summary: the file the dialog then stands on."""
        _ = self.window.grabWindow()
        button = _button(_summary_screen(self.window), "Save Summary")
        at = _placed(button).center().toPoint()
        QTest.mouseClick(self.window, Qt.MouseButton.LeftButton, pos=at)
        assert self.qml("saveDialog.visible") is True
        return self.selected()

    def selected(self) -> str:
        """The path of the file the dialog stands on."""
        return self.bridge.urlToPath(str(self.qml("saveDialog.selectedFile.toString()")))

    def pick(self, index: int) -> None:
        """Choose the dialog's format number ``index``."""
        _ = self.qml(f"saveDialog.selectedNameFilter.index = {index}")

    def accept(self, name: Path | None = None) -> None:
        """Press the dialog's own Save, or have it return ``name`` as if that were typed."""
        if name is None:
            _ = self.qml("saveDialog.accept()")
            return
        _ = self.qml(f"saveDialog.selectedFile = {json.dumps(name.as_uri())}")
        _ = self.qml("saveDialog.accepted()")
        _ = self.qml("saveDialog.close()")


@pytest.fixture
def screen(qapp: QGuiApplication, tmp_path: Path) -> Iterator[_Screen]:
    """The production screen, in a folder whose name has a dot as many do."""
    folder = tmp_path / "my.papers"
    folder.mkdir()
    first, _ = _documents(folder)
    bridge, _ = _scripted()
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    _ = window.setProperty("activeScreen", "summary")
    bridge.loadDocument(str(first))
    yield _Screen(window, bridge, folder)
    shiboken6.delete(engine)


def test_save_dialog_filters_follow_export_formats(screen: _Screen) -> None:
    """Mutation caught: a list of formats of the screen's own, as the one without Markdown."""
    formats = cast("list[dict[str, str]]", screen.bridge.property("exportFormats"))
    filters = str(screen.qml("saveDialog.nameFilters.join('|')")).split("|")
    assert filters == [f"{entry['label']} (*.{entry['ext']})" for entry in formats]
    assert len(filters) == 3


def test_save_dialog_opens_beside_the_document(screen: _Screen) -> None:
    """Also after another folder was visited; the format picked last is proposed again.

    Mutation caught: the dialog left where the last Save ended.
    """
    proposed = screen.folder / "first.txt.detailed.txt"
    assert screen.press_save() == proposed.as_posix()
    folder = str(screen.qml("saveDialog.currentFolder.toString()"))
    assert screen.bridge.urlToPath(folder).rstrip("/") == screen.folder.as_posix()
    screen.pick(1)
    screen.accept(screen.folder.parent / "elsewhere.md")
    assert (screen.folder.parent / "elsewhere.md").is_file()
    assert screen.press_save() == proposed.with_suffix(".md").as_posix()
    _ = screen.qml("saveDialog.close()")


def test_save_dialog_writes_the_format_picked_or_typed(screen: _Screen) -> None:
    """The proposed name follows the format; a typed one keeps its own ending.

    Mutation caught: the picked format never told, so Word is a text file.
    """
    proposed = screen.folder / "first.txt.detailed.txt"
    _ = screen.press_save()
    screen.pick(2)
    screen.accept()
    assert not proposed.exists()
    assert proposed.with_suffix(".docx").read_bytes().startswith(b"PK")
    _ = screen.press_save()
    screen.accept(screen.folder / "REPORT.MD")
    assert (screen.folder / "REPORT.MD").read_text(encoding="utf-8").startswith("# ")


def test_save_dialog_never_completes_a_name_behind_the_question(screen: _Screen) -> None:
    """``notes`` typed where ``notes.txt`` is: the dialog asked about neither, so it stays.

    Mutation caught: a ``defaultSuffix``, which Qt adds after its own question.
    """
    folder = screen.folder.parent / "plain"
    folder.mkdir()
    _ = (folder / "notes.txt").write_text("mine", encoding="utf-8")
    _ = screen.press_save()
    screen.accept(folder / "notes")
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert "notes.txt already exists" in str(_issue(screen.bridge)["detail"])
    assert screen.qml("saveDialog.defaultSuffix") == ""


def test_save_dialog_saves_the_summary_it_was_opened_for(screen: _Screen) -> None:
    """Mutation caught: the next document's summary under this one's name."""
    proposed = screen.press_save()
    screen.bridge.loadDocument(str(screen.folder / "second.txt"))
    screen.accept()
    written = (screen.folder / "first.txt.detailed.txt").read_text(encoding="utf-8")
    assert proposed.endswith("/first.txt.detailed.txt")
    assert ("ALPHA" in written, "BRAVO" in written) == (True, False)


def test_save_elsewhere_opens_on_the_summary_whose_save_failed(screen: _Screen) -> None:
    """The notice's button saves the one it speaks of, with another document on show.

    Mutation caught: the dialog opened for the summary on show.
    """
    _ = screen.press_save()
    screen.bridge.loadDocument(str(screen.folder / "second.txt"))
    screen.accept(screen.folder / "gone" / "x.txt")
    assert _kind(screen.bridge) == "save-failed"
    assert _evaluate(screen.window, 'runIssueAction("save-elsewhere", "")') is True
    assert screen.qml("saveDialog.visible") is True
    screen.accept()
    written = (screen.folder / "first.txt.detailed.txt").read_text(encoding="utf-8")
    assert ("ALPHA" in written, "BRAVO" in written) == (True, False)
    assert not (screen.folder / "second.txt.detailed.txt").exists()
    assert _kind(screen.bridge) is None


def test_save_elsewhere_with_nothing_to_save_opens_no_dialog(screen: _Screen) -> None:
    screen.bridge.unloadDocument()
    assert _evaluate(screen.window, 'runIssueAction("save-elsewhere", "")') is True
    assert screen.qml("saveDialog.visible") is False
    assert _kind(screen.bridge) == "save-failed"
