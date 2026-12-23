# SPDX-License-Identifier: MIT
"""Save writes the summary on show, as its file name says, and over nothing it did not ask about."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication

from docsummarizer.ui.issues import failure_text
from tests.models_support import GatedFactory, wait_until
from tests.test_models_bridge import _settle, _started, _three
from tests.test_ui_flow import (
    _batch_folder,
    _documents,
    _issue,
    _kind,
    _offered,
    _scripted,
    _summary_ready,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.acquisition_support import ModelsRoot

_LOG = logging.getLogger(__name__)

pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@pytest.fixture
def summarized(tmp_path: Path) -> tuple[ConsoleBridge, Path]:
    """A bridge with ``first.txt`` open and summarized, and that file."""
    source, _ = _documents(tmp_path)
    bridge, _ = _scripted()
    bridge.loadDocument(str(source))
    assert bridge.property("summary") != {}
    return bridge, source


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


def _proposed(bridge: ConsoleBridge, fmt: str = "txt") -> Path:
    """The file the Save dialog opens on, with ``fmt`` as its format."""
    return Path(QUrl(bridge.beginSave(fmt)).toLocalFile())


def test_save_refuses_its_own_source(summarized: tuple[ConsoleBridge, Path]) -> None:
    """No spelling of the open document's path, and no link to it, is written over.

    Mutation caught: the check gone, or one that compares the paths as text.
    """
    bridge, source = summarized
    folder = source.parent
    (folder / "sub").mkdir()
    os.link(source, folder / "hard.txt")
    targets = [source, folder / "sub" / ".." / source.name, folder / "hard.txt"]
    if sys.platform != "win32":  # a link needs a privilege there
        (folder / "link.txt").symlink_to(source)
        targets.append(folder / "link.txt")
    before = _files(folder)
    refused = 0
    for target in targets:
        bridge.saveSummary(str(target))
        assert "the document it was made from" in str(_issue(bridge)["detail"]), target
        assert (_kind(bridge), _offered(bridge)) == ("save-failed", [("save-elsewhere", "")])
        bridge.dismissIssue()
        refused += 1
    _LOG.info("refused %d of %d", refused, len(targets))
    assert _files(folder) == before


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="file names differ by case elsewhere")
def test_save_refuses_uppercased_source_path(summarized: tuple[ConsoleBridge, Path]) -> None:
    bridge, source = summarized
    bridge.saveSummary(str(source).upper())
    assert _kind(bridge) == "save-failed"
    assert source.read_text(encoding="utf-8") == "ALPHA"


def test_save_format_is_decided_in_python(summarized: tuple[ConsoleBridge, Path]) -> None:
    """The ending decides, in any case; one that is no format of ours writes nothing.

    Mutation caught: ``REPORT.DOCX`` or ``x.pdf`` written as text.
    """
    from docx import Document

    bridge, source = summarized
    folder = source.parent
    bridge.saveSummary((folder / "REPORT.DOCX").as_uri())
    bridge.saveSummary((folder / "report.MD").as_uri())
    assert (folder / "REPORT.DOCX").read_bytes().startswith(b"PK\x03\x04")
    assert Document(str(folder / "REPORT.DOCX")).paragraphs[0].text == "Summary: first.txt"
    assert (folder / "report.MD").read_text(encoding="utf-8").startswith("# ")
    assert _issue(bridge) == {}
    before = _files(folder)

    _ = _proposed(bridge, "docx")
    bridge.saveSummary(str(folder / "x.pdf"), "docx")

    assert _kind(bridge) == "save-failed"
    detail = str(_issue(bridge)["detail"])
    assert "add .docx to the name" in detail
    assert [ending for ending in (".txt", ".md", ".docx") if ending not in detail] == []
    assert _files(folder) == before


def test_a_bare_name_gets_an_ending_and_replaces_nothing(
    summarized: tuple[ConsoleBridge, Path],
) -> None:
    """The dialog asked about ``notes``, so a ``notes.txt`` that is there stays.

    Mutation caught: the file under the longer name replaced without a question.
    """
    bridge, source = summarized
    folder = source.parent
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)
    bridge.saveSummary(str(folder / "notes"))
    _ = _proposed(bridge, "md")
    bridge.saveSummary(str(folder / "notes"), "md")
    assert toasts == ["Saved: notes.txt", "Saved: notes.md"]
    _ = (folder / "notes.txt").write_text("mine", encoding="utf-8")

    bridge.saveSummary(str(folder / "notes"))

    assert (folder / "notes.txt").read_text(encoding="utf-8") == "mine"
    assert str(_issue(bridge)["detail"]).startswith("notes.txt already exists")
    assert len(toasts) == 2


@pytest.mark.parametrize(
    "name", ["Minutes 12.05.2026", "Report v1.2", "Dr. Smith", "first.txt.detailed"]
)
def test_a_name_with_a_dot_gets_the_ending_picked(
    summarized: tuple[ConsoleBridge, Path], name: str
) -> None:
    """What follows its last dot is no file type, and the file it comes to is not replaced.

    Mutation caught: a date taken for a file type the summary cannot have.
    """
    bridge, source = summarized
    target = source.with_name(f"{name}.docx")
    _ = _proposed(bridge, "docx")
    bridge.saveSummary(str(source.with_name(name)), "docx")
    assert _issue(bridge) == {}
    assert target.read_bytes().startswith(b"PK")
    _ = target.write_bytes(b"mine")
    _ = _proposed(bridge, "docx")

    bridge.saveSummary(str(source.with_name(name)), "docx")

    assert target.read_bytes() == b"mine"
    assert str(_issue(bridge)["detail"]).startswith(f"{target.name} already exists")


def test_the_proposed_name_takes_the_ending_of_the_format_picked(
    summarized: tuple[ConsoleBridge, Path],
) -> None:
    """Only the name as proposed changes with the format; one the user typed is kept.

    Mutation caught: a typed name renamed, or the renamed file replacing one the
    dialog never asked about.
    """
    bridge, source = summarized
    folder = source.parent
    proposed = _proposed(bridge)
    assert proposed == folder / "first.txt.detailed.txt"
    word = proposed.with_suffix(".docx")

    bridge.saveSummary(str(proposed), "docx")
    assert not proposed.exists()
    assert word.read_bytes().startswith(b"PK")
    _ = word.write_bytes(b"mine")
    _ = _proposed(bridge)
    bridge.saveSummary(str(proposed), "docx")
    assert (_kind(bridge), word.read_bytes()) == ("save-failed", b"mine")

    # The dialog asks before it returns a name that is there.
    assert _proposed(bridge, "docx") == word
    bridge.saveSummary(str(word), "docx")
    assert word.read_bytes().startswith(b"PK")
    _ = _proposed(bridge)
    bridge.saveSummary(str(folder / "mine.txt"), "docx")
    assert (folder / "mine.txt").read_text(encoding="utf-8").startswith("Summary of: first.txt")


def test_the_save_dialog_keeps_the_summary_it_opened_on(
    summarized: tuple[ConsoleBridge, Path],
) -> None:
    """A document opened while the dialog is up never ends up under the first one's name.

    Mutation caught: the summary read when the dialog closes.
    """
    bridge, source = summarized
    proposed = _proposed(bridge)
    bridge.loadDocument(str(source.with_name("second.txt")))
    bridge.saveSummary(str(proposed), "txt")
    written = proposed.read_text(encoding="utf-8")
    assert "Summary of: first.txt" in written
    assert "ALPHA" in written

    # The next save is of what is on show again.
    bridge.saveSummary(str(source.with_name("next.txt")), "txt")
    assert "BRAVO" in source.with_name("next.txt").read_text(encoding="utf-8")


def test_the_proposed_url_survives_an_odd_file_name(tmp_path: Path) -> None:
    source = tmp_path / "new #1 100%.txt"
    _ = source.write_text("ALPHA", encoding="utf-8")
    bridge, _ = _scripted()
    bridge.loadDocument(source.as_uri())
    assert _proposed(bridge, "md") == tmp_path / "new #1 100%.txt.detailed.md"


def test_nothing_to_save_opens_no_dialog(tmp_path: Path) -> None:
    """It is a problem on show, without the offer to save nothing elsewhere."""
    bridge, _ = _scripted()
    tries: list[Callable[[], object]] = [
        lambda: bridge.beginSave("txt"),
        lambda: bridge.saveSummary(str(tmp_path / "out.txt")),
    ]
    for attempt in tries:
        assert not attempt()
        assert (_kind(bridge), _offered(bridge)) == ("save-failed", [])
        assert "no summary" in str(_issue(bridge)["detail"])
        bridge.dismissIssue()
    assert _files(tmp_path) == {}


@pytest.mark.usefixtures("roomy_pool")
def test_save_never_takes_the_slot(models_root: ModelsRoot, tmp_path: Path) -> None:
    """During a batch a Save works, another fails, and the batch keeps the model throughout.

    Mutation caught: Save on the shared busy path, where a failed one freed the model.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    _ = _summary_ready(bridge, tmp_path)
    model = factory.models[0]
    model.started.clear()
    model.let_go.clear()
    busy = [bridge.property("busy")]
    bridge.batchProcess(*_batch_folder(tmp_path), {})
    wait_until(model.started.is_set, "in the batch's first call")
    try:
        for target in (tmp_path / "saved.txt", tmp_path / "gone" / "saved.txt"):
            busy.append(bridge.property("busy"))
            bridge.saveSummary(str(target))
            busy.append(bridge.property("busy"))
            wait_until(lambda: len(bridge._active_workers) == 1, "the save ended")
            busy.append(bridge.property("busy"))
        issue = _issue(bridge)
    finally:
        model.let_go.set()
    _settle(bridge)

    _LOG.info("busy=%s", busy)
    assert busy == [False, *[True] * 6]
    assert (tmp_path / "saved.txt").is_file()
    assert issue["kind"] == "save-failed"
    assert "FileNotFoundError" not in f"{issue['title']} {issue['detail']}"
    assert failure_text("FileNotFoundError") in str(issue["detail"])
    assert [row["status"] for row in bridge._batch_rows] == ["DONE", "DONE"]
