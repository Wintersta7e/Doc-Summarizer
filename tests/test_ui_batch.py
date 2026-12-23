# SPDX-License-Identifier: MIT
"""Tests for the bridge's Batch: the plan a folder shows, and the run that follows it."""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
import shiboken6
from PySide6.QtCore import QMetaObject, Qt, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer import io_helpers
from docsummarizer.document_parser import find_documents
from docsummarizer.io_helpers import EXPORT_FORMATS, plan_folder_run, publish_planned
from docsummarizer.model_manager import SummarizationCancelledError, SummaryProgress
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import failure_text
from tests.drive_support import DRIVE_ERRORS, break_looks
from tests.models_support import WAIT_S, GatedFactory, wait_until
from tests.test_cli import _model_ready, _summarize
from tests.test_models_bridge import _A, _B, _started, _three
from tests.test_ui_bridge import _CountingSummarizer
from tests.test_ui_qml_flow import _button, _evaluate, _items

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from docsummarizer.io_helpers import PlannedOutput
    from docsummarizer.model_manager import StructuredSummary
    from tests.acquisition_support import ModelsRoot

_LOG = logging.getLogger(__name__)

# Tests that run a bridge need the application object.
pytestmark = pytest.mark.usefixtures("qapp")


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _make(root: Path, *names: str) -> Path:
    """Create each relative ``name`` under ``root`` (parents included); return ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(f"text of {name}", encoding="utf-8")
    return root


def _rows(bridge: ConsoleBridge) -> list[dict[str, object]]:
    return cast("list[dict[str, object]]", bridge.property("batchRows"))


def _state(bridge: ConsoleBridge) -> object:
    return cast("object", bridge.property("batchState"))


def _column(bridge: ConsoleBridge, name: str) -> list[object]:
    return [row[name] for row in _rows(bridge)]


def test_batch_scan_lists_without_slot_or_busy(tmp_path: Path) -> None:
    """The rows are the files a run would take, in its order; no folder is made for them.

    Mutation caught: a scan that claims the slot, or makes the output folder.
    """
    names = ("zeta.txt", "Mid.txt", "beta.txt", "Alpha.txt", "sub/c.txt")
    left_out = (".hidden.txt", "~$lock.docx", ".git/x.txt")
    src = _make(tmp_path / "in", *names, *left_out)
    outside = _make(tmp_path / "outside", "d.txt")
    if sys.platform != "win32":  # a link needs a privilege there
        (src / "linked").symlink_to(outside, target_is_directory=True)
    bridge = ConsoleBridge(synchronous=True)
    busy = QSignalSpy(bridge.busyChanged)
    out = bridge.defaultBatchOutput(str(src))

    bridge.batchScan(src.as_uri(), out, {})
    flat = _column(bridge, "name")
    bridge.batchScan(str(src), out, {"recursive": True})
    deep = _column(bridge, "name")

    _LOG.info("listed=%d recursive=%d left out=%d", len(flat), len(deep), len(left_out) + 1)
    assert flat == ["Alpha.txt", "beta.txt", "Mid.txt", "zeta.txt"]
    assert deep == ["Alpha.txt", "beta.txt", "Mid.txt", "sub/c.txt", "zeta.txt"]
    assert _rows(bridge)[0] == {
        "name": "Alpha.txt",
        "status": "QUEUED",
        "reason": "",
        "refused": False,
        "detail": "",
        "seconds": 0.0,
        "step": "",
    }
    assert (busy.count(), bridge.property("batchState")) == (0, "idle")
    assert not (src / "summaries").exists()


def test_batch_scan_refusal_is_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A folder that cannot be run says why where its rows would be, and nowhere else.

    Mutation caught: a refusal that is a toast, or one that leaves the old rows.
    """
    src = _make(tmp_path / "in", "a.txt")
    gone, out = tmp_path / "gone", str(tmp_path / "out")
    bridge = ConsoleBridge(synchronous=True)
    toasts, issues = QSignalSpy(bridge.toast), QSignalSpy(bridge.issueChanged)

    def scan(folder: Path, out_dir: str, options: dict[str, object]) -> str:
        bridge.batchScan(str(src), out, {})
        assert (len(_rows(bridge)), bridge.property("batchRefusal")) == (1, "")
        bridge.batchScan(str(folder), out_dir, options)
        assert _rows(bridge) == []
        return cast("str", bridge.property("batchRefusal"))

    assert scan(src, str(src), {}).startswith("Choose a different output folder")
    assert scan(gone, out, {}) == f"The folder {gone} does not exist"
    assert "pdf" in scan(src, out, {"format": "pdf"})
    assert "haiku" in scan(src, out, {"summaryType": "haiku"})

    def unreadable(folder: Path, *_args: object, **_kwargs: object) -> list[PlannedOutput]:
        if folder == gone:
            raise PermissionError(13, "Permission denied")
        return plan_folder_run(
            folder, tmp_path / "out", summary_type="brief", fmt="txt", recursive=False
        )

    monkeypatch.setattr(bridge_mod, "plan_folder_run", unreadable)
    gone.mkdir()
    assert scan(gone, out, {}) == f"Can't read {gone}: Permission denied"
    assert (toasts.count(), issues.count()) == (0, 0)


def test_batch_scan_replace_marks_rows_queued(tmp_path: Path) -> None:
    """The file each row looks for is named by the type and format asked for."""
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    out = _make(tmp_path / "out", "a.txt.brief.md")
    bridge = ConsoleBridge(synchronous=True)
    seen: list[list[tuple[object, object]]] = []
    for overwrite in (False, True):
        options = {"summaryType": "brief", "format": "md", "overwrite": overwrite}
        bridge.batchScan(str(src), str(out), options)
        seen.append([(row["status"], row["reason"]) for row in _rows(bridge)])
    assert seen == [
        [("SKIPPED", "summary exists"), ("QUEUED", "")],
        [("QUEUED", "will replace the existing summary"), ("QUEUED", "")],
    ]


@pytest.mark.usefixtures("roomy_pool")
def test_an_older_scan_never_replaces_a_newer_ones_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow folder that is read to its end after the next was chosen is not shown.

    Mutation caught: the rows of whichever scan ends last.
    """
    slow, quick = _make(tmp_path / "slow", "old.txt"), _make(tmp_path / "quick", "new.txt")
    reading, let_go = threading.Event(), threading.Event()

    def plan(folder: Path, out: Path, **_options: object) -> list[PlannedOutput]:
        if folder == slow:
            reading.set()
            assert let_go.wait(WAIT_S)
        return plan_folder_run(folder, out, summary_type="brief", fmt="txt", recursive=False)

    monkeypatch.setattr(bridge_mod, "plan_folder_run", plan)
    bridge = ConsoleBridge()
    try:
        bridge.batchScan(str(slow), str(tmp_path / "out"), {})
        assert reading.wait(WAIT_S)
        bridge.batchScan(str(quick), str(tmp_path / "out"), {})
        wait_until(lambda: _column(bridge, "name") == ["new.txt"], "the new folder listed")
    finally:
        let_go.set()
    wait_until(lambda: not bridge._active_workers, "both scans ended")
    assert _column(bridge, "name") == ["new.txt"]


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_folder_read_again_keeps_what_is_unchanged(tmp_path: Path, *, overwrite: bool) -> None:
    """Only a file that changed, or whose summary did, gets another row; an edit is safe.

    Mutation caught: a second look that forgets which files are finished, so that
    Replace writes over them, or one that calls a document changed since finished.
    """
    names = ("changed.txt", "deleted.txt", "done.txt", "edited.txt", "empty.txt")
    src, out = _make(tmp_path / "in", *names), tmp_path / "out"
    _ = (src / "empty.txt").write_text("", encoding="utf-8")
    bridge, model = _ready()
    options: dict[str, object] = {"overwrite": overwrite}
    again = {**options, "again": True}
    bridge.batchProcess(str(src), str(out), options)
    assert _column(bridge, "status") == ["DONE", "DONE", "DONE", "DONE", "FAILED"]
    ended = _rows(bridge)
    changes = QSignalSpy(bridge.batchRowsChanged)
    bridge.batchScan(str(src), str(out), again)
    assert (_rows(bridge), changes.count()) == (ended, 0)

    _ = (src / "changed.txt").write_text("another text altogether", encoding="utf-8")
    (out / "deleted.txt.detailed.txt").unlink()
    mine = out / "edited.txt.detailed.txt"
    _ = mine.write_text("my own words", encoding="utf-8")
    bridge.batchScan(str(src), str(out), again)
    changed = "QUEUED" if overwrite else "SKIPPED"
    assert _column(bridge, "status") == [changed, "QUEUED", "DONE", "SKIPPED", "FAILED"]
    assert [_rows(bridge)[index] for index in (2, 4)] == [ended[2], ended[4]]

    _ = src.rename(tmp_path / "away")
    shown = _rows(bridge)
    bridge.batchScan(str(src), str(out), again)
    refusal = cast("str", bridge.property("batchRefusal"))
    assert (_rows(bridge), refusal) == (shown, f"The folder {src} does not exist")
    _ = (tmp_path / "away").rename(src)
    bridge.batchScan(str(src), str(out), again)
    assert (_rows(bridge), bridge.property("batchRefusal")) == (shown, "")

    calls = model.calls
    bridge.batchProcess(str(src), str(out), options)
    assert model.calls - calls == 1 + overwrite
    assert mine.read_text(encoding="utf-8") == "my own words"


def test_a_finished_file_that_was_away_is_still_finished(tmp_path: Path) -> None:
    """Catches Replace over a summary its user edited, because its document was gone for a look."""
    src, out = _make(tmp_path / "in", "a.txt", "b.txt"), tmp_path / "out"
    bridge, model = _ready()
    options: dict[str, object] = {"overwrite": True}
    again = {**options, "again": True}
    bridge.batchProcess(str(src), str(out), options)
    mine = out / "b.txt.detailed.txt"
    _ = mine.write_text("my own words", encoding="utf-8")

    away = (src / "b.txt").rename(tmp_path / "b.txt")
    bridge.batchScan(str(src), str(out), again)
    assert _column(bridge, "name") == ["a.txt"]
    _ = away.rename(src / "b.txt")
    bridge.batchScan(str(src), str(out), again)
    bridge.batchProcess(str(src), str(out), options)

    assert (_column(bridge, "status"), model.calls) == (["SKIPPED", "SKIPPED"], 2)
    assert mine.read_text(encoding="utf-8") == "my own words"


def test_default_batch_output_is_summaries_subfolder(tmp_path: Path) -> None:
    bridge = ConsoleBridge(synchronous=True)
    assert bridge.defaultBatchOutput("") == ""
    assert bridge.defaultBatchOutput(str(tmp_path)) == str(tmp_path / "summaries")
    assert bridge.defaultBatchOutput(tmp_path.as_uri()) == str(tmp_path / "summaries")


def test_export_formats_follow_the_export_module() -> None:
    formats = cast(
        "list[dict[str, str]]", ConsoleBridge(synchronous=True).property("exportFormats")
    )
    assert [entry["ext"] for entry in formats] == list(EXPORT_FORMATS)
    assert [entry["label"] for entry in formats] == ["Text", "Markdown", "Word document"]


def test_batch_contract_members() -> None:
    """The names and argument types the Batch screen binds to."""
    bridge = ConsoleBridge(synchronous=True)
    meta = bridge.metaObject()
    methods = {
        bytes(meta.method(index).methodSignature().data()).decode()
        for index in range(meta.methodCount())
    }
    properties = {str(meta.property(index).name()) for index in range(meta.propertyCount())}
    assert {"exportFormats", "batchState", "batchRefusal", "batchRows"} <= properties
    assert {"batchProcess(QString,QString)", "saveSummary(QString,bool)"} & methods == set()
    assert {
        "batchStateChanged()",
        "batchComplete(QVariantMap)",
        "batchProcess(QString,QString,QVariant)",
        "batchScan(QString,QString,QVariant)",
        "cancelBatch()",
        "defaultBatchOutput(QString)",
        "saveSummary(QString)",
    } <= methods


class _Stepping(_CountingSummarizer):
    """A model that reports three steps for each file, the first one twice."""

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        seed: int = 0,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        assert on_progress is not None
        for step in (0, 0, 1, 2):
            on_progress(SummaryProgress("reading", step, 3))
        return super().summarize_structured(
            text, summary_type, should_cancel=should_cancel, language=language, seed=seed
        )


class _Stoppable(_CountingSummarizer):
    """Runs ``hook`` in each call; one told to stop "stops", "finishes" all the same or "breaks"."""

    def __init__(self, hook: Callable[[str], None], ending: str = "stops") -> None:
        super().__init__(hook)
        self.ending: str = ending

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        seed: int = 0,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        assert should_cancel is not None
        result = super().summarize_structured(
            text, summary_type, should_cancel=should_cancel, language=language, seed=seed
        )
        if should_cancel() and self.ending == "stops":
            raise SummarizationCancelledError
        if should_cancel() and self.ending == "breaks":
            raise RuntimeError(self.ending)
        return result


def _ready(
    model: _CountingSummarizer | None = None, *, synchronous: bool = True
) -> tuple[ConsoleBridge, _CountingSummarizer]:
    """A bridge with ``model`` loaded, and that model."""
    bridge = ConsoleBridge(synchronous=synchronous)
    loaded = model or _CountingSummarizer()
    bridge._set_summarizer(loaded)
    return bridge, loaded


def _said(spy: QSignalSpy) -> list[object]:
    """The first argument of each emission."""
    return [cast("list[object]", spy.at(index))[0] for index in range(spy.count())]


def _run_on(surface: str, src: Path, out: Path, **options: bool) -> int:
    """Run ``src`` into ``out`` from Batch or the CLI; the number of files it summarized."""
    if surface == "batch":
        bridge, model = _ready()
        bridge.batchProcess(str(src), str(out), options)
        assert "FAILED" not in _column(bridge, "status")
        return model.calls
    flags = {"recursive": "-r", "overwrite": "--overwrite"}
    argv = [str(src), "-o", str(out), *(flags[name] for name, on in options.items() if on)]
    result, factory = _summarize(argv)
    assert result.code == 0, result.stderr
    return len(factory.requests)


@pytest.mark.windows
@pytest.mark.parametrize("surface", ["batch", "cli"])
def test_folder_run_never_replaces_unchecked_file_both_surfaces(
    surface: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that is there stays as it is; Replace writes the planned ones anew, no other.

    Mutation caught: a run that replaces what it did not say it would replace,
    or an option that is lost on its way.
    """
    _model_ready(tmp_path, monkeypatch)
    src = _make(tmp_path / "in", "a.txt", "sub/b.txt")
    out = _make(tmp_path / "out", "a.txt.detailed.txt", "a_summary.txt")
    there = [out / "a.txt.detailed.txt", out / "a_summary.txt"]
    before = [(path.read_bytes(), path.stat().st_mtime_ns) for path in there]

    first = _run_on(surface, src, out, recursive=True)
    kept = [(path.read_bytes(), path.stat().st_mtime_ns) for path in there]
    again = _run_on(surface, src, out, recursive=True)
    nested = out / "sub" / "b.txt.detailed.txt"
    written = nested.is_file()
    replaced = _run_on(surface, src, out, recursive=True, overwrite=True)

    _LOG.info("%s: summarized %d, %d, then %d with Replace", surface, first, again, replaced)
    assert (first, again, replaced, written) == (1, 0, 2, True)
    assert kept == before
    assert there[0].read_bytes() != before[0][0]
    assert (there[1].read_bytes(), there[1].stat().st_mtime_ns) == before[1]
    assert len([path for path in out.rglob("*") if path.is_file()]) == 3


@pytest.mark.windows
@pytest.mark.parametrize("surface", ["batch", "cli"])
def test_every_input_maps_to_its_own_output_both_surfaces(
    surface: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Like names give a file each, a subfolder's in its own; no summary is read as an input.

    Mutation caught: outputs named by the stem alone, or all put into one folder.
    """
    _model_ready(tmp_path, monkeypatch)
    src = _make(tmp_path / "in", "a.txt", "a.md", "sub/a.txt")
    out = src / "summaries"

    runs = [_run_on(surface, src, out, recursive=True, overwrite=on) for on in (False, True)]

    files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    assert runs == [3, 3]
    assert files == ["a.md.detailed.txt", "a.txt.detailed.txt", "sub/a.txt.detailed.txt"]


def test_batch_takes_type_and_format_from_its_options(tmp_path: Path) -> None:
    src, out = _make(tmp_path / "in", "a.txt"), tmp_path / "out"
    bridge, _ = _ready()
    bridge.batchProcess(str(src), str(out), {"summaryType": "brief", "format": "md"})
    assert [path.name for path in out.iterdir()] == ["a.txt.brief.md"]
    assert (out / "a.txt.brief.md").read_text(encoding="utf-8").startswith("# a")
    assert bridge.property("summaryType") == "detailed"


@pytest.mark.usefixtures("roomy_pool")
def test_batch_rows_change_on_gui_thread(tmp_path: Path) -> None:
    """The worker only says what changed; the rows and the progress change where QML reads them.

    A row's step is told once. Mutation caught: a worker that writes the rows itself.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    out = _make(tmp_path / "out", "b.txt.detailed.txt")
    bridge, _ = _ready(_Stepping(), synchronous=False)
    threads: set[int] = set()
    seen: list[tuple[object, object]] = []

    def changed() -> None:
        threads.add(threading.get_ident())
        seen.append((_rows(bridge)[0]["status"], _rows(bridge)[0]["step"]))

    # Direct: called on whichever thread emits.
    _ = bridge.batchRowsChanged.connect(changed, Qt.ConnectionType.DirectConnection)
    progress = QSignalSpy(bridge.batchProgress)
    bridge.batchProcess(str(src), str(out), {})
    wait_until(lambda: not bridge.property("busy"), "the batch ended")

    _LOG.info("row changes: %d on %d threads", len(seen), len(threads))
    assert threads == {threading.get_ident()}
    assert seen[:6] == [
        ("QUEUED", ""),
        ("PROCESSING", ""),
        ("PROCESSING", "1/3"),
        ("PROCESSING", "2/3"),
        ("PROCESSING", "3/3"),
        ("DONE", ""),
    ]
    assert _column(bridge, "status") == ["DONE", "SKIPPED", "DONE"]
    told = [cast("list[object]", progress.at(index)) for index in range(progress.count())]
    assert told == [[0, 2, "a.txt"], [1, 2, "c.txt"]]


def test_batch_failure_reason_reaches_row_and_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The row says in plain words why a file failed; the log names the error's class.

    Mutation caught: a FAILED row without its reason, a failure nobody logs, or
    a log line with the message, which can quote the document.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    message = "fake failure that quotes text of b.txt"

    def fail(text: str) -> None:
        time.sleep(0.06)  # a time that shows once it is rounded
        if text == "text of b.txt":
            raise RuntimeError(message)

    bridge, _ = _ready(_CountingSummarizer(fail))
    toasts, issues = QSignalSpy(bridge.toast), QSignalSpy(bridge.issueChanged)
    caplog.set_level(logging.DEBUG)
    bridge.batchProcess(str(src), str(tmp_path / "out"), {})

    done, failed, last = _rows(bridge)
    lines = [record.getMessage() for record in caplog.records]
    _LOG.info("log lines scanned: %d", len(lines))
    assert (failed["status"], failed["reason"]) == ("FAILED", failure_text("RuntimeError"))
    assert (failed["detail"], failed["step"]) == (message, "")
    assert [line for line in lines if "batch file" in line] == [
        "batch file 2/3 failed: RuntimeError"
    ]
    assert not [line for line in lines if "text of" in line]
    assert [(row["status"], row["reason"], row["detail"]) for row in (done, last)] == [
        ("DONE", "", "")
    ] * 2
    seconds = cast("float", done["seconds"])
    assert 0.1 <= seconds == round(seconds, 1)
    assert _said(toasts) == ["Batch finished: 2 written · 0 skipped · 1 failed"]
    assert issues.count() == 0


def test_a_pdf_with_a_password_says_so_in_its_row(tmp_path: Path) -> None:
    """Catches the row of a locked PDF that only says that something went wrong."""
    from pypdf import PdfWriter

    src = tmp_path / "in"
    src.mkdir()
    writer = PdfWriter()
    _ = writer.add_blank_page(100, 100)
    writer.encrypt("secret", algorithm="RC4-128")
    _ = writer.write(str(src / "locked.pdf"))
    bridge, _ = _ready()
    bridge.batchProcess(str(src), str(tmp_path / "out"), {})
    (row,) = _rows(bridge)
    assert (row["status"], row["reason"]) == (
        "FAILED",
        "The PDF is encrypted or needs a password",
    )
    assert "Save a copy without the protection" in str(row["detail"])


def test_a_file_without_text_says_why(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """The row has the words the single document's problem has; the log has one word for all.

    Mutation caught: "Something went wrong" beside a scanned page, or the
    parser's message in the log.
    """
    src = _make(tmp_path / "in", "broken.docx", "empty.txt", "gone.txt", "good.txt")
    _ = (src / "empty.txt").write_text("  ", encoding="utf-8")
    bridge, _ = _ready()

    def started(_done: int, _total: int, name: str) -> None:
        if name == "gone.txt":
            (src / name).unlink()

    _ = bridge.batchProgress.connect(started)
    caplog.set_level(logging.DEBUG)
    bridge.batchProcess(str(src), str(tmp_path / "out"), {})

    rows = _rows(bridge)
    lines = [record.getMessage() for record in caplog.records]
    assert _column(bridge, "status") == ["FAILED", "FAILED", "FAILED", "DONE"]
    assert _column(bridge, "reason") == [
        failure_text("PackageNotFoundError"),
        "No text was found in the file",
        "The file could not be found",
        "",
    ]
    assert [line for line in lines if "batch file" in line] == [
        f"batch file {place}/4 failed: extraction" for place in (1, 2, 3)
    ]
    for row in rows[:3]:
        assert row["detail"]
        assert str(row["detail"]) not in caplog.text


@pytest.mark.parametrize("ending", ["stops", "finishes", "breaks"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_batch_stop_ends_batch_and_resumes(tmp_path: Path, ending: str, *, overwrite: bool) -> None:
    """Stop leaves nothing half done; Process All goes on with what is not finished, once.

    Mutation caught: a batch that runs its other files in spite of Stop, writes
    the stopped one, or with Replace starts over at the first file.
    """
    names = ("a.txt", "b.txt", "c.txt", "d.txt")
    src, out = _make(tmp_path / "in", *names), tmp_path / "out"
    if overwrite:
        _ = _make(out, *(f"{name}.detailed.txt" for name in names))
    texts: list[str] = []
    stops = True

    def during(text: str) -> None:
        texts.append(text.removeprefix("text of "))
        if stops and texts[-1] == "b.txt":
            raise ValueError(_QUOTED)
        if stops and texts[-1] == "c.txt":
            bridge.cancelBatch()
            assert _state(bridge) == "stopping"

    bridge, _ = _ready(_Stoppable(during, ending))
    complete, toasts = QSignalSpy(bridge.batchComplete), QSignalSpy(bridge.toast)
    options = {"overwrite": overwrite}
    before = {path.name: path.read_bytes() for path in out.glob("*")}
    bridge.batchProcess(str(src), str(out), options)

    assert texts == ["a.txt", "b.txt", "c.txt"]
    assert _column(bridge, "status") == ["DONE", "FAILED", "STOPPED", "QUEUED"]
    assert (_rows(bridge)[2]["reason"], _rows(bridge)[2]["step"]) == ("", "")
    result = cast("dict[str, object]", _said(complete)[0])
    counts = [result[name] for name in ("written", "failed", "stopped", "notRun", "total")]
    assert (complete.count(), counts) == (1, [1, 1, 1, 1, 4])
    assert _said(toasts) == [
        "Batch stopped: 1 written · 1 failed · 1 stopped · 1 not run — you stopped it"
    ]
    assert (_state(bridge), bridge.property("busy")) == ("idle", False)
    first = "a.txt.detailed.txt"
    after = {path.name: path.read_bytes() for path in out.glob("*")}
    assert after.pop(first) != before.pop(first, b"")
    assert after == before

    stops = False
    states = QSignalSpy(bridge.batchStateChanged)
    bridge.cancelBatch()  # nothing runs
    assert states.count() == 0
    kept = (out / first).stat().st_mtime_ns
    bridge.batchProcess(str(src), str(out), options)
    assert texts[3:] == ["b.txt", "c.txt", "d.txt"]
    assert _column(bridge, "status") == ["SKIPPED", "DONE", "DONE", "DONE"]
    bridge.batchProcess(str(src), str(out), options)
    assert (len(texts), _column(bridge, "status")) == (6, ["SKIPPED"] * 4)
    assert (out / first).stat().st_mtime_ns == kept
    bridge.batchScan(str(src), str(out), options)  # asked for anew
    assert _column(bridge, "status") == ["QUEUED" if overwrite else "SKIPPED"] * 4


@pytest.mark.parametrize("trouble", ["gone", "full", "locked", "one file", *DRIVE_ERRORS])
def test_a_lost_output_folder_ends_the_batch(
    trouble: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No summary is made that could not be written; the run goes on once one can be.

    Mutation caught: a night of summaries thrown away one by one, also where
    asking for the folder is itself an error, or a run that ends because of a
    single file.
    """
    src, out = _make(tmp_path / "in", *(f"{n}.txt" for n in range(4))), tmp_path / "out"
    real, broken = publish_planned, True

    def write(item: PlannedOutput, summary: StructuredSummary, *, fmt: str, replace: bool) -> bool:
        if broken and item.name == "1.txt":
            if trouble == "gone" or trouble in DRIVE_ERRORS:
                shutil.rmtree(out)
            if trouble in DRIVE_ERRORS:
                break_looks(out, trouble, monkeypatch)
                raise OSError(*DRIVE_ERRORS[trouble])
            if trouble == "locked":
                monkeypatch.setattr(tempfile, "mkstemp", _no_link)
            raise OSError(errno.ENOSPC if trouble == "full" else errno.EIO, "a write failed")
        return real(item, summary, fmt=fmt, replace=replace)

    monkeypatch.setattr(bridge_mod, "publish_planned", write)
    bridge, model = _ready()
    toasts = QSignalSpy(bridge.toast)
    bridge.batchProcess(str(src), str(out), {})
    said = str(_said(toasts)[0])
    if trouble == "one file":
        assert _column(bridge, "status") == ["DONE", "FAILED", "DONE", "DONE"]
        assert "stopped" not in said
        return
    assert _column(bridge, "status") == ["DONE", "FAILED", "QUEUED", "QUEUED"]
    why = str(_rows(bridge)[1]["reason"])
    _LOG.info("%s: %s", trouble, why)
    assert str(out) in why
    assert said == f"Batch stopped: 1 written · 1 failed · 2 not run — {why[0].lower()}{why[1:]}"
    assert (model.calls, os.path.lexists(out)) == (2, trouble in {"full", "locked"})

    broken = False
    monkeypatch.undo()
    bridge.batchProcess(str(src), str(out), {})
    assert "FAILED" not in _column(bridge, "status")
    assert len(list(out.iterdir())) == 4


def test_a_broken_input_under_a_stop_is_failed_and_the_last(tmp_path: Path) -> None:
    """Mutation caught: a file that gave no text called stopped, or the next one started."""
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    _ = (src / "a.txt").write_text(" ", encoding="utf-8")
    bridge, model = _ready()

    def stop(_done: int, _total: int, _name: str) -> None:
        bridge.cancelBatch()

    _ = bridge.batchProgress.connect(stop)
    toasts = QSignalSpy(bridge.toast)
    bridge.batchProcess(str(src), str(tmp_path / "out"), {})
    assert (_column(bridge, "status"), model.calls) == (["FAILED", "QUEUED"], 0)
    assert _said(toasts) == ["Batch stopped: 0 written · 1 failed · 1 not run — you stopped it"]


_MODEL_GONE = "the model was switched, repaired or released"


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("change", ["switch", "release", "file", "stop, switch", "switch, stop"])
def test_a_change_of_model_ends_a_running_batch(
    models_root: ModelsRoot, tmp_path: Path, change: str
) -> None:
    """The file in the call stops, the change goes ahead, and the first cause is the one told.

    ``file`` is what a repair does with the file in use. Mutation caught: a
    switch that waits for the last file, or a toast that blames the user for it.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    model = factory.models[0]
    model.let_go.clear()
    complete, toasts = QSignalSpy(bridge.batchComplete), QSignalSpy(bridge.toast)
    moved: list[bool] = []
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    bridge.batchProcess(str(src), str(tmp_path / "out"), {})
    wait_until(model.started.is_set, "in the call")
    try:
        for step in change.split(", "):
            match step:
                case "stop":
                    bridge.cancelBatch()
                case "switch":
                    bridge.selectModel(_B)
                case "release":
                    bridge.release_model()
                case _:
                    path = bridge._models.rows[0].path
                    assert bridge.run_model_file_op(path, lambda: moved.append(model.closed))
        assert _state(bridge) == "stopping"
    finally:
        model.let_go.set()
    wait_until(lambda: not (bridge._active_workers or bridge.property("busy")), "over")

    assert _column(bridge, "status") == ["STOPPED", "QUEUED", "QUEUED"]
    assert (model.texts, model.closed, model.closed_in_call) == (["text of a.txt"], True, False)
    cause = "you stopped it" if change.startswith("stop") else _MODEL_GONE
    said = [text for text in _said(toasts) if str(text).startswith("Batch")]
    assert said == [f"Batch stopped: 0 written · 1 stopped · 2 not run — {cause}"]
    assert (complete.count(), list((tmp_path / "out").iterdir())) == (1, [])
    assert factory.builds == ([_A, _B] if "switch" in change else [_A])
    assert moved == ([True] if change == "file" else [])


def _no_link(*_args: object, **_kwargs: object) -> NoReturn:
    raise PermissionError(errno.EPERM, "no links here")


def test_batch_refusals_are_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that cannot start says why beside the rows; nothing is kept, asked or written.

    Mutation caught: a refusal as a toast, or one that keeps the slot.
    """
    src = _make(tmp_path / "in", "a.txt")
    under_a_file = _make(tmp_path / "x", "file.txt") / "file.txt" / "out"
    bridge, model = _ready()
    toasts, complete = QSignalSpy(bridge.toast), QSignalSpy(bridge.batchComplete)
    refusals: list[str] = []

    def refuse(folder: Path, out: Path) -> None:
        bridge.batchProcess(str(folder), str(out), {})
        refusals.append(cast("str", bridge.property("batchRefusal")))
        assert (_state(bridge), bridge.property("busy")) == ("idle", False)

    refuse(tmp_path / "gone", tmp_path / "out")
    refuse(src, src)
    assert _rows(bridge) == []
    refuse(src, under_a_file)
    if sys.platform != "win32":  # there a rename does the link's work
        monkeypatch.setattr(os, "link", _no_link)
        refuse(src, tmp_path / "linkless")
        assert list((tmp_path / "linkless").iterdir()) == []

    _LOG.info("refusals: %s", refusals)
    assert all(refusals)
    assert len(set(refusals)) == len(refusals)
    # The folder may be there again in a moment, so the plan stays to be run.
    assert _column(bridge, "status") == ["QUEUED"]
    assert (complete.count(), toasts.count(), model.calls) == (0, 0, 0)


def test_a_batch_with_nothing_to_run_never_starts(tmp_path: Path) -> None:
    src = _make(tmp_path / "in", "a.txt")
    out = _make(tmp_path / "out", "a.txt.detailed.txt")
    bridge, model = _ready()
    spies = [QSignalSpy(signal) for signal in (bridge.batchComplete, bridge.toast)]
    bridge.batchProcess(str(src), str(out), {})
    assert _column(bridge, "status") == ["SKIPPED"]
    assert (_state(bridge), bridge.property("busy")) == ("idle", False)
    assert ([spy.count() for spy in spies], model.calls) == ([0, 0], 0)


def _plan_held(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event, list[int]]:
    """Hold every plan of a folder: it began, let it go on, and the threads they ran on."""
    planning, let_go = threading.Event(), threading.Event()
    threads: list[int] = []

    def plan(
        folder: Path, out: Path, *, summary_type: str, fmt: str, recursive: bool, **_: object
    ) -> list[PlannedOutput]:
        threads.append(threading.get_ident())
        planning.set()
        assert let_go.wait(WAIT_S)
        return plan_folder_run(folder, out, summary_type=summary_type, fmt=fmt, recursive=recursive)

    monkeypatch.setattr(bridge_mod, "plan_folder_run", plan)
    return planning, let_go, threads


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("then", ["runs", "refused", "quit", "stop"])
def test_a_big_folder_is_planned_beside_the_window(
    then: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listing takes seconds for many files, so a worker does it while the batch has the model.

    Mutation caught: a plan on the window's thread, one that lets a second batch
    start beside it, or a refusal that keeps the model for good.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    out = tmp_path / "out" if then != "refused" else src
    planning, let_go, threads = _plan_held(monkeypatch)
    bridge, model = _ready(synchronous=False)
    complete = QSignalSpy(bridge.batchComplete)
    try:
        bridge.batchProcess(str(src), str(out), {})
        assert planning.wait(WAIT_S)
        bridge.batchProcess(str(src), str(out), {})  # no second one starts
        assert (_state(bridge), bridge.property("busy")) == ("running", True)
        if then == "quit":
            bridge.begin_quit()
        if then == "stop":
            bridge.cancelBatch()
    finally:
        let_go.set()
    wait_until(lambda: not bridge._active_workers, "the batch ended")

    assert len(threads) == 1
    assert threads != [threading.get_ident()]
    assert (_state(bridge), bridge.property("busy")) == ("idle", False)
    ran = then == "runs"
    left = [] if then == "refused" else ["QUEUED", "QUEUED"]
    assert _column(bridge, "status") == (["DONE", "DONE"] if ran else left)
    assert (model.calls, bridge.property("batchRefusal") != "") == (2 * ran, then == "refused")
    # A run that never started has no end to tell of.
    assert (complete.count(), (tmp_path / "out").exists()) == (then != "refused", ran)


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("then", ["stop", "close", "close in a scan", "another folder"])
def test_a_slow_folder_is_read_no_further(
    then: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop, the close of the window and the next folder end a walk that could take minutes.

    Mutation caught: an app that is closed and waits, out of sight, for a network drive.
    """
    src, reading = _make(tmp_path / "in", "a.txt"), threading.Event()
    real, told, slow = find_documents, threading.Event(), False

    def walk(
        path: Path, *, recursive: bool, exclude: Path | None, should_cancel: Callable[[], bool]
    ) -> list[Path]:
        if slow and path == src:
            reading.set()
            until = time.monotonic() + WAIT_S
            while not should_cancel() and time.monotonic() < until:
                time.sleep(0.005)
            if should_cancel():
                told.set()
        return real(path, recursive=recursive, exclude=exclude, should_cancel=should_cancel)

    monkeypatch.setattr(io_helpers, "find_documents", walk)
    bridge, model = _ready(synchronous=False)
    bridge.batchScan(str(src), str(tmp_path / "out"), {})
    wait_until(lambda: _state(bridge) == "idle", "the folder listed")
    shown, slow = _rows(bridge), True
    complete = QSignalSpy(bridge.batchComplete)
    if then in {"stop", "close"}:
        bridge.batchProcess(str(src), str(tmp_path / "out"), {})
    else:
        bridge.batchScan(str(src), str(tmp_path / "out"), {})
    assert reading.wait(WAIT_S)
    if then == "stop":
        bridge.cancelBatch()
    elif then == "another folder":
        bridge.batchScan(str(_make(tmp_path / "next", "b.txt")), str(tmp_path / "out"), {})
    else:
        bridge.shutdown()
    wait_until(lambda: not bridge._active_workers, "the walk ended")

    assert (told.is_set(), model.calls, complete.count()) == (True, 0, 0)
    if then == "another folder":
        assert _column(bridge, "name") == ["b.txt"]
    else:
        assert _rows(bridge) == shown
    if then == "stop":
        assert (_state(bridge), bridge.property("busy")) == ("idle", False)


def test_a_plan_that_breaks_frees_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: an error in the listing that leaves the app busy until it is closed."""

    def broken(*_args: object, **_kwargs: object) -> NoReturn:
        raise ValueError(_QUOTED)

    monkeypatch.setattr(bridge_mod, "plan_folder_run", broken)
    bridge, _ = _ready()
    complete = QSignalSpy(bridge.batchComplete)
    bridge.batchProcess(str(_make(tmp_path / "in", "a.txt")), str(tmp_path / "out"), {})
    assert (_state(bridge), bridge.property("busy"), complete.count()) == ("idle", False, 0)
    assert cast("dict[str, object]", bridge.property("issue"))["kind"] == "uncaught"


@pytest.mark.parametrize("blocked", ["no model", "slot", "between two legs"])
def test_a_batch_that_may_not_start_changes_nothing(
    blocked: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Mutation caught: a second batch started while the first waits for its reload."""
    bridge, model = _ready()
    match blocked:
        case "no model":
            bridge._set_summarizer(None)
        case "slot":
            bridge._claim_slot("summary")
        case _:
            bridge._batch = bridge_mod._BatchRun(
                bridge_mod._batch_request("in", "out", {}, "brief"), [], [], "auto"
            )
    caplog.set_level(logging.INFO)
    bridge.batchProcess(str(_make(tmp_path / "in", "a.txt")), str(tmp_path / "out"), {})
    assert "Batch not started" in caplog.text
    assert (_rows(bridge), model.calls, (tmp_path / "out").exists()) == ([], 0, False)


def test_batch_complete_reports_counts_and_toasts_info(tmp_path: Path) -> None:
    """One map and one line say how it ended; what waits gets the model only after that."""
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    out = _make(tmp_path / "out", "b.txt.detailed.txt")
    bridge, _ = _ready()
    complete, toasts = QSignalSpy(bridge.batchComplete), QSignalSpy(bridge.toast)
    issues = QSignalSpy(bridge.issueChanged)
    at_the_end: list[tuple[object, object]] = []

    def ended(_result: dict[str, object]) -> None:
        at_the_end.append((_state(bridge), bridge.property("busy")))

    _ = bridge.batchComplete.connect(ended)
    states: list[object] = []
    _ = bridge.batchStateChanged.connect(lambda: states.append(_state(bridge)))

    bridge.batchProcess(str(src), str(out), {})

    assert _said(complete) == [
        {
            "written": 2,
            "skipped": 1,
            "failed": 0,
            "stopped": 0,
            "notRun": 0,
            "total": 3,
            "outFolder": str(out),
            "outUrl": QUrl.fromLocalFile(str(out)).toString(),
        }
    ]
    assert _said(toasts) == ["Batch finished: 2 written · 1 skipped · 0 failed"]
    assert (issues.count(), states, at_the_end) == (0, ["running", "idle"], [("idle", True)])
    assert bridge.property("busy") is False


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("ending", ["finished", "broken"])
def test_the_end_of_a_batch_asks_no_drive_on_the_windows_thread(
    ending: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a window that hangs at the end of a run while a share does not answer."""
    src, out = _make(tmp_path / "in", "a.txt"), tmp_path / "out"
    real, asked = os.path.lexists, set[int]()

    def lexists(path: str | os.PathLike[str]) -> bool:
        if str(path) == str(out):
            asked.add(threading.get_ident())
        return real(path)

    def broken(*_args: object, **_kwargs: object) -> NoReturn:
        raise ValueError(_QUOTED)

    monkeypatch.setattr(os.path, "lexists", lexists)
    if ending == "broken":
        monkeypatch.setattr(bridge_mod, "summarize_item", broken)
    bridge, _ = _ready(synchronous=False)
    complete = QSignalSpy(bridge.batchComplete)
    bridge.batchProcess(str(src), str(out), {})
    wait_until(lambda: complete.count() == 1, "the batch ended")

    result = cast("dict[str, object]", _said(complete)[0])
    assert result["outUrl"] == QUrl.fromLocalFile(str(out)).toString()
    assert threading.get_ident() not in asked


def test_batch_worker_error_names_not_run_in_toast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The file that ran gets the blame, and the ones left are counted.

    Mutation caught: an end whose toast hides the files it never ran, a row left
    PROCESSING for good.
    """

    def broken(*_args: object, **_kwargs: object) -> NoReturn:
        raise ValueError(_QUOTED)

    monkeypatch.setattr(bridge_mod, "summarize_item", broken)
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    bridge, _ = _ready()
    complete, toasts = QSignalSpy(bridge.batchComplete), QSignalSpy(bridge.toast)

    bridge.batchProcess(str(src), str(tmp_path / "out"), {})

    (result,) = cast("list[dict[str, object]]", _said(complete))
    assert _column(bridge, "status") == ["FAILED", "QUEUED", "QUEUED"]
    assert _rows(bridge)[0]["reason"] == failure_text("ValueError")
    assert _rows(bridge)[0]["detail"] == _QUOTED
    assert "batch file 1/3 failed: ValueError" in caplog.text
    assert _QUOTED not in caplog.text
    assert (result["failed"], result["notRun"]) == (1, 2)
    assert _said(toasts) == [
        "Batch stopped: 0 written · 1 failed · 2 not run — an error ended the run"
    ]
    assert cast("dict[str, object]", bridge.property("issue"))["kind"] == "uncaught"
    assert (bridge.property("busy"), bridge.property("batchState")) == (False, "idle")


_QUOTED = "an exception that quotes the document"


def test_batch_end_toast_names_what_did_not_run() -> None:
    """A run whose last file was stopped has none left, and is not finished all the same."""
    counts = {"written": 2, "skipped": 0, "failed": 0, "stopped": 0, "notRun": 0}
    assert (
        bridge_mod._batch_end_toast(counts, None)
        == "Batch finished: 2 written · 0 skipped · 0 failed"
    )
    lost = bridge_mod._batch_end_toast({**counts, "notRun": 4}, "reload")
    assert lost == "Batch stopped: 2 written · 4 not run — the model could not be loaded again"
    last = bridge_mod._batch_end_toast({**counts, "stopped": 1}, None)
    assert last == "Batch stopped: 2 written · 1 stopped · 0 not run"
    some = bridge_mod._batch_end_toast({**counts, "failed": 5, "stopped": 1, "notRun": 3}, "stop")
    assert some == "Batch stopped: 2 written · 5 failed · 1 stopped · 3 not run — you stopped it"


@pytest.mark.usefixtures("roomy_pool")
def test_a_scan_that_ends_after_the_batch_leaves_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: the finished rows shown as QUEUED again by a scan begun before them."""
    src, out = _make(tmp_path / "in", "a.txt"), str(tmp_path / "out")
    scanning, let_go = threading.Event(), threading.Event()

    def plan(folder: Path, out_dir: Path, **_options: object) -> list[PlannedOutput]:
        planned = plan_folder_run(
            folder, out_dir, summary_type="detailed", fmt="txt", recursive=False
        )
        if not scanning.is_set():  # the scan plans first, the batch after it
            scanning.set()
            assert let_go.wait(WAIT_S)
        return planned

    monkeypatch.setattr(bridge_mod, "plan_folder_run", plan)
    bridge, _ = _ready(synchronous=False)
    try:
        bridge.batchScan(str(src), out, {})
        assert scanning.wait(WAIT_S)
        bridge.batchProcess(str(src), out, {})
        wait_until(lambda: not bridge.property("busy"), "the batch ended")
    finally:
        let_go.set()
    wait_until(lambda: not bridge._active_workers, "the scan ended")
    assert _column(bridge, "status") == ["DONE"]


def test_the_batch_screen_runs_what_it_shows(qapp: QGuiApplication, tmp_path: Path) -> None:
    """The options reach the run from QML; a long path is cut in the middle, never the buttons.

    Mutation caught: a map from QML that reads as one without options.
    """
    src = _make(tmp_path / ("a-long-folder-name-" * 4), "a.txt", "sub/b.txt")
    out = tmp_path / "out"
    bridge, _ = _ready()
    engine, _ = create_engine(qapp, bridge=bridge)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        _ = window.setProperty("activeScreen", "batch")
        (screen,) = [i for i in _items(window) if "BatchScreen" in i.metaObject().className()]
        for function, folder in (("chooseFolder", src), ("chooseOutput", out)):
            _ = _evaluate(screen, f"{function}({json.dumps(str(folder))})")
        assert QMetaObject.invokeMethod(_button(screen, "Process All"), "click")
        shown = [screen.property(name) for name in ("doneCount", "totalCount")]
        files = [path.name for path in out.iterdir()]
        options = "{summaryType: 'detailed', format: 'txt', recursive: true, overwrite: true}"
        _ = _evaluate(screen, f"bridge.batchScan(folder, outDir, {options})")
        title = screen.findChild(QQuickItem, "batchFolder")
        assert title is not None
        _ = window.grabWindow()  # the layout sets the title's width, so what of it is cut
        spoken = cast("str", _evaluate(title, "Accessible.name"))
        cut = cast("bool", title.property("truncated"))
    finally:
        shiboken6.delete(engine)
    assert (shown, files) == ([1, 1], ["a.txt.detailed.txt"])
    assert [(row["name"], row["reason"]) for row in _rows(bridge)] == [
        ("a.txt", "will replace the existing summary"),
        ("sub/b.txt", ""),
    ]
    assert (spoken, cut) == (str(src), True)
