# SPDX-License-Identifier: MIT
"""Tests for the bridge's Batch: the plan a folder shows, and the run that follows it."""

from __future__ import annotations

import logging
import sys
import threading
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer.io_helpers import EXPORT_FORMATS, plan_folder_run
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge
from tests.models_support import WAIT_S, wait_until

if TYPE_CHECKING:
    from pathlib import Path

    from docsummarizer.io_helpers import PlannedOutput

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
        "detail": "",
        "seconds": 0.0,
        "step": "",
        "tokens": 0,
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
    assert {
        "batchStateChanged()",
        "batchScan(QString,QString,QVariant)",
        "defaultBatchOutput(QString)",
    } <= methods
