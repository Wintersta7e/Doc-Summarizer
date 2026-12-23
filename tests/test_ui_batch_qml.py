# SPDX-License-Identifier: MIT
"""The Batch screen in the production window at its smallest size: what it says and what it asks."""

from __future__ import annotations

import contextlib
import json
import logging
import threading
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
import shiboken6
from PySide6.QtCore import QObject, QPointF, QRect, Qt, QUrl, Slot
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QImage, QWindow
from PySide6.QtQml import QQmlComponent, QQmlEngine
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QSignalSpy, QTest
from typing_extensions import override

from docsummarizer.acquisition import idle_download_info
from docsummarizer.io_helpers import plan_folder_run
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge, _batch_request
from docsummarizer.ui.issues import failure_text
from tests.models_support import WAIT_S, hold_document, wait_until
from tests.test_ui_batch import _column, _make, _ready, _rows, _state, _Stoppable
from tests.test_ui_bridge import _CountingSummarizer
from tests.test_ui_qml_flow import _APP_QML, _batch_screen, _evaluate, _items_under, _property

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from docsummarizer.io_helpers import PlannedOutput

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


def _return_to(window: QQuickWindow) -> None:
    """Go to another window and come back, as after a look at the folder."""
    other = QWindow()
    other.show()
    other.requestActivate()
    wait_until(lambda: not window.isActive(), "the other window in front")
    window.requestActivate()
    wait_until(window.isActive, "back at the app's window")
    _ = other.close()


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


def test_long_paths_can_be_told_apart() -> None:
    """Two files deep in one folder: each row draws its file's name, and holds all of it on hover.

    Mutation caught: a path cut at its end, where the name is.
    """
    deep = "/".join(["Correspondence and reports of the second quarter"] * 4)
    names = [f"{deep}/minutes.txt", f"{deep}/budget.txt", "short.txt"]
    bridge, _ = _ready()
    with batch_window(bridge) as (window, screen):
        drawn: list[QImage] = []
        hover: list[str] = []
        for name in names:  # one at a time, so that each is drawn in the same place
            _show_rows(bridge, ({**_row("QUEUED"), "name": name},))
            (item,) = _row_items(window, screen)
            title = _part(item, "batchRowName")
            hover.append(_hover_text(item))
            at = title.mapToScene(QPointF(0, 0)).toPoint()
            size = title.size().toSize()
            drawn.append(window.grabWindow().copy(QRect(at, size)))
    assert drawn[0] != drawn[1]
    assert hover == [*names[:2], ""]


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


def test_files_that_come_and_go_leave_the_list_and_the_keyboard_where_they_are(
    tmp_path: Path,
) -> None:
    """A look at the folder shows a new file; the file at the top of the view stays there.

    Mutation caught: a list built anew, which starts at its top, or one that keeps
    its offset and so shows other files.
    """
    src = _make(tmp_path / "in", *(f"b{n:02}.txt" for n in range(40)))
    bridge, _ = _ready()
    with batch_window(bridge) as (window, screen):
        _choose(screen, "chooseFolder", src)
        _ = window.grabWindow()
        (view,) = [item for item in _items_under(screen) if item.inherits("QQuickListView")]
        view.forceActiveFocus()
        _ = _evaluate(view, "scrollBy(900)")

        def top() -> tuple[object, float]:
            """The first row whose top is in view, and how far down it is."""
            y = cast("float", view.property("contentY"))
            row = next(item for item in _row_items(window, screen) if item.y() >= y)
            return _evaluate(row, "entry.name"), row.y() - y

        before = top()
        _ = _make(src, "a.txt", "c.txt")
        _return_to(window)
        assert len(_rows(bridge)) == 42
        assert (top(), view.hasActiveFocus()) == (before, True)


@pytest.mark.parametrize("comes_back", ["window", "screen"])
def test_a_return_to_batch_finds_a_new_file(tmp_path: Path, comes_back: str) -> None:
    """After a run a new file waits, and what became of the others stays to be read.

    Mutation caught: rows that never change after a run, whose line then advises
    to replace summaries while a file has none.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    bridge, model = _ready()
    with batch_window(bridge) as (window, screen):

        def come_back() -> None:
            if comes_back == "window":
                _return_to(window)
            else:
                _ = window.setProperty("activeScreen", "summary")
                _ = window.setProperty("activeScreen", "batch")

        _choose(screen, "chooseFolder", src)
        _click(window, _part(screen, "batchProcessButton"))
        ended = _rows(bridge)
        changes = QSignalSpy(bridge.batchRowsChanged)
        come_back()
        assert (_rows(bridge), changes.count()) == (ended, 0)  # nothing new, so nothing is sent
        assert _property(screen, "doneCount") == "2"
        _ = _make(src, "new.txt")
        come_back()
        assert (_process(screen), _reason(screen)) == (("Process All", True), "")
        assert _rows(bridge)[:2] == ended
        assert _column(bridge, "status") == ["DONE", "DONE", "QUEUED"]
        _click(window, _part(screen, "batchProcessButton"))
    assert (model.calls, _column(bridge, "status")) == (3, ["SKIPPED", "SKIPPED", "DONE"])


@pytest.mark.usefixtures("roomy_pool")
def test_a_problem_shown_during_a_scan_does_not_end_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until the folder is read, the rows are another one's and nothing can be run on them.

    A look at the folder on show takes nothing away meanwhile, but advises nothing.
    Mutation caught: a scan that the screen takes for ended at any change of the banner.
    """
    one, two = _make(tmp_path / "one", "a.txt"), _make(tmp_path / "two", "x.txt", "y.txt")
    let_go = threading.Event()
    hold = [two]

    def plan(folder: Path, out: Path, **_options: object) -> list[PlannedOutput]:
        if folder in hold:
            assert let_go.wait(WAIT_S)
        return plan_folder_run(folder, out, summary_type="brief", fmt="txt", recursive=False)

    monkeypatch.setattr(bridge_mod, "plan_folder_run", plan)
    bridge, _ = _ready(synchronous=False)
    reading = "Reading the folder…"
    try:
        with batch_window(bridge) as (window, screen):
            _choose(screen, "chooseFolder", one)
            wait_until(lambda: _process(screen)[1], "the first folder read")
            _choose(screen, "chooseFolder", two)
            bridge._post_issue("save-failed", {"reason": "no-summary"})
            assert (_process(screen)[1], _reason(screen)) == (False, reading)
            let_go.set()
            wait_until(lambda: _process(screen)[1], "the second folder read")
            assert _column(bridge, "name") == ["x.txt", "y.txt"]
            let_go.clear()
            toggle = _part(screen, "batchRecursiveToggle")
            toggle.forceActiveFocus()
            enabled = QSignalSpy(toggle.enabledChanged)
            _return_to(window)
            assert (toggle.hasActiveFocus(), enabled.count()) == (True, 0)
            assert (_state(bridge), _process(screen)[1]) == ("scanning", True)
            _show_rows(bridge, (_EVERY_STATUS[1],))
            assert (_process(screen)[1], _reason(screen)) == (False, reading)
            let_go.set()
            wait_until(lambda: _state(bridge) == "idle", "read again")
    finally:
        let_go.set()


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_file_that_can_have_no_summary_is_left_out_and_says_why(
    tmp_path: Path, *, overwrite: bool
) -> None:
    """The model is not asked for it, and the line does not say that all have a summary.

    Mutation caught: a folder in the summary's place that fails the file after its
    call, or that passes for the summary.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    (src / "summaries" / "a.txt.detailed.txt").mkdir(parents=True)
    bridge, model = _ready()
    with batch_window(bridge) as (window, screen):
        assert screen.setProperty("overwrite", overwrite)
        _choose(screen, "chooseFolder", src)
        assert _column(bridge, "status") == ["SKIPPED", "QUEUED"]
        assert (_process(screen), _reason(screen)) == (("Process All", True), "")
        assert "a folder has the name" in _row_line(_row_items(window, screen)[0])
        _click(window, _part(screen, "batchProcessButton"))
        assert (model.calls, _column(bridge, "status")) == (1, ["SKIPPED", "DONE"])
        line = "Nothing is left to run, but not every file has a summary: a row says why."
        assert (_process(screen)[1], _reason(screen)) == (False, line)


def test_a_scan_that_breaks_leaves_no_other_folders_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation caught: the rows of the folder before, ready to be run as the new one's."""
    bridge, _ = _ready()
    with batch_window(bridge) as (_window, screen):
        _choose(screen, "chooseFolder", _make(tmp_path / "one", "a.txt"))

        def broken(*_args: object, **_kwargs: object) -> NoReturn:
            raise ValueError

        monkeypatch.setattr(bridge_mod, "plan_folder_run", broken)
        _choose(screen, "chooseFolder", _make(tmp_path / "two", "b.txt"))
        assert (_process(screen)[1], _rows(bridge)) == (False, [])
        assert _reason(screen) == "The folder could not be read. Choose it again."


def _part(screen: QQuickItem, name: str) -> QQuickItem:
    (item,) = [item for item in _items_under(screen) if item.objectName() == name]
    return item


def _click(window: QQuickWindow, item: QQuickItem) -> None:
    """Click the middle of ``item`` with the mouse."""
    _ = window.grabWindow()
    middle = item.mapToScene(item.boundingRect().center()).toPoint()
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, middle)


def _choose(screen: QQuickItem, function: str, path: Path) -> None:
    """Choose a folder as the dialog's OK does."""
    _ = _evaluate(screen, f"{function}({json.dumps(str(path))})")


def _process(screen: QQuickItem) -> tuple[str, bool]:
    """The label of the Process All button, and whether it can be pressed."""
    button = _part(screen, "batchProcessButton")
    return _property(button, "text"), button.isEnabled()


def _reason(screen: QQuickItem) -> str:
    line = _part(screen, "batchReasonLine")
    return _property(line, "text") if line.isVisible() else ""


class _Recording(ConsoleBridge):
    """A bridge that also writes down what each run was asked for."""

    def __init__(self, *, synchronous: bool = True) -> None:
        super().__init__(synchronous=synchronous)
        self.asked: list[tuple[str, str, bool, bool]] = []
        self.stops: list[str] = []

    @Slot(str, str, "QVariant")
    @override
    def batchProcess(self, folder_path: str, out_dir: str, options: object) -> None:
        run = _batch_request(folder_path, out_dir, options, "none given")
        self.asked.append((run.summary_type, run.fmt, run.recursive, run.overwrite))
        super().batchProcess(folder_path, out_dir, options)

    @Slot()
    @override
    def cancelBatch(self) -> None:
        self.stops.append("batch")
        super().cancelBatch()

    @Slot()
    @override
    def cancelSummarize(self) -> None:
        self.stops.append("summary")
        super().cancelSummarize()


def test_choosing_a_folder_scans_and_prefills_output(tmp_path: Path) -> None:
    """The files and the output folder show at once; a folder that cannot be run says why.

    Mutation caught: a refusal nobody shows, which looks like a dead button.
    """
    src = _make(tmp_path / "in", "zeta.txt", "Mid.txt", "beta.txt", "Alpha.txt")
    bridge, _ = _ready()
    busy, toasts = QSignalSpy(bridge.busyChanged), QSignalSpy(bridge.toast)
    with batch_window(bridge) as (_window, screen):
        _choose(screen, "chooseFolder", src)
        assert _column(bridge, "name") == ["Alpha.txt", "beta.txt", "Mid.txt", "zeta.txt"]
        assert _property(screen, "outDir") == str(src / "summaries")
        assert _property(_part(screen, "batchCounts"), "text") == "4 to run · 0 skipped"
        assert (_process(screen), _reason(screen)) == (("Process All", True), "")
        _choose(screen, "chooseOutput", src)
        assert _process(screen) == ("Process All", False)
        assert _reason(screen) == bridge.property("batchRefusal") != ""
    assert (busy.count(), toasts.count()) == (0, 0)


def test_process_all_says_why_it_is_off(tmp_path: Path) -> None:
    """Off means a reason beside it, and the reason is the true one.

    Mutation caught: "turn on Replace" when Replace is on and every file is done.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    bridge = ConsoleBridge(synchronous=True)
    seen: dict[str, tuple[bool, str]] = {}
    with batch_window(bridge) as (window, screen):

        def look(state: str) -> None:
            seen[state] = (_process(screen)[1], _reason(screen))

        look("no folder")
        _choose(screen, "chooseFolder", src)
        look("loading")
        info = idle_download_info(state="missing", model_id="", name="", bytes_total=1.0)
        bridge._set_download_info(info)
        look("no model")
        bridge._set_summarizer(_CountingSummarizer())
        look("ready")
        bridge._claim_slot("file")
        look("another step")
        bridge._release_slot()
        _click(window, _part(screen, "batchProcessButton"))
        assert _column(bridge, "status") == ["DONE", "DONE"]
        look("done")
        _click(window, _part(screen, "batchOverwriteToggle"))
        look("Replace")
        _click(window, _part(screen, "batchProcessButton"))
        look("replaced")
    _LOG.info("states: %s", seen)
    assert seen == {
        "no folder": (False, "Choose a folder of documents first."),
        "loading": (False, "Waiting for the model to load."),
        "no model": (False, "There is no model yet. Get one in Config."),
        "ready": (True, ""),
        "another step": (False, "Waiting for the current step to finish."),
        "done": (
            False,
            "Every summary already exists. Turn on Replace existing to write them again.",
        ),
        "Replace": (True, "2 existing summaries will be replaced."),
        "replaced": (False, "Every file is done. Choose the folder again to start over."),
    }


@pytest.mark.usefixtures("roomy_pool")
def test_a_running_summary_can_be_stopped_from_batch(tmp_path: Path) -> None:
    """The batch waits for no summary the user can end from here.

    Mutation caught: a button that is off with no way on, or a Stop that stays.
    """
    src = _make(tmp_path / "in", "a.txt")
    running, let_go = threading.Event(), threading.Event()

    def hold(_text: str) -> None:
        running.set()
        assert let_go.wait(WAIT_S)

    bridge = _Recording(synchronous=False)
    bridge._set_summarizer(_Stoppable(hold))
    try:
        with batch_window(bridge) as (window, screen):
            stop = _part(screen, "batchStopSummary")
            hidden = not stop.isVisible()
            _choose(screen, "chooseFolder", src)
            wait_until(lambda: _process(screen)[1], "the folder read")
            hold_document(bridge)
            bridge.summarize()
            assert running.wait(WAIT_S)
            assert (hidden, stop.isVisible(), _process(screen)[1]) == (True, True, False)
            assert _reason(screen).startswith("A summary is running.")
            _click(window, stop)
            assert (_property(stop, "text"), stop.isEnabled()) == ("Stopping…", False)
            let_go.set()
            wait_until(lambda: _process(screen)[1], "the model free")
            assert (stop.isVisible(), _reason(screen)) == (False, "")
    finally:
        let_go.set()
    assert (bridge.stops, bridge.property("summaryState")) == (["summary"], "stopped")


def test_the_options_are_the_batchs_own(tmp_path: Path) -> None:
    """Each control changes what is listed and what a run is asked for; the document keeps its type.

    Mutation caught: a type that is set on the open document's summary, an
    option that reaches the run but not the list above it.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt", "sub/c.txt")
    _ = _make(src / "summaries", "a.txt.brief.md")
    bridge = _Recording()
    bridge._set_summarizer(_CountingSummarizer())
    formats = cast("list[dict[str, str]]", bridge.property("exportFormats"))
    with batch_window(bridge) as (window, screen):
        chosen = [_part(screen, f"batchFormatControl_{entry['ext']}") for entry in formats]
        _choose(screen, "chooseFolder", src)
        listed = [_column(bridge, "status")]
        for name in (
            "batchTypeControl_brief",
            "batchFormatControl_md",
            "batchRecursiveToggle",
            "batchOverwriteToggle",
        ):
            _click(window, _part(screen, name))
            listed.append(_column(bridge, "status"))
        assert bridge.asked == []
        _click(window, _part(screen, "batchProcessButton"))
    _LOG.info("formats: %d, listed: %s", len(chosen), listed)
    assert listed == [
        ["QUEUED", "QUEUED"],
        ["QUEUED", "QUEUED"],
        ["SKIPPED", "QUEUED"],
        ["SKIPPED", "QUEUED", "QUEUED"],
        ["QUEUED", "QUEUED", "QUEUED"],
    ]
    assert bridge.asked == [("brief", "md", True, True)]
    assert bridge.property("summaryType") == "detailed"


@pytest.mark.usefixtures("roomy_pool")
def test_a_batch_is_stopped_by_one_click_and_goes_on(tmp_path: Path) -> None:
    """Stop shows at once; what is left can run, and nothing claims that all of it is done.

    Mutation caught: a bar that is full after a Stop, options that change under
    a run, a Process All that stays off with files left.
    """
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    _ = _make(src / "summaries", "b.txt.detailed.txt")
    second, let_go = threading.Event(), threading.Event()

    def hold(text: str) -> None:
        if text == "text of b.txt":
            second.set()
            assert let_go.wait(WAIT_S)

    bridge = _Recording(synchronous=False)
    bridge._set_summarizer(_Stoppable(hold))
    options = (
        "batchFolderButton",
        "batchOutputButton",
        "batchTypeControl_brief",
        "batchFormatControl_md",
        "batchRecursiveToggle",
        "batchOverwriteToggle",
    )

    def usable() -> set[bool]:
        return {_part(screen, name).isEnabled() for name in options}

    try:
        with batch_window(bridge) as (window, screen):
            _click(window, _part(screen, "batchOverwriteToggle"))
            _choose(screen, "chooseFolder", src)
            wait_until(lambda: _process(screen)[1], "the folder read")
            assert (_reason(screen), usable()) == ("1 existing summary will be replaced.", {True})
            _click(window, _part(screen, "batchProcessButton"))
            wait_until(second.is_set, "the second file read")
            wait_until(lambda: "PROCESSING" in _column(bridge, "status")[1:2], "the second file")
            assert (_process(screen), usable()) == (("Stop", True), {False})
            _click(window, _part(screen, "batchProcessButton"))
            assert _process(screen) == ("Stopping…", False)
            let_go.set()
            wait_until(lambda: _state(bridge) == "idle", "the batch ended")
            assert _column(bridge, "status") == ["DONE", "STOPPED", "QUEUED"]
            assert screen.property("progress") == pytest.approx(1 / 3)
            assert (_process(screen), usable()) == (("Process All", True), {True})
            assert _reason(screen).startswith("Existing summaries will be replaced, except")
            counts = _property(_part(screen, "batchCounts"), "text")
            assert counts == "2 to run (1 stopped) · 0 skipped · 1 done"
            _click(window, _part(screen, "batchProcessButton"))
            wait_until(lambda: _state(bridge) == "idle" and not bridge._active_workers, "all done")
            assert _column(bridge, "status") == ["SKIPPED", "DONE", "DONE"]
            assert screen.property("progress") == 1.0
    finally:
        let_go.set()
    assert bridge.stops == ["batch"]


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("stop", ["click", "key"])
def test_a_double_click_starts_a_batch_and_does_not_stop_it(tmp_path: Path, stop: str) -> None:
    """A click on Stop after it, or Space, stops at once all the same.

    Mutation caught: a double click whose second half stops what its first half
    started; a Stop that is ignored because the last click was a start.
    """
    entered, let_go = threading.Event(), threading.Event()

    def hold(_text: str) -> None:
        entered.set()
        assert let_go.wait(WAIT_S)

    bridge = _Recording(synchronous=False)
    bridge._set_summarizer(_Stoppable(hold))
    try:
        with batch_window(bridge) as (window, screen):
            _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt", "b.txt"))
            wait_until(lambda: _process(screen)[1], "the folder read")
            button = _part(screen, "batchProcessButton")
            middle = button.mapToScene(button.boundingRect().center()).toPoint()
            left, plain = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
            QTest.mouseDClick(window, left, plain, middle)
            assert (len(bridge.asked), bridge.stops) == (1, [])
            assert (_process(screen), _state(bridge)) == (("Stop", True), "running")
            wait_until(entered.is_set, "in the call")  # a Stop before it ends the run at once
            if stop == "click":
                _click(window, button)
            else:
                button.forceActiveFocus(Qt.FocusReason.TabFocusReason)
                QTest.keyClick(window, Qt.Key.Key_Space)
            assert (_process(screen), bridge.stops) == (("Stopping…", False), ["batch"])
            let_go.set()
            wait_until(lambda: _state(bridge) == "idle" and not bridge._active_workers, "ended")
    finally:
        let_go.set()


def test_a_double_click_that_began_on_a_button_still_off_starts_the_batch(tmp_path: Path) -> None:
    """Its first half did nothing, so its second half is the only click there was."""
    bridge = _Recording()
    bridge._set_summarizer(_CountingSummarizer())
    with batch_window(bridge) as (_window, screen):
        _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt"))
        _ = _evaluate(_part(screen, "batchProcessButton"), "doubleClicked()")
    assert _column(bridge, "status") == ["DONE"]


class _Desktop(QObject):
    """Takes the folders the app opens, so that none opens on this machine."""

    def __init__(self) -> None:
        super().__init__()
        self.opened: list[str] = []

    @Slot(QUrl)
    def take(self, url: QUrl) -> None:
        self.opened.append(url.toLocalFile())


def test_the_output_folder_opens_after_a_run(tmp_path: Path) -> None:
    """Where the summaries went is one click away until another folder is chosen."""
    src, other = _make(tmp_path / "in", "a.txt"), _make(tmp_path / "other", "b.txt")
    bridge, _ = _ready()
    desktop = _Desktop()
    # The stubs promise bytes; the binding takes the slot's name as text alone.
    QDesktopServices.setUrlHandler("file", desktop, cast("bytes", cast("object", "take")))
    try:
        with batch_window(bridge) as (window, screen):
            button = _part(screen, "batchOpenOutputButton")
            _choose(screen, "chooseFolder", src)
            shown = [button.isVisible()]
            _click(window, _part(screen, "batchProcessButton"))
            shown.append(button.isVisible())
            _click(window, button)
            _choose(screen, "chooseFolder", other)
            shown.append(button.isVisible())
    finally:
        QDesktopServices.unsetUrlHandler("file")
    assert shown == [False, True, False]
    assert [path.rstrip("/") for path in desktop.opened] == [(src / "summaries").as_posix()]


def test_the_toggles_work_from_the_keyboard(tmp_path: Path) -> None:
    """Space and Return both turn an option on or off, once each."""
    bridge, _ = _ready()
    with batch_window(bridge) as (window, screen):
        _choose(screen, "chooseFolder", _make(tmp_path / "in", "a.txt", "sub/b.txt"))
        toggle = _part(screen, "batchRecursiveToggle")
        toggle.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        listed: list[int] = []
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            QTest.keyClick(window, key)
            listed.append(len(_rows(bridge)))
    assert listed == [2, 1, 2]


def test_the_same_folder_again_keeps_the_output_folder_picked(tmp_path: Path) -> None:
    """The screen itself says to choose the folder again; another folder starts afresh.

    Mutation caught: the summaries of the next run put among the documents.
    """
    src, other = _make(tmp_path / "in", "a.txt"), _make(tmp_path / "other", "b.txt")
    bridge, _ = _ready()
    with batch_window(bridge) as (_window, screen):
        _choose(screen, "chooseFolder", src)
        _choose(screen, "chooseOutput", tmp_path / "mine")
        outs: list[str] = []
        for folder in (src, other):
            _choose(screen, "chooseFolder", folder)
            outs.append(_property(screen, "outDir"))
    assert outs == [str(tmp_path / "mine"), str(other / "summaries")]


@pytest.mark.parametrize("end", ["stopped before it was made", "lost in the run"])
def test_a_folder_that_is_not_there_is_not_offered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    """Mutation caught: Open Output Folder shown with nothing for it to open."""
    src, out = _make(tmp_path / "in", "a.txt", "b.txt"), tmp_path / "out"
    lost = end == "lost in the run"

    def lose(_text: str) -> None:
        if lost:
            out.rmdir()

    bridge, _ = _ready(_CountingSummarizer(lose))
    plan = bridge_mod._plan_batch

    def stop_in_plan(
        request: bridge_mod._BatchRequest, cancelled: Callable[[], bool]
    ) -> list[PlannedOutput] | str | None:
        planned = plan(request, cancelled)
        bridge.cancelBatch()
        return planned

    ends = QSignalSpy(bridge.batchComplete)
    with batch_window(bridge) as (window, screen):
        _choose(screen, "chooseFolder", src)
        _choose(screen, "chooseOutput", out)
        if not lost:
            monkeypatch.setattr(bridge_mod, "_plan_batch", stop_in_plan)
        _click(window, _part(screen, "batchProcessButton"))
        shown = _part(screen, "batchOpenOutputButton").isVisible()
    assert (ends.count(), out.exists(), shown) == (1, False, False)


def test_an_output_folder_nothing_can_open_is_named(tmp_path: Path) -> None:
    """A desktop without a file manager: the press says where the summaries are.

    Mutation caught: a button that does nothing one can see.
    """
    src = _make(tmp_path / "in", "a.txt")
    bridge, _ = _ready()
    with batch_window(bridge) as (window, screen):
        _choose(screen, "chooseFolder", src)
        _click(window, _part(screen, "batchProcessButton"))
        toasts = QSignalSpy(bridge.toast)
        # An address without a scheme is one that no system opens.
        _ = _evaluate(screen, "lastResult = Object.assign({}, lastResult, {outUrl: '//'})")
        _click(window, _part(screen, "batchOpenOutputButton"))
        said = [toasts.at(index)[0] for index in range(toasts.count())]
    assert said == [f"The output folder could not be opened: {src / 'summaries'}"]
