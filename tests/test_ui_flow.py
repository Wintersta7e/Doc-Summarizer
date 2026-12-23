# SPDX-License-Identifier: MIT
"""Problems reach the user through one issue, and a failure never frees another's slot.

Each failure is driven through the bridge the way the app meets it, and read
back from the ``issue`` property the banner shows.
"""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import document_parser
from docsummarizer.acquisition import load_gate
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import settings_path
from docsummarizer.ui import app as app_mod
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import ISSUE_ACTION_LABELS, ISSUE_ACTIONS, failure_text
from tests.acquisition_support import make_bridge
from tests.models_support import FakeFactory, GatedFactory, wait_until
from tests.test_models_bridge import (
    _A,
    _B,
    _C,
    _hold_summary,
    _settle,
    _started,
    _state,
    _three,
)
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from PySide6.QtCore import QUrl

    from tests.acquisition_support import ModelsRoot

_LOG = logging.getLogger(__name__)
# Stands for document text an exception's message quotes.
_QUOTED = "SENTINEL sentence"


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _issue(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("issue"))


def _kind(bridge: ConsoleBridge) -> object:
    return _issue(bridge).get("kind")


def _broken(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError(_QUOTED)


def _logged(caplog: pytest.LogCaptureFixture) -> str:
    """Every record as the log file writes it, tracebacks included."""
    return "\n".join(logging.Formatter().format(record) for record in caplog.records)


def _silent_excepthook(*_args: object) -> None:
    """Stand in for the default hook, which would print the traceback."""


def _drive_uncaught(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge) -> None:
    monkeypatch.setattr(sys, "__excepthook__", _silent_excepthook)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # put back after the test
    app_mod._install_excepthook(bridge)
    error = ValueError("boom")
    sys.excepthook(type(error), error, error.__traceback__)


def _drive_settings_save_failed(_monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge) -> None:
    settings_path().mkdir()
    bridge.setAppearance("Light")


_DRIVERS: dict[str, Callable[[pytest.MonkeyPatch, ConsoleBridge], None]] = {
    "uncaught": _drive_uncaught,
    "settings-save-failed": _drive_settings_save_failed,
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("kind", _DRIVERS)
def test_every_failure_raises_an_issue(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure becomes one issue with words and something to do, and no toast.

    Mutation caught: a failure routed to a toast, which is gone before it is read.
    """
    bridge = ConsoleBridge(synchronous=True)
    toasts, changes = QSignalSpy(bridge.toast), QSignalSpy(bridge.issueChanged)
    assert _issue(bridge) == {}

    _DRIVERS[kind](monkeypatch, bridge)

    issue = _issue(bridge)
    _LOG.info("kinds covered=%d, %s, toasts=%d", len(_DRIVERS), issue, toasts.count())
    assert issue["kind"] == kind
    assert issue["title"]
    assert issue["actions"] == [
        {"id": action, "label": ISSUE_ACTION_LABELS[action], "arg": ""}
        for action in ISSUE_ACTIONS[kind]
    ]
    assert (toasts.count(), changes.count()) == (0, 1)


@pytest.mark.usefixtures("qapp")
def test_informational_issue_waits_behind_a_failure() -> None:
    """Notices raised under a failure wait, and show one by one, the oldest first.

    Mutation caught: a raise that always replaces, so the failure and its
    actions vanish under a memory warning.
    """
    bridge = ConsoleBridge(synchronous=True)
    shown: list[object] = []
    bridge.report_uncaught("ValueError")
    shown.append(_kind(bridge))
    bridge._post_issue("ram-low", {"need_bytes": 2**33, "available_bytes": 2**32})
    shown.append(_kind(bridge))
    bridge._post_issue("settings-save-failed", {"field": "appearance"})
    shown.append(_kind(bridge))
    for _ in range(3):
        bridge.dismissIssue()
        shown.append(_kind(bridge))
    _LOG.info("shown after each step: %s", shown)
    assert shown == ["uncaught"] * 3 + ["ram-low", "settings-save-failed", None]


@pytest.mark.usefixtures("qapp")
def test_a_waiting_notice_is_kept_once_with_its_newest_facts() -> None:
    bridge = ConsoleBridge(synchronous=True)
    bridge.report_uncaught("ValueError")
    for need in (6, 7):
        bridge._post_issue("ram-low", {"need_bytes": need * 2**30, "available_bytes": 2**30})
    bridge.dismissIssue()
    detail = str(_issue(bridge)["detail"])
    bridge.dismissIssue()
    assert "7.0 GB" in detail
    assert _issue(bridge) == {}


@pytest.mark.usefixtures("qapp")
def test_a_failure_puts_the_shown_notice_first_in_line() -> None:
    """A notice a failure takes over from comes back, ahead of the ones already waiting.

    Only a notice does: a failure a newer one replaces is gone, and so is a
    notice a newer notice replaces. Mutation caught: a displaced notice dropped,
    or sent to the back.
    """
    bridge = ConsoleBridge(synchronous=True)
    bridge.report_uncaught("ValueError")
    bridge._post_issue("ram-low", {"need_bytes": 2**33, "available_bytes": 2**32})
    bridge._post_issue("settings-save-failed", {"field": "appearance"})
    bridge.dismissIssue()
    shown = [_kind(bridge)]
    for error in ("OSError", "ValueError"):
        bridge.report_uncaught(error)
        shown.append(_issue(bridge)["title"])
    for _ in range(3):
        bridge.dismissIssue()
        shown.append(_kind(bridge))
    for kind in ("settings-save-failed", "gpu-fallback"):
        bridge._post_issue(kind, {})
    bridge.dismissIssue()
    shown.append(_kind(bridge))

    failures = [failure_text("OSError"), failure_text("ValueError")]
    assert shown == ["ram-low", *failures, "ram-low", "settings-save-failed", None, None]


@pytest.mark.usefixtures("qapp")
def test_the_uncaught_error_log_quotes_no_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The log names each error in the chain and where it was raised, and quotes none.

    Mutation caught: ``traceback.format_exception`` in the log line, whose last
    line is the message.
    """
    monkeypatch.setattr(sys, "__excepthook__", _silent_excepthook)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # put back after the test
    app_mod._install_excepthook(ConsoleBridge(synchronous=True))
    try:
        try:
            _broken()
        except RuntimeError as cause:
            raise ValueError(_QUOTED) from cause
    except ValueError as error:
        sys.excepthook(type(error), error, error.__traceback__)

    logged = _logged(caplog)
    assert "Uncaught exception: ValueError" in logged
    assert "RuntimeError" in logged
    assert "in _broken" in logged
    assert _QUOTED not in logged


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("waiting", [False, True])
def test_a_saved_setting_ends_the_save_failure(*, waiting: bool) -> None:
    """The next setting that saves takes the notice away, shown or still waiting.

    Mutation caught: a clear that reads only the shown issue.
    """
    bridge = ConsoleBridge(synchronous=True)
    if waiting:
        bridge.report_uncaught("ValueError")
    settings_path().mkdir()
    bridge.setAppearance("Light")
    settings_path().rmdir()
    bridge.setAppearance("Dark")
    left = [_kind(bridge)]
    bridge.dismissIssue()
    left.append(_kind(bridge))
    assert left == (["uncaught", None] if waiting else [None, None])


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_switch_is_told_until_that_model_loads(models_root: ModelsRoot) -> None:
    """The notice outlives the old model's return and another model's load.

    Mutation caught: a notice any loaded model clears; the rollback clearing its own.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    factory.failing[_B] = RuntimeError("no")
    bridge = _started(factory)

    bridge.selectModel(_B)
    _settle(bridge)
    issue = _issue(bridge)
    kinds = [_kind(bridge)]
    factory.failing.clear()
    for key in (_C, _B):
        bridge.selectModel(key)
        _settle(bridge)
        kinds.append(_kind(bridge))

    assert factory.builds == [_A, _B, _A, _C, _B]
    assert entries[_B].name in str(issue["detail"])
    assert entries[_A].name in str(issue["detail"])
    assert kinds == ["model-switch-failed", "model-switch-failed", None]


@pytest.mark.usefixtures("qapp")
def test_a_failed_remove_names_the_file(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = _three(models_root)
    bridge = make_bridge(GatedFactory())

    def refused(*_args: object, **_kwargs: object) -> NoReturn:
        raise PermissionError(_QUOTED)

    monkeypatch.setattr(bridge_mod, "remove_model", refused)
    bridge.removeModel(_B)
    issue = _issue(bridge)
    assert issue["kind"] == "model-remove-failed"
    assert entries[_B].filename in str(issue["detail"])
    assert failure_text("PermissionError") in str(issue["detail"])
    assert _QUOTED not in str(issue)


def _summary_ready(bridge: ConsoleBridge, tmp_path: Path) -> Path:
    """Load a document and summarize it, so there is something to save."""
    document = tmp_path / "doc.txt"
    _ = document.write_text("A river mill.", encoding="utf-8")
    bridge.loadDocument(str(document))
    _settle(bridge)
    bridge.summarize()
    _settle(bridge)
    assert bridge._last_summary is not None
    return document


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_save_never_frees_the_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Save that fails during a summary leaves it running, and a waiting load waiting.

    Mutation caught: the shared failure path freeing the slot, so the waiting
    load unloads the model under the running call.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    _ = _summary_ready(bridge, tmp_path)
    let_go = _hold_summary(bridge, factory)
    bridge.request_load(bridge._models.rows[1], "graphics")
    monkeypatch.setattr(bridge_mod, "export_summary", _broken)

    bridge.saveSummary(str(tmp_path / "out.txt"))
    wait_until(lambda: len(bridge._active_workers) == 1, "the save ended")
    during = (bridge.property("busy"), list(factory.builds), _kind(bridge))
    let_go.set()
    _settle(bridge)

    assert during == (True, [_A], "uncaught")
    assert not factory.models[0].closed_in_call
    assert factory.builds == [_A, _B]


@pytest.mark.usefixtures("qapp")
def test_a_load_that_breaks_ends_as_a_failed_load(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An error the load does not foresee leaves no load behind: the next one runs.

    Mutation caught: the slot freed while the bridge still counts the load as
    running, so the screens say Loading for the rest of the session.
    """
    _ = _three(models_root)
    factory = FakeFactory()
    monkeypatch.setattr(bridge_mod, "load_gate", _broken)
    bridge = make_bridge(factory, synchronous=False)
    wait_until(lambda: _state(bridge)[1] == "failed", "the load ended")
    broken = (bridge._inflight, bridge.property("busy"), bridge.load_error)

    monkeypatch.setattr(bridge_mod, "load_gate", load_gate)
    bridge.selectModel(_B)
    _settle(bridge)

    assert broken == (None, False, ("load-failed", failure_text("RuntimeError")))
    assert (factory.builds, bridge.property("modelState")) == ([_B], "ready")


def _break_extraction(
    monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, document: Path
) -> None:
    monkeypatch.setattr(document_parser, "extract_text", _broken)
    bridge.loadDocument(str(document))


def _break_summary(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _document: Path) -> None:
    monkeypatch.setattr(_FakeSummarizer, "summarize_structured", _broken)
    bridge.summarize()


def _break_batch(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, document: Path) -> None:
    monkeypatch.setattr(ConsoleBridge, "_run_batch", _broken)
    bridge.batchProcess(str(document.parent), str(document.parent / "out"))


def _break_file_op(_monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, document: Path) -> None:
    assert bridge.run_model_file_op(document, _broken)


_HOLDERS: dict[str, Callable[[pytest.MonkeyPatch, ConsoleBridge, Path], None]] = {
    "extraction": _break_extraction,
    "summary": _break_summary,
    "batch": _break_batch,
    "file-operation": _break_file_op,
}


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("case", [(h, s) for h in _HOLDERS for s in (True, False)])
def test_a_holder_that_breaks_frees_its_slot_and_says_so(
    case: tuple[str, bool],
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The operation holding the slot frees it when it breaks, inline or on a worker.

    The message shows in the detail only; the log names the class. Mutation
    caught: a holder left on the shared failure path, which never touches the
    slot; an inline failure that escapes; the message written to the log.
    """
    _ = _three(models_root)
    holder, synchronous = case
    bridge = make_bridge(FakeFactory(), synchronous=synchronous)
    wait_until(lambda: _state(bridge)[1] == "ready", "loaded")
    _settle(bridge)
    document = _summary_ready(bridge, tmp_path)
    caplog.set_level(logging.DEBUG)

    _HOLDERS[holder](monkeypatch, bridge, document)
    wait_until(lambda: not bridge._active_workers, "the work ended")

    issue = _issue(bridge)
    logged = _logged(caplog)
    assert (bridge.property("busy"), issue["kind"]) == (False, "uncaught")
    assert (issue["title"], issue["detail"]) == (failure_text("RuntimeError"), _QUOTED)
    assert "Issue uncaught: error=RuntimeError op=" in logged
    assert _QUOTED not in logged


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("opens", [True, False])
def test_the_log_folder_opens_or_is_named(monkeypatch: pytest.MonkeyPatch, *, opens: bool) -> None:
    """The action opens the logs folder; where nothing can open it, a toast says where it is."""
    asked: list[str] = []

    def open_url(url: QUrl) -> bool:
        asked.append(url.toLocalFile())
        return opens

    monkeypatch.setattr(QDesktopServices, "openUrl", open_url)
    bridge = ConsoleBridge(synchronous=True)
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)

    bridge.openLogFolder()

    folder = app_data_dir("logs")
    assert asked == [folder.as_posix()]
    assert [str(folder) in text for text in toasts] == ([] if opens else [True])
