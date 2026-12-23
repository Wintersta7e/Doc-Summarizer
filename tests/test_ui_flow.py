# SPDX-License-Identifier: MIT
"""Problems reach the user through one issue, and a failure never frees another's slot.

Each failure is driven through the bridge the way the app meets it, and read
back from the ``issue`` property the banner shows.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import logging
import sys
import threading
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
import shiboken6
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer import acquisition, document_parser, hardware, model_manager, native
from docsummarizer.acquisition import (
    AcquisitionCancelledError,
    AcquisitionError,
    load_gate,
    sidecar_path,
)
from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.model_files import remove_model, resolve_models_dir
from docsummarizer.model_manager import (
    RunStats,
    StructuredSummary,
    SummarizationCancelledError,
    SummaryPoint,
    SummaryProgress,
)
from docsummarizer.non_thinking import ThinkingOutputError
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import load_settings, save_settings, settings_path
from docsummarizer.ui import app as app_mod
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import (
    ISSUE_ACTION_LABELS,
    ISSUE_ACTIONS,
    ISSUE_KINDS,
    failure_text,
)
from tests.acquisition_support import ModelsRoot, fake_report, make_bridge, model_entry
from tests.models_support import (
    WAIT_S,
    FakeClock,
    FakeFactory,
    GatedFactory,
    GatedModel,
    hold_document,
    seed_models,
    stop_asked,
    wait_until,
)
from tests.pipeline_fakes import PATHS, PipelinePath, ScriptLLM, make_summarizer
from tests.test_bridge_acquisition import _fail, _file_url, _source, _stub_download
from tests.test_document_parser import _write_pdf
from tests.test_gpu_fallback_inference import _FATAL as _CARD_LOST
from tests.test_models_bridge import (
    _A,
    _B,
    _C,
    _entry,
    _hold_summary,
    _rows,
    _save_active,
    _settle,
    _started,
    _state,
    _three,
)
from tests.test_pipeline import _failures_before, _path_steps
from tests.test_ui_bridge import _FakeSummarizer
from tests.test_ui_qml_flow import (
    _banner,
    _button,
    _evaluate,
    _items_under,
    _shown_texts,
    _summary_screen,
)
from tests.test_ui_startup import _REAL_PROBE
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
    from pathlib import Path

    from PySide6.QtCore import QUrl

    from docsummarizer.acquisition import DownloadState, ErrorKind, TransferProgress
    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from docsummarizer.ui.bridge import SlotHolder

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


def _read(bridge: ConsoleBridge, name: str) -> object:
    return cast("object", bridge.property(name))


def _progress(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("summaryProgress"))


def _kind(bridge: ConsoleBridge) -> object:
    return _issue(bridge).get("kind")


def _broken(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError(_QUOTED)


@pytest.mark.usefixtures("qapp")
def test_startup_log_records_version(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The log of a normal start names the version that wrote it, before anything can fail.

    Mutation caught: the line missing, or written after the window is up.
    """

    def launch(_app: QGuiApplication) -> NoReturn:
        msg = "no window"
        raise RuntimeError(msg)

    monkeypatch.setattr(app_mod, "__version__", "9.9.9")
    monkeypatch.setattr(app_mod, "launch", launch)
    caplog.set_level(logging.INFO)
    with pytest.raises(RuntimeError, match="no window"):
        _ = app_mod.main(["DocSummarizer"])
    lines = [record.getMessage() for record in caplog.records]
    assert lines.count("version=9.9.9") == 1
    assert lines.index("DocSummarizer Starting") < lines.index("version=9.9.9")


def _logged(caplog: pytest.LogCaptureFixture) -> str:
    """Every record as the log file writes it, tracebacks included."""
    return "\n".join(logging.Formatter().format(record) for record in caplog.records)


def _silent_excepthook(*_args: object) -> None:
    """Stand in for the default hook, which would print the traceback."""


def _drive_uncaught(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path) -> None:
    monkeypatch.setattr(sys, "__excepthook__", _silent_excepthook)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # put back after the test
    app_mod._install_excepthook(bridge)
    error = ValueError("boom")
    sys.excepthook(type(error), error, error.__traceback__)


def _drive_settings_save_failed(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path
) -> None:
    settings_path().mkdir()
    bridge.setAppearance("Light")


def _drive_file_not_found(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, tmp_path: Path
) -> None:
    bridge.loadDocument(str(tmp_path / "gone.txt"))


def _drive_file_unsupported(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, tmp_path: Path
) -> None:
    folder = tmp_path / "reports.pdf"
    folder.mkdir()
    bridge.loadDocument(str(folder))


def _drive_file_unreadable(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, tmp_path: Path
) -> None:
    corrupt = tmp_path / "corrupt.pdf"
    _ = corrupt.write_bytes(b"not a pdf at all")
    bridge.loadDocument(str(corrupt))


def _drive_file_no_text(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, tmp_path: Path
) -> None:
    blank = tmp_path / "blank.txt"
    _ = blank.write_text(" \n\n", encoding="utf-8")
    bridge.loadDocument(str(blank))


def _drive_summary_failed(
    monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _tmp_path: Path
) -> None:
    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        msg = "llama_decode returned -3"
        raise RuntimeError(msg)

    monkeypatch.setattr(_FakeSummarizer, "summarize_structured", fail)
    bridge._summarizer = _FakeSummarizer()
    hold_document(bridge)
    bridge.summarize()


# What a load is said to need, and what the machine has free: too little, or plenty.
_NEED = 6 * 2**30
_SHORT, _PLENTY = 4 * 2**30, 64 * 2**30


def _fixed_need(*_args: object) -> int:
    """Stand in for the estimate of what a load needs."""
    return _NEED


def _set_memory(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    """Every load needs ``_NEED`` bytes of memory from now on, and ``free`` are free."""
    monkeypatch.setattr(hardware, "ram_need", _fixed_need)
    monkeypatch.setattr(hardware, "_ram_available", lambda: free)


def _small(model_id: str = "test-model-small", *, min_ram_gb: float = 4.0) -> ModelConfig:
    """A catalog model with a file smaller than any other here; the file is absent."""
    return dataclasses.replace(_entry(model_id), size_bytes=1, min_ram_gb=min_ram_gb)


def _install(
    monkeypatch: pytest.MonkeyPatch, *, active: str | None, absent: Sequence[ModelConfig] = ()
) -> ModelsRoot:
    """Models A and B in the folder and the catalog, the ``absent`` in the catalog only."""
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    present = [_entry(_A), _entry(_B, seed=1)]
    root.use_catalog(*present, *absent)
    _ = seed_models(root, verified=present)
    if active is not None:
        _save_active(active)
    return root


def _save_models_dir(folder: Path) -> None:
    """Make ``folder`` the models folder before the bridge starts."""
    settings = load_settings()
    settings.models_dir = str(folder)
    assert save_settings(settings, "models_dir")


def _start(bridge: ConsoleBridge, factory: FakeFactory, ram: int = 16 * 2**30) -> None:
    """Start ``bridge`` as the app does, on a machine with ``ram`` bytes and no card."""
    bridge._factory = factory
    bridge._probe = lambda: fake_report(ram)
    bridge.start_up()


def _failing(errors: Mapping[str, BaseException]) -> GatedFactory:
    """A factory whose models in ``errors`` raise theirs."""
    factory = GatedFactory()
    factory.failing.update(errors)
    return factory


def _drive_load_failure(
    error: BaseException, _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path
) -> None:
    """The saved model, B, cannot be built at start-up."""
    _start(bridge, _failing({_B: error}))


def _drive_model_switch_failed(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path
) -> None:
    _start(bridge, _failing({_A: IncompatibleModelError("context_too_short")}))
    bridge.selectModel(_A)


def _drive_start(_monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path) -> None:
    """The start-up itself meets the failure."""
    _start(bridge, FakeFactory())


def _drive_ram_low(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path) -> None:
    _set_memory(monkeypatch, _SHORT)
    factory = FakeFactory()
    _start(bridge, factory)
    assert factory.builds == [_B]


def _drive_gpu_fallback(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path) -> None:
    def build(record: ModelRecord, plan: ComputePlan, n_ctx: int) -> _FakeSummarizer:
        if plan.device is not None:
            raise RuntimeError(_QUOTED)
        return FakeFactory()(record, plan, n_ctx)

    _set_memory(monkeypatch, _PLENTY)
    bridge._factory = build
    bridge._probe = lambda: _GPU_MACHINE
    bridge.start_up()


def _no_engine(_set_root: Path | None = None) -> NoReturn:
    raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)


def _drive_engine_unavailable(
    monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path
) -> None:
    monkeypatch.setattr(native, "select_native", _no_engine)
    bridge._probe = _REAL_PROBE
    bridge.start_up()


def _drive_download_failed(
    monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _tmp_path: Path
) -> None:
    _start(bridge, FakeFactory())
    _ = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge.beginDownload("test-model-small")


def _drive_model_remove_failed(
    monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path
) -> None:
    _start(bridge, FakeFactory())
    monkeypatch.setattr(bridge_mod, "remove_model", _unreadable)
    bridge.removeModel(_A)


def _drive_parts_failed(_monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _: Path) -> None:
    bridge._summarizer = model = _Scripted()
    model.parts = (1, 3)
    hold_document(bridge)
    bridge.summarize()


def _drive_save_failed(
    _monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, tmp_path: Path
) -> None:
    """The folder chosen for the summary is gone when it is written."""
    bridge._summarizer = _Scripted()
    hold_document(bridge)
    bridge.summarize()
    bridge.saveSummary(str(tmp_path / "gone" / "summary.txt"))


_DRIVERS: dict[str, Callable[[pytest.MonkeyPatch, ConsoleBridge, Path], None]] = {
    "file-no-text": _drive_file_no_text,
    "file-not-found": _drive_file_not_found,
    "file-unreadable": _drive_file_unreadable,
    "file-unsupported": _drive_file_unsupported,
    "uncaught": _drive_uncaught,
    "settings-save-failed": _drive_settings_save_failed,
    "summary-failed": _drive_summary_failed,
    "model-load-failed": functools.partial(_drive_load_failure, ValueError(_QUOTED)),
    "model-out-of-memory": functools.partial(_drive_load_failure, MemoryError(_QUOTED)),
    "model-refused": functools.partial(
        _drive_load_failure, IncompatibleModelError("context_too_short")
    ),
    "model-switch-failed": _drive_model_switch_failed,
    "model-file-missing": _drive_start,
    "models-folder-missing": _drive_start,
    "gpu-fallback": _drive_gpu_fallback,
    "ram-low": _drive_ram_low,
    "engine-unavailable": _drive_engine_unavailable,
    "download-failed": _drive_download_failed,
    "model-remove-failed": _drive_model_remove_failed,
    "parts-failed": _drive_parts_failed,
    "save-failed": _drive_save_failed,
}

# The actions of a model's problem, where they are not all its kind's, each with no argument.
_OFFERED: dict[str, list[tuple[str, str]]] = {
    "model-load-failed": [("use-model", _A), ("choose-model", "")],
    "model-file-missing": [("download-model", "test-model-small"), ("choose-model", "")],
    "download-failed": [("retry-download", "test-model-small"), ("open-config", "")],
}


def _offered(bridge: ConsoleBridge) -> list[tuple[str, str]]:
    """The ids and arguments of the shown problem's actions."""
    actions = cast("list[dict[str, str]]", _issue(bridge).get("actions", []))
    return [(action["id"], action["arg"]) for action in actions]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("kind", _DRIVERS)
def test_every_failure_raises_an_issue(
    kind: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failure becomes one issue with words and something to do, and no toast.

    The catalog is a fixture: the app's own has no smaller model to warn in
    favour of. Mutation caught: a failure routed to a toast, which is gone before
    it is read; an error's class or message in the title; a load failure told
    apart by its message instead of its kind.
    """
    assert set(_DRIVERS) == set(ISSUE_KINDS)
    if kind.startswith(("model", "gpu", "ram", "engine", "download")):
        saved = "test-model-small" if kind == "model-file-missing" else _B
        _ = _install(monkeypatch, active=saved, absent=[_small()])
    if kind == "models-folder-missing":
        _save_models_dir(tmp_path / "gone")
    bridge = ConsoleBridge(synchronous=True)
    toasts, changes = QSignalSpy(bridge.toast), QSignalSpy(bridge.issueChanged)
    assert _issue(bridge) == {}

    _DRIVERS[kind](monkeypatch, bridge, tmp_path)

    issue = _issue(bridge)
    _LOG.info("kinds covered=%d, %s, toasts=%d", len(_DRIVERS), issue, toasts.count())
    assert issue["kind"] == kind
    assert issue["title"]
    assert not any(word in str(issue["title"]) for word in ("Error", "boom", "llama_decode"))
    assert _QUOTED not in f"{issue['title']} {issue['detail']}"
    assert issue["actions"] == [
        {"id": action, "label": ISSUE_ACTION_LABELS[action], "arg": arg}
        for action, arg in _OFFERED.get(kind, [(action, "") for action in ISSUE_ACTIONS[kind]])
    ]
    assert (toasts.count(), changes.count()) == (0, 1)
    doc_state = "ready" if kind in {"summary-failed", "parts-failed", "save-failed"} else "none"
    assert bridge.property("docState") == ("failed" if kind.startswith("file-") else doc_state)


@dataclasses.dataclass(frozen=True)
class _Leg:
    """A start-up whose saved model cannot be used, and what the banner offers then."""

    kind: str
    offered: list[tuple[str, str]]
    # Words the detail holds, and words it does not.
    says: tuple[str, ...]
    never: tuple[str, ...] = ()


_CHOOSE = ("choose-model", "")


def _damage(root: ModelsRoot, *, retired: bool = False) -> None:
    """Model B's file is not the published one."""
    entry = _entry(_B, seed=1, retired=retired)
    root.use_catalog(_entry(_A), entry)
    _ = root.write_damaged(entry)


def _unreadable(*_args: object, **_kwargs: object) -> NoReturn:
    raise PermissionError(_QUOTED)


def _vanish(_config: object, path: Path, *_args: object, **_kwargs: object) -> str:
    """A gate that finds the file gone since it was listed."""
    path.unlink()
    return "missing"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("case", "leg"),
    [
        (
            "absent",
            _Leg(
                "model-file-missing",
                [("download-model", "test-model-small"), _CHOOSE],
                ("Name test-model-small", "models"),
            ),
        ),
        ("outside", _Leg("model-file-missing", [_CHOOSE], ("outside.gguf", "models"))),
        ("unknown", _Leg("model-file-missing", [_CHOOSE], ("no-such-model",))),
        (
            "raises",
            _Leg("model-load-failed", [("use-model", _A), _CHOOSE], ("complete",), ("ValueError",)),
        ),
        (
            "damaged",
            _Leg(
                "model-load-failed",
                [("repair-model", _B), ("use-model", _A), _CHOOSE],
                ("does not match",),
                ("damaged", "complete"),
            ),
        ),
        (
            "damaged-retired",
            _Leg("model-load-failed", [("use-model", _A), _CHOOSE], ("does not match",)),
        ),
        (
            "unreadable",
            _Leg(
                "model-load-failed",
                [("use-model", _A), _CHOOSE],
                ("Close any program",),
                (_QUOTED, "unchecked", "complete"),
            ),
        ),
        (
            "vanished",
            _Leg("model-file-missing", [("download-model", _B), _CHOOSE], (f"Name {_B}",)),
        ),
        ("refused", _Leg("model-refused", [_CHOOSE], ("broken.gguf",), ("not_gguf",))),
    ],
)
def test_model_issue_legs(
    case: str, leg: _Leg, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A saved model that cannot be used is one problem, whose actions fit that very case.

    Mutation caught: a problem raised with no action, or with one that has
    nothing to work on; the file's bare status or the error's message shown; a
    repair offered for a file that is fine, or that no download can replace.
    """
    root = _install(monkeypatch, active=_B, absent=[_small()])
    broken = root.path / "broken.gguf"
    match case:
        case "absent":
            _save_active("test-model-small")
        case "outside":
            _save_active(str(tmp_path / "outside.gguf"))
        case "unknown":
            _save_active("no-such-model")
        case "damaged" | "damaged-retired":
            _damage(root, retired=case != "damaged")
        case "unreadable":
            sidecar_path(root.file(_entry(_B, seed=1))).unlink()  # never checked
            monkeypatch.setattr(bridge_mod, "load_gate", _unreadable)
        case "vanished":
            monkeypatch.setattr(bridge_mod, "load_gate", _vanish)
        case "refused":
            _ = broken.write_bytes(b"not a model file")
            _save_active(str(broken))
        case _:
            pass

    bridge = make_bridge(_failing({_B: ValueError(_QUOTED)}))

    issue = _issue(bridge)
    _LOG.info("%s: %s %s", case, issue.get("kind"), _offered(bridge))
    assert (issue["kind"], _offered(bridge)) == (leg.kind, leg.offered)
    assert [word for word in leg.says if word not in str(issue["detail"])] == []
    assert [word for word in leg.never if word in str(issue["detail"])] == []
    assert bridge._pending_issues == ()


@pytest.mark.usefixtures("qapp")
def test_a_missing_models_folder_is_the_only_problem_until_it_is_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A folder that is gone explains the missing model too, so the model is not named beside it.

    Mutation caught: a second problem for the model; the notice still up when
    the folder reads again; the default folder offered to someone who is in it.
    """
    root, folder = _install(monkeypatch, active=_A), tmp_path / "models-elsewhere"
    _save_models_dir(folder)
    bridge = make_bridge(FakeFactory())
    issue = _issue(bridge)
    assert (issue["kind"], bridge._pending_issues) == ("models-folder-missing", ())
    assert _offered(bridge) == [("choose-folder", ""), ("use-default-folder", "")]
    assert str(folder) in str(issue["detail"])

    folder.mkdir()
    bridge.refreshModels()
    assert _issue(bridge) == {}

    def denied(*_args: object, **_kwargs: object) -> NoReturn:
        raise PermissionError

    bridge.setModelsDir("")
    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})
    assert root.path == resolve_models_dir(None)
    monkeypatch.setattr(bridge_mod, "list_models", denied)
    bridge.checkModel()
    assert (_kind(bridge), _offered(bridge)) == ("models-folder-missing", [("choose-folder", "")])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("first", ["default", "chosen"])
def test_a_folder_without_the_model_offers_the_way_back(
    first: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The folder just chosen stays until the user takes the offer to return.

    Mutation caught: the change undone by itself; the old folder missing from
    the action, or offered once it is gone.
    """
    root = _install(monkeypatch, active=_A)
    before = ""
    if first == "chosen":
        chosen = tmp_path / "first"
        _ = root.path.rename(chosen)
        _save_models_dir(chosen)
        before = str(chosen)
    empty = tmp_path / "empty"
    empty.mkdir()
    bridge = make_bridge(FakeFactory())
    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})

    bridge.setModelsDir(str(empty))

    assert _kind(bridge) == "model-file-missing"
    assert _offered(bridge) == [("download-model", _A), _CHOOSE, ("use-previous-folder", before)]
    assert load_settings().models_dir == str(empty)

    bridge.setModelsDir(_offered(bridge)[-1][1])

    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})
    if first == "chosen":
        _ = (tmp_path / "first").rename(tmp_path / "renamed")
        bridge.setModelsDir(str(empty))
        assert _offered(bridge) == [("download-model", _A), _CHOOSE]


@pytest.mark.usefixtures("qapp")
def test_a_model_file_put_back_ends_its_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    """The banner never says a file is missing that the list beside it shows."""
    root = _install(monkeypatch, active=_A)
    path = root.file(_entry(_A))
    aside = path.rename(path.with_suffix(".aside"))
    bridge = make_bridge(FakeFactory())
    assert _kind(bridge) == "model-file-missing"
    bridge.refreshModels()
    assert _kind(bridge) == "model-file-missing"

    _ = aside.rename(path)
    bridge.refreshModels()

    assert _issue(bridge) == {}


@pytest.mark.usefixtures("qapp")
def test_a_problem_with_a_models_file_stays_in_its_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no model saved, an empty folder raises nothing, so the old notice must go by itself."""
    _ = _install(monkeypatch, active=None)
    bridge = make_bridge(_failing({_A: ValueError(_QUOTED)}))
    assert _kind(bridge) == "model-load-failed"
    empty = tmp_path / "empty"
    empty.mkdir()

    bridge.setModelsDir(str(empty))

    assert (bridge.property("modelState"), _issue(bridge)) == ("missing", {})


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (MemoryError(_QUOTED), "model-out-of-memory"),
        (RuntimeError(_QUOTED), "model-load-failed"),
        (IncompatibleModelError("context_too_short"), "model-refused"),
    ],
)
def test_a_rollback_that_fails_too_names_both_models(
    error: BaseException, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither model is in place: one problem says so, and offers neither of the two.

    Mutation caught: silence, since the switch's own notice waits for the old
    model to load; the model that just failed offered as the way out.
    """
    _ = _install(monkeypatch, active=_B)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    factory.failing = {_A: RuntimeError(_QUOTED), _B: error}

    bridge.selectModel(_A)

    issue = _issue(bridge)
    _LOG.info("%s", issue)
    assert (issue["kind"], bridge._pending_issues) == (kind, ())
    assert f"Name {_A} did not load either" in str(issue["detail"])
    assert f"{_B}" in str(issue["detail"])
    assert ("use-model", _A) not in _offered(bridge)
    assert bridge.property("modelState") == "failed"

    factory.failing.clear()
    bridge.selectModel(_B)
    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})


@pytest.mark.usefixtures("qapp")
def test_a_failed_choice_with_no_model_to_return_to_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model chosen while none is loaded fails as loudly as one at start-up."""
    _ = _install(monkeypatch, active="test-model-small", absent=[_small()])
    bridge = make_bridge(_failing({_B: ValueError(_QUOTED)}))
    assert _kind(bridge) == "model-file-missing"

    bridge.selectModel(_B)

    assert _kind(bridge) == "model-load-failed"
    assert f"Name {_B}" in str(_issue(bridge)["detail"])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("file", ["verified", "unchecked", "absent"])
def test_without_an_engine_the_model_is_failed_not_loading(
    file: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No library loads: nothing is built, nothing reads as loading, and a document waits for it.

    Mutation caught: the state left at "loading" for good; a model load tried
    later that blames the model; the first-run panel offering a download that
    cannot help.
    """
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    root.use_catalog(_entry(_A))
    if file != "absent":
        write = root.write_verified if file == "verified" else root.write_unchecked
        _ = write(_entry(_A))
    monkeypatch.setattr(native, "select_native", _no_engine)
    factory = FakeFactory()
    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True, hardware_probe=_REAL_PROBE)
    bridge.start_up()
    hold_document(bridge)
    bridge.summarize()

    _LOG.info("%s: %s %s", file, _state(bridge), _progress(bridge)["reason"])
    assert _kind(bridge) == "engine-unavailable"
    assert bridge.property("modelState") == "failed"
    assert _progress(bridge)["reason"] == "model-failed"
    assert cast("dict[str, object]", bridge.property("firstRun"))["visible"] is False
    if file != "absent":
        assert [row["key"] for row in _rows(bridge)] == [_A]
        bridge.dismissIssue()
        bridge.selectModel(_A)
        assert _kind(bridge) == "engine-unavailable"
        assert bridge.property("modelState") == "failed"
    assert factory.builds == []


@pytest.mark.usefixtures("qapp")
def test_a_failed_hardware_read_still_checks_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """The machine could not be read once: the load reads it again, and is not given up.

    Mutation caught: the state left at "loading" for good.
    """
    _ = _install(monkeypatch, active=_A)
    reads: list[str] = []

    def probe() -> hardware.HardwareReport:
        reads.append("read")
        if len(reads) == 1:
            raise OSError(_QUOTED)
        return fake_report(16 * 2**30)

    factory = FakeFactory()
    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True, hardware_probe=probe)
    bridge.start_up()
    assert _kind(bridge) == "uncaught"
    assert (bridge.property("modelState"), factory.builds) == ("ready", [_A])


@pytest.mark.usefixtures("qapp")
def test_failed_switch_keeps_its_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    """The notice of a failed switch outlives the old model's return and its memory warning.

    Mutation caught: ``model-ready`` ends it, so the rollback wipes it at once;
    the rollback's memory warning takes its place.
    """
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    _set_memory(monkeypatch, _SHORT)
    factory = _failing({_B: MemoryError()})
    bridge = make_bridge(factory)
    shown = [_kind(bridge)]

    bridge.selectModel(_B)
    shown.append(_kind(bridge))
    detail = str(_issue(bridge)["detail"])
    errors = {row["key"]: row["lastError"] for row in _rows(bridge)}
    assert bridge.property("modelState") == "ready"

    bridge.setGpuMode("off")  # reloads A
    shown.append(_kind(bridge))
    bridge.dismissIssue()
    shown.append(_kind(bridge))
    bridge.dismissIssue()
    shown.append(_kind(bridge))

    bridge.selectModel(_B)
    shown.append(_kind(bridge))
    factory.failing.clear()
    _set_memory(monkeypatch, _PLENTY)
    bridge.selectModel(_B)
    shown.append(_kind(bridge))

    _LOG.info("shown after each step: %s", shown)
    failed = "model-switch-failed"
    assert shown == ["ram-low", failed, failed, "ram-low", None, failed, None]
    assert f"Name {_B}" in detail
    assert errors[_B]
    assert factory.builds == [_A, _B, _A, _A, _B, _A, _B]


@pytest.mark.usefixtures("qapp")
def test_a_memory_warning_is_raised_once_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """One warning per model and session, and a build with room to spare ends it.

    Mutation caught: the warning raised with every reload; one that outlives its cause.
    """
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    _set_memory(monkeypatch, _SHORT)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    first = _issue(bridge)
    assert first["kind"] == "ram-low"
    assert [word for word in ("6.0 GB", "4.0 GB", f"Name {_A}") if word not in str(first)] == []

    bridge.dismissIssue()
    bridge.setGpuMode("off")
    assert (factory.builds, _issue(bridge)) == ([_A, _A], {})

    bridge.selectModel(_B)
    assert _kind(bridge) == "ram-low"
    _set_memory(monkeypatch, _PLENTY)
    bridge.setGpuMode("auto")
    assert (factory.builds[-1], _issue(bridge)) == (_B, {})


@pytest.mark.usefixtures("qapp")
def test_a_load_that_fails_for_memory_leaves_its_warning_for_the_one_that_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The failure says it already; a warning that the model is in use would be false.

    Mutation caught: the warning raised behind the failure, and used up by it.
    """
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    _set_memory(monkeypatch, _SHORT)
    factory = _failing({_A: MemoryError()})
    bridge = make_bridge(factory)
    assert (_kind(bridge), bridge._pending_issues) == ("model-out-of-memory", ())

    factory.failing.clear()
    bridge.selectModel(_A)

    assert (bridge.property("modelState"), _kind(bridge)) == ("ready", "ram-low")


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("smaller", "warns"),
    [
        ([], False),
        ([_small()], True),
        ([dataclasses.replace(_small(), retired=True)], False),
        ([_small(min_ram_gb=8.0)], False),
        ([dataclasses.replace(_small(), size_bytes=2**40)], False),
    ],
    ids=["none", "eligible", "retired", "needs-more", "larger"],
)
def test_ram_low_once_and_only_with_a_smaller_model(
    smaller: list[ModelConfig],
    monkeypatch: pytest.MonkeyPatch,
    qapp: QGuiApplication,
    *,
    warns: bool,
) -> None:
    """A warning needs a smaller model to point to; Config states the shortfall either way.

    The catalog is a fixture, since the app's own holds one model. Mutation
    caught: a banner whose one action leads to a list with nothing to choose.
    """
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    root.use_catalog(_entry(_A), *smaller)
    _ = root.write_verified(_entry(_A))
    _set_memory(monkeypatch, _SHORT)
    factory = FakeFactory()
    bridge = make_bridge(factory, report=fake_report(int(7.8 * 2**30)))
    raised = _kind(bridge)
    bridge.dismissIssue()
    bridge.setGpuMode("off")

    _LOG.info("builds=%d raised=%s then %s", len(factory.builds), raised, _kind(bridge))
    assert factory.builds == [_A, _A]
    assert (raised, _kind(bridge)) == ("ram-low" if warns else None, None)
    compute = cast("dict[str, object]", bridge.property("compute"))
    assert compute["ramShortfall"] == {"needGb": 6.0, "availableGb": 4.0}

    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    _ = window.setProperty("activeScreen", "config")
    line = window.findChild(QQuickItem, "ramShortfallLine")
    assert line is not None
    assert line.isVisible()
    text = str(cast("object", line.property("text")))
    assert "6.0 GB" in text
    assert "4.0 GB" in text

    _set_memory(monkeypatch, _PLENTY)
    bridge.setGpuMode("auto")
    assert cast("dict[str, object]", bridge.property("compute"))["ramShortfall"] == {}
    assert not line.isVisible()
    shiboken6.delete(engine)


@pytest.mark.usefixtures("qapp")
def test_a_fallback_build_with_room_takes_the_warning_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One load builds twice when the card fails; the build in use is the one that counts."""
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    _set_memory(monkeypatch, _SHORT)

    def build(record: ModelRecord, plan: ComputePlan, n_ctx: int) -> _FakeSummarizer:
        if plan.device is not None:
            _set_memory(monkeypatch, _PLENTY)
            raise RuntimeError(_QUOTED)
        return FakeFactory()(record, plan, n_ctx)

    bridge = ConsoleBridge(
        summarizer_factory=build, synchronous=True, hardware_probe=lambda: _GPU_MACHINE
    )
    bridge.start_up()

    assert (_kind(bridge), bridge._pending_issues) == ("gpu-fallback", ())
    assert cast("dict[str, object]", bridge.property("compute"))["ramShortfall"] == {}


@pytest.mark.usefixtures("qapp")
def test_a_model_problem_logs_no_message_and_no_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The problem's own log line has its kind and the file's name, nothing the error said."""
    lines: list[str] = []
    _ = _install(monkeypatch, active=_B)
    monkeypatch.setattr(bridge_mod, "log_warning", lines.append)
    bridge = make_bridge(_failing({_B: ValueError(_QUOTED)}))
    bridge.setModelsDir(str(tmp_path))

    raised = [line for line in lines if line.startswith("Issue")]
    _LOG.info("%s", raised)
    assert raised == [
        f"Issue model-load-failed: file={_B}-Q4_K_M.gguf status=verified",
        f"Issue model-file-missing: file={_B}-Q4_K_M.gguf",
    ]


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


@pytest.mark.usefixtures("qapp")
def test_a_lost_setting_is_written_with_the_next_one() -> None:
    """The notice goes only once every choice on screen is on disk.

    Mutation caught: a write that works for one setting taken as the end of all.
    """
    bridge = ConsoleBridge(synchronous=True)
    settings_path().mkdir()
    bridge.setOutputLanguage("French")
    bridge.setAppearance("Light")
    lost = _kind(bridge)
    settings_path().rmdir()
    assert save_settings(load_settings())
    bridge.setSummaryType("brief")
    saved = load_settings()
    assert (lost, _kind(bridge)) == ("settings-save-failed", None)
    assert (saved.output_language, saved.appearance) == ("French", "Light")
    assert saved.summary_type == "brief"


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
def test_a_pdf_with_a_password_says_so(tmp_path: Path) -> None:
    """The user learns why, and what gets the text out; the library's words help nobody.

    Mutation caught: "Something went wrong", with "File has not been decrypted" behind it.
    """
    from pypdf import PdfWriter

    writer = PdfWriter()
    _ = writer.add_blank_page(100, 100)
    writer.encrypt("secret", algorithm="RC4-128")
    locked = tmp_path / "locked.pdf"
    _ = writer.write(str(locked))
    bridge = make_bridge(FakeFactory())

    bridge.loadDocument(str(locked))

    issue = _issue(bridge)
    assert (issue["kind"], issue["title"]) == ("file-unreadable", "The file could not be read")
    assert issue["detail"] == (
        "locked.pdf: The PDF is encrypted or needs a password. "
        "Save a copy without the protection in a PDF program, then use that copy."
    )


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
    assert _read(bridge, "summary") != {}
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

    assert during == (True, [_A], "save-failed")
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


def _break_summary(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, _document: Path) -> None:
    monkeypatch.setattr(_FakeSummarizer, "summarize_structured", _broken)
    bridge.summarize()


def _break_batch(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, document: Path) -> None:
    monkeypatch.setattr(ConsoleBridge, "_run_batch", _broken)
    bridge.batchProcess(str(document.parent), str(document.parent / "out"), {})


def _break_file_op(_monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge, document: Path) -> None:
    assert bridge.run_model_file_op(document, _broken)


_HOLDERS: dict[str, Callable[[pytest.MonkeyPatch, ConsoleBridge, Path], None]] = {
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
    kind = "summary-failed" if holder == "summary" else "uncaught"
    assert (bridge.property("busy"), issue["kind"]) == (False, kind)
    assert (issue["title"], issue["detail"]) == (failure_text("RuntimeError"), _QUOTED)
    assert f"Issue {kind}: error=RuntimeError op=" in logged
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


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    "case", [(k, s) for k in ("file-unreadable", "uncaught") for s in (True, False)]
)
def test_a_document_that_breaks_the_reader_fails_and_quotes_nothing_in_the_log(
    case: tuple[str, bool],
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The parsing library's error, or one nobody foresaw, leaves a failed document.

    The message shows in the detail only; the log names the class. Mutation
    caught: a document left ``extracting``; the message among the logged facts.
    """
    _ = models_root.install_verified()
    breaks, synchronous = case
    bridge = make_bridge(FakeFactory(), synchronous=synchronous)
    wait_until(lambda: _read(bridge, "modelState") == "ready", "loaded")
    document = tmp_path / "doc.txt"
    _ = document.write_text("A river mill.", encoding="utf-8")
    if breaks == "uncaught":
        monkeypatch.setattr(document_parser, "extract", _broken)
    else:
        monkeypatch.setitem(document_parser._EXTRACTORS, ".txt", _broken)
    caplog.set_level(logging.DEBUG)

    bridge.loadDocument(str(document))
    wait_until(lambda: not bridge._active_workers, "read")

    issue, logged = _issue(bridge), _logged(caplog)
    assert (bridge.property("docState"), issue["kind"]) == ("failed", breaks)
    assert [bridge.property(name) for name in ("busy", "hasDoc", "canSummarize")] == [False] * 3
    assert _QUOTED in str(issue["detail"])
    assert _QUOTED not in str(issue["title"])
    assert f"Issue {breaks}: error=RuntimeError" in logged
    assert _QUOTED not in logged


@pytest.mark.usefixtures("qapp")
def test_analyze_document_once_per_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Each document is analyzed once, as it loads, and the screens read those figures.

    Mutation caught: the analysis run by the property, so again at each read.
    """
    returned: list[document_parser.DocumentStats] = []
    analyze = document_parser.analyze_document

    def counted(file_path: str, text: str | None = None) -> document_parser.DocumentStats:
        returned.append(analyze(file_path, text))
        return returned[-1]

    monkeypatch.setattr(document_parser, "analyze_document", counted)
    pdf, note, rich = (tmp_path / name for name in ("paper.pdf", "note.md", "memo.rtf"))
    _write_pdf(pdf, "first page", "second page")
    _ = note.write_text("A river mill. 水車", encoding="utf-8")
    _ = rich.write_text(r"{\rtf1\ansi A windmill.}", encoding="utf-8")
    bridge = ConsoleBridge(synchronous=True)
    before = _read(bridge, "docStats")
    shown: list[dict[str, object]] = []
    for document in (pdf, note, rich):
        bridge.loadDocument(str(document))
        shown += [cast("dict[str, object]", bridge.property("docStats")) for _ in range(2)]
    bridge.unloadDocument()

    _LOG.info("loads=3 calls=%d", len(returned))
    assert len(returned) == 3
    assert shown[::2] == shown[1::2]
    assert [stats["words"] for stats in shown[::2]] == [4, 5, 2]
    assert [stats["pages"] for stats in shown[::2]] == [2, -1, -1]
    assert [stats["encoding"] for stats in shown[::2]] == ["", "utf-8", ""]
    for name in ("format", "words", "chars", "parser"):
        assert [stats[name] for stats in shown[::2]] == [stats[name] for stats in returned]
    assert set(shown[0]) == {"format", "pages", "words", "chars", "encoding", "parser"}
    assert (before, _read(bridge, "docStats"), _read(bridge, "docState")) == ({}, {}, "none")


def _hold_extraction(
    monkeypatch: pytest.MonkeyPatch, name: str, *, breaks: bool = False
) -> tuple[threading.Event, threading.Event]:
    """Reading the file ``name`` waits for the second event, having set the first."""
    started, let_go = threading.Event(), threading.Event()
    read = document_parser.extract

    def gated(file_path: str) -> document_parser.Extraction:
        if file_path.endswith(name):
            started.set()
            assert let_go.wait(WAIT_S)
            if breaks:
                _broken()
        return read(file_path)

    monkeypatch.setattr(document_parser, "extract", gated)
    return started, let_go


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("breaks", [False, True])
@pytest.mark.parametrize("unloads", [False, True])
def test_a_superseded_extraction_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    *,
    breaks: bool,
    unloads: bool,
) -> None:
    """A document replaced or unloaded while it is read never comes back, nor does its failure.

    Mutation caught: a result applied without comparing its token.
    """
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    _ = first.write_text("The first text.", encoding="utf-8")
    _ = second.write_text("The second text.", encoding="utf-8")
    started, let_go = _hold_extraction(monkeypatch, first.name, breaks=breaks)
    caplog.set_level(logging.DEBUG)
    bridge = ConsoleBridge()

    def seen() -> tuple[object, ...]:
        return tuple(
            _read(bridge, name) for name in ("docState", "currentFileName", "extractedText", "busy")
        )

    bridge.loadDocument(str(first))
    assert started.wait(WAIT_S)
    reading = seen()
    if unloads:
        bridge.unloadDocument()
    else:
        bridge.loadDocument(str(second))
        wait_until(lambda: _read(bridge, "docState") == "ready", "the second read")
    replaced = seen()
    let_go.set()
    wait_until(lambda: not bridge._active_workers, "the first ended")

    assert reading == ("extracting", "first.txt", "", False)
    assert replaced == (
        ("none", "", "", False) if unloads else ("ready", "second.txt", "The second text.", False)
    )
    assert (seen(), _issue(bridge)) == (replaced, {})
    assert "extract: stale result discarded (token 1, current 2)" in _logged(caplog)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_stalled_read_never_holds_up_the_next_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """More stalled reads than the pool has threads, and the next document opens and is summarized.

    Mutation caught: documents read in the pool that everything else runs in.
    """
    first, stalled = _documents(tmp_path)
    started, let_go = _hold_extraction(monkeypatch, stalled.name)
    bridge, _ = _scripted(synchronous=False)
    threads = bridge._pool.maxThreadCount()
    bridge._pool.setMaxThreadCount(2)
    try:
        for _ in range(3):
            bridge.loadDocument(str(stalled))
        assert started.wait(WAIT_S)
        bridge.loadDocument(str(first))
        wait_until(lambda: _summary(bridge) != {}, "the readable one is summarized")
        held = len(bridge._active_workers)
    finally:
        let_go.set()
        wait_until(lambda: not bridge._active_workers, "the stalled reads ended")
        bridge._pool.setMaxThreadCount(threads)
    assert (held, _read(bridge, "currentFileName")) == (3, first.name)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_an_extraction_never_frees_the_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A document read to its end during a batch leaves it running, and a waiting load waiting.

    Mutation caught: an extraction that ends by freeing the slot, so the waiting
    load unloads the model under the running call.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    document, folder = tmp_path / "doc.txt", tmp_path / "folder"
    folder.mkdir()
    _ = document.write_text("A river mill.", encoding="utf-8")
    _ = (folder / "item.txt").write_text("A windmill.", encoding="utf-8")
    reading, let_go = _hold_extraction(monkeypatch, document.name)
    model = factory.models[0]
    model.let_go.clear()

    bridge.loadDocument(str(document))
    assert reading.wait(WAIT_S)
    bridge.batchProcess(str(folder), str(tmp_path / "out"), {})
    wait_until(model.started.is_set, "in the call")
    bridge.request_load(bridge._models.rows[1], "graphics")
    let_go.set()
    wait_until(lambda: _read(bridge, "docState") == "ready", "the document read")
    during = (bridge.property("busy"), list(factory.builds))
    model.let_go.set()
    _settle(bridge)

    assert during == (True, [_A])
    assert not model.closed_in_call
    assert factory.builds == [_A, _B]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ends", ["a document that opens", "unload", "another failure"])
def test_a_file_problem_lasts_until_the_document_changes(ends: str, tmp_path: Path) -> None:
    """Opening a readable document or unloading ends it; the next unreadable one replaces it."""
    good, blank = tmp_path / "good.txt", tmp_path / "blank.txt"
    _ = good.write_text("A river mill.", encoding="utf-8")
    _ = blank.write_text(" ", encoding="utf-8")
    bridge = ConsoleBridge(synchronous=True)
    bridge.loadDocument(str(tmp_path / "gone.txt"))
    kinds = [_kind(bridge)]
    match ends:
        case "unload":
            bridge.unloadDocument()
        case "another failure":
            bridge.loadDocument(str(blank))
        case _:
            bridge.loadDocument(str(good))
    kinds.append(_kind(bridge))
    bridge.dismissIssue()
    kinds.append(_kind(bridge))
    after = "file-no-text" if ends == "another failure" else None
    assert kinds == ["file-not-found", after, None]


def _stats(wall_seconds: float) -> RunStats:
    return RunStats(1, 0, None, None, None, 40, None, wall_seconds)


class _Scripted(_FakeSummarizer):
    """A model whose lead names its document; ``during`` runs inside each call."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: int = 0
        self.seeds: list[int] = []
        self.during: Callable[[], None] = lambda: None
        # Makes a progress report from inside the call.
        self.tell: Callable[[SummaryProgress], None] = lambda _progress: None
        # The parts that gave no points, and all of them.
        self.parts: tuple[int, int] = (0, 1)
        # Whether a stopped call ends there; unset, it finishes in spite of the Stop.
        self.stops: bool = True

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
        self.calls += 1
        self.seeds.append(seed)
        self.tell = on_progress or self.tell
        self.during()
        if self.stops and should_cancel is not None and should_cancel():
            raise SummarizationCancelledError
        failed, total = self.parts
        return StructuredSummary(
            summary_type,
            f"LEAD of {text}",
            [] if failed == total else [SummaryPoint("a point")],
            None,
            f"TEXT of {text}",
            parts_total=total,
            parts_failed=failed,
            cut_short=False,
            degraded_reason="all_parts" if failed == total else None,
            run_stats=_stats(12.5),
        )


def _scripted(*, synchronous: bool = True) -> tuple[ConsoleBridge, _Scripted]:
    """A bridge with a scripted model in place."""
    bridge, model = ConsoleBridge(synchronous=synchronous), _Scripted()
    bridge._summarizer = model
    return bridge, model


def _documents(tmp_path: Path) -> tuple[Path, Path]:
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    _ = first.write_text("ALPHA", encoding="utf-8")
    _ = second.write_text("BRAVO", encoding="utf-8")
    return first, second


def _summary(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("summary"))


@pytest.fixture
def screen(qapp: QGuiApplication) -> Iterator[tuple[ConsoleBridge, _Scripted, QQuickItem]]:
    """The production Summary screen on a bridge with a scripted model."""
    bridge, model = _scripted(synchronous=False)
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    _settle(bridge)
    _ = window.setProperty("activeScreen", "summary")
    yield bridge, model, _summary_screen(window)
    # Destroy the engine (and its window) while the bridge its bindings read is alive.
    shiboken6.delete(engine)


def _buttons(root: QQuickItem) -> dict[object, tuple[bool, bool]]:
    """Whether each button is on show, and whether it is enabled, by its label."""
    return {
        cast("object", item.property("text")): (item.isVisible(), item.isEnabled())
        for item in _items_under(root)
        if item.inherits("QQuickButton")
    }


@pytest.mark.usefixtures("roomy_pool")
def test_document_switch_discards_stale_summary(
    screen: tuple[ConsoleBridge, _Scripted, QQuickItem],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A summary that ends after another document took over is never shown on that one.

    Mutation caught: the done handler without its token comparison.
    """
    bridge, model, item = screen
    first, second = _documents(tmp_path)
    started = threading.Event()
    let_go, second_let_go = threading.Event(), threading.Event()

    def held() -> None:
        started.set()
        assert (let_go if model.calls == 1 else second_let_go).wait(WAIT_S)

    model.during, model.stops = held, False
    caplog.set_level(logging.INFO)
    bridge.loadDocument(str(first))
    wait_until(started.is_set, "the first one's summary started")

    bridge.loadDocument(str(second))
    replaced = (_summary(bridge), _read(bridge, "summaryState"), _read(bridge, "busy"))
    wait_until(lambda: _read(bridge, "docState") == "ready", "the second read")
    let_go.set()
    wait_until(lambda: model.calls > 1, "the second one's summary started")
    discarded = caplog.messages.count("summary: stale result discarded (token 1, current 2)")
    after = (_summary(bridge), _read(bridge, "summaryState"))
    texts, buttons = _shown_texts(item), _buttons(item)
    second_let_go.set()
    _settle(bridge)

    _LOG.info("discarded=%d", discarded)
    assert replaced == ({}, "idle", True)
    assert (discarded, after) == (1, ({}, "running"))
    assert "BRAVO" in " ".join(texts)
    assert not any("ALPHA" in text for text in texts)
    assert (buttons["Copy"], buttons["Save Summary"]) == ((True, False), (True, False))
    assert "LEAD of BRAVO" in _shown_texts(item)
    assert _buttons(item)["Copy"] == _buttons(item)["Save Summary"] == (True, True)


def _piped(path: PipelinePath) -> tuple[ConsoleBridge, ScriptLLM, list[int]]:
    """A bridge whose document takes ``path`` through the real pipeline.

    The user presses Stop during each call (1-based) listed in the result's
    last part; clearing the model's calls starts the count again.
    """
    bridge = ConsoleBridge(synchronous=True)
    stops: list[int] = []

    def respond(
        index: int, messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        if index + 1 in stops:
            bridge.cancelSummarize()
        return path.respond(index, messages, kwargs)

    llm = ScriptLLM(respond)
    bridge._summarizer = make_summarizer(llm, 4096)
    bridge.setSummaryType(path.summary_type)
    hold_document(bridge, text=path.document())
    return bridge, llm, stops


@pytest.mark.usefixtures("qapp")
def test_stop_matrix_no_call_after_cancel(caplog: pytest.LogCaptureFixture) -> None:
    """After Stop during any call of any path no call starts, and the last summary stays.

    Its figures stay its own, and only the counts of the stopped run are told,
    in the log. The paths reach every step the pipeline budgets, the prose
    fallbacks included. Mutation caught: a nested call that replaces the cancel
    check with none; the elapsed time taken from the stopped run.
    """
    caplog.set_level(logging.INFO)
    runs = expected = 0
    covered: set[str] = set()
    for path in PATHS:
        bridge, llm, stops = _piped(path)
        bridge.summarize()
        bridge.dismissIssue()  # the parts this one lacks
        kept, calls = _summary(bridge), list(llm.calls)
        parts = bridge._retained[path.summary_type].result.parts_total
        covered |= set(_path_steps(path, llm, parts))
        expected += len(calls)
        for call in range(1, len(calls) + 1):
            stops[:] = [call]
            llm.calls.clear()
            caplog.clear()
            bridge.summarize()
            label = (path.label, call)
            failed = _failures_before(path, calls, parts, call)
            counts = f"summary: cancelled parts_total={parts} parts_failed={failed}"
            assert len(llm.calls) == call, label
            assert (_read(bridge, "summaryState"), _read(bridge, "busy")) == ("stopped", False)
            assert (kept != {}, _summary(bridge)) == (True, kept), label
            assert counts in caplog.messages, label
            assert _issue(bridge) == {}, label
            runs += 1
    _LOG.info("(paths x k) run=%d of %d", runs, expected)
    assert covered == {step for step, _ in model_manager._STEP_OUTPUT_TOKENS}
    assert runs == expected
    assert runs > 0


@pytest.mark.usefixtures("qapp")
def test_stop_between_an_unusable_answer_and_its_fallback_starts_no_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation caught: the prose fallback's first call skipping the cancel check."""
    (path,) = [path for path in PATHS if path.label == "detailed-1-unusable"]
    bridge, llm, _ = _piped(path)
    parse = model_manager.parse_structured_json

    def parse_then_stop(raw: str) -> dict[str, object] | None:
        bridge.cancelSummarize()
        return parse(raw)

    monkeypatch.setattr(model_manager, "parse_structured_json", parse_then_stop)
    bridge.summarize()
    assert (len(llm.calls), _read(bridge, "summaryState"), _summary(bridge)) == (1, "stopped", {})


@pytest.mark.usefixtures("qapp")
def test_a_stop_before_any_count_says_so_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    bridge, model = _scripted()
    hold_document(bridge)
    model.during = bridge.cancelSummarize
    caplog.set_level(logging.INFO)
    bridge.summarize()
    assert (model.calls, _read(bridge, "summaryState")) == (1, "stopped")
    assert "summary: cancelled parts_total=-1 parts_failed=-1" in caplog.messages


@pytest.mark.usefixtures("qapp")
def test_a_summary_finished_after_an_unload_cannot_be_saved(tmp_path: Path) -> None:
    """Mutation caught: Save reading a result that belongs to no document."""
    first, _ = _documents(tmp_path)
    bridge, model = _scripted()
    model.during, model.stops = bridge.unloadDocument, False
    bridge.loadDocument(str(first))
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)

    bridge.saveSummary(str(tmp_path / "out.txt"))

    assert (toasts, _kind(bridge)) == ([], "save-failed")
    assert not (tmp_path / "out.txt").exists()


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("unloads", [True, False])
def test_a_document_takes_its_finished_summary_with_it(tmp_path: Path, *, unloads: bool) -> None:
    """Mutation caught: a document change that keeps the results of the one before it."""
    first, _ = _documents(tmp_path)
    bridge, _ = _scripted()
    bridge.loadDocument(str(first))
    seen = [_summary(bridge).get("lead"), _read(bridge, "summaryState")]
    if unloads:
        bridge.unloadDocument()
    else:  # one that cannot be read, so it has no summary of its own
        bridge.loadDocument(str(tmp_path / "gone.txt"))
    seen += [_summary(bridge).get("lead"), _read(bridge, "summaryState")]
    assert seen == ["LEAD of ALPHA", "done", None, "idle"]


@pytest.mark.usefixtures("qapp")
def test_each_type_keeps_its_own_last_summary() -> None:
    """A stopped summary leaves the last one of its own type on show, never another type's."""
    bridge, model = _scripted()
    hold_document(bridge)
    bridge.summarize()
    model.during = bridge.cancelSummarize
    shown: list[object] = []
    for summary_type in ("brief", "detailed"):
        bridge.setSummaryType(summary_type)
        bridge.regenerate()
        shown.append((_summary(bridge).get("summaryType"), _read(bridge, "summaryState")))
    assert shown == [(None, "stopped"), ("detailed", "stopped")]
    assert model.calls == 4


@pytest.mark.usefixtures("qapp")
def test_a_summary_is_current_while_its_settings_hold(models_root: ModelsRoot) -> None:
    """Another output language or model makes the shown summary old, and tells the screens."""
    _ = _three(models_root)
    bridge = make_bridge(GatedFactory())
    hold_document(bridge)
    bridge.summarize()
    current = [_summary(bridge)["current"]]
    _ = bridge.summaryChanged.connect(lambda: current.append(_summary(bridge)["current"]))
    for language in ("French", "auto"):
        bridge.setOutputLanguage(language)
    bridge.selectModel(_B)
    assert current == [True, False, True, False]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ends", ["summary", "document"])
def test_a_summary_failure_lasts_until_the_next_result(
    ends: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The next finished summary ends the notice, and so does another document."""
    first, _ = _documents(tmp_path)
    bridge = ConsoleBridge(synchronous=True)
    with monkeypatch.context() as patch:
        _drive_summary_failed(patch, bridge, tmp_path)
    kinds = [_kind(bridge), bridge.property("summaryState")]
    if ends == "summary":
        bridge.summarize()
    else:
        bridge._summarizer = None  # so that no summary ends the notice instead
        bridge.loadDocument(str(first))
    kinds += [_kind(bridge), bridge.property("summaryState")]
    after = "done" if ends == "summary" else "queued"
    assert kinds == ["summary-failed", "failed", None, after]


@pytest.mark.usefixtures("qapp")
def test_a_failure_of_a_replaced_document_is_not_told(tmp_path: Path) -> None:
    first, second = _documents(tmp_path)
    bridge, model = _scripted()

    def replace_and_break() -> None:
        bridge._summarizer = None  # so that no summary of the second ends the notice
        bridge.loadDocument(str(second))
        _broken()

    model.during = replace_and_break
    bridge.loadDocument(str(first))
    assert (_issue(bridge), bridge.property("summaryState")) == ({}, "queued")
    assert bridge.property("busy") is False


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    ("op", "error"), [("summary", ValueError(_QUOTED)), ("extract", OSError(_QUOTED))]
)
def test_failure_message_never_logged(
    op: str,
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The worker's line and the bridge's both name the class, and neither the message.

    Mutation caught: the message in ``attempt``'s line, or after the class in
    ``_run``'s.
    """

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    first, _ = _documents(tmp_path)
    bridge, _ = _scripted(synchronous=False)
    caplog.set_level(logging.DEBUG)
    if op == "summary":
        monkeypatch.setattr(_Scripted, "summarize_structured", fail)
        hold_document(bridge)
        bridge.summarize()
    else:
        monkeypatch.setattr(document_parser, "extract", fail)
        bridge.loadDocument(str(first))
    _settle(bridge)

    lines = [logging.Formatter().format(record) for record in caplog.records]
    name = type(error).__name__
    worker = [line for line in lines if line.startswith(f"Worker failed: {name}")]
    told = [line for line in lines if line.startswith(f"{op}: failed after") and name in line]
    quoted = [line for line in lines if _QUOTED in line]
    _LOG.info("%s: worker=%d bridge=%d quoted=%d", op, len(worker), len(told), len(quoted))
    assert (len(worker), len(told), len(quoted)) == (1, 1, 0)
    assert _QUOTED in str(_issue(bridge)["detail"])


@pytest.mark.usefixtures("qapp")
def test_an_empty_path_keeps_the_document() -> None:
    bridge = ConsoleBridge(synchronous=True)
    hold_document(bridge, "kept.txt")
    bridge.loadDocument("")
    assert (bridge.property("currentFileName"), _issue(bridge)) == ("kept.txt", {})


def test_the_footer_follows_the_summary_request(
    screen: tuple[ConsoleBridge, _Scripted, QQuickItem],
) -> None:
    """Stop shows only for a running summary, and Copy and Save only for one on show.

    Mutation caught: a control that reads ``busy``, which a load or a batch sets too.
    """
    bridge, _, item = screen
    hold_document(bridge)
    bridge.summarize()
    _settle(bridge)
    bridge._claim_slot("batch")  # something else holds the slot
    seen: dict[str, tuple[object, ...]] = {}
    for state in ("idle", "queued", "running", "stopping", "done", "stopped", "failed"):
        bridge._set_summary_state(state)
        buttons = _buttons(item)
        stop = {name: buttons[name] for name in ("Stop", "Stopping…") if name in buttons}
        texts = _shown_texts(item)
        key = _evaluate(item.childItems()[0], "screen.statusKey()")
        seen[state] = (stop, buttons["Copy"][1], buttons["Save Summary"][1], key)
        # A summary that is hidden for the next one leaves no word on how it was made.
        assert ("GENERATED LOCALLY · 13 S" in texts) is buttons["Copy"][1]
    bridge._release_slot()

    hidden = {"Stop": (False, False)}
    assert seen == {
        "idle": (hidden, True, True, "ok"),
        "queued": ({"Stop": (True, True)}, False, False, "ok"),
        "running": ({"Stop": (True, True)}, False, False, "ok"),
        "stopping": ({"Stopping…": (True, False)}, False, False, "warn"),
        "done": (hidden, True, True, "ok"),
        "stopped": (hidden, True, True, "warn"),
        "failed": (hidden, True, True, "error"),
    }


# What keeps a document's summary waiting: the model state and the reason shown then.
_WAITS = {
    "loading": ("loading", "model-loading"),
    "preparing": ("preparing", "model-loading"),
    "missing": ("missing", "model-missing"),
    "failed": ("failed", "model-failed"),
    "batch": ("ready", "batch-running"),
    "summary": ("ready", "finishing"),
    "file": ("ready", "finishing"),
}


def _keep_model(
    case: str, root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, factory: GatedFactory
) -> Callable[[ConsoleBridge], None]:
    """Keep the saved model from being ready, as ``case`` says; the result lets it be."""
    path = root.path / f"{_A}-Q4_K_M.gguf"
    away = root.path.parent / "elsewhere.gguf"
    gate = threading.Event()

    def warm_up(_model: GatedModel) -> None:
        assert gate.wait(WAIT_S)

    def let_be(bridge: ConsoleBridge) -> None:
        gate.set()
        factory.failing.clear()
        if case == "missing":
            _ = away.rename(path)
            bridge.checkModel()
        elif case == "failed":
            bridge.request_load(bridge._models.rows[0], "acquired")

    match case:
        case "loading":
            factory.gates[_A] = gate
        case "preparing":
            monkeypatch.setattr(GatedModel, "warm_up", warm_up)
        case "missing":
            _ = path.rename(away)
        case _:
            factory.failing[_A] = RuntimeError("no")
    return let_be


def _hold_slot(
    case: str, bridge: ConsoleBridge, factory: GatedFactory, tmp_path: Path
) -> Callable[[], None]:
    """Give the slot to a summary, a batch or a file operation; the result ends that."""
    if case == "summary":
        return _hold_summary(bridge, factory).set
    if case == "file":
        gate = threading.Event()
        path = bridge._models.rows[2].path
        assert bridge.run_model_file_op(path, lambda: gate.wait(WAIT_S))
        return gate.set
    folder = tmp_path / "folder"
    folder.mkdir()
    _ = (folder / "item.txt").write_text("ITEM", encoding="utf-8")
    model = factory.models[0]
    model.let_go.clear()
    bridge.batchProcess(str(folder), str(tmp_path / "out"), {})
    wait_until(model.started.is_set, "in the call")
    return model.let_go.set


def _blocked(
    case: str, root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ConsoleBridge, GatedFactory, Callable[[], None]]:
    """A bridge where ``case`` keeps every summary waiting, its models, and what ends that."""
    _ = _three(root)
    factory = GatedFactory()
    if case in {"summary", "batch", "file"}:
        bridge = _started(factory)
        return bridge, factory, _hold_slot(case, bridge, factory, tmp_path)
    let_be = _keep_model(case, root, monkeypatch, factory)
    report = _GPU_MACHINE if case == "preparing" else None
    bridge = make_bridge(factory, synchronous=False, report=report)
    held = case in {"loading", "preparing"}  # the state reads so before the load starts, too
    wait_until(
        lambda: _state(bridge)[1] == _WAITS[case][0] and (bool(factory.builds) or not held), case
    )
    return bridge, factory, functools.partial(let_be, bridge)


def _open(bridge: ConsoleBridge, document: Path) -> None:
    """Load ``document`` and wait until it is read, whatever else runs."""
    bridge.loadDocument(str(document))
    wait_until(
        lambda: (
            _read(bridge, "docState") == "ready"
            and _read(bridge, "currentFileName") == document.name
        ),
        "read",
    )


def _calls(factory: GatedFactory) -> list[tuple[str, str]]:
    """Every summary call: its model and its text."""
    return [(model.key, text) for model in factory.models for text in model.texts]


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("case", ["ready", *_WAITS])
def test_auto_run_starts_one_summary_per_document(
    case: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A document is summarized once, by itself, as soon as a model and the slot are free.

    Mutation caught: no request made when the text was read; one started on a
    model that is not there yet.
    """
    first, _ = _documents(tmp_path)
    if case == "ready":
        factory = GatedFactory()
        _ = _three(models_root)
        bridge = _started(factory)
        blocked: object = None
        _open(bridge, first)
    else:
        bridge, factory, unblock = _blocked(case, models_root, monkeypatch, tmp_path)
        _open(bridge, first)
        blocked = (
            _calls(factory).count((_A, "ALPHA")),
            _read(bridge, "summaryState"),
            _state(bridge)[1],
            _progress(bridge)["reason"],
        )
        unblock()
    _settle(bridge)
    wait_until(lambda: not bridge._active_workers, "settled")
    _settle(bridge)

    calls = _calls(factory).count((_A, "ALPHA"))
    _LOG.info("calls per case: %s blocked=%s after=%d", case, blocked, calls)
    assert calls == 1
    assert (_read(bridge, "summaryState"), _summary(bridge)["current"]) == ("done", True)
    if case != "ready":
        assert blocked == (0, "queued", *_WAITS[case])
    assert _progress(bridge)["reason"] == ""


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("case", ["loading", "summary", "preparing", "batch"])
def test_load_document_never_refused_while_busy(
    case: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Whatever holds the slot, a document opens, and the holder keeps the slot.

    Mutation caught: ``loadDocument`` returning while ``busy``.
    """
    first, _ = _documents(tmp_path)
    bridge, _, unblock = _blocked(case, models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    during = tuple(_read(bridge, name) for name in ("docState", "extractedText", "busy"))
    unblock()
    _settle(bridge)
    _LOG.info("%s: %s", case, during)
    assert during == ("ready", "ALPHA", True)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_document_read_during_a_summary_leaves_the_waiting_load_waiting(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model stays until the running call returns; the load then goes before the summary.

    Mutation caught: an extraction that frees the slot it never took; the
    waiting summary served first, on the model about to go.
    """
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    bridge.request_load(bridge._models.rows[1], "graphics")
    _open(bridge, first)
    during = list(factory.log)
    unblock()
    _settle(bridge)

    assert during == [f"build {_A}"]
    assert factory.log == [
        *during,
        f"stopped {_A}",
        f"close {_A}",
        f"build {_B}",
        f"done {_B}",
    ]
    assert not factory.models[0].closed_in_call


def _watch(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge) -> list[str]:
    """Log each unload, whether the slot was held then, and each load that starts."""
    log: list[str] = []
    unload, load = bridge._unload, bridge._start_load_job

    def watched_unload() -> None:
        log.append(f"unload busy={_read(bridge, 'busy')}")
        unload()
        log.append("unloaded")

    def watched_load() -> None:
        log.append(f"load busy={_read(bridge, 'busy')}")
        load()

    monkeypatch.setattr(bridge, "_unload", watched_unload)
    monkeypatch.setattr(bridge, "_start_load_job", watched_load)
    return log


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("asked", ["file operation", "release"])
def test_what_waited_for_the_old_model_runs_before_the_new_one_loads(
    asked: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An operation on the loaded model's file, or its release, never unloads the next model.

    Mutation caught: the waiting load granted first, so the older request frees
    the model just built; the slot granted again inside the unload.
    """
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    log = _watch(monkeypatch, bridge)
    if asked == "release":
        bridge.release_model()
    else:
        path = bridge._models.rows[0].path
        assert bridge.run_model_file_op(path, lambda: log.append("file"))
    bridge.selectModel(_B)
    unblock()
    _settle(bridge)

    held = asked == "file operation"
    assert log == [
        f"unload busy={held}",
        "unloaded",
        *(["file"] if held else []),
        "load busy=False",
        "unload busy=True",
        "unloaded",
    ]
    assert factory.log == [
        f"build {_A}",
        f"stopped {_A}",
        f"close {_A}",
        f"build {_B}",
        f"done {_B}",  # the stopped summary, on the model that came
    ]
    assert _state(bridge)[1] == "ready"
    assert bridge._loaded is not None
    assert bridge._loaded.request.record.key == _B


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_reload_called_off_lets_the_waiting_summary_run(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Off then Auto during a summary reloads nothing, and the next document still gets its turn.

    Mutation caught: one grant per free slot, spent on the load that found
    nothing to do.
    """
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    for mode in ("off", "auto"):
        bridge.setGpuMode(mode)
    waiting = bridge._pending is not None
    unblock()
    _settle(bridge)

    assert waiting
    assert (factory.builds, _calls(factory)) == ([_A], [(_A, "text"), (_A, "ALPHA")])
    assert _read(bridge, "summaryState") == "done"


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_asking_again_while_waiting_adds_no_summary(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation caught: each request kept beside the one that waits, so all of them run."""
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("loading", models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    for _ in range(2):
        bridge.summarize()
    state = _read(bridge, "summaryState")
    unblock()
    _settle(bridge)
    assert (state, _calls(factory)) == ("queued", [(_A, "ALPHA")])


@pytest.mark.usefixtures("qapp")
def test_a_summary_waits_while_its_model_is_not_ready() -> None:
    """A model in place that is still warming up gets no call, even with the slot free.

    Mutation caught: a grant that asks only whether a model is there; the model
    turning ready without the slot being handed out again.
    """
    bridge, model = _scripted()
    hold_document(bridge)
    bridge._set_load_phase("warming")
    bridge.summarize()
    waiting = (_read(bridge, "summaryState"), model.calls)
    bridge._set_load_phase("idle")
    assert waiting == ("queued", 0)
    assert (_read(bridge, "summaryState"), model.calls) == ("done", 1)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    "ending",
    [
        ("stop", "stopped", []),
        ("unload", "idle", []),
        ("replace", "queued", [(_A, "BRAVO")]),
        ("quit", "idle", []),
    ],
)
def test_a_waiting_summary_that_was_ended_never_runs(
    ending: tuple[str, str, list[tuple[str, str]]],
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Stop, unload, another document and quitting each drop it; the model's arrival starts none.

    Mutation caught: a claim that outlives its request; the slot granted while
    the app quits.
    """
    ends, state, calls = ending
    first, second = _documents(tmp_path)
    bridge, factory, unblock = _blocked("loading", models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    waited = _read(bridge, "summaryState")
    match ends:
        case "stop":
            bridge.cancelSummarize()
        case "unload":
            bridge.unloadDocument()
        case "replace":
            _open(bridge, second)
        case _:
            bridge.begin_quit()
    ended = _read(bridge, "summaryState")
    unblock()
    _settle(bridge)
    _LOG.info("%s -> %s calls=%s", ends, ended, _calls(factory))
    assert (waited, ended, _calls(factory)) == ("queued", state, calls)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_nothing_is_granted_while_quitting(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file operation, a load or a document that comes after the quit waits for good."""
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    ran: list[str] = []
    monkeypatch.setattr(bridge, "_unload", lambda: ran.append("unload"))
    bridge.begin_quit()
    assert bridge.run_model_file_op(tmp_path / "other.gguf", lambda: ran.append("file"))
    _open(bridge, first)
    unblock()
    _settle(bridge)
    bridge.shutdown()
    assert ran == ["unload"]
    assert (factory.builds, _calls(factory)) == ([_A], [(_A, "text")])


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("change", ["switch", "file operation"])
def test_a_waiting_summary_outlives_a_model_change(
    change: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the user's Stop ends it: it runs on the model that comes, and is that model's.

    Mutation caught: the Stop a switch or a swap gives the running call reaching
    the summary that waits; the model's id taken when the summary was asked for.
    """
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    if change == "file operation":
        assert bridge.run_model_file_op(bridge._models.rows[0].path, lambda: None)
    waited = _read(bridge, "summaryState")
    bridge.selectModel(_B)
    unblock()
    _settle(bridge)
    assert waited == "queued"
    assert _calls(factory) == [(_A, "text"), (_B, "ALPHA")]
    assert (_read(bridge, "summaryState"), _summary(bridge)["current"]) == ("done", True)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_waiting_summary_reads_its_type_and_language_when_it_starts(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation caught: the settings of the moment the document was read."""
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("missing", models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    bridge.setSummaryType("brief")
    bridge.setOutputLanguage("French")
    unblock()
    _settle(bridge)
    wait_until(lambda: not bridge._active_workers, "settled")
    _settle(bridge)
    assert _calls(factory) == [(_A, "ALPHA")]
    assert (factory.models[0].language, _summary(bridge)["summaryType"]) == ("French", "brief")
    assert _summary(bridge)["current"] is True


def _interrupt(trigger: str, bridge: ConsoleBridge, tmp_path: Path) -> None:
    """End or interrupt the summary that runs on the first model, as ``trigger`` says."""
    rows = bridge._models.rows
    match trigger:
        case "stop":
            bridge.cancelSummarize()
        case "unload":
            bridge.unloadDocument()
        case "replace":
            _open(bridge, _documents(tmp_path)[1])
        case "type":
            bridge.setSummaryType("brief")
        case "switch":
            bridge.selectModel(_B)
        case "repair":
            first = rows[0]
            assert bridge.run_model_file_op(
                first.path, lambda: None, on_done=lambda _: bridge.request_load(first, "acquired")
            )
        case "release":
            bridge.release_model()
            bridge.request_load(rows[1], "graphics")
        case _:
            folder = tmp_path / "no models"
            folder.mkdir()
            bridge.setModelsDir(str(folder))
            wait_until(lambda: stop_asked(bridge) or bool(bridge._queued), "listed")


# How a summary goes on after each trigger, and what runs after it: the model, the
# text, the type and the seed. The one that is interrupted has seed 5, which only its own
# model goes on with.
_RERUN = ["stopping", "queued", "running", "done"]
_TRIGGERS: dict[str, tuple[list[str], list[tuple[str, str, str, int]]]] = {
    "stop": (["stopping", "stopped"], []),
    "unload": (["idle"], []),
    "replace": (["idle", "queued", "running", "done"], [(_A, "BRAVO", "detailed", 0)]),
    "type": (_RERUN, [(_A, "text", "brief", 0)]),
    "switch": (_RERUN, [(_B, "text", "detailed", 0)]),
    "repair": (_RERUN, [(_A, "text", "detailed", 5)]),
    "release": (_RERUN, [(_B, "text", "detailed", 5)]),
    "folder": (["stopping", "queued"], []),
}


def _asked(factory: GatedFactory) -> list[tuple[str, str, str, int]]:
    """Every summary call: its model, its text, its type and its seed."""
    return [
        (model.key, text, *asked)
        for model in factory.models
        for text, asked in zip(model.texts, model.asked, strict=True)
    ]


def _states(bridge: ConsoleBridge) -> list[object]:
    """The summary's state now and at every change from now on, repeats collapsed."""
    seen = [_read(bridge, "summaryState")]

    def record() -> None:
        state = _read(bridge, "summaryState")
        if state != seen[-1]:
            seen.append(state)

    _ = bridge.summaryChanged.connect(record)
    return seen


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("ending", ["stops", "finishes", "breaks"])
@pytest.mark.parametrize("trigger", _TRIGGERS)
def test_implicit_stops(
    trigger: str,
    ending: str,
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the user's Stop, an unload and another document end a summary for good.

    Any other change stops it and runs it again, on the model and the type then
    in place. How the stopped call ended makes no difference, and an error it
    ended with is not told. Mutation caught: a request ended by
    a model change; the slot freed before the summary waits again; the old
    model's id or the seed of a type's first run carried over.
    """
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    assert bridge._request is not None
    bridge._request.seed = 5
    factory.models[0].ending = ending
    states = _states(bridge)

    _interrupt(trigger, bridge, tmp_path)
    asked = stop_asked(bridge)
    unblock()
    _settle(bridge)

    after, runs = _TRIGGERS[trigger]
    _LOG.info("%s, %s: %s -> %s", trigger, ending, states, _asked(factory)[1:])
    assert asked
    assert states == ["running", *after]
    assert _asked(factory) == [(_A, "text", "detailed", 0), *runs]
    assert _summary(bridge).get("current") is (True if runs else None)
    assert _kind(bridge) == ("model-file-missing" if trigger == "folder" else None)
    assert _progress(bridge)["reason"] == ("model-missing" if trigger == "folder" else "")
    assert not factory.models[0].closed_in_call


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("stop_first", [True, False])
@pytest.mark.parametrize("change", ["type", "switch", "repair", "release", "folder"])
def test_the_users_stop_holds_against_a_model_change(
    change: str,
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    stop_first: bool,
) -> None:
    """Whichever comes first, the summary stays stopped; only a type chosen later asks anew.

    Mutation caught: a model change that revives a stopped summary; a Stop
    ignored because the call was already told to end.
    """
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    states = _states(bridge)
    for trigger in ("stop", change) if stop_first else (change, "stop"):
        _interrupt(trigger, bridge, tmp_path)
    unblock()
    _settle(bridge)

    asks_anew = stop_first and change == "type"
    assert states == ["running", *(_RERUN if asks_anew else ["stopping", "stopped"])]
    assert len(_asked(factory)) == (2 if asks_anew else 1)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("ends", ["unload", "replace"])
def test_a_summary_to_run_again_goes_with_its_document(
    ends: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation caught: the summary of a document that is gone waiting for the next model."""
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    for trigger in ("switch", ends):
        _interrupt(trigger, bridge, tmp_path)
    unblock()
    _settle(bridge)
    after = [] if ends == "unload" else [(_B, "BRAVO")]
    assert _calls(factory) == [(_A, "text"), *after]
    assert _read(bridge, "summaryState") == ("idle" if ends == "unload" else "done")


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("none_loads", [False, True])
def test_a_summary_stopped_for_a_failed_switch_follows_the_model_that_stays(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, none_loads: bool
) -> None:
    """It runs on the model that comes back, or waits when that one fails too.

    Mutation caught: the summary started before the model that comes back loads.
    """
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    factory.failing = {key: RuntimeError("no") for key in ((_A, _B) if none_loads else (_B,))}
    bridge.selectModel(_B)
    unblock()
    _settle(bridge)

    assert factory.builds == [_A, _B, _A]
    again = [] if none_loads else [(_A, "text")]
    assert _calls(factory) == [(_A, "text"), *again]
    waiting = (_read(bridge, "summaryState"), _progress(bridge)["reason"])
    assert waiting == (("queued", "model-failed") if none_loads else ("done", ""))


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_stop_during_a_batch_ends_only_the_waiting_summary(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation caught: a Stop that reaches whatever holds the slot, or nothing at all."""
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked("batch", models_root, monkeypatch, tmp_path)
    complete = QSignalSpy(bridge.batchComplete)
    _open(bridge, first)
    bridge.cancelSummarize()
    unblock()
    _settle(bridge)

    rows = cast("list[dict[str, object]]", _read(bridge, "batchRows"))
    assert ([row["status"] for row in rows], complete.count()) == (["DONE"], 1)
    assert (_read(bridge, "summaryState"), _calls(factory)) == ("stopped", [(_A, "ITEM")])


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("case", ["loading", "batch"])
def test_a_type_chosen_while_the_slot_is_held_is_the_one_that_runs(
    case: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Mutation caught: the choice ignored because a load or a batch runs."""
    first, _ = _documents(tmp_path)
    bridge, factory, unblock = _blocked(case, models_root, monkeypatch, tmp_path)
    _open(bridge, first)
    bridge.setSummaryType("brief")
    unblock()
    _settle(bridge)
    batch = [(_A, "ITEM", "detailed", 0)] if case == "batch" else []
    assert _asked(factory) == [*batch, (_A, "ALPHA", "brief", 0)]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_choosing_the_type_that_runs_changes_nothing(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bridge, factory, unblock = _blocked("summary", models_root, monkeypatch, tmp_path)
    for summary_type in ("detailed", "no such type"):
        bridge.setSummaryType(summary_type)
    asked = stop_asked(bridge)
    unblock()
    _settle(bridge)
    assert (asked, _calls(factory)) == (False, [(_A, "text")])


def _opened(factory: GatedFactory, document: Path) -> ConsoleBridge:
    """An asynchronous bridge whose document has its first summary."""
    bridge = _started(factory)
    _open(bridge, document)
    _settle(bridge)
    return bridge


def _hold(factory: GatedFactory, ask: Callable[[], None]) -> Callable[[], None]:
    """Ask for a summary on the newest model; it runs until the result is called."""
    model = factory.models[-1]
    model.started.clear()
    model.let_go.clear()
    ask()
    assert model.started.wait(WAIT_S)
    return model.let_go.set


def _seeds(factory: GatedFactory) -> list[int]:
    """The seed of every summary call; the models never take turns."""
    return [seed for model in factory.models for _, seed in model.asked]


@pytest.mark.usefixtures("qapp")
def test_regenerate_seed_sequence(models_root: ModelsRoot, tmp_path: Path) -> None:
    """Each Regenerate takes the next seed of its document, type and language.

    Another language or model asks for nothing and makes the summary on show an
    old one; the numbers go on after a model change only. Mutation caught: seed 0
    for each Regenerate; the model counted in, or the language left out.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    first, second = _documents(tmp_path)
    steps: list[tuple[str, Callable[[], None], list[int], bool]] = [
        ("first document", lambda: bridge.loadDocument(str(first)), [0], True),
        ("summarize", bridge.summarize, [0], True),
        ("regenerate", bridge.regenerate, [1], True),
        ("regenerate 2", bridge.regenerate, [2], True),
        ("regenerate 3", bridge.regenerate, [3], True),
        ("language", lambda: bridge.setOutputLanguage("French"), [], False),
        ("summarize in it", bridge.summarize, [0], True),
        ("regenerate in it", bridge.regenerate, [1], True),
        ("model", lambda: bridge.selectModel(_B), [], False),
        ("summarize on it", bridge.summarize, [0], True),
        ("regenerate on it", bridge.regenerate, [2], True),
        ("type", lambda: bridge.setSummaryType("brief"), [0], True),
        ("regenerate as it", bridge.regenerate, [1], True),
        ("second document", lambda: bridge.loadDocument(str(second)), [0], True),
        ("regenerate that", bridge.regenerate, [1], True),
    ]
    seen: dict[str, tuple[list[int], object]] = {}
    for name, step, _, _ in steps:
        before = len(_seeds(factory))
        step()
        seen[name] = (_seeds(factory)[before:], _summary(bridge).get("current"))
    _LOG.info("seeds: %s", seen)
    assert seen == {name: (seeds, current) for name, _, seeds, current in steps}


@pytest.mark.usefixtures("qapp")
def test_production_seed_callers() -> None:
    """Every model call of a request samples at the request's seed; only seed 0 starts cold.

    Mutation caught: a Regenerate at seed 0, which writes the shown summary again.
    """
    (path,) = [path for path in PATHS if path.label == "detailed-consolidated-k"]
    bridge, llm, _ = _piped(path)
    seen: list[tuple[set[object], int]] = []
    for ask in (bridge.summarize, bridge.regenerate, bridge.regenerate, bridge.summarize):
        llm.calls.clear()
        llm.resets.clear()
        ask()
        assert len(llm.calls) > 1
        seen.append(({call.kwargs.get("seed") for call in llm.calls}, len(llm.resets)))
    _LOG.info("seeds and resets per request: %s", seen)
    assert seen == [({0}, 1), ({1}, 0), ({2}, 0), ({0}, 1)]


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("ending", ["stops", "finishes", "breaks"])
@pytest.mark.parametrize("trigger", ["stop", "switch"])
def test_an_interrupted_regenerate_uses_one_number(
    trigger: str, ending: str, models_root: ModelsRoot, tmp_path: Path
) -> None:
    """Its number is spent when the user stops it or changes the model.

    Asking again while it runs spends none. Mutation caught: a number given back
    by a Stop, or taken twice by a model change.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _opened(factory, _documents(tmp_path)[0])
    let_go = _hold(factory, bridge.regenerate)
    factory.models[0].ending = ending
    bridge.regenerate()
    _interrupt(trigger, bridge, tmp_path)
    let_go()
    _settle(bridge)
    bridge.regenerate()
    _settle(bridge)
    assert _seeds(factory) == ([0, 1, 2] if trigger == "stop" else [0, 1, 0, 2])


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("trigger", ["switch", "repair", "switch while it waits"])
def test_a_regenerate_is_the_first_summary_on_another_model(
    trigger: str, models_root: ModelsRoot, tmp_path: Path
) -> None:
    """A new model starts with the summary it always gives; the same one goes on where it was.

    Mutation caught: a Regenerate's seed carried over to a model nobody asked to reword.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _opened(factory, _documents(tmp_path)[0])
    if trigger == "switch while it waits":
        bridge._claim_slot("batch")
        bridge.regenerate()
        bridge.selectModel(_B)
        bridge._release_slot()
    else:
        let_go = _hold(factory, bridge.regenerate)
        _interrupt(trigger, bridge, tmp_path)
        let_go()
    _settle(bridge)
    last = factory.models[-1]
    assert (last.key, last.asked[-1][1]) == ((_A, 1) if trigger == "repair" else (_B, 0))


@pytest.mark.usefixtures("qapp")
def test_a_failed_regenerate_uses_its_number() -> None:
    """Mutation caught: the number counted when a summary is done."""
    bridge, model = _scripted()
    hold_document(bridge)
    bridge.summarize()
    model.during = _broken
    bridge.regenerate()
    failed = _read(bridge, "summaryState")
    model.during = lambda: None
    bridge.regenerate()
    assert (failed, model.seeds) == ("failed", [0, 1, 2])


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("while_it", ["runs", "waits"])
def test_a_regenerate_rerun_in_another_language_is_its_first_summary(
    while_it: str, models_root: ModelsRoot, tmp_path: Path
) -> None:
    """A number belongs to its language: the re-run in a new one is the plain summary there.

    Mutation caught: the old number carried over, which the new language's own
    count then hands out a second time.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _opened(factory, _documents(tmp_path)[0])
    let_go = _hold(factory, bridge.regenerate)
    factory.gates[_B] = threading.Event()
    if while_it == "runs":
        bridge.setOutputLanguage("French")
    bridge.selectModel(_B)
    let_go()
    wait_until(lambda: _read(bridge, "summaryState") == "queued", "waiting")
    if while_it == "waits":
        bridge.setOutputLanguage("French")
    factory.gates[_B].set()
    _settle(bridge)
    bridge.regenerate()
    _settle(bridge)
    assert factory.models[1].language == "French"
    assert _seeds(factory) == [0, 1, 0, 1]


@pytest.mark.usefixtures("qapp")
def test_type_round_trip_reuses_retained_result(models_root: ModelsRoot, tmp_path: Path) -> None:
    """Going back to a type whose summary is current shows that one, and its count goes on.

    Mutation caught: ``setSummaryType`` that always asks for a summary.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    bridge.loadDocument(str(_documents(tmp_path)[0]))
    for _ in range(2):
        bridge.regenerate()
    detailed = _summary(bridge)
    bridge.setSummaryType("brief")
    before = len(_seeds(factory))
    bridge.setSummaryType("detailed")
    calls = len(_seeds(factory)) - before
    _LOG.info("calls=%d, seeds=%s", calls, _seeds(factory))
    assert calls == 0
    assert (_summary(bridge), detailed["current"]) == (detailed, True)
    assert _read(bridge, "summaryState") == "done"
    bridge.regenerate()
    assert _seeds(factory) == [0, 1, 2, 0, 3]


@pytest.mark.usefixtures("qapp")
def test_a_type_asked_for_anew_counts_from_one(models_root: ModelsRoot, tmp_path: Path) -> None:
    """A type whose summary is another model's is summarized again, and starts its count over.

    Mutation caught: an old summary shown as if it were current; the count kept.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    bridge.loadDocument(str(_documents(tmp_path)[0]))
    for _ in range(2):
        bridge.regenerate()
    bridge.setSummaryType("brief")
    bridge.selectModel(_B)
    bridge.setSummaryType("detailed")
    bridge.regenerate()
    assert factory.models[0].asked[-1] == ("brief", 0)
    assert factory.models[1].asked == [("detailed", 0), ("detailed", 1)]


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("ending", ["stops", "finishes", "breaks"])
@pytest.mark.parametrize("stop_first", [False, True])
def test_going_back_to_a_current_summary_ends_the_one_that_runs(
    ending: str, models_root: ModelsRoot, tmp_path: Path, *, stop_first: bool
) -> None:
    """The summary on show is whole, so the request ends as done, whichever way its call ends.

    Mutation caught: the request run again; the state left at stopped; a late
    result or an error of the call that was told to stop.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _opened(factory, _documents(tmp_path)[0])
    detailed = _summary(bridge)
    let_go = _hold(factory, lambda: bridge.setSummaryType("brief"))
    factory.models[0].ending = ending
    states = _states(bridge)
    if stop_first:
        bridge.cancelSummarize()
    bridge.setSummaryType("detailed")
    asked = stop_asked(bridge)
    let_go()
    _settle(bridge)

    _LOG.info("%s, stop first=%s: %s %s", ending, stop_first, states, _asked(factory))
    assert asked
    assert states == ["running", "stopping", "done"]
    assert (_summary(bridge), detailed["current"]) == (detailed, True)
    assert _kind(bridge) is None
    bridge.setSummaryType("brief")  # what the call gave in spite of the Stop was not kept
    _settle(bridge)
    assert factory.models[0].asked == [("detailed", 0), ("brief", 0), ("brief", 0)]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_type_round_trip_during_a_regenerate_keeps_the_summary_on_show(
    models_root: ModelsRoot, tmp_path: Path
) -> None:
    """The Regenerate it ends has the type gone back to, and its number is spent.

    Mutation caught: the end read from the type of the request.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _opened(factory, _documents(tmp_path)[0])
    detailed = _summary(bridge)
    let_go = _hold(factory, bridge.regenerate)
    for summary_type in ("brief", "detailed"):
        bridge.setSummaryType(summary_type)
    let_go()
    _settle(bridge)
    assert (_read(bridge, "summaryState"), _summary(bridge)) == ("done", detailed)
    bridge.regenerate()
    _settle(bridge)
    assert _seeds(factory) == [0, 1, 2]


@pytest.mark.usefixtures("qapp")
def test_going_back_to_a_current_summary_drops_the_one_that_waits() -> None:
    """Mutation caught: the claim left in place, so it runs once the slot is free."""
    bridge, model = _scripted()
    hold_document(bridge)
    bridge.summarize()
    bridge._claim_slot("batch")
    bridge.setSummaryType("brief")
    waited = _read(bridge, "summaryState")
    bridge.setSummaryType("detailed")
    back = _read(bridge, "summaryState")
    bridge._release_slot()
    assert (waited, back, model.calls) == ("queued", "done", 1)


@pytest.mark.usefixtures("qapp")
def test_going_back_to_a_current_summary_ends_the_other_types_failure() -> None:
    """Mutation caught: "failed" and its message left over a summary that is whole."""
    bridge, model = _scripted()
    hold_document(bridge)
    bridge.summarize()
    model.during = _broken
    bridge.setSummaryType("brief")
    seen = [(_read(bridge, "summaryState"), _kind(bridge))]
    bridge.setSummaryType("detailed")
    seen.append((_read(bridge, "summaryState"), _kind(bridge)))
    assert seen == [("failed", "summary-failed"), ("done", None)]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_type_chosen_while_a_replaced_documents_call_ends_is_summarized(
    models_root: ModelsRoot, tmp_path: Path
) -> None:
    """Mutation caught: the choice given to the old document's call, which nothing runs again."""
    _ = _three(models_root)
    factory = GatedFactory()
    first, second = _documents(tmp_path)
    bridge = _opened(factory, first)
    let_go = _hold(factory, bridge.regenerate)
    _open(bridge, second)
    bridge.cancelSummarize()
    bridge.setSummaryType("brief")
    let_go()
    _settle(bridge)
    assert _asked(factory)[2:] == [(_A, "BRAVO", "brief", 0)]


@pytest.mark.usefixtures("qapp")
def test_summary_type_persists(tmp_path: Path) -> None:
    """The type chosen last is the one the next session's first summary has.

    Mutation caught: a start that always takes the default; a stored type that
    is none of the three used as it is.
    """
    first, _ = _documents(tmp_path)
    ConsoleBridge(synchronous=True).setSummaryType("brief")
    stored = cast("dict[str, object]", json.loads(settings_path().read_text(encoding="utf-8")))
    seen: dict[object, object] = {}
    for written in (stored["summary_type"], "haiku"):
        _ = settings_path().write_text(json.dumps({"summary_type": written}), encoding="utf-8")
        bridge, _ = _scripted()
        bridge.loadDocument(str(first))
        seen[written] = (_read(bridge, "summaryType"), _summary(bridge).get("summaryType"))
    _LOG.info("type stored -> on screen, summarized: %s", seen)
    assert seen == {"brief": ("brief", "brief"), "haiku": ("detailed", "detailed")}


def test_the_footer_button_does_what_it_says(
    screen: tuple[ConsoleBridge, _Scripted, QQuickItem],
) -> None:
    """It offers a new wording only of a summary that is current, and a plain one otherwise.

    Mutation caught: a fixed label; a label and a click that read different things.
    """
    bridge, model, item = screen
    hold_document(bridge)
    seen: list[tuple[str, list[int]]] = []

    def look() -> None:
        (label,) = [name for name in ("Summarize", "Regenerate") if name in _buttons(item)]
        assert _buttons(item)[label] == (True, True)
        seen.append((label, list(model.seeds)))

    def press() -> None:
        _ = _evaluate(_button(item, "Summarize", "Regenerate"), "clicked()")
        _settle(bridge)
        look()

    look()
    press()
    press()
    bridge.setOutputLanguage("French")
    look()
    press()
    _LOG.info("label and seeds so far: %s", seen)
    assert seen == [
        ("Summarize", []),
        ("Regenerate", [0]),
        ("Regenerate", [0, 1]),
        ("Summarize", [0, 1]),
        ("Regenerate", [0, 1, 0]),
    ]


def test_the_pane_says_what_a_waiting_summary_waits_for(
    screen: tuple[ConsoleBridge, _Scripted, QQuickItem],
) -> None:
    """Each reason has its own words, and Stop shows unless the model is on its way.

    A model that failed to load promises no start. Mutation caught: a reason
    without words; the shimmer of a running summary shown for a waiting one.
    """
    bridge, model, item = screen
    seen: dict[str, tuple[str, bool]] = {}
    hold_document(bridge)
    # The download state while no model is there, then who holds the slot of one that is.
    waits: list[tuple[DownloadState | None, SlotHolder | None]] = [
        ("missing", None),
        ("downloading", None),
        ("verifying", None),
        ("damaged", None),
        (None, "batch"),
        (None, "file"),
    ]
    for state, holder in waits:
        bridge._summarizer = None if holder is None else model
        bridge._slot_holder = holder
        if state is not None:
            bridge._download_info["state"] = state
        bridge._set_summary_state("queued")
        bridge.modelReadyChanged.emit()
        texts = _shown_texts(item)
        assert "QUEUED" in texts
        assert "GENERATING…" not in texts
        (words,) = [
            str(cast("object", child.property("text")))
            for child in _items_under(item)
            if child.objectName() == "queuedText" and child.isVisible()
        ]
        shimmers = [
            child
            for child in _items_under(item)
            if child.metaObject().className().startswith("Skeleton") and child.isVisible()
        ]
        assert shimmers == []
        seen[str(_progress(bridge)["reason"])] = (words, _buttons(item)["Stop"][0])
    bridge._slot_holder = None
    bridge._set_summary_state("idle")

    _LOG.info("%s", seen)
    assert {reason: stop for reason, (_, stop) in seen.items()} == {
        "model-missing": True,
        "model-downloading": False,
        "model-loading": False,
        "model-failed": True,
        "batch-running": True,
        "finishing": True,
    }
    assert len({words for words, _ in seen.values()}) == len(seen)
    promised = {reason for reason, (words, _) in seen.items() if "starts by itself" in words}
    assert promised == set(seen) - {"model-failed"}


def _timed() -> tuple[ConsoleBridge, _Scripted, FakeClock]:
    """A bridge with a document, a scripted model and a clock the test sets."""
    bridge, model = _scripted()
    clock = bridge._clock = FakeClock()
    hold_document(bridge)
    return bridge, model, clock


@pytest.mark.usefixtures("qapp")
def test_progress_eta_needs_a_finished_step() -> None:
    """The estimate is a finished step's mean time for each step left, and only steps move it.

    Mutation caught: an estimate at step 0; one that grows while a step runs; one
    read from the wall clock, which can be set back.
    """
    bridge, model, clock = _timed()
    bridge._wall_clock = lambda: 1_700_000_000.0 - clock.now
    # Seconds since the start, calls finished and calls planned.
    reports = [(10, 0, 5), (30, 1, 5), (50, 1, 5), (60, 2, 5), (70, 2, 6), (80, 3, 3)]
    seen: list[tuple[object, object]] = []

    def run() -> None:
        for after, step, steps in reports:
            clock.now = 100.0 + after
            model.tell(SummaryProgress("reading", step, steps))
            shown = _progress(bridge)
            seen.append((shown["etaSec"], shown["startedAtMs"]))

    model.during = run
    bridge.summarize()

    started = 1_699_999_900_000.0
    assert seen == [(eta, started) for eta in (-1.0, 120.0, 120.0, 90.0, 120.0, 0.0)]
    assert _progress(bridge) == {
        "stage": "",
        "step": 0,
        "steps": 0,
        "startedAtMs": 0.0,
        "etaSec": -1.0,
        "reason": "",
        "actions": [],
    }


@pytest.mark.usefixtures("qapp")
def test_a_single_call_never_has_an_estimate() -> None:
    bridge, model, clock = _timed()
    seen: list[object] = []

    def run() -> None:
        for step in (0, 1):
            clock.now += 10
            model.tell(SummaryProgress("reading", step, 1))
            seen.append((_progress(bridge)["step"], _progress(bridge)["etaSec"]))

    model.during = run
    bridge.summarize()
    assert seen == [(0, -1.0), (1, -1.0)]


@pytest.mark.usefixtures("qapp")
def test_the_last_progress_report_shows_although_none_follows() -> None:
    """Two reports 10 ms apart, then minutes of silence: the second one is on screen.

    Mutation caught: a report that comes too soon after another dropped for good.
    """
    bridge, model, clock = _timed()
    seen: list[object] = []

    def run() -> None:
        clock.now += 1
        model.tell(SummaryProgress("reading", 0, 3))
        clock.now += 0.01
        model.tell(SummaryProgress("writing", 0, 3))
        seen.append(_progress(bridge)["stage"])
        clock.now += 1
        wait_until(lambda: _progress(bridge)["stage"] == "writing", "shown")

    model.during = run
    bridge.summarize()
    assert seen == ["reading"]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("ends", ["stop", "type", "unload", "replace"])
def test_progress_of_an_ended_request_is_not_shown(ends: str, tmp_path: Path) -> None:
    """Neither a report that was still due nor one made afterwards reaches the screen.

    Mutation caught: a map that shows the reports of whatever holds the slot; the
    timer of a report held back left running after its summary.
    """
    second = _documents(tmp_path)[1]
    bridge, model, clock = _timed()
    end = {
        "stop": bridge.cancelSummarize,
        "type": lambda: bridge.setSummaryType("brief"),
        "unload": bridge.unloadDocument,
        "replace": lambda: bridge.loadDocument(str(second)),
    }[ends]
    seen: list[tuple[object, ...]] = []
    timed: list[bool] = []

    def look() -> None:
        shown = _progress(bridge)
        seen.append(tuple(shown[name] for name in ("stage", "etaSec", "reason")))

    def run() -> None:
        model.during = lambda: None  # the summary that follows makes no report
        clock.now += 1
        model.tell(SummaryProgress("reading", 1, 3))
        look()
        clock.now += 0.01
        model.tell(SummaryProgress("writing", 1, 3))
        end()
        timed.append(bridge._progress_timer.isActive())
        clock.now += 1
        bridge._progress_timer.timeout.emit()
        look()
        model.tell(SummaryProgress("combining", 2, 3))
        timed.append(bridge._progress_timer.isActive())
        look()

    model.during = run
    bridge.summarize()
    ended = ("", -1.0, "finishing" if ends == "replace" else "")
    assert seen == [("reading", 2.0, ""), ended, ended]
    assert timed == [False, False]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_new_reason_is_told_while_the_summary_still_waits(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The load it waited for fails: its state stays, its reason does not.

    Mutation caught: the reason told only when the summary's state changes.
    """
    bridge, factory, _ = _blocked("loading", models_root, monkeypatch, tmp_path)
    _open(bridge, _documents(tmp_path)[0])
    reasons = [_progress(bridge)["reason"]]
    _ = bridge.summaryProgressChanged.connect(lambda: reasons.append(_progress(bridge)["reason"]))
    states = _states(bridge)
    factory.failing[_A] = RuntimeError("no")
    factory.gates[_A].set()
    _settle(bridge)
    assert reasons == ["model-loading", "model-failed"]
    assert set(states) <= {"queued"}


@contextlib.contextmanager
def _window(app: QGuiApplication, bridge: ConsoleBridge) -> Generator[QQuickWindow, None, None]:
    """The production window on ``bridge``."""
    engine, _ = create_engine(app, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    try:
        yield window
    finally:
        # The engine and its window go while the bridge their bindings read is alive.
        shiboken6.delete(engine)


def _pane_buttons(window: QQuickWindow) -> dict[str, QQuickItem]:
    """The waiting pane's own buttons that take a click, by their action."""
    return {
        item.objectName().removeprefix("queuedAction_"): item
        for item in _items_under(_summary_screen(window))
        if item.objectName().startswith("queuedAction_") and item.isVisible() and item.isEnabled()
    }


def _pane_offers(bridge: ConsoleBridge) -> list[tuple[str, str]]:
    """The ids and arguments of the waiting pane's actions."""
    actions = cast("list[dict[str, str]]", _progress(bridge)["actions"])
    return [(action["id"], action["arg"]) for action in actions]


def _strip_buttons(window: QQuickWindow) -> set[str]:
    """The model strip's buttons on show, by object name."""
    return {
        item.objectName()
        for item in _items_under(_summary_screen(window))
        if item.objectName().startswith(("acq", "manualRoute")) and item.isVisible()
    }


@pytest.mark.parametrize(
    ("case", "offers", "strip"),
    [
        ("raises", [("use-model", _A), _CHOOSE], set[str]()),
        ("damaged", [("repair-model", _B), ("use-model", _A), _CHOOSE], set[str]()),
        ("memory", [("open-config", "")], set[str]()),
        ("refused", [_CHOOSE], set[str]()),
        ("absent", [_CHOOSE], {"acqDownload", "acqUseFile"}),
    ],
)
def test_failed_load_pane_offers_actions(
    case: str,
    offers: list[tuple[str, str]],
    strip: set[str],
    qapp: QGuiApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pane of a waiting summary leads on by itself, and repeats nothing of the strip above it.

    Mutation caught: the actions read from the problem on show, which a dismiss
    empties; a second Download beside the strip's; a button that reaches no slot.
    """
    root = _install(monkeypatch, active=_B, absent=[_small()])
    errors: dict[str, BaseException] = {
        "memory": MemoryError(),
        "refused": IncompatibleModelError("context_too_short"),
    }
    if case == "damaged":
        _damage(root)
    if case == "absent":
        _save_active("test-model-small")
    bridge = make_bridge(_failing({_B: errors.get(case, ValueError(_QUOTED))}))
    hold_document(bridge)
    bridge.summarize()
    bridge.dismissIssue()
    assert _issue(bridge) == {}
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))

    assert _pane_offers(bridge) == offers
    with _window(qapp, bridge) as window:
        _ = window.grabWindow()
        buttons = _pane_buttons(window)
        texts = _shown_texts(_summary_screen(window))
        _LOG.info("%s: pane %s, strip %s", case, list(buttons), _strip_buttons(window))
        assert list(buttons) == [action for action, _ in offers]
        assert _strip_buttons(window) == strip
        assert any("starts by itself" in text for text in texts) is (case == "absent")
        action = offers[0][0]
        _ = _evaluate(buttons[action], "clicked()")
        config = cast("object", window.property("activeScreen")) == "config"

    assert config is (action in {"choose-model", "open-config"})
    if action == "use-model":
        assert (_state(bridge)[1], _pane_offers(bridge)) == ("ready", [])
        assert _summary(bridge) != {}
    assert calls == ([_B] if action == "repair-model" else [])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("case", "op", "title"),
    [
        ("download", "network", "The model could not be downloaded"),
        ("offline", "offline", "The model could not be downloaded"),
        ("repair", "in_use", "The model file could not be repaired"),
        ("import", "source", "The model file could not be added"),
        ("import-swap", "in_use", "The model file could not be added"),
        ("no-model", "incompatible", "The model file could not be added"),
    ],
)
def test_a_failed_job_says_what_failed_and_how_to_go_on(
    case: str, op: ErrorKind, title: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The words fit the job and carry its reason; only what can be fetched again is offered.

    Mutation caught: a retry for an import, whose slot would find nothing to
    download, or with downloads turned off; one title for all three jobs.
    """
    root = _install(monkeypatch, active=_A, absent=[_small()])
    entry = _entry(_B, seed=1)
    reason = "not_gguf" if op == "incompatible" else ""
    fail = _fail(AcquisitionError(op, reason=reason))

    def raising(*_args: object, **_kwargs: object) -> NoReturn:
        _ = fail(_ignore_progress)
        raise AssertionError

    def copied(*_args: object, **_kwargs: object) -> tuple[Path, ModelConfig]:
        return tmp_path / "copy", entry

    bridge = make_bridge(FakeFactory())
    offered = [("open-config", "")]
    if case in {"download", "offline"}:
        _ = _stub_download(monkeypatch, fail)
        bridge.beginDownload("test-model-small")
        if case == "download":
            offered.insert(0, ("retry-download", "test-model-small"))
    elif case == "repair":
        _ = root.write_damaged(entry)
        part = _stub_download(monkeypatch, lambda _post: root.write_partial(entry, 1))
        monkeypatch.setattr(bridge_mod, "swap_in", raising)
        bridge.beginDownload(_B)
        offered.insert(0, ("retry-download", _B))
        assert part == [_B]
    else:
        if case == "import-swap":
            monkeypatch.setattr(bridge_mod, "import_file", copied)
            monkeypatch.setattr(bridge_mod, "swap_in", raising)
        else:
            monkeypatch.setattr(bridge_mod, "import_file", raising)
        bridge.importModelFile(_file_url(_source(tmp_path, b"x")))

    issue, detail = _issue(bridge), str(_issue(bridge).get("detail"))
    _LOG.info("%s: %s", case, issue)
    assert (issue["kind"], issue["title"], _offered(bridge)) == ("download-failed", title, offered)
    assert detail
    if case != "no-model":
        words = bridge_mod._error_text(op) if op != "network" else "Could not reach"
        assert words in detail
    if case == "download":
        info = cast("dict[str, object]", bridge.property("downloadInfo"))
        assert "Name test-model-small" in detail
        assert info["state"] in {"failed", "verified"}


def _ignore_progress(_progress: TransferProgress) -> None:
    """Take a transfer's report and do nothing."""


def test_a_failed_download_is_tried_again_from_its_notice(
    qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The button starts the same transfer over, and the notice goes as it starts.

    Mutation caught: a button that carries no model; a notice that outlives the retry.
    """
    root = _install(monkeypatch, active="test-model-small", absent=[_small()])
    bridge = make_bridge(FakeFactory())
    during: list[object] = []

    def arrive(_on_progress: Callable[[TransferProgress], None]) -> Path:
        during.append(_kind(bridge))
        return root.write_verified(_small())

    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge.beginDownload("test-model-small")
    assert _kind(bridge) == "download-failed"
    again = _stub_download(monkeypatch, arrive)
    with _window(qapp, bridge) as window:
        (button,) = [
            item
            for item in _items_under(_banner(window))
            if item.objectName() == "issueAction_retry-download"
        ]
        _ = _evaluate(button, "clicked()")

    assert (calls, again) == (["test-model-small"], ["test-model-small"])
    assert (during, _kind(bridge)) == ([None], None)


@pytest.mark.usefixtures("qapp")
def test_a_failed_download_ends_once_its_file_is_good(monkeypatch: pytest.MonkeyPatch) -> None:
    """The file got here another way, so nothing is missing; another model in use ends nothing.

    Mutation caught: a notice that only a new transfer ends; one that any
    listing ends, while its model is still absent.
    """
    entry = _entry("test-model-small", seed=2)
    root = _install(monkeypatch, active=_A, absent=[entry])
    bridge = make_bridge(FakeFactory())
    _ = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge.beginDownload(entry.id)
    kinds = [_kind(bridge)]
    bridge.refreshModels()
    kinds.append(_kind(bridge))
    _ = root.write_verified(entry)
    bridge.refreshModels()
    assert (kinds, _kind(bridge)) == (["download-failed"] * 2, None)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("way", ["the file comes back", "another model is chosen"])
def test_a_failed_download_ends_once_a_model_is_ready(
    monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """With a model in use the summaries go on, so the notice has nothing left to ask for.

    Mutation caught: a load that leaves the notice of a named model alone.
    """
    root = _install(monkeypatch, active=_A)
    path = root.file(_entry(_A))
    aside = path.rename(path.with_suffix(".aside"))
    bridge = make_bridge(FakeFactory())
    _ = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge.beginDownload(_A)
    failed = _kind(bridge)
    if way == "the file comes back":
        _ = aside.rename(path)
        bridge.checkModel()
    else:
        bridge.selectModel(_B)
    assert failed == "download-failed"
    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})


@pytest.mark.usefixtures("qapp")
def test_a_failed_import_outlives_a_look_at_the_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The files that are there say nothing about the one that could not be added.

    Mutation caught: the notice ended by a good file it is not about.
    """
    _ = _install(monkeypatch, active=_A)
    bridge = make_bridge(FakeFactory())
    error = AcquisitionError("disk")

    def refused(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(bridge_mod, "import_file", refused)
    bridge.importModelFile(_file_url(_source(tmp_path, b"x")))
    bridge.refreshModels()
    assert _kind(bridge) == "download-failed"


@pytest.mark.usefixtures("qapp")
def test_a_failed_import_outlives_the_load_of_another_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No row keeps the reason of a file that was not added, so only the notice tells it.

    Mutation caught: any model that becomes ready taking the notice with it.
    """
    _ = _install(monkeypatch, active=_A)
    factory = FakeFactory()
    bridge = make_bridge(factory)
    error = AcquisitionError("disk")

    def refused(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(bridge_mod, "import_file", refused)
    bridge.importModelFile(_file_url(_source(tmp_path, b"x")))
    bridge.setGpuMode("off")
    assert (factory.builds, bridge.property("modelState")) == ([_A, _A], "ready")
    assert _kind(bridge) == "download-failed"


@pytest.mark.usefixtures("qapp")
def test_a_failed_download_is_of_the_folder_it_was_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A retry would fetch into another folder than the one the notice is about.

    Mutation caught: the notice kept, though the download's failure is forgotten.
    """
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    bridge = make_bridge(FakeFactory())
    _ = _stub_download(monkeypatch, _fail(AcquisitionError("disk")))
    bridge.beginDownload("test-model-small")
    assert _kind(bridge) == "download-failed"
    new = tmp_path / "new"
    new.mkdir()
    _ = ModelsRoot(new, monkeypatch).write_verified(_entry(_A))
    bridge.setModelsDir(str(new))
    assert (bridge.property("modelState"), _issue(bridge)) == ("ready", {})


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("way", ["here", "elsewhere"])
def test_a_failed_remove_ends_once_the_file_is_gone(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, way: str
) -> None:
    """A second try, or a delete outside the app, does what the notice said could not be done.

    Mutation caught: a notice only Dismiss ends; one that ends while the file is still there.
    """
    entries = _three(models_root)
    bridge = make_bridge(GatedFactory())
    monkeypatch.setattr(bridge_mod, "remove_model", _unreadable)
    bridge.removeModel(_B)
    monkeypatch.setattr(bridge_mod, "remove_model", remove_model)
    kinds = [_kind(bridge)]
    bridge.removeModel(_C)
    kinds.append(_kind(bridge))
    if way == "here":
        bridge.removeModel(_B)
    else:
        models_root.file(entries[_B]).unlink()
        bridge.refreshModels()
    gone = [not models_root.file(entries[key]).exists() for key in (_B, _C)]
    assert (kinds, gone) == (["model-remove-failed"] * 2, [True, True])
    assert _issue(bridge) == {}


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_remove_that_waits_says_so(models_root: ModelsRoot) -> None:
    """Nothing is wrong yet, so a passing message tells it; the file goes once the summary ends."""
    entries = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    toasts = QSignalSpy(bridge.toast)
    let_go = _hold_summary(bridge, factory)

    bridge.removeModel(_B)
    waiting = (models_root.file(entries[_B]).exists(), toasts.count())
    let_go.set()
    _settle(bridge)

    assert waiting == (True, 1)
    assert entries[_B].filename in str(cast("list[object]", toasts.at(0))[0])
    assert not models_root.file(entries[_B]).exists()
    bridge.removeModel(_C)
    _settle(bridge)
    assert (toasts.count(), _issue(bridge)) == (1, {})


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
@pytest.mark.usefixtures("qapp")
def test_a_refused_remove_says_why(models_root: ModelsRoot) -> None:
    """A link to the loaded model's file looks free in the list, so the refusal needs words."""
    entries = _three(models_root)
    link = models_root.path / "linked.gguf"
    link.symlink_to(models_root.file(entries[_A]))
    bridge = make_bridge(GatedFactory())

    bridge.removeModel(str(link))

    issue = _issue(bridge)
    assert (issue["kind"], link.is_symlink()) == ("model-remove-failed", True)
    assert "linked.gguf" in str(issue["detail"])
    assert "using" in str(issue["detail"])


@pytest.mark.parametrize(
    ("parts", "said"),
    [
        ((1, 3), "1 of 3 parts could not be summarized"),
        ((3, 3), "None of the 3 parts"),
        ((1, 1), "The document could not be summarized into points"),
        ((0, 3), ""),
    ],
)
def test_missing_parts_are_told_on_the_summary_screen(
    parts: tuple[int, int], said: str, screen: tuple[ConsoleBridge, _Scripted, QQuickItem]
) -> None:
    """The window that shows a summary with gaps says so in words, beside that summary.

    Mutation caught: the count dropped on its way to the screen; a plain
    summary, whose every part failed, said to miss only some.
    """
    bridge, model, item = screen
    model.parts = parts
    hold_document(bridge)
    bridge.summarize()
    _settle(bridge)

    window = item.window()
    assert isinstance(window, QQuickWindow)
    _ = window.grabWindow()
    told = [text for text in _shown_texts(_banner(window)) if said and said in text]
    _LOG.info("%s: %s", parts, told)
    assert "LEAD of text" in _shown_texts(item)
    assert (len(told), _kind(bridge)) == ((1, "parts-failed") if said else (0, None))


@pytest.mark.usefixtures("qapp")
def test_the_missing_parts_told_are_those_of_the_summary_on_show(tmp_path: Path) -> None:
    """Another type's summary has its own gaps; the next result and another document end the notice.

    Mutation caught: going back to a summary with gaps without a word about them.
    """
    first, second = _documents(tmp_path)
    bridge, model = _scripted()
    model.parts = (1, 3)
    bridge.loadDocument(str(first))
    kinds = [_kind(bridge)]
    model.parts = (0, 3)
    for summary_type in ("structured", "detailed", "structured", "detailed"):
        bridge.setSummaryType(summary_type)
        kinds.append(_kind(bridge))
    bridge.loadDocument(str(second))
    kinds.append(_kind(bridge))
    gaps = "parts-failed"
    assert (model.calls, kinds) == (3, [gaps, None, gaps, None, gaps, None])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("kind", ["parts-failed", "summary-failed"])
def test_a_summary_asked_for_ends_what_was_said_of_the_last_one(kind: str) -> None:
    """The notice is gone while the next summary runs, and stays gone when that is stopped.

    Mutation caught: a notice only a finished summary ends, over a pane that has none.
    """
    bridge, model = _scripted()
    hold_document(bridge)
    model.parts = (1, 3)
    if kind == "summary-failed":
        model.during = _broken
    bridge.summarize()
    during: list[object] = [_kind(bridge)]

    def stop() -> None:
        during.append(_kind(bridge))
        bridge.cancelSummarize()

    model.during, model.stops = stop, True
    if kind == "summary-failed":
        bridge.summarize()
    else:
        bridge.setSummaryType("brief")
    assert (during, _issue(bridge), _read(bridge, "summaryState")) == ([kind, None], {}, "stopped")


@pytest.mark.usefixtures("qapp")
def test_missing_parts_are_told_with_an_older_summary_on_show() -> None:
    """Back at a type whose summary is of another language, the gaps are still that one's.

    Mutation caught: the notice raised again only for a summary that is current.
    """
    bridge, model = _scripted()
    hold_document(bridge)
    model.parts = (1, 3)
    bridge.summarize()
    model.parts = (0, 3)
    bridge.setSummaryType("brief")
    bridge.setOutputLanguage("French")
    during: list[object] = [_kind(bridge)]
    model.during = lambda: during.append(_kind(bridge))
    bridge.setSummaryType("detailed")
    assert (during, _kind(bridge)) == ([None, "parts-failed"], None)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("ends", ["save", "document"])
def test_a_failed_save_is_told_until_one_works(
    ends: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The notice names the file and its log line quotes nothing; a save that works ends it.

    So does another document, since the summary to save went with the old one.
    Mutation caught: the unforeseen-error notice, with no way to save elsewhere.
    """
    first, second = _documents(tmp_path)
    bridge, _ = _scripted(synchronous=False)
    caplog.set_level(logging.DEBUG)
    bridge.loadDocument(str(first))
    _settle(bridge)
    bridge.saveSummary(str(tmp_path / "gone" / "summary.txt"))
    _settle(bridge)
    issue = _issue(bridge)

    assert (issue["kind"], _offered(bridge)) == ("save-failed", [("save-elsewhere", "")])
    assert str(issue["detail"]).startswith("summary.txt: ")
    assert failure_text("FileNotFoundError") in str(issue["detail"])
    assert str(tmp_path / "gone") not in _logged(caplog)
    if ends == "save":
        bridge.saveSummary(str(tmp_path / "summary.txt"))
    else:
        bridge.loadDocument(str(second))
    _settle(bridge)
    assert _issue(bridge) == {}


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("on_show", ["another type", "another document", "nothing yet"])
def test_save_elsewhere_is_for_the_summary_whose_save_failed(
    on_show: str, models_root: ModelsRoot, tmp_path: Path
) -> None:
    """Its notice's button saves that very one; saving what is on show leaves the notice up.

    Mutation caught: the summary on show offered under the failed one's notice;
    the notice ended by another document's save.
    """
    _ = _three(models_root)
    factory = GatedFactory()
    first, second = _documents(tmp_path)
    bridge = _opened(factory, first)
    gone = str(tmp_path / "gone" / "x.txt")
    if on_show == "another type":
        bridge.saveSummary(gone)
        wait_until(lambda: _kind(bridge) == "save-failed", "the save failed")
        bridge.setSummaryType("brief")
        _settle(bridge)
    else:
        _ = bridge.beginSave("txt")
        if on_show == "nothing yet":
            factory.models[-1].let_go.clear()
        bridge.loadDocument(str(second))
        wait_until(lambda: _read(bridge, "docState") == "ready", "the second read")
        if on_show == "another document":
            _settle(bridge)
        bridge.saveSummary(gone, "txt")
        wait_until(lambda: _kind(bridge) == "save-failed", "the save failed")
    if on_show != "nothing yet":
        bridge.saveSummary(str(tmp_path / "shown.txt"))
        wait_until((tmp_path / "shown.txt").exists, "the one on show is saved")
        _settle(bridge)
    kept = _kind(bridge)
    proposed = bridge.beginSave("md", "failed")
    bridge.saveSummary(str(tmp_path / "rescued.md"), "md")
    wait_until(lambda: _kind(bridge) is None, "the save ended the notice")
    factory.models[-1].let_go.set()
    _settle(bridge)

    assert (kept, proposed.rpartition("/")[2]) == ("save-failed", "first.txt.detailed.md")
    assert (tmp_path / "rescued.md").read_text(encoding="utf-8").startswith("# first")


@pytest.mark.usefixtures("qapp")
def test_an_answer_of_only_reasoning_has_its_own_words(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The user reads what the model did and what to do; the log keeps the class."""
    caplog.set_level(logging.DEBUG)

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise ThinkingOutputError(_QUOTED)

    monkeypatch.setattr(_Scripted, "summarize_structured", fail)
    bridge, _ = _scripted()
    hold_document(bridge)
    bridge.summarize()

    issue = _issue(bridge)
    assert issue["kind"] == "summary-failed"
    assert issue["title"] == "This model wrote its reasoning instead of a summary"
    assert issue["detail"] == "Try again, or choose another model in Config."
    assert "ThinkingOutputError" in _logged(caplog)
    assert _QUOTED not in _logged(caplog)


def test_summarize_again_does_what_the_footer_button_does(
    screen: tuple[ConsoleBridge, _Scripted, QQuickItem],
) -> None:
    """After a failed Regenerate it asks for a new wording again; with no summary, for a plain one.

    Mutation caught: a plain summary asked for each time, which would only
    write the text already on show once more.
    """
    bridge, model, item = screen
    window = item.window()
    hold_document(bridge)

    def press() -> None:
        assert _kind(bridge) == "summary-failed"
        assert _evaluate(window, 'runIssueAction("summarize-again", "")') is True
        _settle(bridge)

    model.during = _broken
    bridge.summarize()
    _settle(bridge)
    model.during = lambda: None
    press()
    model.during = _broken
    bridge.regenerate()
    _settle(bridge)
    model.during = lambda: None
    press()
    assert model.seeds == [0, 0, 1, 2]


@pytest.mark.parametrize("file", ["absent", "partial", "damaged", "failed"])
def test_without_an_engine_nothing_offers_a_download(
    file: str, qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No summary can ever run here, so no button asks for gigabytes, and a click fetches none.

    Mutation caught: the strip's Download, Resume, Retry or address kept; a
    repair or download among the actions of a notice or of the waiting pane.
    """
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    entry = _entry(_A)
    root.use_catalog(entry)
    _save_active(_A)
    if file == "partial":
        _ = root.write_partial(entry, 1)
    if file == "damaged":
        _ = root.write_damaged(entry)
    monkeypatch.setattr(native, "select_native", _no_engine)
    bridge = ConsoleBridge(
        summarizer_factory=FakeFactory(), synchronous=True, hardware_probe=_REAL_PROBE
    )
    bridge.start_up()
    if file == "failed":
        monkeypatch.setattr(bridge_mod, "import_file", _import_broken)
        bridge.importModelFile(_file_url(_source(tmp_path, b"x")))
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    hold_document(bridge)
    bridge.summarize()
    bridge.dismissIssue()

    with _window(qapp, bridge) as window:
        _ = window.grabWindow()
        strip, texts = _strip_buttons(window), _shown_texts(_summary_screen(window))
    info = cast("dict[str, object]", bridge.property("downloadInfo"))
    _LOG.info("%s: strip %s, pane %s", file, strip, _pane_offers(bridge))
    assert strip.isdisjoint({"acqDownload", "acqResume", "acqRetry", "manualRoute"})
    assert strip.isdisjoint({"acqUrl", "acqSize", "acqSha256"})
    assert (info["allowed"], bridge.property("modelDownloadable")) == (False, False)
    assert _pane_offers(bridge) == [("open-log-folder", "")]
    assert any("engine could not start" in text for text in texts)

    bridge.dismissIssue()
    bridge.beginDownload(_A)
    assert (calls, _kind(bridge)) == ([], "engine-unavailable")
    empty = tmp_path / "empty"
    empty.mkdir()
    bridge.setModelsDir(str(empty))
    assert {"download-model", "retry-download", "repair-model"}.isdisjoint(
        action for action, _ in _offered(bridge)
    )


@pytest.mark.parametrize("case", ["read", "offline", "retired", "verify too", "still held"])
def test_retry_of_an_unread_model_file_reads_it_again(
    case: str, qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model file its check could not read is on disk: the strip's Retry reads it, fetching none.

    Mutation caught: a Retry that looks for a download and finds none; one that
    needs a server, or a model still on offer, to read a local file; the
    failure of a Verify in between left on show beside a loaded model.
    """
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    entry = model_entry(_A, retired=case == "retired")
    root.use_catalog(entry, _small())
    _ = root.write_unchecked(entry)
    _save_active(_A)
    whole = acquisition._hash_file
    monkeypatch.setattr(acquisition, "_hash_file", _unreadable)
    monkeypatch.setattr(bridge_mod, "is_offline", lambda: case == "offline")
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    factory = FakeFactory()
    bridge = make_bridge(factory)
    if case == "verify too":
        bridge.verifyModel()
    hold_document(bridge)
    bridge.summarize()

    with _window(qapp, bridge) as window:
        _ = window.grabWindow()
        retry = _button(_summary_screen(window), "Retry")
        before = (_state(bridge)[1], retry.isVisible(), retry.isEnabled(), len(factory.builds))
        if case != "still held":
            monkeypatch.setattr(acquisition, "_hash_file", whole)
        _ = _evaluate(retry, "clicked()")
        _settle(bridge)
        again = retry.isVisible() and retry.isEnabled()
    info = cast("dict[str, object]", bridge.property("downloadInfo"))
    after = (_state(bridge)[1], info["state"], _summary(bridge) != {}, factory.builds, again)
    _LOG.info("%s: %s -> %s, transfers %s", case, before, after, calls)
    assert before == ("failed", True, True, 0)
    if case == "still held":
        assert after == ("failed", "failed", False, [], True)
        assert _kind(bridge) == "model-load-failed"
    else:
        assert after == ("ready", "verified", True, [_A], False)
    assert calls == []


@pytest.mark.parametrize("file", ["never here", "gone since"])
def test_retry_of_a_failed_transfer_transfers(
    file: str, qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no file on disk there is nothing to read: Retry fetches, as it says.

    Mutation caught: a file its check could not read, deleted since, read again
    in place of fetched.
    """
    entry = _entry("test-model-new", seed=2)
    root = _install(monkeypatch, active=entry.id, absent=[entry])
    if file == "gone since":
        _ = root.write_unchecked(entry)
        monkeypatch.setattr(acquisition, "_hash_file", _unreadable)
    calls = _stub_download(monkeypatch, _fail(AcquisitionError("network")))
    bridge = make_bridge(FakeFactory())
    root.file(entry).unlink(missing_ok=True)
    bridge.beginDownload(entry.id)
    _settle(bridge)
    hold_document(bridge)
    bridge.summarize()
    with _window(qapp, bridge) as window:
        _ = window.grabWindow()
        _ = _evaluate(_button(_summary_screen(window), "Retry"), "clicked()")
        _settle(bridge)
    assert calls == [entry.id] * 2


def _import_broken(*_args: object, **_kwargs: object) -> NoReturn:
    kind = "source"
    raise AcquisitionError(kind)


@pytest.mark.usefixtures("qapp")
def test_a_refused_folder_change_says_why(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The notice's folder buttons answer a click even when the folder has to stay.

    Mutation caught: a refusal only the log knows of; a second click on a
    download that is running answered by nothing.
    """
    _ = _install(monkeypatch, active=_A, absent=[_small()])
    toasts: list[str] = []
    said: dict[str, list[str]] = {}

    def build(record: ModelRecord, plan: ComputePlan, n_ctx: int) -> _FakeSummarizer:
        if record.key == _B:
            refuse("load")
        return FakeFactory()(record, plan, n_ctx)

    bridge = make_bridge(build)
    _ = bridge.toast.connect(toasts.append)

    def refuse(case: str, url: str = "") -> None:
        toasts.clear()
        bridge.setModelsDir(url or str(tmp_path))
        said[case] = list(toasts)

    def transfer(_on_progress: Callable[[TransferProgress], None]) -> Path:
        refuse("job")
        toasts.clear()
        bridge.beginDownload("test-model-small")
        said["download"] = list(toasts)
        raise AcquisitionError(network)

    network: ErrorKind = "network"
    calls = _stub_download(monkeypatch, transfer)
    bridge.beginDownload("test-model-small")
    bridge.selectModel(_B)
    refuse("no folder", str(tmp_path / "gone"))

    _LOG.info("%s", said)
    assert [len(words) for words in said.values()] == [1, 1, 1, 1]
    assert said["job"] == said["load"] != said["no folder"]
    assert calls == ["test-model-small"]
    assert bridge.property("modelsDir") != str(tmp_path)


@pytest.mark.usefixtures("qapp")
def test_choosing_the_missing_folder_again_once_it_is_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The folder in use is chosen anew after it came back: it is read, and its model loads."""
    root = _install(monkeypatch, active=_A)
    gone = tmp_path / "gone"
    _save_models_dir(gone)
    factory = FakeFactory()
    bridge = make_bridge(factory)
    assert _kind(bridge) == "models-folder-missing"
    _ = root.path.rename(gone)

    bridge.setModelsDir(str(gone))

    assert (_issue(bridge), factory.builds) == ({}, [_A])


@pytest.mark.usefixtures("qapp")
def test_the_panes_offer_follows_the_model_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model deleted while a summary waits is not offered to it any more.

    Mutation caught: the actions told only when the failed model's state moves.
    """
    _ = _install(monkeypatch, active=_B)
    bridge = make_bridge(_failing({_B: ValueError(_QUOTED)}))
    hold_document(bridge)
    bridge.summarize()
    told = [_pane_offers(bridge)]
    _ = bridge.summaryProgressChanged.connect(lambda: told.append(_pane_offers(bridge)))
    bridge.removeModel(_A)
    assert told == [[("use-model", _A), _CHOOSE], [_CHOOSE]]


@pytest.mark.usefixtures("qapp")
def test_a_model_that_failed_is_not_offered_again(models_root: ModelsRoot) -> None:
    """Each failed model drops out of the way back, however it was asked for.

    Mutation caught: two models that both fail, each offered in place of the other.
    """
    _ = _three(models_root)
    factory = _failing({key: ValueError(_QUOTED) for key in (_A, _B, _C)})
    bridge = make_bridge(factory)
    offered = [dict(_offered(bridge)).get("use-model")]
    for key in (_B, _C):
        bridge.selectModel(key)
        offered.append(dict(_offered(bridge)).get("use-model"))
    assert offered == [_B, _C, None]
    assert all(row["lastError"] for row in _rows(bridge))


class _Ended(threading.Event):
    """A worker's end that tells ``awaited`` when someone starts to wait for it."""

    def __init__(self, awaited: threading.Event) -> None:
        super().__init__()
        self._awaited: threading.Event = awaited

    @override
    def wait(self, timeout: float | None = None) -> bool:
        self._awaited.set()
        return super().wait(timeout)


def _shut_down(bridge: ConsoleBridge, awaited: threading.Event) -> None:
    """Shut ``bridge`` down; work held by ``awaited`` goes on only once it is waited for."""
    for worker in bridge._active_workers:
        worker.finished = _Ended(awaited)
    bridge.shutdown()


def _batch_folder(tmp_path: Path) -> tuple[str, str]:
    """A folder of two documents, and one for what is written."""
    folder = tmp_path / "folder"
    folder.mkdir()
    for name in ("one", "two"):
        _ = (folder / f"{name}.txt").write_text(name.upper(), encoding="utf-8")
    return str(folder), str(tmp_path / "out")


@pytest.mark.usefixtures("qapp")
def test_a_word_file_that_is_no_zip_is_called_damaged(tmp_path: Path) -> None:
    """A single document and a Batch row say it alike, and neither shrugs.

    Mutation caught: ``PackageNotFoundError`` left to the words for anything unforeseen.
    """
    folder, out = _batch_folder(tmp_path)
    broken = tmp_path / "folder" / "broken.docx"
    _ = broken.write_bytes(b"not a zip")
    bridge, _ = _scripted()
    damaged = "The document file is damaged"

    bridge.loadDocument(str(broken))
    issue = _issue(bridge)
    bridge.batchProcess(folder, out, {})

    assert issue["kind"] == "file-unreadable"
    assert damaged in str(issue["detail"])
    rows = [(row["name"], row["status"], row["reason"]) for row in bridge._batch_rows]
    assert rows[0] == ("broken.docx", "FAILED", damaged)
    assert _batch_states(bridge)[1:] == ["DONE", "DONE"]


def _batch_states(bridge: ConsoleBridge) -> list[object]:
    return [row["status"] for row in bridge._batch_rows]


def _hold_load(
    monkeypatch: pytest.MonkeyPatch, factory: GatedFactory, awaited: threading.Event
) -> ConsoleBridge:
    """A bridge whose first load is warming its model up until ``awaited``."""

    def warm_up(model: GatedModel) -> None:
        assert awaited.wait(WAIT_S)
        model.log.append(f"warmed {model.key}")

    monkeypatch.setattr(GatedModel, "warm_up", warm_up)
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    wait_until(lambda: _state(bridge)[1] == "preparing", "preparing")
    return bridge


def _hold_work(
    case: str,
    bridge: ConsoleBridge,
    factory: GatedFactory,
    root: ModelsRoot,
    awaited: threading.Event,
) -> None:
    """Start ``case``'s work on the loaded model; it runs until ``awaited``."""
    model, log, folder = factory.models[0], factory.log, root.path.parent

    def held(word: str) -> None:
        assert awaited.wait(WAIT_S)
        log.append(word)

    match case:
        case "summary":
            model.let_go = awaited
            hold_document(bridge)
            bridge.summarize()
            assert model.started.wait(WAIT_S)
        case "batch":
            model.let_go = awaited
            bridge.batchProcess(*_batch_folder(folder), {})
            wait_until(model.started.is_set, "in the call")
        case "save":
            hold_document(bridge)
            bridge.summarize()
            _settle(bridge)

            def export(*_args: object, **_kwargs: object) -> None:
                held("saved")

            root.monkeypatch.setattr(bridge_mod, "export_summary", export)
            bridge.saveSummary(str(folder / "saved.txt"))
        case "file":
            assert bridge.run_model_file_op(bridge._models.rows[2].path, lambda: held("moved"))
        case _:
            started = threading.Event()

            def step(_on_progress: Callable[[TransferProgress], None]) -> NoReturn:
                started.set()
                assert awaited.wait(WAIT_S)
                raise AcquisitionCancelledError

            _ = _stub_download(root.monkeypatch, step)
            bridge._models.rows[2].path.unlink()
            bridge.beginDownload(_C)
            assert started.wait(WAIT_S)


def _told_to_end(bridge: ConsoleBridge, case: str) -> bool:
    """Whether the quit reached ``case``'s work; what has no Stop only runs to its end."""
    match case:
        case "summary":
            return stop_asked(bridge)
        case "batch":
            return bridge._batch is not None and bridge._batch.cancel.is_set()
        case "transfer":
            return bridge._acq is not None and bridge._acq.cancel.is_set()
        case _:
            return bridge._quitting


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize(
    ("case", "returned"),
    [
        ("summary", [f"stopped {_A}"]),
        ("preparing", [f"warmed {_A}"]),
        ("batch", [f"stopped {_A}"]),
        ("save", ["saved"]),
        ("file", ["moved"]),
        ("transfer", []),
    ],
)
def test_shutdown_waits_for_worker_before_close(
    qapp: QGuiApplication, models_root: ModelsRoot, case: str, returned: list[str]
) -> None:
    """Closing the window tells the work to end, hides, waits for it, then frees the model.

    A model that is still loading is closed by that same quit. A transfer is
    told to stop and never waited for: here it does not end before the quit has.

    Mutation caught: the model closed before the wait, or no wait at all, which
    frees it under a running call; the flags set only once the window is gone.
    """
    _ = _three(models_root)
    factory, awaited = GatedFactory(), threading.Event()
    if case == "preparing":
        bridge = _hold_load(models_root.monkeypatch, factory, awaited)
    else:
        bridge = _started(factory)
        _hold_work(case, bridge, factory, models_root, awaited)
    log = factory.log
    log.clear()  # what is held adds nothing before it is awaited

    try:
        with _window(qapp, bridge) as window:

            def hidden() -> None:
                if _told_to_end(bridge, case):
                    log.append("told to end")
                log.append("hidden")

            _ = window.visibleChanged.connect(hidden)
            assert window.close()
            bridge.begin_quit()  # a second one changes nothing
            _shut_down(bridge, awaited)
            seen = log.copy()
            bridge.shutdown()
    finally:
        awaited.set()
    wait_until(lambda: bridge._acq is None and not bridge._active_workers, "ended")

    _LOG.info("%s: %s", case, " -> ".join(seen))
    assert seen == ["told to end", "hidden", *returned, f"close {_A}"]
    assert log.count(f"close {_A}") == 1
    assert [model.closed_in_call for model in factory.models] == [False]


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    ("ending", "states"),
    [("stops", ["PROCESSING", "QUEUED"]), ("finishes", ["PROCESSING", "QUEUED"])],
)
def test_a_batch_leaves_its_loop_at_the_quit(
    models_root: ModelsRoot, tmp_path: Path, ending: str, states: list[str]
) -> None:
    """The input the quit stopped did not fail, and the next one never starts.

    A summary that came through all the same is not written, as after any Stop.
    Mutation caught: the flag never set; a stopped input counted as failed.
    """
    _ = _three(models_root)
    factory, awaited = GatedFactory(), threading.Event()
    bridge = _started(factory)
    model = factory.models[0]
    model.let_go, model.ending = awaited, ending
    folder, out = _batch_folder(tmp_path)
    bridge.batchProcess(folder, out, {})
    wait_until(model.started.is_set, "in the call")

    try:
        _shut_down(bridge, awaited)
    finally:
        awaited.set()

    assert (_batch_states(bridge), model.texts) == (states, ["ONE"])
    assert len(list((tmp_path / "out").iterdir())) == states.count("DONE")
    assert (bridge._batch, model.closed) == (None, True)


@pytest.mark.usefixtures("qapp")
def test_a_batch_that_breaks_is_over(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nothing of it runs any more, so nothing of it is left to stop.

    Mutation caught: a broken batch that counts as running for good.
    """
    _ = models_root.install_verified()
    bridge = make_bridge(FakeFactory())
    _break_batch(monkeypatch, bridge, _documents(tmp_path)[0])
    assert (_kind(bridge), bridge._batch) == ("uncaught", None)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_quit_during_a_batchs_reload_ends_the_batch_there(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The card failed and the model loads again on the processor; the batch never goes on.

    Mutation caught: a wait for the leg the quit dropped, which never ends; the
    reloaded model left open.
    """
    _ = _three(models_root)
    factory, awaited = GatedFactory(), threading.Event()
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    wait_until(lambda: _state(bridge)[1] == "ready", "loaded")

    def card_lost(*_args: object, **_kwargs: object) -> NoReturn:
        raise RuntimeError(_CARD_LOST)

    monkeypatch.setattr(factory.models[0], "summarize_structured", card_lost)
    factory.gates[_A] = awaited
    bridge.batchProcess(*_batch_folder(tmp_path), {})
    wait_until(lambda: len(factory.builds) == 2, "reloading")
    batch = bridge._batch
    assert batch is not None

    try:
        _shut_down(bridge, awaited)
    finally:
        awaited.set()

    assert batch.cancel.is_set()
    assert _batch_states(bridge) == ["QUEUED", "QUEUED"]
    assert [(model.closed, model.texts) for model in factory.models] == [(True, [])] * 2


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("waits", ["load", "remove", "summary"])
def test_what_waits_at_the_quit_never_starts(
    models_root: ModelsRoot, tmp_path: Path, waits: str
) -> None:
    """A load, a delete and a summary behind the running one are dropped; the quit ends.

    Mutation caught: a request handed the slot by the results the quit delivers.
    """
    _ = _three(models_root)
    factory, awaited = GatedFactory(), threading.Event()
    bridge = _started(factory)
    model, removable = factory.models[0], bridge._models.rows[2]
    model.let_go = awaited
    hold_document(bridge)
    bridge.summarize()
    assert model.started.wait(WAIT_S)
    match waits:
        case "load":
            bridge.selectModel(_B)
        case "remove":
            bridge.removeModel(removable.key)
        case _:
            _open(bridge, _documents(tmp_path)[0])
            assert _read(bridge, "summaryState") == "queued"

    try:
        _shut_down(bridge, awaited)
    finally:
        awaited.set()

    assert (factory.builds, _calls(factory)) == ([_A], [(_A, "text")])
    assert removable.path.is_file()
    assert model.closed


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_quit_during_a_repairs_first_move_starts_no_transfer(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The move ends and is waited for; the download that follows it would only be cut off.

    Mutation caught: a connection opened by a result the quit delivered.
    """
    entries = _three(models_root)
    bridge = _started(GatedFactory())
    _ = models_root.write_damaged(entries[_C])
    calls = _stub_download(monkeypatch, _fail(AcquisitionCancelledError()))
    moving, awaited, moved = threading.Event(), threading.Event(), threading.Event()

    def adopt(*_args: object) -> None:
        moving.set()
        assert awaited.wait(WAIT_S)
        moved.set()

    monkeypatch.setattr(bridge_mod, "_adopt", adopt)
    bridge.refreshModels()
    _settle(bridge)
    bridge.beginDownload(_C)
    assert moving.wait(WAIT_S)

    try:
        _shut_down(bridge, awaited)
        ended = moved.is_set()
    finally:
        awaited.set()

    assert (ended, calls, _read(bridge, "networkActive")) == (True, [], False)
