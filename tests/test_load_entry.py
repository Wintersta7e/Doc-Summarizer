# SPDX-License-Identifier: MIT
"""Tests for the bridge's one load entry point: ``request_load`` and its queue.

Every model build goes through one serialized job: a request for what is
already loaded or loading is a no-op, a request while the slot is held waits
for it, the old model is freed before the new one is built and never while a
call runs, and a file operation on a file being loaded is refused.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.model_manager import DEFAULT_MODEL, ModelRecord, build_model_record
from docsummarizer.settings import load_settings
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge, LoadError
from tests.gguf_writer import install_model, write_model_gguf
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import StructuredSummary, SummaryProgress

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


class _Model(_FakeSummarizer):
    """A built model that logs its close and whether a call was running then."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log: list[str] = log
        self.in_call: bool = False
        self.closed_in_call: bool | None = None
        self.during_call: Callable[[], None] = lambda: None

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        self.in_call = True
        try:
            self.during_call()
            return super().summarize_structured(
                text,
                summary_type,
                should_cancel=should_cancel,
                language=language,
                on_progress=on_progress,
            )
        finally:
            self.in_call = False

    @override
    def close(self) -> None:
        self.closed_in_call = self.in_call
        self.log.append("close")
        super().close()


class _Factory:
    """Counts builds and the models alive at each, or raises ``error``."""

    def __init__(self) -> None:
        self.log: list[str] = []
        self.models: list[_Model] = []
        self.live_at_build: list[int] = []
        self.error: BaseException | None = None
        self.during_build: Callable[[], None] = lambda: None

    @property
    def builds(self) -> int:
        return self.log.count("build")

    def __call__(self, _record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> _Model:
        self.live_at_build.append(sum(not model.closed for model in self.models))
        self.log.append("build")
        self.during_build()
        if self.error is not None:
            raise self.error
        model = _Model(self.log)
        self.models.append(model)
        return model


def _bridge(factory: _Factory) -> ConsoleBridge:
    return ConsoleBridge(summarizer_factory=factory, synchronous=True)


def _record() -> ModelRecord:
    return build_model_record(install_model(), DEFAULT_MODEL)


def _phases(bridge: ConsoleBridge) -> list[str]:
    """``load_phase`` at each ``modelReadyChanged``, repeats collapsed."""
    phases: list[str] = []

    def record() -> None:
        if not phases or phases[-1] != bridge.load_phase:
            phases.append(bridge.load_phase)

    _ = bridge.modelReadyChanged.connect(record)
    return phases


@pytest.mark.usefixtures("qapp")
def test_startup_same_target_twice_builds_once() -> None:
    """Catches a load entry that rebuilds what is already loaded."""
    factory = _Factory()
    _ = install_model()  # before the bridge: the file's arrival is not a load phase
    bridge = _bridge(factory)
    phases = _phases(bridge)

    bridge.checkModel()
    bridge.checkModel()

    assert factory.builds == 1
    assert phases == ["building", "idle"]
    assert bridge.property("modelReady") is True
    assert bridge.load_error is None


@pytest.mark.usefixtures("qapp")
def test_startup_without_file_builds_nothing() -> None:
    factory = _Factory()
    bridge = _bridge(factory)

    bridge.checkModel()

    assert factory.builds == 0
    assert bridge.load_phase == "idle"
    assert bridge.load_error is None
    assert bridge.property("modelReady") is False


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("boom"), ("load-failed", "boom")),
        (RuntimeError(), ("load-failed", "RuntimeError")),
        (MemoryError("no room"), ("out-of-memory", "no room")),
        (IncompatibleModelError("context_too_short"), ("refused", "context_too_short")),
    ],
)
def test_failed_build_sets_error_before_on_failed(
    error: BaseException, expected: LoadError
) -> None:
    """Catches a failure that reaches its caller before the bridge records it."""
    factory = _Factory()
    factory.error = error
    bridge = _bridge(factory)
    record = _record()
    phases = _phases(bridge)
    seen: list[tuple[str, LoadError | None, LoadError, object]] = []

    def on_failed(failure: LoadError) -> None:
        seen.append((bridge.load_phase, bridge.load_error, failure, bridge.property("busy")))

    bridge.request_load(record, "switch", on_failed=on_failed)

    assert seen == [("idle", expected, expected, True)]
    assert phases == ["building", "idle"]
    assert bridge.busy is False
    assert bridge.property("modelReady") is False


@pytest.mark.usefixtures("qapp")
def test_refused_record_never_reaches_the_factory() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    path = install_model()
    with path.open("r+b") as stream:
        _ = stream.truncate(path.stat().st_size - 1)
    failures: list[LoadError] = []

    bridge.request_load(
        build_model_record(path, DEFAULT_MODEL), "switch", on_failed=failures.append
    )

    assert failures == [("refused", "incomplete")]
    assert bridge.load_error == ("refused", "incomplete")
    assert factory.builds == 0


@pytest.mark.usefixtures("qapp")
def test_startup_still_reports_load_complete() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    spy = QSignalSpy(bridge.loadComplete)
    _ = install_model()

    bridge.checkModel()

    assert spy.count() == 1
    assert list(spy.at(0)) == [True, ""]


@pytest.mark.usefixtures("qapp")
def test_acquired_loads_only_when_nothing_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    def download(**_options: object) -> tuple[Path, str | None]:
        return install_model(), None

    monkeypatch.setattr(bridge_mod, "download_model", download)
    factory = _Factory()
    bridge = _bridge(factory)

    bridge.beginDownload()
    assert factory.builds == 1
    assert bridge.property("modelReady") is True

    bridge.beginDownload()
    assert factory.builds == 1


@pytest.mark.usefixtures("qapp")
def test_reload_frees_before_building() -> None:
    """Catches a reload that builds the new model while the old one still holds memory."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_model()
    bridge.checkModel()

    bridge.toggleGpu()
    bridge.setThreads(3)
    bridge.reloadModel()

    _LOG.info("log=%s live at each build=%s", factory.log, factory.live_at_build)
    assert factory.builds == 2
    assert factory.live_at_build == [0, 0]
    assert factory.log == ["build", "close", "build"]
    assert load_settings().n_threads == 3
    assert bridge.property("modelReady") is True


@pytest.mark.usefixtures("qapp")
def test_switch_frees_before_building(tmp_path: Path) -> None:
    """Catches a switch that builds the new model while the old one still holds memory."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_model()
    bridge.checkModel()
    other = build_model_record(write_model_gguf(tmp_path / "other.gguf"), None)

    bridge.request_load(other, "switch")

    assert factory.live_at_build == [0, 0]
    assert factory.log == ["build", "close", "build"]


@pytest.mark.usefixtures("qapp")
def test_repeat_request_never_stops_a_running_call(tmp_path: Path) -> None:
    """Catches a request for the loaded model that stops the user's summary for nothing."""
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    bridge.checkModel()
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    stopped: list[bool] = []

    def during_call() -> None:
        bridge.request_load(record, "switch")
        stopped.append(bridge._cancel_requested)

    factory.models[0].during_call = during_call
    bridge.summarize()

    assert stopped == [False]
    assert factory.builds == 1


@pytest.mark.usefixtures("qapp")
def test_pending_load_waits_for_the_slot() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    bridge._set_busy(busy=True)  # a running summary holds the slot

    bridge.request_load(record, "graphics")
    assert factory.builds == 0
    assert bridge._cancel_requested is False

    bridge._finish("done")
    assert factory.builds == 1
    assert bridge.property("modelReady") is True


@pytest.mark.usefixtures("qapp")
def test_switch_while_the_slot_is_held_stops_the_holder() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    bridge._set_busy(busy=True)

    bridge.request_load(record, "graphics")
    bridge.request_load(None, "switch")
    assert bridge._cancel_requested is True
    assert factory.builds == 0

    bridge._finish("stopped")
    assert factory.builds == 1


@pytest.mark.usefixtures("qapp")
def test_release_never_frees_under_a_call(tmp_path: Path) -> None:
    """Catches a release that closes the model a running summary still uses."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_model()
    bridge.checkModel()
    model = factory.models[0]
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    closed_during_call: list[bool] = []

    def release() -> None:
        bridge.release_model()
        closed_during_call.append(model.closed)

    model.during_call = release
    bridge.summarize()

    assert closed_during_call == [False]
    assert model.closed is True
    assert model.closed_in_call is False
    assert bridge.property("modelReady") is False


@pytest.mark.usefixtures("qapp")
def test_file_op_refused_for_pending_target_and_unloads_loaded(tmp_path: Path) -> None:
    """Catches a refusal that returns ``True`` (or ``None``).

    The caller would then publish a success that never happened.
    """
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    ran: list[str] = []
    spies = [
        QSignalSpy(signal)
        for signal in (bridge.modelReadyChanged, bridge.downloadChanged, bridge.busyChanged)
    ]

    # Pending target: the slot is held, so the request waits.
    bridge._set_busy(busy=True)
    bridge.request_load(record, "graphics")
    workers = len(bridge._active_workers)
    before = [spy.count() for spy in spies]
    assert bridge.run_model_file_op(record.path, lambda: ran.append("op")) is False
    assert [spy.count() for spy in spies] == before
    assert len(bridge._active_workers) == workers
    assert ran == []

    # In-flight target: asked from inside the build.
    in_flight: list[bool] = []
    factory.during_build = lambda: in_flight.append(
        bridge.run_model_file_op(record.path, lambda: ran.append("op"))
    )
    bridge._finish("done")
    assert in_flight == [False]
    assert ran == []
    factory.during_build = lambda: None

    # Loaded target: unloaded first, then the op runs holding the slot.
    def op() -> None:
        factory.log.append("op")
        ran.append(f"busy={bridge.busy}")

    assert bridge.run_model_file_op(record.path, op) is True
    assert factory.log[-2:] == ["close", "op"]
    assert ran == ["busy=True"]
    assert bridge.property("modelReady") is False
    assert bridge.busy is False

    # Neither: the op runs, nothing is closed.
    bridge.checkModel()
    other = tmp_path / "other.gguf"
    assert bridge.run_model_file_op(other, lambda: ran.append("other")) is True
    assert ran[-1] == "other"
    assert factory.models[-1].closed is False


@pytest.mark.usefixtures("qapp")
def test_file_op_on_loaded_file_waits_for_a_running_call(tmp_path: Path) -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    path = install_model()
    bridge.checkModel()
    model = factory.models[0]
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    seen: list[str] = []

    def during_call() -> None:
        assert bridge.run_model_file_op(path, lambda: seen.append("op")) is True
        seen.append(f"stop={bridge._cancel_requested} closed={model.closed}")

    model.during_call = during_call
    bridge.summarize()

    assert seen == ["stop=True closed=False", "op"]
    assert model.closed_in_call is False


@pytest.mark.usefixtures("qapp")
def test_shutdown_drops_requests() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_model()

    bridge.shutdown()
    bridge.checkModel()

    assert factory.builds == 0


@pytest.mark.usefixtures("qapp")
def test_a_build_finishing_after_quit_is_closed() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    factory.during_build = bridge.shutdown
    _ = install_model()

    bridge.checkModel()

    assert factory.builds == 1
    assert factory.models[0].closed is True
    assert bridge.property("modelReady") is False
    assert bridge.load_phase == "idle"


def test_qml_never_starts_a_load() -> None:
    """Fails against a screen that calls ``bridge.checkModel()`` on entering the app."""
    files = sorted((_REPO / "src" / "docsummarizer" / "ui" / "qml" / "App").glob("*.qml"))
    files += sorted((_REPO / "scripts").glob("*.qml"))
    _LOG.info("files scanned: %d", len(files))
    assert files, "no QML files found to scan"
    hits = [
        f"{path.name}:{number}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "bridge.checkModel(" in line or "bridge.loadModel(" in line
    ]
    assert hits == []


@pytest.mark.usefixtures("qapp")
def test_bridge_slot_delta() -> None:
    meta = _bridge(_Factory()).metaObject()

    assert meta.indexOfMethod("checkModel()") == -1
    assert meta.indexOfMethod("loadModel()") == -1
