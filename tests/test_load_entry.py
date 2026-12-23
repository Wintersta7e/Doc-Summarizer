# SPDX-License-Identifier: MIT
"""Tests for the bridge's one load entry point: ``request_load`` and its queue.

Every model build goes through one serialized job: a request for what is
already loaded or loading is a no-op, a request while the slot is held waits
for it, the old model is freed before the new one is built and never while a
call runs, and a file operation on a file being loaded is refused.
"""

from __future__ import annotations

import functools
import logging
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer import hardware, non_thinking
from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.model_manager import DEFAULT_MODEL, ModelRecord, build_model_record
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge, LoadError, _SummaryRequest
from tests.acquisition_fakes import count_connections
from tests.acquisition_support import (
    ModelsRoot,
    default_twin,
    install_verified,
    make_bridge,
    model_entry,
)
from tests.fake_llama import LOAD_WAIT_MS, make_facts, make_record
from tests.gguf_writer import write_model_gguf
from tests.models_support import hold_document, stop_asked
from tests.test_ui_bridge import _FakeSummarizer
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from docsummarizer.hardware import ComputePlan, HardwareReport
    from docsummarizer.model_manager import StructuredSummary, SummaryProgress

# Every load passes the gate: the default model is a verified few-byte twin.
pytestmark = pytest.mark.usefixtures("models_root")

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
        self.warm_error: BaseException | None = None

    @override
    def warm_up(self) -> None:
        if self.warm_error is not None:
            raise self.warm_error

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
        self.in_call = True
        try:
            self.during_call()
            return super().summarize_structured(
                text,
                summary_type,
                should_cancel=should_cancel,
                language=language,
                seed=seed,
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
    """Counts builds and the models alive at each, or raises ``error``.

    ``gpu_error`` fails a build on a GPU plan; ``warm_error`` fails its warm-up.
    """

    def __init__(self) -> None:
        self.log: list[str] = []
        self.models: list[_Model] = []
        self.live_at_build: list[int] = []
        self.calls: list[tuple[ComputePlan, int]] = []
        self.error: BaseException | None = None
        self.gpu_error: BaseException | None = None
        self.warm_error: BaseException | None = None
        self.handling_at_build: list[bool] = []
        self.during_build: Callable[[], None] = lambda: None

    @property
    def builds(self) -> int:
        return self.log.count("build")

    def __call__(self, _record: ModelRecord, plan: ComputePlan, n_ctx: int) -> _Model:
        self.calls.append((plan, n_ctx))
        self.live_at_build.append(sum(not model.closed for model in self.models))
        self.handling_at_build.append(sys.exc_info() != (None, None, None))
        self.log.append("build")
        self.during_build()
        on_gpu = plan.device is not None
        if self.error is not None:
            raise self.error
        if on_gpu and self.gpu_error is not None:
            raise self.gpu_error
        model = _Model(self.log)
        if on_gpu:
            model.warm_error = self.warm_error
        self.models.append(model)
        return model


def _bridge(
    factory: _Factory, machine: HardwareReport | None = None, *, synchronous: bool = True
) -> ConsoleBridge:
    """A bridge building with ``factory``; ``machine`` replaces the fixed test machine."""
    return ConsoleBridge(
        summarizer_factory=factory,
        synchronous=synchronous,
        hardware_probe=None if machine is None else lambda: machine,
    )


def _record() -> ModelRecord:
    """The default model's verified twin, as the gate lets it through."""
    return build_model_record(install_verified(), default_twin())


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
    _ = install_verified()  # before the bridge: the file's arrival is not a load phase
    bridge = _bridge(factory)
    phases = _phases(bridge)

    bridge.checkModel()
    bridge.checkModel()

    assert factory.builds == 1
    assert phases == ["building", "idle"]
    assert bridge.property("modelState") == "ready"
    assert bridge.load_error is None


@pytest.mark.usefixtures("qapp")
def test_startup_without_file_builds_nothing() -> None:
    factory = _Factory()
    bridge = _bridge(factory)

    bridge.checkModel()

    assert factory.builds == 0
    assert bridge.load_phase == "idle"
    assert bridge.load_error is None
    assert bridge.property("modelState") != "ready"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("boom"), ("load-failed", "RuntimeError: boom")),
        (RuntimeError(), ("load-failed", "RuntimeError: ")),
        (ValueError("bad tensor"), ("load-failed", "ValueError: bad tensor")),
        (MemoryError("no room"), ("out-of-memory", "MemoryError: no room")),
        (
            IncompatibleModelError("context_too_short"),
            (
                "refused",
                non_thinking.refusal_message(
                    "context_too_short", DEFAULT_MODEL.filename, trained_ctx=262_144
                ),
            ),
        ),
    ],
)
def test_failed_build_sets_error_before_on_failed(
    error: BaseException, expected: LoadError
) -> None:
    """Each failure carries its kind and words, set before the caller hears of it.

    Mutation caught: a failure that reaches its caller before the bridge
    records it; a refusal shown as its bare code, or without the file's window.
    """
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
    assert bridge.property("modelState") != "ready"


@pytest.mark.usefixtures("qapp")
def test_refused_record_never_reaches_the_factory(tmp_path: Path) -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    # A local file: a cut catalog file is damaged, and the gate refuses it before inspection.
    path = write_model_gguf(tmp_path / "cut.gguf")
    with path.open("r+b") as stream:
        _ = stream.truncate(path.stat().st_size - 1)
    failures: list[LoadError] = []

    bridge.request_load(build_model_record(path, None), "switch", on_failed=failures.append)

    assert failures == [("refused", "incomplete")]
    assert bridge.load_error == ("refused", "incomplete")
    assert factory.builds == 0


@pytest.mark.usefixtures("qapp")
def test_startup_ends_with_the_model_ready() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    states: list[object] = []
    _ = bridge.modelReadyChanged.connect(
        lambda: states.append(cast("object", bridge.property("modelState")))
    )
    _ = install_verified()

    bridge.checkModel()

    assert (states[-1], factory.builds, bridge.property("issue")) == ("ready", 1, {})


@pytest.mark.usefixtures("qapp")
def test_reload_frees_before_building() -> None:
    """Catches a reload that builds the new model while the old one still holds memory."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_verified()
    bridge.checkModel()

    bridge.setGpuMode("off")

    _LOG.info("log=%s live at each build=%s", factory.log, factory.live_at_build)
    assert factory.builds == 2
    assert factory.live_at_build == [0, 0]
    assert factory.log == ["build", "close", "build"]
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp")
def test_switch_frees_before_building(tmp_path: Path) -> None:
    """Catches a switch that builds the new model while the old one still holds memory."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_verified()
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
        stopped.append(stop_asked(bridge))

    factory.models[0].during_call = during_call
    bridge.summarize()

    assert stopped == [False]
    assert factory.builds == 1


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("case", "modes", "log"),
    [
        (
            "a graphics change during a running summary",
            ["off"],
            ["build", "call", "close", "build"],
        ),
        ("Off then Auto while waiting", ["off", "auto"], ["build", "call"]),
    ],
)
def test_entry_point_graphics_cases(
    tmp_path: Path, case: str, modes: list[str], log: list[str]
) -> None:
    """A graphics change during a summary never stops it; any rebuild comes after the call.

    Mutation caught: the change requested through a stopping trigger; a change
    reverted before the slot frees still rebuilding; the model closed under
    the running call.
    """
    factory = _Factory()
    bridge = _bridge(factory)
    bridge.request_load(_record(), "acquired")
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    stopped: list[bool] = []

    def during_call() -> None:
        factory.log.append("call")
        for mode in modes:
            bridge.setGpuMode(mode)
        stopped.append(stop_asked(bridge))

    factory.models[0].during_call = during_call
    bridge.summarize()

    closed_in_call = [model.closed_in_call for model in factory.models]
    _LOG.info(
        "%s: stops=%d builds after the call=%d closes under a call=%d",
        case,
        stopped.count(True),
        factory.builds - 1,
        closed_in_call.count(True),
    )
    assert stopped == [False]
    assert factory.log == log
    assert True not in closed_in_call


@pytest.mark.usefixtures("qapp")
def test_pending_load_waits_for_the_slot() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    bridge._claim_slot("summary")  # a running summary holds the slot

    bridge.request_load(record, "graphics")
    assert factory.builds == 0
    assert not stop_asked(bridge)

    bridge._release_slot()
    assert factory.builds == 1
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp")
def test_switch_while_the_slot_is_held_stops_the_holder() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    record = _record()
    bridge._request = _SummaryRequest(0, "detailed", "auto", "")
    bridge._claim_slot("summary")

    bridge.request_load(record, "graphics")
    assert not stop_asked(bridge)
    bridge.request_load(None, "switch")
    assert stop_asked(bridge)
    assert factory.builds == 0

    bridge._end_request()
    assert factory.builds == 1


@pytest.mark.usefixtures("qapp")
def test_release_never_frees_under_a_call(tmp_path: Path) -> None:
    """Catches a release that closes the model a running summary still uses."""
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_verified()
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
    assert bridge.property("modelState") != "ready"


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
    bridge._claim_slot("summary")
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
    bridge._release_slot()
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
    assert bridge.property("modelState") != "ready"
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
    path = install_verified()
    bridge.checkModel()
    model = factory.models[0]
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    seen: list[str] = []

    def during_call() -> None:
        assert bridge.run_model_file_op(path, lambda: seen.append("op")) is True
        seen.append(f"stop={stop_asked(bridge)} closed={model.closed}")

    model.during_call = during_call
    bridge.summarize()

    assert seen == ["stop=True closed=False", "op"]
    assert model.closed_in_call is False


@pytest.mark.usefixtures("qapp")
def test_repair_journey_builds_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start-up, Verify, then the model check again: one build and no connection.

    The unfixed journey builds 3: the start-up check, the download's success
    and the panel's own check each loaded the model.
    """
    connections = count_connections(monkeypatch)
    factory = _Factory()
    _ = install_verified()
    bridge = _bridge(factory)

    bridge.checkModel()
    bridge.verifyModel()
    bridge.checkModel()

    info = cast("dict[str, object]", bridge.property("downloadInfo"))
    _LOG.info("builds %d, connections %s, state %s", factory.builds, connections, info["state"])
    assert (factory.builds, connections) == (1, [])
    assert info["state"] == "verified"
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp")
def test_shutdown_drops_requests() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_verified()

    bridge.shutdown()
    bridge.checkModel()

    assert factory.builds == 0


@pytest.mark.usefixtures("qapp")
def test_a_build_finishing_after_quit_is_closed() -> None:
    factory = _Factory()
    bridge = _bridge(factory)
    factory.during_build = bridge.shutdown
    _ = install_verified()

    bridge.checkModel()

    assert factory.builds == 1
    assert factory.models[0].closed is True
    assert bridge.property("modelState") != "ready"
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


# For ``make_facts()``, the installed RAM whose CPU-plan ceiling is exactly 8192 tokens;
# one byte less drops it a whole step, to 7168.
_BOUNDARY_RAM = 6_765_028_749
_STEP_BELOW = 7168
_GIB = 1 << 30


def _with_free_ram(available: int, report: HardwareReport) -> HardwareReport:
    """``hardware.refresh`` on a machine whose free RAM reads ``available``."""
    return replace(report, ram_available=available)


def _spy(monkeypatch: pytest.MonkeyPatch, owner: object, name: str, log: list[str]) -> None:
    """Replace ``owner.name`` with a wrapper that logs its name, then calls the real one."""
    real = cast("Callable[..., object]", getattr(owner, name))

    def spy(*args: object, **kwargs: object) -> object:
        log.append(name)
        return real(*args, **kwargs)

    monkeypatch.setattr(owner, name, spy)


@pytest.mark.usefixtures("qapp")
def test_load_runs_in_order(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Free, re-read the machine, size the context, plan, check the RAM, then build.

    Mutation caught: the plan computed before the old model is freed and used
    for the build; the RAM check skipped.
    """
    factory = _Factory()
    bridge = _bridge(factory)
    _ = install_verified()
    bridge.checkModel()
    for owner, name in (
        (hardware, "refresh"),
        (hardware, "max_ctx"),
        (bridge_mod, "resolve_n_ctx"),
        (hardware, "plan_compute"),
        (hardware, "ram_is_low"),
    ):
        _spy(monkeypatch, owner, name, factory.log)
    other = build_model_record(write_model_gguf(tmp_path / "other.gguf"), None)

    bridge.request_load(other, "switch")

    _LOG.info("log=%s", factory.log)
    assert factory.log[factory.log.index("close") :] == [
        "close",
        "refresh",
        "max_ctx",
        "resolve_n_ctx",
        "plan_compute",
        "refresh",
        "ram_is_low",
        "build",
    ]


@pytest.mark.usefixtures("qapp")
def test_ceiling_is_an_oom_guard_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    """The ceiling reads the installed RAM, never the free RAM, and only the log shows it.

    Mutation caught: the ceiling taken from the free RAM; the ceiling exposed
    as a bridge property.
    """
    record = make_record(write_model_gguf(tmp_path / "m.gguf"), make_facts())
    sizes: dict[tuple[int, int], int] = {}
    bridge = None
    for ram_total in (_BOUNDARY_RAM, _BOUNDARY_RAM - 1):
        for available in (_GIB, 4 * _GIB):
            monkeypatch.setattr(hardware, "refresh", functools.partial(_with_free_ram, available))
            factory = _Factory()
            bridge = _bridge(factory, replace(hardware.detect_cpu(), ram_total=ram_total))
            with caplog.at_level(logging.INFO, logger="DocSummarizer"):
                bridge.request_load(record, "switch")
            sizes[ram_total, available] = factory.calls[0][1]

    _LOG.info("n_ctx by (ram_total, ram_available): %s", sizes)
    assert sizes == {
        (_BOUNDARY_RAM, _GIB): 8192,
        (_BOUNDARY_RAM, 4 * _GIB): 8192,
        (_BOUNDARY_RAM - 1, _GIB): _STEP_BELOW,
        (_BOUNDARY_RAM - 1, 4 * _GIB): _STEP_BELOW,
    }
    assert f"n_ctx {_STEP_BELOW} (model 8192, ceiling {_STEP_BELOW})" in caplog.messages
    assert bridge is not None
    meta = bridge.metaObject()
    values = [cast("object", meta.property(i).read(bridge)) for i in range(meta.propertyCount())]
    _LOG.info("bridge properties read: %d", len(values))
    assert values
    assert _STEP_BELOW not in values


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("large", [False, True], ids=["small", "above-2-gib"])
def test_ram_warning_never_refuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, large: bool
) -> None:
    """Too little free RAM raises one issue with both byte counts, and the load goes ahead.

    The large case runs on the worker pool, so its counts cross the thread
    boundary. Mutation caught: the RAM check skipped; a warning that refuses
    the load; a count cut to 32 bits on the way.
    """
    available = 2**31 + 1 if large else 2**20
    monkeypatch.setattr(hardware, "refresh", functools.partial(_with_free_ram, available))
    factory = _Factory()
    bridge = _bridge(factory, synchronous=not large)
    issues: list[tuple[str, dict[str, object]]] = []

    def post_issue(kind: str, detail: Mapping[str, object]) -> None:
        issues.append((kind, dict(detail)))

    monkeypatch.setattr(bridge, "_post_issue", post_issue)
    # A warning needs a smaller model to point to, and the app's catalog has one model.
    smaller = replace(default_twin(), id="smaller", size_bytes=1, min_ram_gb=1.0)
    monkeypatch.setattr(bridge_mod, "CATALOG", (default_twin(), smaller))
    record = (
        make_record(write_model_gguf(tmp_path / "m.gguf"), make_facts()) if large else _record()
    )

    bridge.request_load(record, "switch")
    assert bridge._pool.waitForDone(5000)
    QCoreApplication.processEvents()

    need = factory.calls[0][0].ram_need
    _LOG.info("issues=%s", issues)
    facts = {"name": record.name, "need_bytes": need, "available_bytes": available}
    assert issues == [("ram-low", facts)]
    assert (min(need, available) > 2**31) is large
    assert factory.builds == 1
    assert bridge.load_error is None
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp", "fake_llama")
def test_render_check_runs_off_gui_thread(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The real build, render check included, runs on the worker pool.

    Mutation caught: the build called on the GUI thread instead of through the pool.
    """
    calls: list[tuple[int, str]] = []
    real = non_thinking.check_render

    def check_render(*args: object, **kwargs: object) -> str:
        verdict = cast("Callable[..., str]", real)(*args, **kwargs)
        calls.append((threading.get_ident(), verdict))
        return verdict

    monkeypatch.setattr("docsummarizer.model_manager.check_render", check_render)
    bridge = ConsoleBridge(synchronous=False)
    phases = _phases(bridge)
    try:
        bridge.request_load(
            make_record(write_model_gguf(tmp_path / "m.gguf"), make_facts()), "acquired"
        )
        assert bridge._pool.waitForDone(LOAD_WAIT_MS)
        QCoreApplication.processEvents()

        _LOG.info("render checks=%s phases=%s", calls, phases)
        assert len(calls) == 1
        assert calls[0][0] != threading.get_ident()
        assert calls[0][1] == "ok"
        assert bridge.load_error is None
        assert phases == ["building", "idle"]
    finally:
        bridge.release_model()


@pytest.mark.usefixtures("qapp")
def test_load_paths_pass_resolved_n_ctx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The load builds at the resolved window; a file trained below the floor is refused.

    Fails against a load key that fixed the window at the catalog's 8192
    (``_load_key``). Mutation caught: a load path that skips ``resolve_n_ctx``.
    """

    def max_ctx(_facts: object, _budget: int) -> int:
        return 6144

    monkeypatch.setattr(hardware, "max_ctx", max_ctx)
    factory = _Factory()
    bridge = _bridge(factory)

    bridge.request_load(_record(), "switch")

    assert [n_ctx for _, n_ctx in factory.calls] == [6144]
    short = build_model_record(write_model_gguf(tmp_path / "short.gguf", context_length=2048), None)
    failures: list[LoadError] = []
    bridge.request_load(short, "switch", on_failed=failures.append)
    assert failures == [("refused", "context_too_short")]
    assert factory.builds == 1


def _gpu_bridge(
    monkeypatch: pytest.MonkeyPatch, factory: _Factory
) -> tuple[ConsoleBridge, list[tuple[str, dict[str, object]]]]:
    """A bridge on a machine with one usable GPU and plenty of free RAM, and its issues."""
    monkeypatch.setattr(hardware, "refresh", functools.partial(_with_free_ram, 64 * _GIB))
    bridge = _bridge(factory, _GPU_MACHINE)
    issues: list[tuple[str, dict[str, object]]] = []

    def post_issue(kind: str, detail: Mapping[str, object]) -> None:
        issues.append((kind, dict(detail)))

    monkeypatch.setattr(bridge, "_post_issue", post_issue)
    return bridge, issues


def _devices(factory: _Factory) -> list[str]:
    """Where each build ran: the GPU's name, or the reason it ran on the CPU."""
    return [
        str(plan.reason) if plan.device is None else plan.device.name for plan, _ in factory.calls
    ]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("stage", ["build", "warm-up"])
def test_load_fallback_through_bridge(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    """A failed GPU build rebuilds on the CPU once, and the session stays there.

    Mutation caught: the CPU built while the GPU failure is being handled;
    the half-built model left open; the session fallback forgotten, so the
    next load tries the GPU again; the notice raised on every fallback.
    """
    factory = _Factory()
    failure = RuntimeError("device lost")
    if stage == "build":
        factory.gpu_error = failure
    else:
        factory.warm_error = failure
    bridge, issues = _gpu_bridge(monkeypatch, factory)
    record = _record()

    bridge.request_load(record, "switch")
    bridge.request_load(record, "switch")
    other = write_model_gguf(record.path.with_name("o.gguf"))
    bridge.request_load(build_model_record(other, None), "switch")

    _LOG.info("devices=%s log=%s", _devices(factory), factory.log)
    assert _devices(factory) == ["Test GPU A", "fallback_load", "fallback_load"]
    assert factory.handling_at_build == [False, False, False]
    half_built = [] if stage == "build" else ["close"]
    assert factory.log == ["build", *half_built, "build", "close", "build"]
    assert bridge.load_error is None
    assert bridge.property("modelState") == "ready"
    assert bridge._session_fallback == "fallback_load"
    loaded_plan = bridge._loaded_plan
    assert loaded_plan is not None
    assert loaded_plan.device is None
    assert loaded_plan.reason == "fallback_load"
    assert issues == [("gpu-fallback", {"reason": "fallback_load"})]

    compute = cast("dict[str, object]", bridge.property("compute"))
    assert (compute["onGpu"], compute["reason"], bridge.property("gpuMode")) == (
        False,
        "fallback_load",
        "auto",
    )

    # A graphics-mode change clears the session fallback; a second failure raises no notice.
    bridge.setGpuMode("auto")

    assert _devices(factory)[3:] == ["Test GPU A", "fallback_load"]
    assert issues == [("gpu-fallback", {"reason": "fallback_load"})]
    compute = cast("dict[str, object]", bridge.property("compute"))
    assert (compute["loaded"], compute["onGpu"], compute["reason"]) == (
        True,
        False,
        "fallback_load",
    )


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("stage", "expected"),
    [
        ("warm-up", (["building", "warming", "building", "idle"], None)),
        ("every-build", (["building", "idle"], "out-of-memory")),
    ],
)
def test_entry_point_fallback_phases(
    monkeypatch: pytest.MonkeyPatch, stage: str, expected: tuple[list[str], str | None]
) -> None:
    """The fallback's CPU build shows ``building`` again; a CPU failure ends the load.

    Mutation caught: the fallback built without its ``building`` phase; a
    failed CPU build that leaves the load running or records no error.
    """
    factory = _Factory()
    if stage == "warm-up":
        factory.warm_error = RuntimeError("shader compile failed")
    else:
        factory.error = MemoryError("no room")
    bridge, _ = _gpu_bridge(monkeypatch, factory)
    phases = _phases(bridge)

    bridge.request_load(_record(), "switch")

    _LOG.info("%s: phases=%s error=%s", stage, phases, bridge.load_error)
    error = bridge.load_error
    assert (phases, None if error is None else error[0]) == expected
    assert bridge.load_phase == "idle"
    assert bridge.busy is False


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MemoryError("no room"), ("out-of-memory", "MemoryError: no room")),
        (OSError("sensor gone"), ("load-failed", "OSError: sensor gone")),
    ],
)
def test_failure_before_the_build_keeps_its_kind(
    monkeypatch: pytest.MonkeyPatch, error: BaseException, expected: LoadError
) -> None:
    """A failure while reading the machine, before any build, still carries its kind.

    Mutation caught: running out of memory there reported as a generic load failure.
    """

    def refresh(_report: HardwareReport) -> HardwareReport:
        raise error

    monkeypatch.setattr(hardware, "refresh", refresh)
    factory = _Factory()
    bridge = _bridge(factory)

    bridge.request_load(_record(), "switch")

    assert bridge.load_error == expected
    assert factory.builds == 0


@pytest.mark.parametrize("request_", ["off", "auto", "require"])
def test_load_key_identity_per_request(request_: str, tmp_path: Path) -> None:
    """The load key for each graphics request, crash-guard state and session fallback.

    Mutation caught: a key that drops the request, the guard or the fallback, so a
    graphics change would count as already loaded.
    """
    record = build_model_record(write_model_gguf(tmp_path / "m.gguf"), None)
    n_ctx, _, _ = bridge_mod._context_size(record, 16 * _GIB)
    for threads in (None, 3):
        for guard in (False, True):
            for fallback in (None, hardware.REASON_FALLBACK_LOAD):
                snapshot = bridge_mod._LoadSnapshot(
                    request=request_,
                    threads=threads,
                    guard_suspended=guard,
                    session_fallback=fallback,
                    report=None,
                    ram_total=16 * _GIB,
                    models_dir=tmp_path,
                )
                # The full-offload plan the worker builds on a large GPU: it differs
                # from the key in every field a plan does not compare by.
                plan = hardware.plan_from_layers(
                    -1, 5, request=request_, reason=hardware.REASON_GPU_FULL
                )
                expected = replace(plan, guard_suspended=guard, session_fallback=fallback)
                assert bridge_mod._load_key(record, snapshot) == (
                    record.path.resolve(),
                    n_ctx,
                    expected,
                )


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("case", "log", "stops", "mode"),
    [
        ("switch during a build", ["build", "close", "build"], [], "auto"),
        ("switch during a summary", ["build", "call", "close", "build"], [True], "auto"),
        ("graphics, then switch", ["build", "call", "close", "build"], [False, True], "off"),
        ("download while loaded", ["build"], [], "auto"),
    ],
)
def test_entry_point_through_callers(
    models_root: ModelsRoot, case: str, log: list[str], stops: list[bool], mode: str
) -> None:
    """The bridge's own callers get one build per change, one model alive, no close in a call.

    The repeated start-up check, the graphics setter alone and the fallback
    phases have tests of their own above. Mutation caught: a switch that
    builds beside the running load, or a finished download that replaces the
    loaded model.
    """
    first, second = model_entry("test-model-a"), model_entry("test-model-b", seed=1)
    models_root.use_catalog(first, second)
    _ = models_root.write_verified(first)
    if case != "download while loaded":
        _ = models_root.write_verified(second)
    factory = _Factory()
    bridge: ConsoleBridge | None = None
    stopped: list[bool] = []

    def during_call() -> None:
        assert bridge is not None
        factory.log.append("call")
        if case == "graphics, then switch":
            bridge.setGpuMode("off")
            stopped.append(stop_asked(bridge))
        bridge.selectModel(second.id)
        stopped.append(stop_asked(bridge))

    bridge = make_bridge(factory)
    phases = _phases(bridge)
    if case == "switch during a build":
        bridge.release_model()
        factory.log.clear()
        factory.during_build = lambda: bridge.selectModel(second.id)
        bridge.selectModel(first.id)
    elif case == "download while loaded":
        source = models_root.path.parent / "download.gguf"
        _ = models_root.write_verified(second).rename(source)
        bridge.importModelFile(str(source))
    else:
        factory.models[0].during_call = during_call
        hold_document(bridge)
        bridge.summarize()

    _LOG.info("%s: %s, phases %s", case, factory.log, phases)
    assert (factory.log, stopped) == (log, stops)
    assert (max(factory.live_at_build), factory.calls[-1][0].request) == (0, mode)
    assert True not in [model.closed_in_call for model in factory.models]
    assert (bridge.load_error, bridge.load_phase) == (None, "idle")
