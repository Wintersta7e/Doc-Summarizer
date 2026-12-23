# SPDX-License-Identifier: MIT
"""A fatal graphics-card error during a summary reloads the model on the processor.

Single document and Batch, on an asynchronous bridge with a fake factory: the
first build on the test machine's graphics card, the reload on the processor.
"""

from __future__ import annotations

import functools
import logging
import threading
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer import hardware
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge
from tests.models_support import WAIT_S, read_document, seed_models, wait_until
from tests.test_load_entry import _GIB, _record, _with_free_ram
from tests.test_models_bridge import _HeldListings
from tests.test_ui_bridge import _FakeSummarizer
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan, GpuDevice, HardwareReport, PlanReason
    from docsummarizer.model_manager import ModelRecord, StructuredSummary, SummaryProgress
    from tests.acquisition_support import ModelsRoot

# Every load passes the gate: the default model is a verified few-byte twin.
pytestmark = pytest.mark.usefixtures("models_root")

_LOG = logging.getLogger(__name__)
_FATAL = "llama_decode returned -3"
_Issues = list[tuple[str, dict[str, object]]]


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


class _Engine(_FakeSummarizer):
    """A built model: records each call's first word and the bridge's busy flag then."""

    def __init__(self, raises: Mapping[str, BaseException], busy: Callable[[], bool]) -> None:
        super().__init__()
        self.raises: dict[str, BaseException] = dict(raises)
        self.busy: Callable[[], bool] = busy
        self.calls: list[str] = []
        # The type and seed of each call.
        self.asked: list[tuple[str, int]] = []
        self.busy_in_call: list[bool] = []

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
        word = text.split(maxsplit=1)[0]
        self.calls.append(word)
        self.asked.append((summary_type, seed))
        self.busy_in_call.append(self.busy())
        error = self.raises.get(word)
        if error is not None:
            raise error
        return super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )


class _Factory:
    """Builds a graphics-card engine or a CPU engine, by the plan; records each plan."""

    def __init__(self) -> None:
        self.plans: list[ComputePlan] = []
        self.gpu: list[_Engine] = []
        self.cpu: list[_Engine] = []
        self.gpu_raises: dict[str, BaseException] = {}
        self.cpu_raises: dict[str, BaseException] = {}
        self.cpu_build_error: BaseException | None = None
        self.events: list[str] = []
        self.busy: Callable[[], bool] = lambda: False
        self.on_build: Callable[[], None] = lambda: None

    def __call__(self, _record: ModelRecord, plan: ComputePlan, _n_ctx: int) -> _Engine:
        on_gpu = plan.device is not None
        self.plans.append(plan)
        self.events.append("build gpu" if on_gpu else "build cpu")
        self.on_build()
        if not on_gpu and self.cpu_build_error is not None:
            raise self.cpu_build_error
        engine = _Engine(self.gpu_raises if on_gpu else self.cpu_raises, self.busy)
        (self.gpu if on_gpu else self.cpu).append(engine)
        return engine


def _idle(bridge: ConsoleBridge) -> None:
    """Settle until the slot stays free: a finished call can start a reload, and a reload a leg."""
    for _ in range(20):
        assert bridge._pool.waitForDone(5000)
        QCoreApplication.processEvents()
        if not cast("bool", bridge.property("busy")):
            return
    pytest.fail("the bridge never freed its slot")


def _loaded(
    monkeypatch: pytest.MonkeyPatch, factory: _Factory, *, gpu: bool = True
) -> tuple[ConsoleBridge, _Issues]:
    """An asynchronous bridge with the model loaded, on the test GPU or the fixed CPU machine."""
    monkeypatch.setattr(hardware, "refresh", functools.partial(_with_free_ram, 64 * _GIB))
    bridge = ConsoleBridge(
        summarizer_factory=factory,
        synchronous=False,
        hardware_probe=(lambda: _GPU_MACHINE) if gpu else None,
    )
    issues: _Issues = []

    def post_issue(kind: str, detail: Mapping[str, object]) -> None:
        issues.append((kind, dict(detail)))
        factory.events.append(f"issue {kind}")

    monkeypatch.setattr(bridge, "_post_issue", post_issue)
    factory.busy = lambda: cast("bool", bridge.property("busy"))
    bridge.request_load(_record(), "acquired")
    _idle(bridge)
    assert [plan.device is not None for plan in factory.plans] == [gpu]
    return bridge, issues


def _open(bridge: ConsoleBridge, tmp_path: Path) -> None:
    """Load a document; its first summary runs by itself, to its end."""
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("Alpha is a document about a river mill.", encoding="utf-8")
    read_document(bridge, doc)
    _idle(bridge)


def _failed(**facts: str) -> tuple[str, dict[str, object]]:
    """The report of a summary that failed."""
    return "summary-failed", {"op": "summary", "error": "RuntimeError", **facts}


@pytest.mark.usefixtures("qapp")
def test_gpu_fatal_decode_reloads_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A fatal decode error on the graphics card rebuilds the model on the CPU, once.

    Catches a fatal error left to the next request on the same broken setup, a
    reload that plans the GPU again, a notice per fallback, and a log line that
    carries the error's message instead of its class.
    """
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(_FATAL)
    bridge, issues = _loaded(monkeypatch, factory)
    caplog.set_level(logging.INFO)

    _open(bridge, tmp_path)

    cpu = factory.plans[1:]
    assert [(plan.device, plan.reason) for plan in cpu] == [(None, "fallback_inference")]
    assert issues == [("gpu-fallback", {"reason": "fallback_inference"})]
    assert any(
        "RuntimeError" in r.getMessage() and "summary" in r.getMessage() for r in caplog.records
    )
    assert "llama_decode" not in caplog.text


def _states(bridge: ConsoleBridge) -> list[object]:
    """The summary's state now and at every change from now on, repeats collapsed."""
    seen: list[object] = [bridge.property("summaryState")]

    def record() -> None:
        state = cast("object", bridge.property("summaryState"))
        if state != seen[-1]:
            seen.append(state)

    _ = bridge.summaryChanged.connect(record)
    return seen


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("reloads", [True, False])
def test_single_document_gpu_fatal_requeues_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, reloads: bool
) -> None:
    """The summary the card failed runs once more, as it was asked for, on the processor.

    With no model to run on it waits. Catches a single-document failure that is
    reported instead, and a second re-run mechanism beside the summary queue
    (the batch's continuation is never filled).
    """
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(_FATAL)
    if not reloads:
        factory.cpu_build_error = RuntimeError("the CPU build failed")
    bridge, issues = _loaded(monkeypatch, factory)
    resumes: list[object] = []
    factory.on_build = lambda: resumes.append(bridge._resume_after_reload)

    def reseed() -> bool:  # as if the user had asked for another wording
        assert bridge._request is not None
        bridge._request.seed = 7
        return True

    factory.gpu[0].busy = reseed
    bridge.setSummaryType("brief")
    states = _states(bridge)

    _open(bridge, tmp_path)

    _LOG.info("states: %s", states)
    assert states == [
        "idle",
        "running",
        "stopping",
        "queued",
        *(["running", "done"] if reloads else []),
    ]
    assert issues[0] == ("gpu-fallback", {"reason": "fallback_inference"})
    failed = [] if reloads else ["issue model-load-failed"]
    assert factory.events[1:] == ["issue gpu-fallback", "build cpu", *failed]
    assert [*resumes, bridge._resume_after_reload] == [None, None]
    assert factory.gpu[0].asked == [("brief", 0)]
    assert [engine.asked for engine in factory.cpu] == ([[("brief", 7)]] if reloads else [])
    assert _queued_reason(bridge) == ("" if reloads else "model-failed")


def _queued_reason(bridge: ConsoleBridge) -> object:
    """What a waiting summary waits for."""
    return cast("dict[str, object]", bridge.property("summaryProgress"))["reason"]


def _hold_call(bridge: ConsoleBridge, engine: _Engine, tmp_path: Path) -> threading.Event:
    """Open a document; its summary's call fails once the event returned is set."""
    in_call, call_ends = threading.Event(), threading.Event()

    def hold() -> bool:
        in_call.set()
        return call_ends.wait(WAIT_S)

    engine.busy = hold
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("Alpha is a document about a river mill.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    wait_until(in_call.is_set, "in the call")
    return call_ends


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_summary_the_user_stopped_stays_stopped_when_the_card_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model still reloads for the next one. Mutation caught: the reload running it again."""
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(_FATAL)
    bridge, issues = _loaded(monkeypatch, factory)
    call_ends = _hold_call(bridge, factory.gpu[0], tmp_path)

    bridge.cancelSummarize()
    call_ends.set()
    _idle(bridge)

    assert [engine.calls for engine in factory.cpu] == [[]]
    assert bridge.property("summaryState") == "stopped"
    assert issues == [("gpu-fallback", {"reason": "fallback_inference"})]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_card_gets_no_second_call_while_another_folder_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model of the folder just left is not reloaded, so it goes and the summary waits.

    Mutation caught: the summary run again, and again, on the model whose card failed.
    """
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(_FATAL)
    bridge, _ = _loaded(monkeypatch, factory)
    engine = factory.gpu[0]
    call_ends = _hold_call(bridge, engine, tmp_path)
    listings = _HeldListings(monkeypatch)
    other = tmp_path / "other models"
    other.mkdir()

    bridge.setModelsDir(str(other))
    assert listings.read[0].wait(WAIT_S)
    call_ends.set()
    wait_until(lambda: not bridge.property("busy") or len(engine.calls) > 1, "ended")
    during = (list(engine.calls), engine.closed, bridge.property("summaryState"))
    listings.finish(bridge, 0)
    _idle(bridge)

    assert during == (["Alpha"], True, "queued")
    assert (engine.calls, len(factory.plans)) == (["Alpha"], 1)
    waiting = (bridge.property("summaryState"), _queued_reason(bridge))
    assert waiting == ("queued", "model-missing")


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("code", [1, 2, -1])
def test_benign_decode_codes_do_not_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, code: int
) -> None:
    """A full context, the request's own Stop and a recoverable error keep the model.

    Catches a classifier on the message text of other errors, and a reload on
    the request's own abort.
    """
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(f"llama_decode returned {code}")
    bridge, issues = _loaded(monkeypatch, factory)

    _open(bridge, tmp_path)

    assert len(factory.plans) == 1
    # The failure, no graphics notice.
    assert issues == [_failed(message=f"llama_decode returned {code}")]


@pytest.mark.usefixtures("qapp")
def test_cpu_plan_decode_error_does_not_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fatal decode error on a CPU plan fails the request through the usual path.

    Catches a reload decided by the error alone, without the loaded plan's device.
    """
    factory = _Factory()
    factory.cpu_raises["Alpha"] = RuntimeError(_FATAL)
    bridge, issues = _loaded(monkeypatch, factory, gpu=False)

    _open(bridge, tmp_path)

    assert len(factory.plans) == 1
    assert issues == [_failed(message=_FATAL)]  # the failure, no graphics notice


def _folder(tmp_path: Path) -> Path:
    folder = tmp_path / "in"
    folder.mkdir()
    for name, word in (("a.txt", "Alpha"), ("b.txt", "Bravo"), ("c.txt", "Charlie")):
        _ = (folder / name).write_text(
            f"{word} is a document about a river mill.", encoding="utf-8"
        )
    return folder


def _ignore_session_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan as if no fallback happened: the reload lands on the graphics card again."""
    real = hardware.preview_plan

    def preview_plan(
        report: HardwareReport,
        *,
        request: str,
        guard_suspended: bool,
        session_fallback: PlanReason | None,
    ) -> tuple[GpuDevice | None, PlanReason | None]:
        del session_fallback
        return real(report, request=request, guard_suspended=guard_suspended, session_fallback=None)

    monkeypatch.setattr(hardware, "preview_plan", preview_plan)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("variant", ["continues", "retry-fails", "reload-fails", "gpu-again"])
def test_batch_gpu_fatal_reloads_on_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variant: str
) -> None:
    """A fatal error mid-batch reloads on the CPU; the batch retries that file once and goes on.

    Catches a batch that keeps feeding a dead context, one that drops its
    remaining items after the reload, an item retried more than once, a
    continuation that runs without holding the slot, and a completion signal
    sent twice or never. "gpu-again" reloads onto the graphics card, which
    fails the retried input the same way: it must fail that row, not reload
    a second time (a no-op reload that never resumes the batch).
    """
    factory = _Factory()
    factory.gpu_raises["Bravo"] = RuntimeError(_FATAL)
    if variant == "retry-fails":
        factory.cpu_raises["Bravo"] = ValueError("the retry failed")
    if variant == "reload-fails":
        factory.cpu_build_error = RuntimeError("the CPU build failed")
    if variant == "gpu-again":
        _ignore_session_fallback(monkeypatch)
    bridge, issues = _loaded(monkeypatch, factory)
    completions: list[tuple[object, object, object]] = []

    def complete(result: dict[str, object]) -> None:
        completions.append((result["written"], result["total"], result["outFolder"]))

    _ = bridge.batchComplete.connect(complete)
    out = tmp_path / "out"

    bridge.batchProcess(str(_folder(tmp_path)), str(out), {})
    _idle(bridge)

    rows = cast("list[dict[str, object]]", bridge.property("batchRows"))
    states = [row["status"] for row in rows]
    failures = [(row["name"], row["detail"]) for row in rows if row["status"] == "FAILED"]
    _LOG.info("%s: rows %s, completions %s", variant, states, completions)
    assert issues[0] == ("gpu-fallback", {"reason": "fallback_inference"})
    failed = ["model-load-failed"] if variant == "reload-fails" else []
    assert [kind for kind, _ in issues[1:]] == failed
    if variant == "gpu-again":  # the retry fails the same way: one reload, no second
        assert [plan.device is not None for plan in factory.plans] == [True, True]
        assert [engine.calls for engine in factory.gpu] == [
            ["Alpha", "Bravo"],
            ["Bravo", "Charlie"],
        ]
        assert states == ["DONE", "FAILED", "DONE"]
        assert (completions, failures) == ([(2, 3, str(out))], [("b.txt", _FATAL)])
        return
    assert [(plan.device, plan.reason) for plan in factory.plans[1:]] == [
        (None, "fallback_inference")
    ]
    assert [engine.calls for engine in factory.gpu] == [["Alpha", "Bravo"]]
    if variant == "reload-fails":
        assert states == ["DONE", "QUEUED", "QUEUED"]
        assert factory.cpu == []
        assert (completions, failures) == ([(1, 3, str(out))], [])
        return
    assert [engine.calls for engine in factory.cpu] == [["Bravo", "Charlie"]]
    assert factory.cpu[0].busy_in_call == [True, True]
    if variant == "continues":
        assert states == ["DONE", "DONE", "DONE"]
        assert (completions, failures) == ([(3, 3, str(out))], [])
    else:
        assert states == ["DONE", "FAILED", "DONE"]
        assert (completions, failures) == ([(2, 3, str(out))], [("b.txt", "the retry failed")])


@pytest.mark.usefixtures("qapp")
def test_batch_goes_on_when_its_reload_is_called_off(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The graphics setting, set back while the reload waits, leaves the model as it was.

    The reload waits behind a file being removed, and by then has nothing left
    to do: the batch retries its input on the model still loaded and goes on.
    Mutation caught: a reload that turns out to be needless and tells nobody,
    which leaves the rows queued for ever.
    """
    _ = seed_models(models_root, refused=["broken.gguf"])
    factory = _Factory()
    factory.gpu_raises["Bravo"] = RuntimeError(_FATAL)
    bridge, _ = _loaded(monkeypatch, factory)
    bridge.refreshModels()
    _idle(bridge)
    engine = factory.gpu[0]
    in_call, call_ends = threading.Event(), threading.Event()
    removing, removed = threading.Event(), threading.Event()

    def hold() -> bool:
        in_call.set()
        return call_ends.wait(WAIT_S)

    def remove(_record: ModelRecord, *, sidecar: Path | None) -> None:
        assert sidecar is None
        removing.set()
        assert removed.wait(WAIT_S)

    engine.busy = hold
    monkeypatch.setattr(bridge_mod, "remove_model", remove)
    completions: list[tuple[object, object]] = []

    def complete(result: dict[str, object]) -> None:
        completions.append((result["written"], result["total"]))

    _ = bridge.batchComplete.connect(complete)

    bridge.batchProcess(str(_folder(tmp_path)), str(tmp_path / "out"), {})
    wait_until(in_call.is_set, "in the call")
    bridge.removeModel(str(models_root.path / "broken.gguf"))
    call_ends.set()
    wait_until(removing.is_set, "removing")
    waiting = bridge._pending is not None
    bridge.setGpuMode("off")
    bridge.setGpuMode("auto")
    engine.raises.clear()
    removed.set()
    _idle(bridge)

    rows = cast("list[dict[str, object]]", bridge.property("batchRows"))
    assert waiting
    assert [row["status"] for row in rows] == ["DONE"] * 3
    assert completions == [(3, 3)]
    assert engine.calls == ["Alpha", "Bravo", "Bravo", "Charlie"]
    assert (len(factory.gpu), factory.cpu) == (1, [])


_BY_USER, _BY_MODEL = "you stopped it", "the model was switched, repaired or released"


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    ("in_call", "in_reload", "cause"),
    [
        (["stop"], [], _BY_USER),
        (["release"], [], _BY_MODEL),
        ([], ["stop"], _BY_USER),
        ([], ["release", "stop"], _BY_MODEL),
        (["stop"], ["release"], _BY_USER),
        ([], ["stop", "fails"], _BY_USER),
        ([], ["quit"], None),
        ([], ["stop", "quit"], None),
        (["quit"], [], None),
        (["stop", "quit"], [], None),
    ],
    ids=[
        "call: stop",
        "call: release",
        "reload: stop",
        "reload: release, stop",
        "call: stop, reload: release",
        "reload: stop, fails",
        "reload: quit",
        "reload: stop, quit",
        "call: quit",
        "call: stop, quit",
    ],
)
def test_a_batch_told_to_end_around_a_lost_card_ends_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    in_call: list[str],
    in_reload: list[str],
    cause: str | None,
) -> None:
    """The card fails in the second file; what ends the batch comes before that or in the reload.

    Mutation caught: a batch that goes on after its reload in spite of a Stop, one
    that ends twice or never, or a later cause told in place of the first.
    """
    factory = _Factory()
    factory.gpu_raises["Bravo"] = RuntimeError(_FATAL)
    bridge, _ = _loaded(monkeypatch, factory)
    engine = factory.gpu[0]
    failing, call_ends = threading.Event(), threading.Event()
    building, build_ends = threading.Event(), threading.Event()

    def hold_call() -> bool:
        if engine.calls[-1] == "Bravo":
            failing.set()
            assert call_ends.wait(WAIT_S)
        return True

    def hold_build() -> None:
        building.set()
        assert build_ends.wait(WAIT_S)

    engine.busy, factory.on_build = hold_call, hold_build
    if "fails" in in_reload:
        factory.cpu_build_error = RuntimeError("the CPU build failed")
    complete, toasts = QSignalSpy(bridge.batchComplete), QSignalSpy(bridge.toast)
    act: dict[str, Callable[[], None]] = {
        "stop": bridge.cancelBatch,
        "release": bridge.release_model,
        "quit": bridge.begin_quit,
        "fails": lambda: None,
    }
    out = tmp_path / "out"
    try:
        bridge.batchProcess(str(_folder(tmp_path)), str(out), {})
        wait_until(failing.is_set, "in the call")
        for step in in_call:
            act[step]()
        call_ends.set()
        if "quit" not in in_call:
            wait_until(building.is_set, "reloading")
        for step in in_reload:
            act[step]()
    finally:
        call_ends.set()
        build_ends.set()
    _idle(bridge)

    rows = cast("list[dict[str, object]]", bridge.property("batchRows"))
    states = [row["status"] for row in rows]
    # Told to end before the card failed, the file was stopped; a quit leaves its row alone.
    stopped = "PROCESSING" if "quit" in in_call else "STOPPED"
    assert states == ["DONE", stopped if in_call else "QUEUED", "QUEUED"]
    assert (complete.count(), bridge.property("batchState")) == (1, "idle")
    assert bridge._resume_after_reload is None
    said = [str(cast("list[object]", toasts.at(i))[0]) for i in range(toasts.count())]
    ends = [text.partition(" — ")[2] for text in said if text.startswith("Batch")]
    assert ends == ([] if cause is None else [cause])
    assert [engine.calls for engine in factory.gpu + factory.cpu if engine.calls] == [
        ["Alpha", "Bravo"]
    ]
    assert [path.name for path in out.iterdir()] == ["a.txt.detailed.txt"]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_reload_ends_the_batch_and_keeps_the_waiting_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no model left the batch still ends, once; the document read meanwhile goes on waiting.

    Mutation caught: the batch's continuation held back until a model is ready,
    so it never ends; the summary started on no model.
    """
    factory = _Factory()
    factory.gpu_raises["Bravo"] = RuntimeError(_FATAL)
    factory.cpu_build_error = RuntimeError("the CPU build failed")
    bridge, _ = _loaded(monkeypatch, factory)
    engine = factory.gpu[0]
    in_call, call_ends = threading.Event(), threading.Event()

    def hold() -> bool:
        in_call.set()
        return call_ends.wait(WAIT_S)

    engine.busy = hold
    completions: list[tuple[object, object]] = []

    def complete(result: dict[str, object]) -> None:
        completions.append((result["written"], result["total"]))

    _ = bridge.batchComplete.connect(complete)
    document = tmp_path / "doc.txt"
    _ = document.write_text("Delta is a document about a river mill.", encoding="utf-8")

    bridge.batchProcess(str(_folder(tmp_path)), str(tmp_path / "out"), {})
    wait_until(in_call.is_set, "in the call")
    bridge.loadDocument(str(document))
    wait_until(lambda: cast("object", bridge.property("docState")) == "ready", "read")
    call_ends.set()
    _idle(bridge)

    assert completions == [(1, 3)]
    assert engine.calls == ["Alpha", "Bravo"]
    waiting = [bridge.property("busy"), bridge.property("summaryState"), _queued_reason(bridge)]
    assert waiting == [False, "queued", "model-failed"]
