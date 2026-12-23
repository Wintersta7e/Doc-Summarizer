# SPDX-License-Identifier: MIT
"""The bridge's compute settings reach the loaded model without a reload."""

from __future__ import annotations

import functools
import json
import logging
import threading
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import __version__, hardware, native
from docsummarizer.model_manager import DEFAULT_MODEL, summarizer_factory
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import load_settings
from docsummarizer.ui.bridge import ConsoleBridge, SummaryEngine, _context_size
from eval import run
from tests.acquisition_support import install_verified
from tests.fake_llama import LOAD_WAIT_MS, make_facts, make_record
from tests.gguf_writer import write_model_gguf
from tests.models_support import read_document, stop_asked, wait_until
from tests.test_hardware import indexed_card
from tests.test_load_entry import (
    _GIB,
    _bridge,
    _devices,
    _Factory,
    _gpu_bridge,
    _Model,
    _record,
    _with_free_ram,
)
from tests.test_ui_bridge import _FakeSummarizer
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

if TYPE_CHECKING:
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelRecord
    from tests.fake_llama import FakeLlamaPackage

# Every load passes the gate: the default model is a verified few-byte twin.
pytestmark = pytest.mark.usefixtures("models_root")

_LOG = logging.getLogger(__name__)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _settle(bridge: ConsoleBridge, wait_ms: int = 5000) -> None:
    assert bridge._pool.waitForDone(wait_ms)
    QCoreApplication.processEvents()


def _thread_sets(events: list[tuple[object, ...]]) -> list[tuple[object, ...]]:
    return [event for event in events if event[0] == "set_threads"]


def _open(bridge: ConsoleBridge, tmp_path: Path) -> None:
    """Load a model and a document; the load reads the machine itself."""
    bridge.request_load(
        make_record(write_model_gguf(tmp_path / "m.gguf"), make_facts()), "acquired"
    )
    _settle(bridge, LOAD_WAIT_MS)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    read_document(bridge, doc)
    _idle(bridge)  # its first summary included


def _summary_events(bridge: ConsoleBridge, package: FakeLlamaPackage) -> list[tuple[object, ...]]:
    """Run one summary to its end; the library calls it made."""
    mark = len(package.events)
    bridge.summarize()
    _settle(bridge)
    return package.events[mark:]


@pytest.mark.usefixtures("qapp")
def test_threads_change_live(
    fake_llama: FakeLlamaPackage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A thread change reaches the loaded model on the worker, at its next summary, never mid-run.

    Fails against the setter that only armed a reload (no ``set_threads`` event,
    a second build). Mutation caught: ``llama_set_n_threads`` called from the
    setter, on the GUI thread, instead of at the start of the next request.
    """
    eight_cpus = functools.partial(replace, hardware.detect_cpu(), cpu_logical=8)
    monkeypatch.setattr(hardware, "detect_cpu", eight_cpus)
    builds: list[int] = []

    def factory(record: ModelRecord, plan: ComputePlan, n_ctx: int) -> SummaryEngine:
        builds.append(n_ctx)
        return summarizer_factory(record, plan, n_ctx)

    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=False)
    main = threading.get_ident()
    entered = threading.Event()
    release = threading.Event()
    try:
        _open(bridge, tmp_path)
        bridge.setThreads(3)
        events = _summary_events(bridge, fake_llama)
        ((_, n, n_batch, ident),) = _thread_sets(events)
        assert (n, n_batch, ident != main) == (3, 3, True)
        kinds = [event[0] for event in events]
        assert kinds.index("set_threads") < kinds.index("chat")

        def hold() -> None:
            entered.set()
            _ = release.wait(5)

        model = fake_llama.models[0]
        model.on_call = hold
        mark = len(fake_llama.events)
        bridge.summarize()
        assert entered.wait(5)
        bridge.setThreads(5)
        release.set()
        _settle(bridge)
        assert _thread_sets(fake_llama.events[mark:]) == []

        model.on_call = lambda: None
        ((_, n, n_batch, ident),) = _thread_sets(_summary_events(bridge, fake_llama))
        assert (n, n_batch, ident != main) == (5, 5, True)
        assert len(builds) == 1
    finally:
        release.set()
        _settle(bridge)
        bridge.release_model()


@pytest.mark.usefixtures("qapp")
def test_threads_changed_during_load_apply_on_publish() -> None:
    """A count changed while the model was building reaches it once, when it is published.

    Mutation caught: the publish skipping ``set_threads``, or calling it when
    the count the model was built with is still current.
    """
    fake = _FakeSummarizer()
    plans: list[ComputePlan] = []

    def factory(_record: ModelRecord, plan: ComputePlan, _n_ctx: int) -> SummaryEngine:
        plans.append(plan)
        if len(plans) == 1:  # the user moves the slider during the first build
            bridge.setThreads(plan.n_threads - 1)
        return fake

    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True)
    _ = install_verified()
    bridge.checkModel()
    assert fake.threads == [plans[0].n_threads - 1]

    bridge.setGpuMode("off")  # built with the saved count: nothing left to apply
    assert plans[1].n_threads == plans[0].n_threads - 1
    assert fake.threads == [plans[0].n_threads - 1]


# What ``compute`` carries, and nothing else.
_COMPUTE_KEYS = frozenset(
    {
        "loaded",
        "onGpu",
        "device",
        "layersOnGpu",
        "layersTotal",
        "threads",
        "reason",
        "libSet",
        "libReason",
        "suspended",
        "pendingSwitch",
        "restartNeeded",
        "ramShortfall",
    }
)


def _compute(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("compute"))


def _label(bridge: ConsoleBridge) -> str:
    return cast("str", bridge.property("computeLabel"))


def _idle(bridge: ConsoleBridge) -> None:
    """Settle until the slot is free: a finished call can start a waiting load."""
    for _ in range(10):
        _settle(bridge)
        if not cast("bool", bridge.property("busy")):
            return
    pytest.fail("the bridge never freed its slot")


def _summary_state(bridge: ConsoleBridge) -> object:
    return cast("object", bridge.property("summaryState"))


def _hold(model: _Model) -> tuple[threading.Event, threading.Event]:
    """Make the model's calls wait for ``release``; ``entered`` is set when one starts."""
    entered, release = threading.Event(), threading.Event()

    def during_call() -> None:
        entered.set()
        _ = release.wait(5)

    model.during_call = during_call
    return entered, release


@pytest.mark.usefixtures("qapp")
def test_graphics_change_never_stops_a_job(tmp_path: Path) -> None:
    """A graphics-mode change during a summary is saved at once; the rebuild waits for it.

    Mutation caught: the change requested through a stopping trigger, which
    cancels the summary; a change reverted before the slot frees still
    rebuilding, or leaving the switch shown as pending.
    """
    factory = _Factory()
    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=False)
    bridge.request_load(_record(), "acquired")
    _idle(bridge)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    read_document(bridge, doc)
    _idle(bridge)
    states: list[object] = []
    _ = bridge.summaryChanged.connect(lambda: states.append(_summary_state(bridge)))

    entered, release = _hold(factory.models[0])
    try:
        bridge.summarize()
        assert entered.wait(5)
        bridge.setGpuMode("off")
        bridge.summarize()  # one runs already: this one is dropped, not queued
        assert (_compute(bridge)["pendingSwitch"], stop_asked(bridge)) == (True, False)
        assert (load_settings().gpu_mode, factory.builds) == ("off", 1)
    finally:
        release.set()
    _idle(bridge)
    _LOG.info("cancels=%d", states.count("stopping"))
    assert states == ["running", "done"]
    assert [plan.request for plan, _ in factory.calls] == ["auto", "off"]
    assert _compute(bridge)["pendingSwitch"] is False

    entered, release = _hold(factory.models[1])
    try:
        bridge.summarize()
        assert entered.wait(5)
        bridge.setGpuMode("auto")
        bridge.setGpuMode("off")  # reverted before the summary ends
    finally:
        release.set()
    _idle(bridge)
    assert (states.count("running"), states[-1], factory.builds) == (2, "done", 2)
    assert _compute(bridge)["pendingSwitch"] is False


def _read_document(bridge: ConsoleBridge, tmp_path: Path) -> None:
    """Open a document while something else holds the slot; its summary waits."""
    doc = tmp_path / "late.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    wait_until(lambda: _summary_state(bridge) == "queued", "waiting")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_graphics_change_during_a_batch_waits_for_it(tmp_path: Path) -> None:
    """The batch goes on to its last file; then one rebuild, then the summary that waits.

    Mutation caught: the change requested through a stopping trigger; the
    waiting summary served before the rebuild.
    """
    factory = _Factory()
    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=False)
    bridge.request_load(_record(), "acquired")
    _idle(bridge)
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        _ = (folder / name).write_text("Hello world. More text follows.", encoding="utf-8")
    spy = QSignalSpy(bridge.batchComplete)
    entered, release = _hold(factory.models[0])
    calls: list[int] = []
    try:
        bridge.batchProcess(str(folder), str(tmp_path / "out"), {})
        wait_until(entered.is_set, "in the call")
        bridge.setGpuMode("off")
        _read_document(bridge, tmp_path)
        assert (_compute(bridge)["pendingSwitch"], factory.builds) == (True, 1)
        factory.during_build = lambda: calls.append(spy.count())
    finally:
        release.set()
    _idle(bridge)

    rows = cast("list[dict[str, object]]", bridge.property("batchRows"))
    assert [row["status"] for row in rows] == ["DONE", "DONE"]
    assert (spy.count(), len(calls)) == (1, 1)
    assert [plan.request for plan, _ in factory.calls] == ["auto", "off"]
    assert (_summary_state(bridge), factory.models[1].language) == ("done", "auto")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_graphics_change_during_a_load_waits_for_it(tmp_path: Path) -> None:
    """A graphics-mode change while the model builds rebuilds it once that build ends.

    A summary that waits for a model runs on the rebuilt one. Mutation caught: a
    re-request that looks only at the waiting and the loaded model, so a change
    during the first build is dropped.
    """
    factory = _Factory()
    building, release = threading.Event(), threading.Event()

    def hold() -> None:
        building.set()
        _ = release.wait(5)

    factory.during_build = hold
    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=False)
    try:
        bridge.request_load(_record(), "acquired")
        assert building.wait(5)
        bridge.setGpuMode("off")
        assert _compute(bridge)["pendingSwitch"] is True
        _read_document(bridge, tmp_path)
    finally:
        release.set()
    _idle(bridge)
    assert [plan.request for plan, _ in factory.calls] == ["auto", "off"]
    assert [model.language for model in factory.models] == [None, "auto"]
    assert _compute(bridge)["pendingSwitch"] is False


@pytest.mark.usefixtures("qapp")
def test_compute_comes_from_loaded_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """``compute`` and its label say where the model loaded, not what the setting asks for.

    Mutation caught: the label read from the graphics setting, which names
    the GPU after the load fell back to the CPU; the processor or the card
    named before a model runs on it.
    """
    factory = _Factory()
    bridge, _ = _gpu_bridge(monkeypatch, factory)
    changes = QSignalSpy(bridge.computeChanged)
    before = _compute(bridge)
    assert (set(before), before["loaded"], before["onGpu"]) == (_COMPUTE_KEYS, False, False)
    assert before["ramShortfall"] == {}
    assert (before["device"], bridge.property("computeLabel")) == ("", "")
    bridge._keep_report(_GPU_MACHINE)
    planned = _compute(bridge)["device"], bridge.property("computeLabel")
    assert planned == ("Test GPU A", "")  # a card nothing runs on yet

    bridge.request_load(_record(), "acquired")
    on_gpu = _compute(bridge)
    label = cast("str", bridge.property("computeLabel"))
    assert (on_gpu["loaded"], on_gpu["onGpu"], on_gpu["device"]) == (True, True, "Test GPU A")
    assert label == f"GPU · Test GPU A · {on_gpu['layersOnGpu']}/{on_gpu['layersTotal']} LAYERS"
    assert changes.count() > 0

    factory.gpu_error = RuntimeError("device lost")
    bridge.setGpuMode("off")
    bridge.setGpuMode("auto")
    after = _compute(bridge)
    label = cast("str", bridge.property("computeLabel"))
    _LOG.info("compute=%s label=%s", after, label)
    assert set(after) == _COMPUTE_KEYS
    assert "flashAttn" not in after
    assert (after["onGpu"], after["reason"], bridge.property("gpuMode")) == (
        False,
        "fallback_load",
        "auto",
    )
    assert label == f"CPU · {after['threads']} THREADS"


@pytest.mark.usefixtures("qapp")
def test_the_label_names_the_processor_where_no_card_would_run() -> None:
    """Without a usable card the processor is where a model will run, loaded or not.

    One thread is one thread. Mutation caught: the label empty on every machine
    without a model; "1 THREADS".
    """
    machine = replace(_GPU_MACHINE, gpus=())
    bridge = _bridge(_Factory(), machine)
    bridge._keep_report(machine)
    labels: list[object] = []
    for threads in (3, 1):
        bridge.setThreads(threads)
        labels.append(_label(bridge))
    assert labels == ["CPU · 3 THREADS", "CPU · 1 THREAD"]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("reason", ["user_off", "guard_suspended", "fallback_load"])
def test_the_label_names_the_processor_where_the_card_is_ruled_out(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A card that is there but will not be used leaves the processor, before a model is loaded.

    The user switched it off, the crash guard did, or a load on it failed and
    the model is gone again. Mutation caught: the label empty wherever the
    machine has a card.
    """
    if reason == "guard_suspended":
        guard = app_data_dir("config") / "gpu-guard.json"
        suspended = {"suspended_for": __version__, "device": "Test GPU A"}
        _ = guard.write_text(json.dumps(suspended), encoding="utf-8")
    factory = _Factory()
    bridge, _ = _gpu_bridge(monkeypatch, factory)
    bridge._keep_report(_GPU_MACHINE)
    bridge.setThreads(3)
    labels = [_label(bridge)]
    if reason == "user_off":
        bridge.setGpuMode("off")
    elif reason == "fallback_load":
        factory.gpu_error = RuntimeError("device lost")
        bridge.request_load(_record(), "acquired")
        labels.append(_label(bridge))
        bridge.release_model()
    compute = _compute(bridge)
    labels.append(_label(bridge))
    assert (compute["loaded"], compute["device"], compute["reason"]) == (False, "", reason)
    cpu = "CPU · 3 THREADS"
    expected = {
        "user_off": ["", cpu],
        "guard_suspended": [cpu, cpu],
        "fallback_load": ["", cpu, cpu],
    }
    assert labels == expected[reason]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("description", "shown"), [("Example GPU 1234", "Example GPU 1234"), ("", "Vulkan0")]
)
def test_compute_names_card_by_description(
    monkeypatch: pytest.MonkeyPatch, description: str, shown: str
) -> None:
    """The Performance line names the user's card, not ggml's backend index.

    Mutation caught: ``device`` read from the ggml name (``Vulkan0``), or an
    empty description shown instead of falling back to the name.
    """
    monkeypatch.setattr(hardware, "refresh", functools.partial(_with_free_ram, 64 * _GIB))
    machine = replace(_GPU_MACHINE, gpus=(indexed_card(description),))
    bridge = _bridge(_Factory(), machine)
    bridge.request_load(_record(), "acquired")
    loaded = _compute(bridge)
    _LOG.info("loaded=%s", loaded)
    assert (loaded["onGpu"], loaded["device"]) == (True, shown)


@pytest.mark.usefixtures("qapp")
def test_resume_gpu_on_set_c(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resuming the GPU clears the crash suspension and re-arms the probe once.

    On the CPU set that needs a restart; with a discrete GPU in the report
    the model is rebuilt on it instead. Mutation caught: the probe not
    re-armed, the restart never shown, or no rebuild on a GPU already there.
    """
    guard = app_data_dir("config") / "gpu-guard.json"
    _ = guard.write_text(
        json.dumps({"suspended_for": __version__, "device": "Test GPU A"}), encoding="utf-8"
    )
    rearms: list[str] = []
    monkeypatch.setattr(native, "rearm_vulkan_probe", lambda: rearms.append("rearm"))
    bridge = ConsoleBridge(synchronous=True)
    bridge.start_up()
    assert (_compute(bridge)["suspended"], _compute(bridge)["libSet"]) == (True, "cpu")

    bridge.resumeGpu()
    compute = _compute(bridge)
    assert (compute["suspended"], compute["restartNeeded"], rearms) == (False, True, ["rearm"])

    hardware._reset_process_state()
    _ = guard.write_text(
        json.dumps({"suspended_for": __version__, "device": "Test GPU A"}), encoding="utf-8"
    )
    factory = _Factory()
    bridge, _ = _gpu_bridge(monkeypatch, factory)
    bridge.request_load(_record(), "acquired")
    bridge.resumeGpu()
    assert _devices(factory) == ["guard_suspended", "Test GPU A"]
    assert (_compute(bridge)["restartNeeded"], rearms) == (False, ["rearm", "rearm"])


@pytest.mark.usefixtures("qapp")
def test_load_keeps_the_report_it_read(monkeypatch: pytest.MonkeyPatch) -> None:
    """A load before the start-up report keeps the machine it read, so nothing is re-set.

    Mutation caught: the job's report dropped, so the count shown comes from
    the CPU read at launch and the publish re-sets the model's threads.
    """
    big_cpu = functools.partial(
        replace, hardware.detect_cpu(), cpu_logical=32, cpu_physical=16, cpu_performance=16
    )
    monkeypatch.setattr(hardware, "detect_cpu", big_cpu)
    fake = _FakeSummarizer()
    plans: list[ComputePlan] = []

    def factory(_record: ModelRecord, plan: ComputePlan, _n_ctx: int) -> SummaryEngine:
        plans.append(plan)
        return fake

    bridge = ConsoleBridge(summarizer_factory=factory, synchronous=True)
    bridge.request_load(_record(), "acquired")

    compute = _compute(bridge)
    assert (compute["libReason"], compute["threads"]) == ("test", plans[0].n_threads)
    assert bridge.property("threads") == plans[0].n_threads
    assert fake.threads == []


def test_eval_runner_sizes_the_context_like_the_load_job(tmp_path: Path) -> None:
    """The eval runner's context and ceiling equal the load job's for each kind of record.

    Catches the runner's own call order drifting from the app's, on a catalog
    record, a local file with a short trained window, and ceilings under the
    model's window.
    """
    facts = make_facts()
    local = make_record(tmp_path / "local.gguf", facts)
    catalog = replace(local, config=DEFAULT_MODEL)
    short = make_record(tmp_path / "short.gguf", make_facts(trained_ctx=6000))
    roomy = 64 * _GIB
    slope = (facts.kv_bytes_per_token_per_layer or 0) * (facts.attention_layers or 0)
    tight = hardware.ram_need(facts, 0, 0) + slope * 6500
    rows = (
        ("catalog", catalog, roomy),
        ("local, short window", short, roomy),
        ("local, capped", local, tight),
        ("catalog, capped", catalog, tight),
    )
    capped = 0
    for name, record, ram_total in rows:
        assert record.facts is not None
        n_ctx, own, ceiling = _context_size(record, ram_total)
        runner = run.app_context(record, record.facts, ram_total)
        _LOG.info("%s: app %s (model %s, ceiling %s), runner %s", name, n_ctx, own, ceiling, runner)
        assert runner == (n_ctx, ceiling), name
        if n_ctx < own:
            capped += 1
    assert capped == 2
