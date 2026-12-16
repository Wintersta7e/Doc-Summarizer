# SPDX-License-Identifier: MIT
"""The bridge's compute settings reach the loaded model without a reload."""

from __future__ import annotations

import functools
import threading
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication

from docsummarizer import hardware
from docsummarizer.model_manager import summarizer_factory
from docsummarizer.ui.bridge import ConsoleBridge, SummaryEngine
from tests.fake_llama import LOAD_WAIT_MS, make_facts, make_record
from tests.gguf_writer import install_model
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelRecord
    from tests.fake_llama import FakeLlamaPackage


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
    """Read the machine, load a model and a document, as at launch."""
    bridge.start_up()
    _settle(bridge)
    bridge.request_load(make_record(tmp_path / "m.gguf", make_facts()), "acquired")
    _settle(bridge, LOAD_WAIT_MS)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    _settle(bridge)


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
    _ = install_model()
    bridge.checkModel()
    assert fake.threads == [plans[0].n_threads - 1]

    bridge.toggleGpu()
    bridge.reloadModel()  # built with the saved count: nothing left to apply
    assert plans[1].n_threads == plans[0].n_threads - 1
    assert fake.threads == [plans[0].n_threads - 1]
