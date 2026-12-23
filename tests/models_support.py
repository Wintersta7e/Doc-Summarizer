# SPDX-License-Identifier: MIT
"""A seeded models folder, and factories whose models count, wait or fail on demand."""

from __future__ import annotations

import queue
import threading
import time
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication
from typing_extensions import override

from docsummarizer.model_manager import SummarizationCancelledError
from tests.gguf_writer import write_model_gguf
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import (
        ModelConfig,
        ModelRecord,
        StructuredSummary,
        SummaryProgress,
    )
    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.acquisition_support import ModelsRoot

# A stalled wait's whole allowance; a passing run never uses it up.
WAIT_S = 60.0


def wait_until(done: Callable[[], bool], what: str) -> None:
    """Run queued signals until ``done()``; the sleep lets the workers have the interpreter."""
    deadline = time.monotonic() + WAIT_S
    while not done():
        if time.monotonic() > deadline:
            pytest.fail(f"never {what}")
        QCoreApplication.processEvents()
        time.sleep(0.002)


def read_document(bridge: ConsoleBridge, document: Path) -> None:
    """Load ``document`` and wait for its text or its failure: no pool holds that read."""
    bridge.loadDocument(str(document))
    wait_until(lambda: cast("object", bridge.property("docState")) != "extracting", "read")


def hold_document(bridge: ConsoleBridge, name: str = "", text: str = "text") -> None:
    """Give ``bridge`` a document whose text is ``text``, as if it had read one."""
    bridge._current_file = name
    bridge._extracted_text = text
    bridge._doc_state = "ready"
    bridge.docChanged.emit()


def stop_asked(bridge: ConsoleBridge) -> bool:
    """Whether the summary holding ``bridge``'s slot was told to stop."""
    return bridge._request is not None and bridge._request.cancel.is_set()


class _Answers(_FakeSummarizer):
    """A model with one answer to everything."""

    def __init__(self, answer: StructuredSummary) -> None:
        super().__init__()
        self.answer: StructuredSummary = answer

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
        return self.answer


def show_summary(bridge: ConsoleBridge, summary: StructuredSummary) -> None:
    """Have ``bridge`` summarize its document with a model that answers ``summary``.

    The model it had, if any, is back in place afterwards.
    """
    had, bridge._summarizer = bridge._summarizer, _Answers(summary)
    bridge._summary_type = summary.summary_type
    bridge.summaryTypeChanged.emit()
    bridge.summarize()
    wait_until(lambda: not bridge.property("busy"), "summarized")
    bridge._summarizer = had
    assert bridge.property("summaryState") == "done"


class FakeClock:
    """A clock that stands still between two steps, and notes the threads that read it."""

    def __init__(self) -> None:
        """Start at 100 seconds."""
        self.now: float = 100.0
        self.readers: set[int] = set()

    def __call__(self) -> float:
        """The time, in seconds."""
        self.readers.add(threading.get_ident())
        return self.now


class ReportingModel(_FakeSummarizer):
    """A model whose call makes the progress reports it is handed, on its worker, until it ends."""

    def __init__(self) -> None:
        """Wait for the first report."""
        super().__init__()
        self._inbox: queue.Queue[SummaryProgress | None] = queue.Queue()
        self._made: threading.Semaphore = threading.Semaphore(0)

    def report(self, progress: SummaryProgress) -> None:
        """Have the running call make ``progress``, and deliver it to this thread."""
        self._inbox.put(progress)
        wait_until(lambda: self._made.acquire(blocking=False), "reported")
        QCoreApplication.processEvents()

    def finish(self) -> None:
        """Let the running call return its summary, or end as stopped when it was told to."""
        self._inbox.put(None)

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
        while (progress := self._inbox.get(timeout=WAIT_S)) is not None:
            if on_progress is not None:
                on_progress(progress)
            self._made.release()
        if should_cancel is not None and should_cancel():
            raise SummarizationCancelledError
        return super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )


class FakeFactory:
    """Builds models whose window is ``n_ctx``, whatever was asked for, or raises ``error``."""

    def __init__(self, *, n_ctx: int = 4096) -> None:
        """Build nothing yet."""
        self.n_ctx: int = n_ctx
        # The key of every model asked for, in order.
        self.builds: list[str] = []
        self.error: BaseException | None = None

    def __call__(self, record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> _FakeSummarizer:
        """Build ``record``'s stand-in."""
        self.builds.append(record.key)
        if self.error is not None:
            raise self.error
        model = _FakeSummarizer()
        model.n_ctx = self.n_ctx
        return model


class GatedModel(_FakeSummarizer):
    """A model whose summary waits for ``let_go``, then ends as a real one does: stopped or done."""

    def __init__(self, key: str, log: list[str]) -> None:
        """Hold nothing yet; ``log`` gets each call, its end and the closing."""
        super().__init__()
        self.key: str = key
        self.log: list[str] = log
        self.started: threading.Event = threading.Event()
        self.let_go: threading.Event = threading.Event()
        self.let_go.set()
        self.closed_in_call: bool = False
        # The text of every call, in order, and the type and seed asked for with it.
        self.texts: list[str] = []
        self.asked: list[tuple[str, int]] = []
        # How a call told to stop ends: it "stops", it "finishes" in spite of it, or it "breaks".
        self.ending: str = "stops"
        self._in_call: bool = False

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
        self._in_call = True
        self.texts.append(text)
        self.asked.append((summary_type, seed))
        self.started.set()
        assert self.let_go.wait(WAIT_S)
        self._in_call = False
        stopped = should_cancel is not None and should_cancel()
        self.log.append(f"{'stopped' if stopped else 'done'} {self.key}")
        if stopped and self.ending == "breaks":
            raise RuntimeError(self.ending)
        if stopped and self.ending == "stops":
            raise SummarizationCancelledError
        return super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )

    @override
    def close(self) -> None:
        self.closed_in_call = self.closed_in_call or self._in_call
        self.log.append(f"close {self.key}")
        super().close()


class GatedFactory(FakeFactory):
    """Builds ``GatedModel``s; a model in ``failing`` raises, one in ``gates`` waits first."""

    def __init__(self) -> None:
        """Fail and hold nothing yet."""
        super().__init__()
        self.failing: dict[str, BaseException] = {}
        self.gates: dict[str, threading.Event] = {}
        self.log: list[str] = []
        self.models: list[GatedModel] = []
        # The most models alive at once, the one being built included.
        self.peak: int = 0

    @override
    def __call__(self, record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> GatedModel:
        """Build ``record``'s stand-in."""
        self.builds.append(record.key)
        self.log.append(f"build {record.key}")
        self.peak = max(self.peak, 1 + sum(not model.closed for model in self.models))
        gate = self.gates.get(record.key)
        assert gate is None or gate.wait(WAIT_S)
        if record.key in self.failing:
            raise self.failing[record.key]
        model = GatedModel(record.key, self.log)
        self.models.append(model)
        return model


def post_spy(
    bridge: ConsoleBridge, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, dict[str, object]]]:
    """Every problem ``bridge`` reports from now on, as its kind and its facts."""
    posts: list[tuple[str, dict[str, object]]] = []

    def post_issue(kind: str, detail: Mapping[str, object]) -> None:
        posts.append((kind, dict(detail)))

    monkeypatch.setattr(bridge, "_post_issue", post_issue)
    return posts


def seed_models(
    root: ModelsRoot,
    *,
    verified: Sequence[ModelConfig] = (),
    unchecked: Sequence[ModelConfig] = (),
    local: Sequence[str] = (),
    refused: Sequence[str] = (),
) -> dict[str, Path]:
    """Fill the models folder: catalog files by entry, other files by name.

    A ``refused`` file holds bytes that are no model at all.

    Returns:
        Each file's path, by its row's key.
    """
    paths = {entry.id: root.write_verified(entry) for entry in verified}
    paths |= {entry.id: root.write_unchecked(entry) for entry in unchecked}
    for name in local:
        path = write_model_gguf(root.path / name, chat_template="shape:ok")
        paths[str(path.absolute())] = path
    for name in refused:
        path = root.path / name
        _ = path.write_bytes(b"not a model file")
        paths[str(path.absolute())] = path
    return paths
