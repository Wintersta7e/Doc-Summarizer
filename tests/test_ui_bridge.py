# SPDX-License-Identifier: MIT
"""Tests for the Qt <-> QML bridge controller (headless / offscreen).

The bridge runs long ops on a thread pool in production; tests use its
``synchronous=True`` seam so flows run inline and deterministically. A fake
summarizer stands in for the llama-cpp-backed one.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, TypedDict, cast

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy
from typing_extensions import override

from docsummarizer.model_manager import (
    LANGUAGE_AUTO,
    RunStats,
    StructuredSummary,
    SummaryPoint,
    SummaryProgress,
)
from docsummarizer.provenance import SourceSpan
from docsummarizer.settings import load_settings
from docsummarizer.ui.bridge import (
    ConsoleBridge,
    SummaryEngine,
    _quant_label,
    join_printed_lines,
    summary_to_variant,
)

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from tests.acquisition_support import ModelsRoot


class _PointVariant(TypedDict):
    """The keys of one marshalled summary point these tests read."""

    text: str
    start: int
    end: int
    hasCitation: bool


class _SummaryVariant(TypedDict):
    """The keys of a marshalled summary these tests read."""

    summaryType: str
    lead: str
    points: list[_PointVariant]
    sections: dict[str, list[_PointVariant]]


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _signal_args(spy: QSignalSpy, index: int = 0) -> list[object]:
    """The arguments of the index-th emission a spy recorded."""
    args: list[object] = spy.at(index)
    return args


def _as_variant(value: object) -> _SummaryVariant:
    """Read a marshalled summary as the keys these tests check."""
    return cast("_SummaryVariant", value)


class _FakeSummarizer(SummaryEngine):
    def __init__(self) -> None:
        self.closed: bool = False
        self.n_ctx: int = 4096
        # Last output language the bridge asked for, so tests can assert the
        # saved setting actually reaches inference.
        self.language: str | None = None
        self.seed: int | None = None
        # Every thread count the bridge handed the loaded model, in order.
        self.threads: list[int] = []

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
        self.language = language
        self.seed = seed
        return StructuredSummary(
            summary_type,
            "the lead",
            [SummaryPoint("a point", SourceSpan(0, 5, "Hello", 1.0))],
            None,
            "rendered text",
            parts_total=1,
            parts_failed=0,
            cut_short=False,
            degraded_reason=None,
        )

    @override
    def warm_up(self) -> None:
        pass

    @override
    def set_threads(self, n: int) -> None:
        self.threads.append(n)

    @override
    def close(self) -> None:
        self.closed = True


def _qt(bridge: ConsoleBridge, name: str) -> object:
    """Read a bridge property through Qt's meta-object, as QML reads it."""
    return cast("object", bridge.property(name))


def _bridge(*, synchronous: bool = True) -> ConsoleBridge:
    return ConsoleBridge(
        summarizer_factory=lambda _record, _plan, _n_ctx: _FakeSummarizer(),
        synchronous=synchronous,
    )


# --------------------------------------------------------------------------- #
# Pure marshalling
# --------------------------------------------------------------------------- #
def test_quant_label_parses_gguf_filename() -> None:
    assert _quant_label("Qwen3-4B-Instruct-2507-Q4_K_M.gguf") == "Q4_K_M"
    assert _quant_label("model-without-quant.gguf") == ""


def test_summary_to_variant_shapes_points_and_sections() -> None:
    summary = StructuredSummary(
        "structured",
        None,
        [],
        {
            "PURPOSE": [SummaryPoint("p", SourceSpan(2, 7, "world", 0.9))],
            "CONCLUSIONS": [SummaryPoint("c", None)],
        },
        "txt",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )
    marshalled = summary_to_variant(summary)
    variant = _as_variant(marshalled)
    assert variant["summaryType"] == "structured"
    purpose = variant["sections"]["PURPOSE"][0]
    assert purpose["start"] == 2
    assert purpose["end"] == 7
    assert purpose["hasCitation"] is True
    assert variant["sections"]["CONCLUSIONS"][0]["hasCitation"] is False
    told = ("degraded", "cutShort", "partsTotal", "partsFailed", "language", "elapsedSec", "words")
    assert [marshalled[name] for name in told] == [False, False, 1, 0, "", -1.0, 1]
    prose = StructuredSummary(
        "detailed",
        "The river mill 水車",
        [],
        None,
        "The river mill 水車",
        parts_total=3,
        parts_failed=3,
        cut_short=True,
        degraded_reason="all_parts",
        run_stats=RunStats(4, 1, None, None, None, 90, None, 12.5),
        language="English",
    )
    marshalled = summary_to_variant(prose)
    assert [marshalled[name] for name in told] == [True, True, 3, 3, "English", 12.5, 5]


# --------------------------------------------------------------------------- #
# Model lifecycle + summarize flow
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("qapp")
def test_check_model_loads_when_present(models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    assert _qt(bridge, "modelState") == "ready"


class _CountingFake(_FakeSummarizer):
    """Fake that records how many times inference is invoked."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: int = 0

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
        return super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )


def _loaded_bridge(
    tmp_path: Path, models_root: ModelsRoot, *, fake: _FakeSummarizer | None = None
) -> tuple[ConsoleBridge, _FakeSummarizer]:
    _ = models_root.install_verified()
    summarizer = fake or _FakeSummarizer()
    bridge = ConsoleBridge(
        summarizer_factory=lambda _record, _plan, _n_ctx: summarizer, synchronous=True
    )
    bridge.checkModel()
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    return bridge, summarizer


@pytest.mark.usefixtures("qapp")
def test_save_summary_writes_displayed_summary_without_rerunning(
    tmp_path: Path, models_root: ModelsRoot
) -> None:
    fake = _CountingFake()
    bridge, _ = _loaded_bridge(tmp_path, models_root, fake=fake)
    assert fake.calls == 1
    out = tmp_path / "out.txt"
    bridge.saveSummary(out.as_uri())
    assert fake.calls == 1  # save must NOT run inference again
    assert out.read_text(encoding="utf-8").strip() != ""


@pytest.mark.usefixtures("qapp")
def test_save_summary_without_a_summary_raises_issue(tmp_path: Path) -> None:
    bridge = _bridge()  # no model, so the document has no summary yet
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    spy = QSignalSpy(bridge.toast)
    out = tmp_path / "out.txt"
    bridge.saveSummary(out.as_uri())
    assert not out.exists()
    assert spy.count() == 0
    assert cast("dict[str, object]", _qt(bridge, "issue"))["kind"] == "save-failed"


@pytest.mark.usefixtures("qapp")
def test_url_to_path_slot_exposed_to_qml() -> None:
    bridge = _bridge()
    assert bridge.urlToPath("file:///C:/x/y.pdf") == "C:/x/y.pdf"


@pytest.mark.usefixtures("qapp")
def test_batch_bad_folder_is_refused_instead_of_crashing(
    tmp_path: Path, models_root: ModelsRoot
) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    spy = QSignalSpy(bridge.toast)
    bridge.batchProcess(str(tmp_path / "does-not-exist"), str(tmp_path / "out"), {})
    assert spy.count() == 0
    assert "does-not-exist" in str(_qt(bridge, "batchRefusal"))
    assert _qt(bridge, "busy") is False


@pytest.mark.usefixtures("qapp")
def test_batch_creates_missing_output_dir(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "a.txt").write_text("Hello world. More text here.", encoding="utf-8")
    out = tmp_path / "out_missing"
    bridge.batchProcess(str(src), str(out), {})
    assert out.is_dir()
    assert (out / "a.txt.detailed.txt").exists()


@pytest.mark.usefixtures("qapp")
def test_async_load_document_completes_off_thread(tmp_path: Path, models_root: ModelsRoot) -> None:
    """The real off-thread worker path must finish.

    Regression guard for the Worker being garbage-collected before run()
    completes (QThreadPool.start keeps no Python reference), which silently lost
    the result and hung every async op. Uses synchronous=False on purpose — the
    sync test seam cannot catch this.
    """
    _ = models_root.install_verified()
    bridge = ConsoleBridge(synchronous=False)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. Real off-thread extraction here.", encoding="utf-8")

    loop = QEventLoop()

    def on_doc_changed() -> None:
        if _qt(bridge, "extractedText"):
            loop.quit()

    _ = bridge.docChanged.connect(on_doc_changed)
    timed_out = {"v": False}

    def on_timeout() -> None:
        timed_out["v"] = True
        loop.quit()

    QTimer.singleShot(8000, on_timeout)
    bridge.loadDocument(doc.as_uri())
    _ = loop.exec()

    assert not timed_out["v"], "async loadDocument hung (worker GC'd before completion)"
    assert _qt(bridge, "hasDoc") is True
    assert _qt(bridge, "busy") is False


@pytest.mark.usefixtures("qapp")
def test_batch_same_stem_inputs_do_not_overwrite(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    src = tmp_path / "src"
    src.mkdir()
    _ = (src / "report.txt").write_text("Hello world one.", encoding="utf-8")
    _ = (src / "report.md").write_text("Hello world two.", encoding="utf-8")
    out = tmp_path / "out"
    bridge.batchProcess(str(src), str(out), {})
    produced = sorted(p.name for p in out.glob("*.detailed.txt"))
    # both saved, neither overwritten
    assert produced == ["report.md.detailed.txt", "report.txt.detailed.txt"], produced


@pytest.mark.usefixtures("qapp")
def test_url_to_path_handles_windows_and_posix_urls() -> None:
    # A QML FileDialog hands back a file:// URL; a Windows URL must not keep the
    # spurious leading slash before the drive letter (the cause of the silent
    # file-open failure on Windows). This must hold on every platform.
    bridge = _bridge()
    assert bridge.urlToPath("file:///C:/Users/me/report.pdf") == "C:/Users/me/report.pdf"
    assert bridge.urlToPath("file:///home/me/report.pdf") == "/home/me/report.pdf"
    assert bridge.urlToPath("/home/me/report.pdf") == "/home/me/report.pdf"


@pytest.mark.usefixtures("qapp")
def test_load_document_from_file_url(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    doc = tmp_path / "sample.txt"
    _ = doc.write_text("Hello world. This is a real document.", encoding="utf-8")
    bridge.loadDocument(doc.as_uri())  # file:///...
    assert _qt(bridge, "hasDoc") is True
    assert _qt(bridge, "extractedText") != ""


# --------------------------------------------------------------------------- #
# Settings: every setter persists immediately; threads apply without reload
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("qapp")
def test_threads_reach_the_loaded_model_without_reload(
    tmp_path: Path, models_root: ModelsRoot
) -> None:
    """A thread change is saved at once and handed to the loaded model; nothing reloads.

    Catches a change kept in memory until a reload.
    """
    bridge, fake = _loaded_bridge(tmp_path, models_root)
    before = len(fake.threads)

    bridge.setThreads(3)
    assert _qt(bridge, "threads") == 3
    assert load_settings().n_threads == 3
    assert fake.threads[before:] == [3]

    bridge.setThreads(0)
    assert _qt(bridge, "threadsAuto") is True
    assert load_settings().n_threads is None
    assert fake.threads[before:] == [3, _qt(bridge, "threads")]


@pytest.mark.usefixtures("qapp")
def test_set_appearance_persists() -> None:
    bridge = _bridge()
    bridge.setAppearance("Dark")
    assert load_settings().appearance == "Dark"


@pytest.mark.usefixtures("qapp")
def test_set_output_language_persists_without_arming_reload() -> None:
    """The language lives in the prompt, so the loaded model needs no reload."""
    bridge = _bridge()
    bridge.setOutputLanguage("Chinese")
    assert load_settings().output_language == "Chinese"
    assert _qt(bridge, "outputLanguage") == "Chinese"


@pytest.mark.usefixtures("qapp")
def test_output_language_reaches_summarize(tmp_path: Path, models_root: ModelsRoot) -> None:
    fake = _FakeSummarizer()
    bridge, _ = _loaded_bridge(tmp_path, models_root, fake=fake)
    bridge.setOutputLanguage("Japanese")
    bridge.summarize()
    assert (fake.language, fake.seed) == ("Japanese", 0)


@pytest.mark.usefixtures("qapp")
def test_output_language_reaches_batch(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    fake = _FakeSummarizer()
    bridge = ConsoleBridge(summarizer_factory=lambda _record, _plan, _n_ctx: fake, synchronous=True)
    bridge.checkModel()
    bridge.setOutputLanguage("French")
    _ = (tmp_path / "a.txt").write_text("Document A content here.", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    bridge.batchProcess(str(tmp_path), str(out), {})

    assert fake.language == "French"


@pytest.mark.usefixtures("qapp")
def test_output_language_defaults_to_auto_at_summarize(
    tmp_path: Path, models_root: ModelsRoot
) -> None:
    fake = _FakeSummarizer()
    bridge, _ = _loaded_bridge(tmp_path, models_root, fake=fake)
    bridge.summarize()
    assert fake.language == LANGUAGE_AUTO


# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
@pytest.mark.usefixtures("qapp")
def test_batch_process_summarizes_folder(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()

    _ = (tmp_path / "a.txt").write_text("Document A content here.", encoding="utf-8")
    _ = (tmp_path / "b.md").write_text("Document B content here.", encoding="utf-8")
    _ = (tmp_path / "ignore.png").write_bytes(b"not a document")
    out = tmp_path / "out"
    out.mkdir()

    spy = QSignalSpy(bridge.batchComplete)
    bridge.batchProcess(str(tmp_path), str(out), {})

    assert spy.count() == 1
    result = cast("dict[str, object]", _signal_args(spy)[0])
    assert result["written"] == 2
    assert result["total"] == 2  # the .png is not a supported document
    assert result["failed"] == 0
    assert (out / "a.txt.detailed.txt").exists()
    assert (out / "b.md.detailed.txt").exists()


@pytest.mark.usefixtures("qapp")
def test_batch_process_no_documents_is_refused(tmp_path: Path, models_root: ModelsRoot) -> None:
    _ = models_root.install_verified()
    bridge = _bridge()
    bridge.checkModel()
    out = tmp_path / "out"
    out.mkdir()
    spy = QSignalSpy(bridge.toast)
    bridge.batchProcess(str(tmp_path), str(out), {})  # empty folder
    assert spy.count() == 0
    assert str(_qt(bridge, "batchRefusal")).startswith("No supported documents found")


# --------------------------------------------------------------------------- #
# Batch: never replace an unchecked file
# --------------------------------------------------------------------------- #
_SENTINEL = b"a file the user wrote\n"


class _CountingSummarizer(_FakeSummarizer):
    """Counts summaries and runs an optional hook inside each model call."""

    def __init__(self, hook: Callable[[str], None] | None = None) -> None:
        super().__init__()
        self.calls: int = 0
        self.hook: Callable[[str], None] | None = hook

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
        if self.hook is not None:
            self.hook(text)
        return super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )


def _batch_bridge(fake: _FakeSummarizer, models_root: ModelsRoot) -> ConsoleBridge:
    _ = models_root.install_verified()
    bridge = ConsoleBridge(summarizer_factory=lambda _record, _plan, _n_ctx: fake, synchronous=True)
    bridge.checkModel()
    return bridge


def _batch_inputs(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        _ = (folder / name).write_text(f"content of {name}", encoding="utf-8")
    return folder


def _rows_by_name(bridge: ConsoleBridge) -> dict[str, dict[str, object]]:
    rows = cast("list[dict[str, object]]", _qt(bridge, "batchRows"))
    return {str(row["name"]): row for row in rows}


@pytest.mark.usefixtures("qapp")
def test_batch_never_replaces_unchecked_files(tmp_path: Path, models_root: ModelsRoot) -> None:
    """Catches Batch without the existence check: it replaces the planned output."""
    fake = _CountingSummarizer()
    bridge = _batch_bridge(fake, models_root)
    src = _batch_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = tmp_path / "out"
    out.mkdir()
    planned = out / "c.txt.detailed.txt"
    _ = planned.write_bytes(_SENTINEL)
    user_file = out / "a_summary.txt"
    _ = user_file.write_bytes(_SENTINEL)
    mtimes = {p: p.stat().st_mtime_ns for p in (planned, user_file)}

    bridge.batchProcess(str(src), str(out), {})

    rows = _rows_by_name(bridge)
    identical = sum(
        p.read_bytes() == _SENTINEL and p.stat().st_mtime_ns == mtimes[p] for p in mtimes
    )
    written = sum((out / n).exists() for n in ("a.txt.detailed.txt", "b.md.detailed.txt"))
    _LOG.info("written=%s preexisting_identical=%s", written, identical)
    assert rows["c.txt"]["status"] == "SKIPPED"
    assert rows["c.txt"]["reason"] == "summary exists"
    assert written == 2
    assert identical == 2
    assert fake.calls == 2


@pytest.mark.usefixtures("qapp")
def test_batch_outputs_are_distinct_and_unscanned(tmp_path: Path, models_root: ModelsRoot) -> None:
    """Catches stem-based names (a.txt and a.md collide) and a rescan of the outputs."""
    fake = _CountingSummarizer()
    bridge = _batch_bridge(fake, models_root)
    src = _batch_inputs(tmp_path / "in", "a.txt", "a.md")
    out = src / "summaries"

    bridge.batchProcess(str(src), str(out), {})
    first = _rows_by_name(bridge)
    bridge.batchProcess(str(src), str(out), {})
    second = _rows_by_name(bridge)

    _LOG.info("rows per run: %s, %s", len(first), len(second))
    assert sorted(p.name for p in out.iterdir()) == ["a.md.detailed.txt", "a.txt.detailed.txt"]
    assert len(first) == len(second) == 2
    assert all(row["status"] == "DONE" for row in first.values())
    assert all(row["status"] == "SKIPPED" for row in second.values())
    assert fake.calls == 2


@pytest.mark.usefixtures("qapp")
def test_batch_output_equal_to_input_is_refused(tmp_path: Path, models_root: ModelsRoot) -> None:
    """Catches Batch without the output-equals-input check: it writes into the input."""
    fake = _CountingSummarizer()
    bridge = _batch_bridge(fake, models_root)
    src = _batch_inputs(tmp_path / "in", "a.txt", "b.md")
    (src / "sub").mkdir()
    before = sorted(src.rglob("*"))

    for out in (src, src / "sub" / ".."):
        spy = QSignalSpy(bridge.toast)
        bridge.batchProcess(str(src), str(out), {})
        assert spy.count() == 0
        assert str(_qt(bridge, "batchRefusal")).startswith("Choose a different output folder")
        assert _qt(bridge, "busy") is False
        assert _qt(bridge, "batchRows") == []

    assert sorted(src.rglob("*")) == before
    assert fake.calls == 0


@pytest.mark.usefixtures("qapp")
def test_batch_refusals_show_the_planner_reason(tmp_path: Path, models_root: ModelsRoot) -> None:
    """Catches Batch dropping a planner refusal, or creating the output folder first."""
    fake = _CountingSummarizer()
    bridge = _batch_bridge(fake, models_root)
    empty = _batch_inputs(tmp_path / "empty", "notes.bin")
    src = _batch_inputs(tmp_path / "in", "a.txt")
    a_file = tmp_path / "file.txt"
    _ = a_file.write_bytes(_SENTINEL)
    cases = [
        (empty, tmp_path / "out", f"No supported documents found in: {empty}"),
        (src, a_file, f"{a_file} is a file, not a folder; rename or move it, or choose another"),
    ]

    for folder, out, reason in cases:
        spy = QSignalSpy(bridge.toast)
        bridge.batchProcess(str(folder), str(out), {})
        refusal = str(_qt(bridge, "batchRefusal"))
        _LOG.info("refusal: %r", refusal)
        assert spy.count() == 0
        assert refusal.startswith(reason)
        assert _qt(bridge, "batchRows") == []

    assert not (tmp_path / "out").exists()
    assert a_file.read_bytes() == _SENTINEL
    assert fake.calls == 0


@pytest.mark.windows
@pytest.mark.usefixtures("qapp")
def test_batch_two_writers_appeared_during_run(tmp_path: Path, models_root: ModelsRoot) -> None:
    """Catches Batch publishing over a file that appeared after its check."""
    out = tmp_path / "out"
    target = out / "b.md.detailed.txt"

    def other_writer(text: str) -> None:
        if text == "content of b.md":
            _ = target.write_bytes(_SENTINEL)

    bridge = _batch_bridge(_CountingSummarizer(other_writer), models_root)
    src = _batch_inputs(tmp_path / "in", "a.txt", "b.md")

    bridge.batchProcess(str(src), str(out), {})

    row = _rows_by_name(bridge)["b.md"]
    assert target.read_bytes() == _SENTINEL
    assert row["status"] == "SKIPPED"
    assert row["reason"] == "appeared during run"
    assert sorted(out.glob("*.partial")) == []


_FULL = "The mill by the river ground its flour all night while the baker slept on"
_SHORT = "until the morning came."
_ZH = "磨坊主人整夜在河边磨面粉而面包师傅一直睡到天亮才起来开店门做生意去了"
_JA = "製粉所の主人は川のほとりで一晩中小麦粉をひきパン屋は朝まで眠っていたのだ"
_BODY = f"{_FULL}\n" * 6 + f"{_FULL}."
_JOINED = f"{_FULL} " * 6 + f"{_FULL}."

# What a PDF gives, and what the source pane makes of it.
_PRINTED_LINES = {
    "running text": (_BODY, _JOINED),
    "a heading": (f"The mill\n{_BODY}", f"The mill\n{_JOINED}"),
    "a paragraph's short last line": (
        f"{_FULL}\n{_SHORT}\n{_FULL}\n{_SHORT}",
        f"{_FULL} {_SHORT}\n{_FULL} {_SHORT}",
    ),
    "a blank line": (f"{_BODY}\n\n{_BODY}\n \n{_BODY}", f"{_JOINED}\n\n{_JOINED}\n \n{_JOINED}"),
    "a bulleted list": (
        f"{_FULL}\n\u2022 {_FULL}\n{_FULL}\n- {_FULL}",
        f"{_FULL}\n\u2022 {_FULL} {_FULL}\n- {_FULL}",
    ),
    "a numbered list": (
        f"{_FULL}\n1. {_FULL}\n{_FULL}\n(2) {_FULL}\n12) {_FULL}",
        f"{_FULL}\n1. {_FULL} {_FULL}\n(2) {_FULL}\n12) {_FULL}",
    ),
    "a year at a line's start": (f"{_FULL}\n1987. {_FULL}", f"{_FULL} 1987. {_FULL}"),
    "a verse": (
        f"{_BODY}\n\nThe river runs,\nthe mill wheel turns,\nthe candle burns.",
        f"{_JOINED}\n\nThe river runs,\nthe mill wheel turns,\nthe candle burns.",
    ),
    "nothing but verse": ("The river runs by the mill,\n" * 9, "The river runs by the mill,\n" * 9),
    "a table": (
        f"Day Sacks\nMonday 12\nTuesday 14\n{_BODY}",
        f"Day Sacks\nMonday 12\nTuesday 14\n{_JOINED}",
    ),
    "a hyphen at a line's end": (f"{_FULL} well-\nknown {_FULL}", f"{_FULL} well- known {_FULL}"),
    "Chinese": (f"{_ZH}\n{_ZH}\n磨坊。\n{_ZH}", f"{_ZH}\u200b{_ZH}\u200b磨坊。\n{_ZH}"),
    "a Chinese list": (
        f"{_ZH}\n1、{_ZH}\n\uff082\uff09{_ZH}",
        f"{_ZH}\n1、{_ZH}\n\uff082\uff09{_ZH}",
    ),
    "Japanese": (f"{_JA}\n{_JA}", f"{_JA}\u200b{_JA}"),
    "Chinese before Latin": (f"{_ZH}\n{_FULL}", f"{_ZH} {_FULL}"),
    "line ends of Windows": (
        f"{_FULL}\r\n{_FULL}\r\n\r\n{_ZH}\r\n{_ZH}",
        f"{_FULL} \u200b{_FULL}\r\n\r\n{_ZH}\u200b\u200b{_ZH}",
    ),
    "one line only": (_FULL, _FULL),
    "no text": ("", ""),
    "blanks only": ("\u3000" * 90 + "\n" + " " * 90, "\u3000" * 90 + "\n" + " " * 90),
    "one endless line among printed ones": (
        f"{_BODY}\n" + "flour " * 400,
        f"{_BODY}\n" + "flour " * 400,
    ),
}


@pytest.mark.parametrize("kind", _PRINTED_LINES)
def test_printed_lines_become_running_text_of_the_same_length(kind: str) -> None:
    """Only a full line runs on into the next, and every character keeps its place.

    Mutation caught: a break removed, not replaced; a blank line or a list
    joined; a blank between two Chinese characters.
    """
    printed, shown = _PRINTED_LINES[kind]
    assert join_printed_lines(printed) == shown
    assert len(shown) == len(printed)


@pytest.mark.parametrize("name", ["mill.txt", "mill.md", "mill.docx", "mill.rtf", "MILL.PDF"])
def test_only_a_pdf_is_shown_without_its_printed_lines(name: str) -> None:
    """Every other document is shown as it is, and a PDF's own text stays what it was.

    Mutation caught: the lines of a text file joined.
    """
    bridge = ConsoleBridge()
    bridge._current_file, bridge._extracted_text = name, _BODY
    assert bridge.property("sourceText") == (_JOINED if name == "MILL.PDF" else _BODY)
    assert bridge.property("extractedText") == _BODY
