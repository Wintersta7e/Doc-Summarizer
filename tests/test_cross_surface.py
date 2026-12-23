# SPDX-License-Identifier: MIT
"""Batch, the CLI and Save: one entry point, one result, one renderer.

Each surface runs a document through the same summarizer seam and writes
through ``io_helpers``. These tests drive the real surfaces (``ConsoleBridge``
in synchronous mode, ``cli.main`` with a patched argv) and compare what each
one called, got and wrote.
"""

from __future__ import annotations

import dataclasses
import logging
import re
import sys
import threading
from typing import TYPE_CHECKING, NoReturn, TypedDict, cast

import pytest
from PySide6.QtGui import QGuiApplication
from typing_extensions import Unpack, override

from docsummarizer import acquisition, cli, io_helpers, model_manager
from docsummarizer.document_parser import ExtractFailure
from docsummarizer.model_manager import (
    LANGUAGE_AUTO,
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    SUMMARY_TYPES,
    StructuredSummary,
    SummarizationCancelledError,
    Summarizer,
    SummaryPoint,
    SummaryProgress,
)
from docsummarizer.provenance import SourceSpan
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import failure_text
from tests.acquisition_support import install_verified
from tests.cli_support import fake_native, fake_report
from tests.gguf_writer import install_model
from tests.pipeline_fakes import (
    DETAILED_CT_REPLY,
    DETAILED_REPLY,
    STRUCTURED_REPLY,
    ScriptLLM,
    consolidate,
    long_document,
    make_summarizer,
    short_document,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from tests.pipeline_fakes import Respond

# The bridge's load passes the gate: the default model is a verified few-byte twin.
pytestmark = pytest.mark.usefixtures("models_root")

_LOG = logging.getLogger(__name__)
_N_CTX = 4096
_SOURCE = "report.txt"


@pytest.fixture
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@dataclasses.dataclass(frozen=True)
class _Entry:
    surface: str
    method: str
    summary_type: str
    result: StructuredSummary | None


class _Options(TypedDict, total=False):
    """The entry points' keyword options, passed through unchanged."""

    should_cancel: Callable[[], bool] | None
    language: str
    seed: int
    on_progress: Callable[[SummaryProgress], None] | None


class _Recording:
    """A scripted ``Summarizer`` that records each entry-point call of one surface."""

    def __init__(self, surface: str, entries: list[_Entry], llm: ScriptLLM) -> None:
        self.surface: str = surface
        self.entries: list[_Entry] = entries
        self.llm: ScriptLLM = llm
        self.inner: Summarizer = make_summarizer(llm, _N_CTX)
        self.n_ctx: int = _N_CTX

    def summarize_structured(
        self, text: str, summary_type: str = SUMMARY_TYPE_DETAILED, **options: Unpack[_Options]
    ) -> StructuredSummary:
        result = self.inner.summarize_structured(text, summary_type, **options)
        self.entries.append(_Entry(self.surface, "summarize_structured", summary_type, result))
        return result

    def summarize(
        self, text: str, summary_type: str = SUMMARY_TYPE_DETAILED, **options: Unpack[_Options]
    ) -> str:
        self.entries.append(_Entry(self.surface, "summarize", summary_type, None))
        return self.inner.summarize(text, summary_type, **options)

    def set_threads(self, n: int) -> None:
        self.inner.set_threads(n)

    def close(self) -> None:
        pass


class _Fixed:
    """Returns a fixed result per type after reporting ``steps`` steps, or raises ``error``."""

    def __init__(
        self,
        results: Mapping[str, StructuredSummary],
        *,
        steps: int = 1,
        error: Exception | None = None,
    ) -> None:
        self.n_ctx: int = _N_CTX
        self.results: Mapping[str, StructuredSummary] = results
        self.steps: int = steps
        self.error: Exception | None = error

    def summarize_structured(
        self,
        text: str,
        summary_type: str = SUMMARY_TYPE_DETAILED,
        **options: Unpack[_Options],
    ) -> StructuredSummary:
        del text
        on_progress = options.get("on_progress")
        if self.error is not None:
            raise self.error
        for k in range(self.steps if on_progress is not None else 0):
            assert on_progress is not None
            on_progress(SummaryProgress("reading", k, self.steps))
            on_progress(SummaryProgress("writing", k, self.steps))
        return self.results[summary_type]

    def summarize(self, text: str, summary_type: str = SUMMARY_TYPE_DETAILED, **_: object) -> str:
        return self.summarize_structured(text, summary_type).text

    def warm_up(self) -> None:
        pass

    def set_threads(self, n: int) -> None:
        del n

    def close(self) -> None:
        pass


class _StopPressed(_Fixed):
    """``_Fixed``, with Stop pressed while the call runs; the call ends as it would anyway."""

    def __init__(
        self,
        stop: threading.Event,
        results: Mapping[str, StructuredSummary],
        error: Exception | None,
    ) -> None:
        super().__init__(results, error=error)
        self.stop: threading.Event = stop

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str = SUMMARY_TYPE_DETAILED,
        **options: Unpack[_Options],
    ) -> StructuredSummary:
        self.stop.set()
        return super().summarize_structured(text, summary_type, **options)


def _respond(summary_type: str) -> Respond:
    reply = {SUMMARY_TYPE_DETAILED: DETAILED_REPLY, SUMMARY_TYPE_STRUCTURED: STRUCTURED_REPLY}

    def respond(
        _index: int, _messages: Sequence[Mapping[str, str]], kwargs: Mapping[str, object]
    ) -> str:
        if "response_format" in kwargs:
            return reply[summary_type]
        return "The mill grinds barley all year."

    return respond


def _bridge(engine: object) -> ConsoleBridge:
    _ = install_verified()
    bridge = ConsoleBridge(
        summarizer_factory=lambda _record, _plan, _n_ctx: cast("_Fixed", engine),
        synchronous=True,
    )
    bridge.checkModel()
    return bridge


def _cli(monkeypatch: pytest.MonkeyPatch, make: Callable[[], object], *argv: str) -> None:
    _ = install_model()
    # The installed header stands in for the pinned file, so its hash is never checked.
    monkeypatch.setattr(acquisition, "load_gate", _verified)
    _ = fake_native(monkeypatch, fake_report(gpu=False))

    def factory(*_args: object, **_kwargs: object) -> object:
        return make()

    monkeypatch.setattr(model_manager, "summarizer_factory", factory)
    monkeypatch.setattr(sys, "argv", ["docsummarizer-cli", *argv])
    assert cli.main() == cli.EXIT_OK


def _verified(*_args: object, **_kwargs: object) -> str:
    """The load gate's answer for a file the test treats as the pinned one."""
    return "verified"


def _source(tmp_path: Path, text: str) -> Path:
    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    doc = folder / _SOURCE
    _ = doc.write_text(text, encoding="utf-8")
    return doc


def _comparable(result: StructuredSummary | None) -> StructuredSummary | None:
    """``result`` with ``run_stats.wall_seconds`` zeroed: the one field time decides."""
    if result is None or result.run_stats is None:
        return result
    stats = dataclasses.replace(result.run_stats, wall_seconds=0.0)
    return dataclasses.replace(result, run_stats=stats)


def _save(bridge: ConsoleBridge, doc: Path, summary_type: str, *targets: Path) -> None:
    bridge.setSummaryType(summary_type)
    bridge.loadDocument(str(doc))
    for target in targets:
        bridge.saveSummary(target.as_uri())


def _batch(bridge: ConsoleBridge, folder: Path, summary_type: str, out: Path) -> None:
    bridge.batchProcess(str(folder), str(out), {"summaryType": summary_type})


@pytest.mark.usefixtures("qapp")
def test_one_entry_point_one_result_one_renderer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a surface calling ``summarize``, or writing through its own formatter."""
    doc = _source(tmp_path, short_document())
    entries: list[_Entry] = []
    files: dict[tuple[str, str, str], bytes] = {}
    stdout: dict[str, str] = {}
    for summary_type in SUMMARY_TYPES:

        def make(surface: str, summary_type: str = summary_type) -> _Recording:
            return _Recording(surface, entries, ScriptLLM(_respond(summary_type)))

        out = tmp_path / summary_type
        out.mkdir()
        _save(_bridge(make("save")), doc, summary_type, out / "save.txt", out / "save.md")
        _batch(_bridge(make("batch")), doc.parent, summary_type, out / "batch")
        for fmt in ("txt", "md"):
            _cli(
                monkeypatch,
                lambda: make("cli"),
                str(doc),
                "-t",
                summary_type,
                "-o",
                str(out / f"cli.{fmt}"),
            )
        _ = capsys.readouterr()
        _cli(monkeypatch, lambda: make("cli"), str(doc), "-t", summary_type)
        stdout[summary_type] = capsys.readouterr().out
        batch_file = out / "batch" / f"{_SOURCE}.{summary_type}.txt"
        for surface, path in [
            ("save", out / "save.txt"),
            ("save", out / "save.md"),
            ("batch", batch_file),
            ("cli", out / "cli.txt"),
            ("cli", out / "cli.md"),
        ]:
            files[surface, summary_type, path.suffix] = path.read_bytes()

    methods = sorted({(e.surface, e.summary_type, e.method) for e in entries})
    for surface, summary_type, method in methods:
        _LOG.info("%s %s: %s", surface, summary_type, method)
    assert {m for *_, m in methods} == {"summarize_structured"}

    for summary_type in SUMMARY_TYPES:
        results = [_comparable(e.result) for e in entries if e.summary_type == summary_type]
        assert len(results) == 5  # save, batch, cli x3
        assert all(r == results[0] for r in results)
        result = results[0]
        assert result is not None
        txt = {files[s, summary_type, ".txt"] for s in ("save", "batch", "cli")}
        md = {files[s, summary_type, ".md"] for s in ("save", "cli")}
        assert len(txt) == 1
        assert len(md) == 1
        assert stdout[summary_type] == io_helpers.render_summary(
            result, source_name=_SOURCE, fmt="txt"
        )


# Located source sentences (no ASCII punctuation, so Markdown shows them as
# written), and the model's own wording of the first, which a file never holds.
_QUOTE = "the river mill on the north bank ground barley every day"
_MODEL_QUOTE = "The river mill ground its barley daily"
_QUOTE_PURPOSE = "the ledger records every sack the mill ground"
_QUOTE_RESULTS = "sacks of barley left the mill each morning"
_OFFSET = 4242


def _span(quote: str) -> SourceSpan:
    return SourceSpan(_OFFSET, _OFFSET + len(quote), quote, 0.97)


def _result(
    summary_type: str,
    lead: str | None,
    points: list[SummaryPoint],
    sections: dict[str, list[SummaryPoint]] | None = None,
    **changes: object,
) -> StructuredSummary:
    base = StructuredSummary(
        summary_type,
        lead,
        points,
        sections,
        lead or "",
        1,
        0,
        cut_short=False,
        degraded_reason=None,
    )
    return dataclasses.replace(base, **changes)


_DETAILED = _result(
    SUMMARY_TYPE_DETAILED,
    "The mill grinds barley",
    [SummaryPoint("The mill works daily", _span(_QUOTE)), SummaryPoint("The mill is old")],
)
_STRUCTURED = _result(
    SUMMARY_TYPE_STRUCTURED,
    None,
    [],
    {
        "PURPOSE": [SummaryPoint("It records the work", _span(_QUOTE_PURPOSE))],
        "METHOD": [],
        "RESULTS": [SummaryPoint("Barley left daily", _span(_QUOTE_RESULTS))],
        "CONCLUSIONS": [SummaryPoint("The mill is busy")],
    },
)
_DEGRADED = _result(
    SUMMARY_TYPE_DETAILED,
    None,
    [],
    text="A plain fallback paragraph about the mill",
    parts_failed=1,
    degraded_reason="all_parts",
)
_BRIEF = _result(SUMMARY_TYPE_BRIEF, "One plain paragraph about the mill", [])


def _file_text(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        from docx import Document

        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8")


def _cells(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, result: StructuredSummary
) -> dict[str, Path]:
    """Write ``result`` through every surface and format this plan drives: 7 cells."""
    summary_type = result.summary_type
    out = tmp_path / f"{summary_type}-{result.degraded}"
    out.mkdir()
    doc = _source(tmp_path, "A document about a river mill.")
    engine = _Fixed({summary_type: result})
    cells: dict[str, Path] = {}
    for fmt in ("txt", "md", "docx"):
        target = out / f"cli.{fmt}"
        _cli(monkeypatch, lambda: engine, str(doc), "-t", summary_type, "-o", str(target))
        cells[f"cli {fmt}"] = target
    targets = [out / f"save.{fmt}" for fmt in ("txt", "md", "docx")]
    _save(_bridge(engine), doc, summary_type, *targets)
    cells.update({f"save {t.suffix[1:]}": t for t in targets})
    _batch(_bridge(engine), doc.parent, summary_type, out / "batch")
    cells["batch txt"] = out / "batch" / f"{_SOURCE}.{summary_type}.txt"
    return cells


@pytest.mark.usefixtures("qapp")
def test_exports_carry_only_verified_quotes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches an export that drops a located quote, adds offsets or the model's wording."""
    cases: list[tuple[StructuredSummary, list[str], str]] = [
        (_DETAILED, [_QUOTE], "The mill is old"),
        (_STRUCTURED, [_QUOTE_PURPOSE, _QUOTE_RESULTS], "The mill is busy"),
        (_DEGRADED, [], "A plain fallback paragraph about the mill"),
        (_BRIEF, [], "One plain paragraph about the mill"),
    ]
    every_quote = [_QUOTE, _QUOTE_PURPOSE, _QUOTE_RESULTS]
    for result, expected, body in cases:
        cells = _cells(tmp_path, monkeypatch, result)
        for cell, path in cells.items():
            text = _file_text(path)
            found = [q for q in every_quote for _ in range(text.count(q))]
            _LOG.info("%s %s: expected %s, found %s", result.summary_type, cell, expected, found)
            assert found == expected, cell
            assert body in text, cell
            assert _MODEL_QUOTE not in text, cell
            assert str(_OFFSET) not in text, cell
        assert len(cells) == 7


@pytest.mark.usefixtures("qapp")
def test_formats_are_decided_in_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a format chosen from a case-sensitive suffix, or text written to a ``.docx``."""
    from docx import Document

    doc = _source(tmp_path, "A document about a river mill.")
    engine = _Fixed({SUMMARY_TYPE_DETAILED: _DETAILED})
    cli_docx, cli_md, cli_txt = (tmp_path / f"x.{fmt}" for fmt in ("docx", "md", "txt"))
    for target in (cli_docx, cli_md, cli_txt):
        _cli(monkeypatch, lambda: engine, str(doc), "-o", str(target))
    save_docx, save_md, save_txt = (
        tmp_path / name for name in ("REPORT.DOCX", "report.MD", "s.txt")
    )
    _save(_bridge(engine), doc, SUMMARY_TYPE_DETAILED, save_docx, save_md, save_txt)
    _batch(_bridge(engine), doc.parent, SUMMARY_TYPE_DETAILED, tmp_path / "batch")
    batch_txt = tmp_path / "batch" / f"{_SOURCE}.detailed.txt"

    for docx in (cli_docx, save_docx):
        assert docx.read_bytes().startswith(b"PK\x03\x04")
        assert _DETAILED.lead in [p.text for p in Document(str(docx)).paragraphs]
    for md in (cli_md, save_md):
        assert md.read_text(encoding="utf-8").startswith("# ")
    rules = {
        p.name: p.read_text(encoding="utf-8").splitlines()[2]
        for p in (cli_txt, save_txt, batch_txt)
    }
    _LOG.info("txt rules: %s", rules)
    assert set(rules.values()) == {"=" * 50}


@pytest.mark.usefixtures("qapp")
def test_batch_and_cli_pass_seed_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a Batch or CLI request sampled at another seed, or without its cache reset."""
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("a.txt", "b.txt"):
        _ = (folder / name).write_text(short_document(), encoding="utf-8")
    entries: list[_Entry] = []
    llms: dict[str, list[ScriptLLM]] = {"batch": [], "cli": []}

    def make(surface: str) -> _Recording:
        llm = ScriptLLM(_respond(SUMMARY_TYPE_DETAILED))
        llms[surface].append(llm)
        return _Recording(surface, entries, llm)

    _batch(_bridge(make("batch")), folder, SUMMARY_TYPE_DETAILED, tmp_path / "batch")
    _cli(monkeypatch, lambda: make("cli"), str(folder), "-o", str(tmp_path / "cli"))
    _cli(monkeypatch, lambda: make("cli"), str(folder / "a.txt"))

    for surface, models in llms.items():
        seeds = [call.kwargs.get("seed") for llm in models for call in llm.calls]
        resets = [len(llm.resets) for llm in models]
        _LOG.info("%s seeds %s, resets per model %s", surface, seeds, resets)
        assert seeds
        assert set(seeds) == {0}
    assert [len(llm.resets) for llm in llms["batch"]] == [2]
    assert [len(llm.resets) for llm in llms["cli"]] == [2, 1]


@pytest.mark.usefixtures("qapp")
def test_batch_rows_report_step_and_notes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A row shows the steps and notes the CLI prints for the same request.

    Catches a row without its step, notes written into the file, or a logged failure message.
    """
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    long_doc = _source(tmp_path, long_document())
    llm = ScriptLLM(consolidate(DETAILED_REPLY, DETAILED_CT_REPLY))
    bridge = _bridge(_Recording("batch", [], llm))
    steps: list[str] = []
    _ = bridge.batchRowsChanged.connect(
        lambda: steps.append(
            str(cast("list[dict[str, object]]", bridge.property("batchRows"))[0]["step"])
        )
    )
    _batch(bridge, long_doc.parent, SUMMARY_TYPE_DETAILED, tmp_path / "long")
    _LOG.info("step per row change: %s", steps)
    assert any(re.fullmatch(r"\d+/\d+", s) and not s.endswith("/1") for s in steps)
    assert steps[-1] == ""

    noted = _result(
        SUMMARY_TYPE_DETAILED,
        "The mill grinds barley",
        [],
        parts_failed=2,
        parts_total=14,
        cut_short=True,
    )
    bridge = _bridge(_Fixed({SUMMARY_TYPE_DETAILED: noted}, steps=4))
    steps.clear()
    _ = bridge.batchRowsChanged.connect(
        lambda: steps.append(
            str(cast("list[dict[str, object]]", bridge.property("batchRows"))[0]["step"])
        )
    )
    _batch(bridge, long_doc.parent, SUMMARY_TYPE_DETAILED, tmp_path / "noted")
    _ = capsys.readouterr()
    engine = _Fixed({SUMMARY_TYPE_DETAILED: noted}, steps=4)
    _cli(monkeypatch, lambda: engine, str(long_doc), "-o", str(tmp_path / "cli.txt"))
    printed = [line.strip() for line in capsys.readouterr().err.splitlines()]
    row = cast("list[dict[str, object]]", bridge.property("batchRows"))[0]
    written = (tmp_path / "noted" / f"{_SOURCE}.detailed.txt").read_text(encoding="utf-8")
    _LOG.info("noted row: %s", row)
    assert row["status"] == "DONE"
    assert [f"step {step}" for step in steps if step] == [
        line for line in printed if line.startswith("step ")
    ]
    assert len([step for step in steps if step]) == 4
    assert row["reason"] == " · ".join(
        line.removeprefix("Note: ") for line in printed if line.startswith("Note: ")
    )
    assert "2 of 14 parts could not be summarized" in str(row["reason"])
    assert "cut short" in str(row["reason"])
    assert "could not be summarized" not in written
    assert "cut short" not in written

    marker = "Entry 0: a document sentence inside an exception message."
    caplog.clear()
    bridge = _bridge(_Fixed({}, error=RuntimeError(marker)))
    _batch(bridge, long_doc.parent, SUMMARY_TYPE_DETAILED, tmp_path / "failed")
    row = cast("list[dict[str, object]]", bridge.property("batchRows"))[0]
    assert row["status"] == "FAILED"
    assert (row["reason"], row["detail"]) == (failure_text("RuntimeError"), marker)
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)
    assert marker not in caplog.text
    assert all(r.exc_info is None for r in caplog.records)

    raising = io_helpers.summarize_item(
        _Fixed({}, error=RuntimeError(marker)),
        long_doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=lambda _r: True,
    )

    def locked(_result: StructuredSummary) -> bool:
        raise PermissionError(marker)

    unwritable = io_helpers.summarize_item(
        _Fixed({SUMMARY_TYPE_DETAILED: noted}),
        long_doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=locked,
    )
    assert (raising.status, raising.error_class) == ("failed", "RuntimeError")
    assert (unwritable.status, unwritable.error_class) == ("failed", "PermissionError")
    assert unwritable.result == noted


def test_item_step_stops_without_publishing(tmp_path: Path) -> None:
    """Catches a stop request reported as a failure, or a stopped result published."""
    doc = _source(tmp_path, "A document about a river mill.")
    published: list[StructuredSummary] = []

    def publish(result: StructuredSummary) -> bool:
        published.append(result)
        return True

    outcome = io_helpers.summarize_item(
        _Fixed({}, error=SummarizationCancelledError()),
        doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=publish,
    )

    assert (outcome.status, outcome.result, outcome.error_class) == ("stopped", None, "")
    assert published == []


@pytest.mark.parametrize("pressed", [False, True], ids=["no stop", "stop pressed"])
@pytest.mark.parametrize("ending", ["stops", "finishes", "breaks"])
def test_item_step_publishes_nothing_after_a_stop(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, ending: str, *, pressed: bool
) -> None:
    """Catches a call that outlives the Stop and is published, or is reported as a failure.

    A call can finish or break before it notices the Stop. Without one, each
    ending keeps its own outcome.
    """
    doc = _source(tmp_path, "A document about a river mill.")
    summary = _result(SUMMARY_TYPE_DETAILED, "The mill grinds barley", [])
    message = "A document about a river mill, inside an exception message."
    error = {"stops": SummarizationCancelledError(), "breaks": RuntimeError(message)}.get(ending)
    results = {SUMMARY_TYPE_DETAILED: summary}
    stop = threading.Event()
    engine = _StopPressed(stop, results, error) if pressed else _Fixed(results, error=error)
    published: list[StructuredSummary] = []

    def publish(result: StructuredSummary) -> bool:
        published.append(result)
        return True

    outcome = io_helpers.summarize_item(
        engine,
        doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=publish,
        should_cancel=stop.is_set,
    )

    _LOG.info("%s, pressed %s: %s", ending, pressed, outcome)
    logged = [r.getMessage() for r in caplog.records if r.name == "DocSummarizer"]
    stopped = io_helpers.ItemOutcome("stopped", "", (), None)
    if pressed or ending == "stops":
        assert outcome == stopped
    elif ending == "finishes":
        assert outcome == io_helpers.ItemOutcome("written", "", (), summary)
    else:
        assert outcome == io_helpers.ItemOutcome("failed", message, (), None, "RuntimeError")
    assert published == ([summary] if ending == "finishes" and not pressed else [])
    # What broke is in the log either way, by its class alone.
    assert logged == (["Summarizing an input failed (RuntimeError)"] if ending == "breaks" else [])


@pytest.mark.parametrize("pressed", [False, True], ids=["no stop", "stop pressed"])
@pytest.mark.parametrize("failure", list(ExtractFailure))
def test_item_step_says_why_an_input_gave_no_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: ExtractFailure, *, pressed: bool
) -> None:
    """Catches an outcome that keeps the message but drops the kind or the exception's class.

    The kind picks the words a row shows. A Stop changes none of it: the
    input was found broken before anything was there to stop.
    """

    def refuse(_file_path: str) -> NoReturn:
        msg = "bad xref"
        raise ValueError(msg)

    monkeypatch.setattr("pypdf.PdfReader", refuse)
    name, content, reason, error_class = {
        ExtractFailure.not_found: ("gone.txt", None, "File not found: ", ""),
        ExtractFailure.unsupported: ("odd.xyz", "text", "Unsupported file format: .xyz", ""),
        ExtractFailure.unreadable: (
            "broken.pdf",
            "%PDF-1.4",
            "Error extracting text: bad xref",
            "ValueError",
        ),
        ExtractFailure.no_text: (
            "blank.txt",
            " \n",
            "No text could be extracted from the document",
            "",
        ),
    }[failure]
    doc = tmp_path / name
    if content is None:
        reason += str(doc)
    else:
        _ = doc.write_text(content, encoding="utf-8")

    outcome = io_helpers.summarize_item(
        _Fixed({}, error=AssertionError("an input without text reached the model")),
        doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=lambda _r: True,
        should_cancel=lambda: pressed,
    )

    _LOG.info("%s, pressed %s: %s", failure, pressed, outcome)
    assert (outcome.status, outcome.reason, outcome.result) == ("failed", reason, None)
    assert outcome.error_class == error_class
    assert outcome.failure is failure


@pytest.mark.parametrize("ending", ["written", "breaks"])
def test_a_stop_during_the_write_reports_what_is_on_disk(tmp_path: Path, ending: str) -> None:
    """Catches a file already written called stopped, or a write that broke called failed."""
    doc = _source(tmp_path, "A document about a river mill.")
    summary = _result(SUMMARY_TYPE_DETAILED, "The mill grinds barley", [])
    stop = threading.Event()

    def publish(_result: StructuredSummary) -> bool:
        stop.set()
        if ending == "breaks":
            msg = "No space left on device"
            raise OSError(msg)
        return True

    outcome = io_helpers.summarize_item(
        _Fixed({SUMMARY_TYPE_DETAILED: summary}),
        doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=publish,
        should_cancel=stop.is_set,
    )

    assert outcome.status == ("written" if ending == "written" else "stopped")


@pytest.mark.parametrize("pressed", [False, True], ids=["no stop", "stop pressed"])
def test_item_step_reraises_only_what_the_caller_recovers_from(
    tmp_path: Path, *, pressed: bool
) -> None:
    """Catches a fatal error turned into one failed input, and every error re-raised.

    A broken model that fails one input would fail every input after it; the
    caller recovers from that (a reload), so the item step must not bury it,
    not even under a Stop.
    """
    doc = _source(tmp_path, "A document about a river mill.")
    fatal = RuntimeError("llama_decode returned -3")

    def is_fatal(exc: BaseException) -> bool:
        return exc is fatal

    with pytest.raises(RuntimeError) as raised:
        _ = io_helpers.summarize_item(
            _Fixed({}, error=fatal),
            doc,
            summary_type=SUMMARY_TYPE_DETAILED,
            language=LANGUAGE_AUTO,
            publish=lambda _r: True,
            should_cancel=lambda: pressed,
            fatal=is_fatal,
        )
    other = io_helpers.summarize_item(
        _Fixed({}, error=RuntimeError("llama_decode returned 1")),
        doc,
        summary_type=SUMMARY_TYPE_DETAILED,
        language=LANGUAGE_AUTO,
        publish=lambda _r: True,
        fatal=is_fatal,
    )

    assert raised.value is fatal
    assert (other.status, other.error_class) == ("failed", "RuntimeError")


def test_cli_notes_and_progress_go_to_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a status, step or note line on stdout, or a step printed twice."""
    doc = _source(tmp_path, "A document about a river mill.")
    noted = _result(
        SUMMARY_TYPE_DETAILED,
        "The mill grinds barley",
        [],
        parts_failed=2,
        parts_total=14,
        cut_short=True,
    )
    engine = _Fixed({SUMMARY_TYPE_DETAILED: noted}, steps=4)

    _cli(monkeypatch, lambda: engine, str(doc))
    out, err = capsys.readouterr()

    step_lines = [line.strip() for line in err.splitlines() if line.strip().startswith("step ")]
    _LOG.info("stderr steps %s", step_lines)
    assert step_lines == ["step 1/4", "step 2/4", "step 3/4", "step 4/4"]
    assert "2 of 14 parts could not be summarized" in err
    assert "cut short at the length limit" in err
    assert out == io_helpers.render_summary(noted, source_name=_SOURCE, fmt="txt")
