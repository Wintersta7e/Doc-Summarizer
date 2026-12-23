# SPDX-License-Identifier: MIT
"""Tests for the CLI's setup paths and per-file outcomes.

``cli.main()`` runs against a fake model: these pin the exits a user sees when
the input is wrong or the model fails to load (a missing model:
``tests/test_cli_download.py``), and what
a run reports when one file fails to extract, summarize or write. Every such
line goes to stderr: stdout carries only summaries.
"""

from __future__ import annotations

import errno
import logging
import os
import sys
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import cli, model_manager
from docsummarizer.model_manager import StructuredSummary
from docsummarizer.non_thinking import refusal_message
from tests.acquisition_fakes import entry_for, refuse_connections
from tests.cli_support import fake_native, fake_report, present_verified, synthetic_catalog

if TYPE_CHECKING:
    from pathlib import Path

USAGE_ERROR = 2


class _FakeSummarizer:
    """Answers every document with a fixed summary, or raises ``error``."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error: Exception | None = error

    def summarize_structured(
        self, text: str, summary_type: str, /, **_options: object
    ) -> StructuredSummary:
        if self.error is not None:
            raise self.error
        lead = f"summary of {text}"
        return StructuredSummary(
            summary_type, lead, [], None, lead, 1, 0, cut_short=False, degraded_reason=None
        )

    def close(self) -> None:
        pass


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int | str | None:
    monkeypatch.setattr(sys, "argv", ["docsummarizer-cli", *argv])
    try:
        return cli.main()
    except SystemExit as exc:
        return exc.code


def _present(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The default model is on disk and verified, on a CPU machine that opens no connection."""
    _ = refuse_connections(monkeypatch)
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = present_verified(entry, data)
    _ = fake_native(monkeypatch, fake_report(gpu=False))


def _load_as(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake: _FakeSummarizer) -> None:
    """The model is downloaded with a valid header and loads as ``fake`` on a CPU machine."""
    _present(monkeypatch, tmp_path)

    def load(*_args: object, **_kwargs: object) -> _FakeSummarizer:
        return fake

    monkeypatch.setattr(model_manager, "summarizer_factory", load)


@pytest.fixture
def model_ready(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The model is downloaded with a valid header and loads as the fake."""
    _load_as(monkeypatch, tmp_path, _FakeSummarizer())


@pytest.mark.usefixtures("model_ready")
def test_main_without_an_input_is_a_usage_error(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _run_cli(monkeypatch) == USAGE_ERROR


@pytest.mark.usefixtures("model_ready")
def test_main_refuses_a_missing_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_cli(monkeypatch, str(tmp_path / "absent.txt")) == USAGE_ERROR
    assert "Path does not exist" in capsys.readouterr().err


@pytest.mark.usefixtures("model_ready")
def test_main_refuses_a_folder_without_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_cli(monkeypatch, str(tmp_path)) == USAGE_ERROR
    assert "No supported documents found" in capsys.readouterr().err


def test_main_exits_1_when_the_model_fails_to_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_args: object, **_kwargs: object) -> NoReturn:
        msg = "bad model file"
        raise RuntimeError(msg)

    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    _present(monkeypatch, tmp_path)
    monkeypatch.setattr(model_manager, "summarizer_factory", broken)

    assert _run_cli(monkeypatch, str(doc)) == 1
    assert "Error loading model: RuntimeError: bad model file" in capsys.readouterr().err


def test_main_exits_1_before_building_a_model_without_header_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a CLI that hands a verified file with a refused header to the native loader."""
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    _ = refuse_connections(monkeypatch)
    content = b"not a model"
    entry = entry_for(content, id="tiny-test-model", filename="tiny-test-model.gguf")
    monkeypatch.setattr(model_manager, "CATALOG", (entry,))
    monkeypatch.setattr(model_manager, "DEFAULT_MODEL_ID", entry.id)
    _ = present_verified(entry, content)
    _ = fake_native(monkeypatch, fake_report(gpu=False))

    def never(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("a model without header facts was built")

    monkeypatch.setattr(model_manager, "summarizer_factory", never)

    assert _run_cli(monkeypatch, str(doc)) == 1
    shown = refusal_message("not_gguf", entry.filename)
    assert f"Error loading model: {shown}" in capsys.readouterr().err


@pytest.mark.usefixtures("model_ready")
def test_a_console_run_prints_the_summary_and_the_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")

    assert _run_cli(monkeypatch, str(doc), "-l", "French") == 0
    out, err = capsys.readouterr()
    assert "Summary language: French" in err
    assert "summary of some text" in out
    assert "Done: 1 written · 0 skipped · 0 failed of 1 in " in err


@pytest.mark.usefixtures("model_ready")
def test_a_folder_run_into_its_own_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = (tmp_path / "doc.txt").write_text("some text", encoding="utf-8")

    assert _run_cli(monkeypatch, str(tmp_path), "-o", str(tmp_path)) == USAGE_ERROR
    err = capsys.readouterr().err
    assert f"the output folder is the input folder; use another one, such as -o {tmp_path}" in err
    assert "default" not in err  # without -o the command line prints: it has no default folder


@pytest.mark.usefixtures("model_ready")
@pytest.mark.parametrize("written", [False, True], ids=["printed", "written"])
def test_documents_of_one_name_are_told_apart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    *,
    written: bool,
) -> None:
    """A run over subfolders names each input by its path in the folder.

    Catches two reports of one name shown alike, on stderr and in the printed
    summaries.
    """
    source = tmp_path / "in"
    for folder in ("north", "south"):
        (source / folder).mkdir(parents=True)
        _ = (source / folder / "report.txt").write_text(folder, encoding="utf-8")

    output = ("-o", str(tmp_path / "out")) if written else ()
    assert _run_cli(monkeypatch, str(source), "-r", *output) == 0

    out, err = capsys.readouterr()
    assert "[1/2] north/report.txt" in err
    assert "[2/2] south/report.txt" in err
    if not written:
        assert "Summary of: north/report.txt" in out
        assert "Summary of: south/report.txt" in out


@pytest.mark.usefixtures("model_ready")
def test_a_single_input_into_a_new_folder_creates_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    out = tmp_path / "new"

    assert _run_cli(monkeypatch, str(doc), "-o", str(out) + os.sep) == 0
    assert (out / "doc.txt.detailed.txt").is_file()


@pytest.mark.usefixtures("model_ready")
def test_an_output_folder_that_cannot_be_made_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    blocker = tmp_path / "blocker"
    _ = blocker.write_text("a file, not a folder", encoding="utf-8")

    out = str(blocker / "sub") + os.sep
    assert _run_cli(monkeypatch, str(doc), "-o", out) == USAGE_ERROR
    assert "can't write to" in capsys.readouterr().err


@pytest.mark.usefixtures("model_ready")
def test_a_run_reports_an_extraction_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "empty.txt"
    _ = doc.write_text("   ", encoding="utf-8")

    assert _run_cli(monkeypatch, str(doc)) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "Done: 0 written · 0 skipped · 1 failed of 1 in " in err
    assert "FAILED: No text could be extracted" in err


@pytest.mark.usefixtures("model_ready")
@pytest.mark.parametrize("kind", ["broken", "blank"])
def test_an_input_without_text_is_logged_as_an_extraction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    kind: str,
) -> None:
    """Catches a log line that names the parser's class or repeats what the parser said.

    The reader gets the parser's message on stderr; the log keeps one word for
    every input that gave no text, whether or not an exception was behind it.
    """
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    sentinel = "sentinel-from-the-document"

    def refuse(_file_path: str) -> NoReturn:
        raise ValueError(sentinel)

    monkeypatch.setattr("pypdf.PdfReader", refuse)
    doc = tmp_path / ("broken.pdf" if kind == "broken" else "blank.txt")
    _ = doc.write_text(f"%PDF-1.4 {sentinel}" if kind == "broken" else " \n", encoding="utf-8")

    assert _run_cli(monkeypatch, str(doc)) == cli.EXIT_FAILED

    shown = {
        "broken": f"Error extracting text: {sentinel}",
        "blank": "No text could be extracted from the document",
    }[kind]
    assert f"  FAILED: {shown}\n" in capsys.readouterr().err
    logged = [record.getMessage() for record in caplog.records]
    failures = [line for line in logged if line.startswith("cli file ")]
    assert failures == ["cli file 1/1 failed (extraction)"]
    assert sentinel not in caplog.text


def test_a_run_reports_a_failed_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    _load_as(monkeypatch, tmp_path, _FakeSummarizer(RuntimeError("out of memory")))

    assert _run_cli(monkeypatch, str(doc)) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "Done: 0 written · 0 skipped · 1 failed of 1 in " in err
    assert "FAILED: out of memory" in err


@pytest.mark.usefixtures("model_ready")
def test_a_run_reports_an_unwritable_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    target = tmp_path / "out.txt"

    def disk_full(*_args: object, **_kwargs: object) -> NoReturn:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cli, "publish_planned", disk_full)

    assert _run_cli(monkeypatch, str(doc), "-o", str(target)) == cli.EXIT_FAILED
    err = capsys.readouterr().err
    assert "Done: 0 written · 0 skipped · 1 failed of 1 in " in err
    assert f"FAILED: could not write {target}" in err


@pytest.mark.usefixtures("model_ready")
def test_format_decides_what_a_suffixless_output_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches `--format` parsed but not applied: the file would hold plain text."""
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    target = tmp_path / "notes"

    assert _run_cli(monkeypatch, str(doc), "-o", str(target), "--format", "md") == 0
    assert target.read_text(encoding="utf-8").startswith("# doc")
