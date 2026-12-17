# SPDX-License-Identifier: MIT
"""Tests for the CLI's setup paths and per-file outcomes.

``cli.main()`` runs against a fake model: these pin the exits a user sees when
the model is missing, the input is wrong or the model fails to load, and what
a run reports when one file fails to extract, summarize or write. Every such
line goes to stderr: stdout carries only summaries.
"""

from __future__ import annotations

import errno
import os
import sys
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import cli, model_manager
from docsummarizer.model_manager import StructuredSummary, get_model_path
from docsummarizer.non_thinking import refusal_message
from tests.cli_support import fake_native, fake_report
from tests.gguf_writer import install_model

if TYPE_CHECKING:
    from collections.abc import Callable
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


def _load_as(monkeypatch: pytest.MonkeyPatch, fake: _FakeSummarizer) -> None:
    """The model is downloaded with a valid header and loads as ``fake`` on a CPU machine."""
    monkeypatch.setattr(cli, "ensure_model", lambda: True)
    _ = install_model()
    _ = fake_native(monkeypatch, fake_report(gpu=False))

    def load(*_args: object, **_kwargs: object) -> _FakeSummarizer:
        return fake

    monkeypatch.setattr(model_manager, "summarizer_factory", load)


@pytest.fixture
def model_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is downloaded with a valid header and loads as the fake."""
    _load_as(monkeypatch, _FakeSummarizer())


def _download(error: str | None, calls: list[str]) -> Callable[..., tuple[Path | None, str | None]]:
    def download(
        progress_callback: Callable[[float, str], None],
    ) -> tuple[Path | None, str | None]:
        calls.append("download")
        progress_callback(100.0, "done")
        return None, error

    return download


def test_print_progress_draws_the_bar_and_ends_the_line_at_100(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli.print_progress(50.0, "halfway")
    half = capsys.readouterr().err
    cli.print_progress(100.0, "done")
    full = capsys.readouterr().err

    assert half == "\r[" + "=" * 20 + "-" * 20 + "] 50.0% - halfway"
    assert full.endswith("] 100.0% - done\n")


def test_ensure_model_skips_the_download_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "is_model_downloaded", lambda: True)
    monkeypatch.setattr(cli, "download_model", _download(None, calls))

    assert cli.ensure_model()
    assert calls == []


def test_ensure_model_downloads_a_missing_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(cli, "is_model_downloaded", lambda: False)
    monkeypatch.setattr(cli, "download_model", _download(None, calls))

    assert cli.ensure_model()
    assert calls == ["download"]
    assert "Model downloaded successfully!" in capsys.readouterr().err


def test_ensure_model_reports_a_failed_download(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "is_model_downloaded", lambda: False)
    monkeypatch.setattr(cli, "download_model", _download("disk full", []))

    assert not cli.ensure_model()
    assert "Error: disk full" in capsys.readouterr().err


def test_main_exits_1_when_the_model_cannot_be_had(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    monkeypatch.setattr(cli, "ensure_model", lambda: False)
    _ = fake_native(monkeypatch, fake_report(gpu=False))

    assert _run_cli(monkeypatch, str(doc)) == 1


@pytest.mark.usefixtures("model_ready")
def test_download_only_stops_after_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_cli(monkeypatch, "--download-only") == 0
    assert "Model is ready." in capsys.readouterr().err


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
    monkeypatch.setattr(cli, "ensure_model", lambda: True)
    _ = install_model()
    _ = fake_native(monkeypatch, fake_report(gpu=False))
    monkeypatch.setattr(model_manager, "summarizer_factory", broken)

    assert _run_cli(monkeypatch, str(doc)) == 1
    assert "Error loading model: RuntimeError: bad model file" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "reason"),
    [(None, "model file missing"), (b"not a model", refusal_message("not_gguf", "{name}"))],
)
def test_main_exits_1_before_building_a_model_without_header_facts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    content: bytes | None,
    reason: str,
) -> None:
    """Catches a CLI that hands a missing or refused file to the native loader."""
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    if content is not None:
        _ = get_model_path().write_bytes(content)
    monkeypatch.setattr(cli, "ensure_model", lambda: True)
    _ = fake_native(monkeypatch, fake_report(gpu=False))

    def never(*_args: object, **_kwargs: object) -> NoReturn:
        pytest.fail("a model without header facts was built")

    monkeypatch.setattr(model_manager, "summarizer_factory", never)

    assert _run_cli(monkeypatch, str(doc)) == 1
    shown = reason.replace("{name}", get_model_path().name)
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
    assert "Done. 1 written, 0 skipped, 0 failed." in err


@pytest.mark.usefixtures("model_ready")
def test_a_folder_run_into_its_own_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ = (tmp_path / "doc.txt").write_text("some text", encoding="utf-8")

    assert _run_cli(monkeypatch, str(tmp_path), "-o", str(tmp_path)) == USAGE_ERROR
    assert "Choose a different output folder" in capsys.readouterr().err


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

    assert _run_cli(monkeypatch, str(doc)) == 0
    err = capsys.readouterr().err
    assert "Done. 0 written, 0 skipped, 1 failed." in err
    assert "Error: No text could be extracted" in err


def test_a_run_reports_a_failed_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    _load_as(monkeypatch, _FakeSummarizer(RuntimeError("out of memory")))

    assert _run_cli(monkeypatch, str(doc)) == 0
    err = capsys.readouterr().err
    assert "Done. 0 written, 0 skipped, 1 failed." in err
    assert "Error: out of memory" in err


@pytest.mark.usefixtures("model_ready")
def test_a_run_reports_an_unwritable_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    target = tmp_path / "out.txt"

    def disk_full(*_args: object, **_kwargs: object) -> NoReturn:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cli, "export_summary", disk_full)

    assert _run_cli(monkeypatch, str(doc), "-o", str(target)) == 0
    err = capsys.readouterr().err
    assert "Done. 0 written, 0 skipped, 1 failed." in err
    assert f"Error: could not write {target}" in err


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
