# SPDX-License-Identifier: MIT
"""Tests for the CLI's standard streams when they fail, close or were never open.

A summary printed to a file or a pipe counts only once it has left the
process. The runs that need a real pipe, a full disk or a killed process are
children started with ``start_driver``.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import IO, cast

import pytest

from docsummarizer import cli
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import (
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    start_driver,
    synthetic_catalog,
)

_LOG = logging.getLogger(__name__)
_CHILD_SECONDS = 60


def _documents(folder: Path, count: int) -> None:
    """``count`` documents in ``folder / "in"``, as the child's folder runs expect."""
    source = folder / "in"
    source.mkdir()
    for number in range(count):
        _ = (source / f"d{number}.txt").write_text(f"text {number}", encoding="utf-8")


def _finish(child: subprocess.Popen[str]) -> str:
    """The rest of the child's stderr, once it has ended."""
    try:
        return child.communicate(timeout=_CHILD_SECONDS)[1]
    except subprocess.TimeoutExpired:
        child.kill()
        raise


@pytest.mark.skipif(sys.platform == "win32", reason="a child's Ctrl-C needs a console there")
def test_two_ctrl_c_keep_the_summaries_already_printed(tmp_path: Path) -> None:
    """A summary reported done is in the redirected file, whatever ends the process next.

    Catches a summary left in Python's buffer, which the second Ctrl-C's exit
    throws away: the file is empty after "done in".
    """
    _documents(tmp_path, 2)
    out = tmp_path / "all.txt"
    with (
        out.open("wb") as sink,
        start_driver("folder-held", tmp_path, stdout=sink.fileno()) as child,
    ):
        stderr = cast("IO[str]", child.stderr)
        before: list[str] = []
        while (line := stderr.readline()) and line.strip() != "READY":
            before.append(line)
        child.send_signal(signal.SIGINT)
        time.sleep(0.2)
        child.send_signal(signal.SIGINT)
        rest = _finish(child)

    _LOG.info("before=%r after=%r", before, rest)
    assert child.returncode == cli.EXIT_INTERRUPTED, rest
    assert any("done in" in line for line in before)
    assert "summary of text 0" in out.read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="/dev/full is Linux's")
def test_a_full_disk_behind_stdout_fails_the_run(tmp_path: Path) -> None:
    """A summary the disk refused is a failure in words, and no later input is summarized.

    Catches a write error seen only as Python exits: the input was counted as
    written, and the exit code was 120.
    """
    full = Path("/dev/full")
    if not full.exists():
        pytest.skip("this system has no /dev/full")
    _documents(tmp_path, 3)
    with full.open("wb") as sink, start_driver("folder", tmp_path, stdout=sink.fileno()) as child:
        stderr = _finish(child)

    _LOG.info("stderr=%r", stderr)
    assert child.returncode == cli.EXIT_FAILED, stderr
    assert "FAILED: could not write to standard output: No space left on device" in stderr
    assert "Done: 0 written · 0 skipped · 1 failed · 2 not run of 3" in stderr
    assert "Exception ignored" not in stderr
    assert (tmp_path / "requests").read_text(encoding="utf-8") == "1"


def _without_a_reader(mode: str, folder: Path) -> tuple[int, str]:
    """Run ``mode`` into a pipe nobody reads; the child's exit code and stderr."""
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        child = start_driver(mode, folder, stdout=write_end)
    finally:
        os.close(write_end)
    with child:
        stderr = _finish(child)
    _LOG.info("%s: code=%d stderr=%r", mode, child.returncode, stderr)
    return child.returncode, stderr


@pytest.mark.windows
def test_a_closed_pipe_ends_the_run_quietly(tmp_path: Path) -> None:
    """Once the reader has left, nothing more is summarized and no input is called failed.

    Catches the error taken for a bad input: every other one was still
    summarized in full, each with a "Broken pipe" of its own.
    """
    _documents(tmp_path, 3)

    code, stderr = _without_a_reader("folder", tmp_path)

    assert code == cli.EXIT_FAILED
    assert "Stopped after 0/3 (0 written)" in stderr
    for noise in ("FAILED", "Broken pipe", "Traceback", "Exception ignored", "Done:"):
        assert noise not in stderr
    assert (tmp_path / "requests").read_text(encoding="utf-8") == "1"


@pytest.mark.windows
def test_list_models_into_a_closed_pipe_is_quiet(tmp_path: Path) -> None:
    """Catches the list's write error escaping as Python exits, with code 120."""
    assert _without_a_reader("list", tmp_path) == (cli.EXIT_FAILED, "")


@pytest.mark.windows
def test_a_run_outlives_the_reader_of_its_status_lines(tmp_path: Path) -> None:
    """A closed stderr pipe costs the status lines, never a summary or the exit code."""
    _documents(tmp_path, 2)
    out = tmp_path / "all.txt"
    with out.open("wb") as sink, start_driver("folder", tmp_path, stdout=sink.fileno()) as child:
        cast("IO[str]", child.stderr).close()
        code = child.wait(timeout=_CHILD_SECONDS)

    printed = out.read_text(encoding="utf-8")
    assert code == cli.EXIT_OK, printed
    assert "summary of text 0" in printed
    assert "summary of text 1" in printed


@pytest.fixture
def document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """A document to summarize; the model is in the catalog, and not downloaded."""
    _ = refuse_connections(monkeypatch)
    _ = synthetic_catalog(monkeypatch, tmp_path)
    _ = fake_native(monkeypatch, fake_report(gpu=False), chat_format=render_fakes)
    _ = FakeFactory().install(monkeypatch)
    doc = tmp_path / "doc.txt"
    _ = doc.write_text("some text", encoding="utf-8")
    return str(doc)


def _main_with_closed(names: tuple[str, ...], argv: list[str]) -> int:
    """``cli.main(argv)`` with the named standard streams closed, which Python shows as None."""
    with pytest.MonkeyPatch.context() as mp:
        for name in names:
            mp.setattr(sys, name, None)
        try:
            return cli.main(argv)
        finally:
            for name in names:
                stream = cast("IO[str] | None", getattr(sys, name))
                if stream is not None:
                    stream.close()


@pytest.mark.windows
def test_closed_streams_do_not_stop_a_run_into_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, document: str
) -> None:
    """With every stream closed a missing model still exits 3, and a run into a file still works.

    Catches ``None`` asked whether it is a console, a traceback with exit 1.
    """
    every = ("stdin", "stdout", "stderr")
    out = tmp_path / "out.txt"

    missing = _main_with_closed(every, [document, "-o", str(out)])
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = present_verified(entry, data)
    present = _main_with_closed(every, [document, "-o", str(out)])

    assert missing == cli.EXIT_UNAVAILABLE
    assert present == cli.EXIT_OK
    assert "summary of some text" in out.read_text(encoding="utf-8")


@pytest.mark.windows
def test_nothing_is_summarized_for_a_closed_stdout(
    capsys: pytest.CaptureFixture[str], document: str
) -> None:
    """Printing to a stdout that was never open is refused before any model step."""
    code = _main_with_closed(("stdout",), [document])

    assert code == cli.EXIT_USAGE
    assert capsys.readouterr().err == (
        "Error: standard output is closed, so nothing can be printed; "
        "name a file or folder with -o\n"
    )


@pytest.mark.windows
def test_a_closed_stderr_leaves_stdout_to_the_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    document: str,
) -> None:
    """Catches status lines printed into stdout when there is no stderr to take them."""
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = present_verified(entry, data)

    code = _main_with_closed(("stderr",), [document])

    assert code == cli.EXIT_OK
    assert capsys.readouterr().out.startswith("Summary of: doc.txt\n")
