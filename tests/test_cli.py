# SPDX-License-Identifier: MIT
"""Tests for the CLI's parser, its refusals, its model listing and its language resolution.

These drive ``main(argv)`` in-process through ``tests.cli_support.run_cli``,
on strict cp1252 streams, and check the parser and the resolution helpers
directly. A refusal must exit 2 before any model or network step.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import acquisition, cli, io_helpers, model_files, model_manager, native
from docsummarizer.cli import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    CliArgs,
    _build_parser,
    _is_model_path,
    _resolve_language,
)
from docsummarizer.io_helpers import EXPORT_FORMATS, publish_planned, render_summary
from docsummarizer.model_manager import SUMMARY_TYPE_DETAILED, StructuredSummary
from docsummarizer.settings import Settings, load_settings, settings_path
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import (
    Counters,
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    settings_bytes,
    synthetic_catalog,
)
from tests.drive_support import DRIVE_ERRORS, break_looks
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from docsummarizer.hardware import HardwareReport
    from docsummarizer.io_helpers import PlannedOutput
    from tests.cli_support import CliResult

# The README whose command-line examples must match the parser's.
_README = Path(__file__).resolve().parents[1] / "README.md"

# Every flag of a run, a listing or a download: each must show in some example.
_CLI_FLAGS = (
    "-t",
    "-o",
    "--format",
    "--overwrite",
    "-r",
    "-l",
    "--gpu",
    "--no-gpu",
    "--threads",
    "-m",
    "--list-models",
    "--download-only",
)

# A saved settings file each refusal must leave byte for byte as it was.
_SAVED_SETTINGS = b'{"gpu_mode": "off", "n_threads": 4, "output_language": "German"}\n'

# The refusal that names a folder input's document-like output, and what it suggests.
_DOCUMENT_LIKE_OUTPUT = "folder + -o new.md"
_SUGGESTION = "-o new/"


def _write(*names: str) -> Callable[[Path, pytest.MonkeyPatch], object]:
    """A setup writing each named file, its folders included, in the working folder."""

    def setup(folder: Path, _mp: pytest.MonkeyPatch) -> None:
        for name in names:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_bytes(b"not a model" if name.endswith(".gguf") else b"some text")

    return setup


def _mkdir(name: str) -> Callable[[Path, pytest.MonkeyPatch], object]:
    """A setup making one empty folder in the working folder."""

    def setup(folder: Path, _mp: pytest.MonkeyPatch) -> None:
        (folder / name).mkdir(exist_ok=True)

    return setup


def _failing(error: OSError) -> Callable[..., NoReturn]:
    """A stand-in for a filesystem call that raises `error`."""

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    return fail


def _unwritable(folder: Path, mp: pytest.MonkeyPatch) -> None:
    """The document exists; no file can be created anywhere."""
    _ = _write("doc.txt")(folder, mp)
    mp.setattr(tempfile, "mkstemp", _failing(PermissionError(errno.EACCES, "denied")))


def _no_links(folder: Path, mp: pytest.MonkeyPatch) -> None:
    """The documents exist; the filesystem refuses hard links."""
    _ = _write("docs/a.txt")(folder, mp)
    mp.setattr(os, "link", _failing(OSError(errno.EPERM, "not permitted")))


def _local_saved(_folder: Path, mp: pytest.MonkeyPatch) -> None:
    """The saved model is a local file in the models folder; the settings file is untouched."""
    path = write_model_gguf(model_files.resolve_models_dir(None) / "local-model.gguf")
    saved = replace(load_settings(), active_model=str(path))
    mp.setattr(cli, "load_settings", lambda: saved)


# The folder no user may open in the cases below, as the refusal must name it.
_LOCKED = "docs/locked"


def _locked(where: ModuleType, call: str) -> Callable[[Path, pytest.MonkeyPatch], object]:
    """A setup with two documents and a filesystem that denies `_LOCKED` to `where.call`."""

    def setup(folder: Path, mp: pytest.MonkeyPatch) -> None:
        _ = _write("doc.txt", "docs/a.txt")(folder, mp)
        mp.setattr(where, call, _failing(PermissionError(errno.EACCES, "denied", _LOCKED)))

    return setup


# (case id, argv, setup run in the working folder first, or None)
_REFUSALS: list[tuple[str, list[str], Callable[[Path, pytest.MonkeyPatch], object] | None]] = [
    ("no input and no action", [], None),
    ("--threads 0", ["doc.txt", "--threads", "0"], None),
    ("--threads -3", ["doc.txt", "--threads", "-3"], None),
    ("--download-only with an input", ["--download-only", "a.txt"], None),
    ("--list-models with an input", ["--list-models", "a.txt"], None),
    ("--list-models with -t", ["--list-models", "-t", "brief"], None),
    ("--list-models with -m", ["--list-models", "-m", "x"], None),
    ("--download-only with a -m path", ["--download-only", "-m", "./x.gguf"], None),
    ("--download-only -m an unknown id", ["--download-only", "-m", "no-such-model"], None),
    ("--download-only with a local saved model", ["--download-only"], _local_saved),
    ("a missing path", ["absent.txt"], None),
    ("an empty folder", ["empty"], _mkdir("empty")),
    ("a folder with no supported document", ["nodocs"], _write("nodocs/notes.bin")),
    (
        "folder + -o an existing file",
        ["docs", "-o", "existing.txt"],
        _write("docs/a.txt", "existing.txt"),
    ),
    ("folder -o == input", ["docs", "-o", "docs"], _write("docs/a.txt")),
    ("file -o == input", ["doc.txt", "-o", "doc.txt"], _write("doc.txt")),
    (_DOCUMENT_LIKE_OUTPUT, ["docs", "-o", "new.md"], _write("docs/a.txt")),
    ("-o x.pdf", ["doc.txt", "-o", "x.pdf"], _write("doc.txt")),
    ("--format md -o x.docx", ["doc.txt", "--format", "md", "-o", "x.docx"], _write("doc.txt")),
    ("--format docx with no -o", ["doc.txt", "--format", "docx"], _write("doc.txt")),
    ("-m an unknown id", ["doc.txt", "-m", "no-such-model"], _write("doc.txt")),
    ("-m a missing file", ["doc.txt", "-m", "absent.gguf"], _write("doc.txt")),
    ("-m a refused file", ["doc.txt", "-m", "refused.gguf"], _write("doc.txt", "refused.gguf")),
    ("an unwritable output", ["doc.txt", "-o", "out/"], _unwritable),
    ("-r into an ancestor of the input", ["o/i", "-o", "o", "-r"], _write("o/i/i/x.txt")),
    ("an empty input", [""], _write("doc.txt")),
    ("an empty -o", ["doc.txt", "-o", ""], _write("doc.txt")),
    ("a locked subfolder", ["docs", "-r"], _locked(io_helpers, "find_documents")),
    (
        "a locked subfolder of a folder run",
        ["docs", "-r", "-o", "out"],
        _locked(io_helpers, "find_documents"),
    ),
    ("a locked output folder", ["doc.txt", "-o", "out.txt"], _locked(cli, "same_file")),
    ("an output name no folder takes", ["doc.txt", "-o", f"{'n' * 300}.txt"], _write("doc.txt")),
]
if sys.platform != "win32":  # Windows publishes with a rename, never a hard link
    _REFUSALS.append(("skip mode without hard links", ["docs", "-o", "linkout"], _no_links))


def test_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every refused command line exits 2 having touched no model, network or setting.

    Catches a refusal reached only after a model or network step: a check moved
    below the native selection, a download or a model build counts one here.
    Catches a folder input whose `-o summary.md` quietly becomes a folder of
    that name instead of a refusal that suggests `-o summary/`.
    """
    monkeypatch.chdir(tmp_path)
    attempts = refuse_connections(monkeypatch)
    counters = Counters.install(monkeypatch)
    _ = settings_path().write_bytes(_SAVED_SETTINGS)

    stderr: dict[str, str] = {}
    for case_id, argv, setup in _REFUSALS:
        with pytest.MonkeyPatch.context() as mp:
            if setup is not None:
                _ = setup(tmp_path, mp)
            result = run_cli(argv)
        assert result.code == EXIT_USAGE, (case_id, result.stderr)
        assert settings_bytes() == _SAVED_SETTINGS, case_id
        stderr[case_id] = result.stderr

    reached = (len(attempts), counters.natives, counters.transfers, counters.constructions)
    _ = sys.stdout.write(
        f"cases={len(stderr)} connections={reached[0]} natives={counters.natives} "
        f"constructions={counters.constructions} transfers={counters.transfers}\n"
    )
    assert stderr
    assert reached == (0, 0, 0, 0)
    assert _SUGGESTION in stderr[_DOCUMENT_LIKE_OUTPUT]
    assert not (tmp_path / "new.md").exists()
    locked = [case_id for case_id in stderr if "locked" in case_id]
    assert len(locked) == 3
    for case_id in locked:
        assert stderr[case_id] == f"Error: can't open {_LOCKED}: denied\n", case_id


def _two_documents(folder: Path) -> Path:
    """A folder `in` holding two documents."""
    source = folder / "in"
    source.mkdir()
    for name in ("a.txt", "b.md"):
        _ = (source / name).write_text(f"content of {name}", encoding="utf-8")
    return source


def test_nothing_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A folder run whose summaries all exist exits 0 before any model step.

    Catches a model check placed before the up-to-date check: it counts a
    native selection, a transfer or a connection here.
    """
    source = _two_documents(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    for name in ("a.txt", "b.md"):
        _ = (out / f"{name}.detailed.txt").write_text("an earlier summary", encoding="utf-8")
    attempts = refuse_connections(monkeypatch)
    counters = Counters.install(monkeypatch)

    result = run_cli([str(source), "-o", str(out)])

    _ = sys.stdout.write(
        f"code={result.code} connections={len(attempts)} natives={counters.natives} "
        f"constructions={counters.constructions} transfers={counters.transfers}\n"
    )
    assert result.code == EXIT_OK
    assert "Nothing to do: 2 summaries already exist (use --overwrite)" in result.stderr
    assert result.stdout == ""
    assert (len(attempts), counters.natives, counters.transfers, counters.constructions) == (
        0,
        0,
        0,
        0,
    )


@pytest.mark.parametrize("into_folder", [True, False], ids=["folder run", "printed run"])
def test_ctrl_c_while_the_folder_is_read_exits_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, into_folder: bool
) -> None:
    """A Ctrl-C between two files of the scan ends it there, without a traceback."""
    source = _two_documents(tmp_path)
    looked: list[Path] = []

    def ctrl_c(path: Path) -> bool:
        looked.append(path)
        signal.raise_signal(signal.SIGINT)
        return False

    monkeypatch.setattr(io_helpers, "_is_summary", ctrl_c)

    result = run_cli([str(source), *(["-o", str(tmp_path / "out")] if into_folder else [])])

    assert result.code == EXIT_INTERRUPTED
    assert result.stderr == "Stopped.\n"
    assert len(looked) == 1


def _counting(calls: list[str], name: str, real: Callable[..., object]) -> Callable[..., object]:
    """`real`, logging each call's `name` to `calls` first."""

    def call(*args: object, **kwargs: object) -> object:
        calls.append(name)
        return real(*args, **kwargs)

    return call


def _no_runtime() -> NoReturn:
    raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)


def test_list_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`--list-models` prints one tab-separated line per model and reads nothing more.

    Catches the listing routed through a hash or a load (a counter reads 1),
    and `compatible` printed when the render check never ran (the run without
    a runtime must say `not-checked`).
    """
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    _ = (models / entry.filename).write_bytes(data)
    local = write_model_gguf(models / "local-notes.gguf", chat_template="shape:ok")
    saved = json.dumps({"models_dir": str(models), "active_model": str(local)}).encode()
    _ = settings_path().write_bytes(saved)
    attempts = refuse_connections(monkeypatch)
    counters = Counters.install(monkeypatch)
    hashes: list[str] = []
    monkeypatch.setattr(hashlib, "sha256", _counting(hashes, "sha256", hashlib.sha256))
    monkeypatch.setattr(hashlib, "new", _counting(hashes, "new", hashlib.new))
    monkeypatch.setattr(acquisition, "verify", _counting(hashes, "verify", acquisition.verify))

    expected = [
        [entry.id, entry.name, str(len(data)), entry.license, "unchecked"],
        [str(local.absolute()), "local-notes", str(local.stat().st_size), "", "imported"],
    ]
    for runtime, verdict in ((False, "not-checked"), (True, "compatible")):
        with pytest.MonkeyPatch.context() as mp:
            if runtime:
                mp.setattr(cli, "_chat_format", lambda: render_fakes)
            else:
                mp.setattr(native, "load_llama_cpp", _no_runtime)
            result = run_cli(["--list-models"])
        rows = [line.split("\t") for line in result.stdout.splitlines()]
        _ = sys.stdout.write(
            f"rows={rows} connections={len(attempts)} natives={counters.natives} "
            f"constructions={counters.constructions} hashes={hashes}\n"
        )
        assert result.code == EXIT_OK, result.stderr
        assert rows == [
            [*row, verdict, mark] for row, mark in zip(expected, ("", "*"), strict=True)
        ]
    assert (len(attempts), counters.natives, counters.constructions, hashes) == (0, 0, 0, [])
    assert settings_bytes() == saved


# What a crafted model file or path can carry to steer a terminal or forge a
# cell: an escape sequence, a tab, a line break, a right-to-left override.
_HOSTILE = "\x1b[31mred\tcell\nrow"
_HOSTILE_LICENSE = "MIT\u202edesrever\t\n\x1b[1m"
_RAW_CONTROLS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_LIST_COLUMNS = 7


def test_printed_names_cannot_steer_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model header or path holding control characters prints without a raw one.

    A header's name arrives with each run of them as one space; its licence and
    the path show them as escapes. Catches any printed field left raw: a line
    break splits its row, a tab adds a column, and an escape byte or override
    reaches the terminal.
    """
    models = tmp_path / "models"
    models.mkdir()
    _ = write_model_gguf(models / "crafted.gguf", name=_HOSTILE, license=_HOSTILE_LICENSE)
    _ = settings_path().write_text(json.dumps({"models_dir": str(models)}), encoding="utf-8")
    monkeypatch.setattr(native, "load_llama_cpp", _no_runtime)
    monkeypatch.chdir(tmp_path)
    _ = (tmp_path / "doc.txt").write_text("some text", encoding="utf-8")

    listed = run_cli(["--list-models"])
    refused = run_cli(["doc.txt", "-m", f"{_HOSTILE}.gguf"])

    rows = [line.split("\t") for line in listed.stdout.splitlines()]
    crafted = [row for row in rows if row[0].endswith("crafted.gguf")]
    _ = sys.stdout.write(f"rows={rows!r} refused={refused.stderr!r}\n")
    assert listed.code == EXIT_OK
    assert [len(row) for row in rows] == [_LIST_COLUMNS] * len(rows)
    assert len(crafted) == 1
    assert crafted[0][1:2] == ["[31mred cell row"]
    assert crafted[0][3:4] == ["MIT\\u202edesrever\\t\\n\\x1b[1m"]
    assert len(refused.stderr.splitlines()) == 1
    # Never splitlines(): it splits on the very controls searched for.
    for text in (listed.stdout, listed.stderr, refused.stderr):
        for line in text.split("\n"):
            assert _RAW_CONTROLS.search(line) is None


def test_refusal_writes_utf8_to_a_cp1252_stream() -> None:
    """A refusal naming a non-Latin value prints it, even on a cp1252 console."""
    result = run_cli(["doc.txt", "-t", "中文"])

    assert result.code == EXIT_USAGE
    assert "中文" in result.stderr


def test_a_model_path_is_told_from_an_id() -> None:
    assert _is_model_path("./x.gguf")
    assert _is_model_path("models/x")
    assert _is_model_path("X.GGUF")
    assert not _is_model_path("tiny-model")


def test_cli_args_defaults_match_the_parser() -> None:
    """The typed namespace's class defaults are the parser's own, flag for flag."""
    parsed = vars(_build_parser().parse_args(["d"], namespace=argparse.Namespace()))
    declared = {name: getattr(CliArgs, name) for name in CliArgs.__annotations__}
    assert declared == {**parsed, "input": None}


def test_parser_defaults() -> None:
    """No `-t` parses as None, so a later step can tell an explicit type from the default."""
    args = _build_parser().parse_args(["doc.pdf"], namespace=CliArgs())
    assert args.input == "doc.pdf"
    assert args.type is None
    assert args.gpu is None
    assert args.threads is None


def test_parser_gpu_flags() -> None:
    assert _build_parser().parse_args(["d", "--gpu"], namespace=CliArgs()).gpu is True
    assert _build_parser().parse_args(["d", "--no-gpu"], namespace=CliArgs()).gpu is False


def test_parser_threads_and_type() -> None:
    args = _build_parser().parse_args(["d", "--threads", "6", "-t", "brief"], namespace=CliArgs())
    assert args.threads == 6
    assert args.type == "brief"


def test_parser_language_defaults_to_none() -> None:
    """No flag means 'defer to the saved setting', not 'auto'."""
    assert _build_parser().parse_args(["doc.pdf"], namespace=CliArgs()).language is None


def test_parser_language_flag() -> None:
    assert (
        _build_parser().parse_args(["d", "-l", "Chinese"], namespace=CliArgs()).language
        == "Chinese"
    )
    assert (
        _build_parser().parse_args(["d", "--language", "German"], namespace=CliArgs()).language
        == "German"
    )


def test_resolve_language_uses_settings_without_flag() -> None:
    args = _build_parser().parse_args(["d"], namespace=CliArgs())
    assert _resolve_language(args, Settings(output_language="Chinese")) == "Chinese"


def test_resolve_language_flag_overrides_settings() -> None:
    args = _build_parser().parse_args(["d", "-l", "French"], namespace=CliArgs())
    assert _resolve_language(args, Settings(output_language="Chinese")) == "French"


def test_resolve_language_normalizes() -> None:
    args = _build_parser().parse_args(["d", "-l", "  auto "], namespace=CliArgs())
    assert _resolve_language(args, Settings(output_language="Chinese")) == "auto"


# A string every document of a run holds, which no status or log line may repeat.
_SENTINEL = "sentinel-quartz-lantern"


def _model_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The synthetic model present and verified, every connection refused.

    The working folder stays where it is: the render check's child process
    starts there, and every path a run here names is absolute.
    """
    _ = refuse_connections(monkeypatch)
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = present_verified(entry, data)


def _documents(folder: Path, *names: str, text: str = "some text") -> Path:
    """`folder`, made, holding one document per name."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        _ = (folder / name).write_text(f"{text} in {name}", encoding="utf-8")
    return folder


def _summarize(
    argv: list[str],
    factory: FakeFactory | None = None,
    *,
    report: HardwareReport | None = None,
    tty: bool = False,
) -> tuple[CliResult, FakeFactory]:
    """Run the CLI on a fake machine with `factory` building the model."""
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, report or fake_report(gpu=False), chat_format=render_fakes)
        built = (factory or FakeFactory()).install(mp)
        result = run_cli(argv, tty=tty)
    return result, built


def _appeared(*_args: object, **_kwargs: object) -> bool:
    """A publish whose target appeared during the run."""
    return False


def test_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run exits 0 only when no input failed; a failed load is 1, a missing model 3.

    Catches `main` returning 0 whatever failed (a run where every input failed
    exited 0), a skipped input counted as a failure, and a `--gpu` run that
    falls back to a CPU build.
    """
    _model_ready(tmp_path, monkeypatch)
    docs = _documents(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    failure = RuntimeError("model step failed")
    codes: dict[str, int | str | None] = {}

    codes["all written"] = _summarize([str(docs), "-o", str(tmp_path / "written")])[0].code
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cli, "publish_planned", _appeared)
        codes["all skipped"] = _summarize([str(docs), "-o", str(tmp_path / "skipped")])[0].code
    one = FakeFactory(raise_on_call={2: failure})
    codes["one of three fails"] = _summarize([str(docs)], one)[0].code
    every = FakeFactory(raise_on_call=dict.fromkeys((1, 2, 3), failure))
    codes["all fail"] = _summarize([str(docs)], every)[0].code
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        mp.setattr(model_manager, "summarizer_factory", _failing(OSError(errno.EIO, "bad file")))
        codes["the build fails"] = run_cli([str(docs)]).code
    gpu, built = _summarize([str(docs), "--gpu"])
    codes["--gpu without a card"] = gpu.code
    _ = settings_path().write_text(
        json.dumps({"active_model": str(tmp_path / "gone.gguf")}), encoding="utf-8"
    )
    codes["the saved imported file is gone"] = _summarize([str(docs)])[0].code

    _ = sys.stdout.write(f"cases={len(codes)} codes={codes}\n")
    assert codes == {
        "all written": EXIT_OK,
        "all skipped": EXIT_OK,
        "one of three fails": cli.EXIT_FAILED,
        "all fail": cli.EXIT_FAILED,
        "the build fails": cli.EXIT_FAILED,
        "--gpu without a card": cli.EXIT_FAILED,
        "the saved imported file is gone": cli.EXIT_UNAVAILABLE,
    }
    assert built.calls == []


def _fixed(lead: str) -> StructuredSummary:
    """The summary the fake model gives every document when its lead is `lead`."""
    return StructuredSummary(
        SUMMARY_TYPE_DETAILED, lead, [], None, lead, 1, 0, cut_short=False, degraded_reason=None
    )


@pytest.mark.windows
def test_stdout_is_summaries_only_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Standard output holds the rendered summary alone, in UTF-8, as text or Markdown.

    Catches a status line printed to stdout, streams left in the console's code
    page (a cp1252 stream raises on the Chinese name), and stdout rendered as
    text whatever `--format` says.
    """
    _model_ready(tmp_path, monkeypatch)
    name = "报告.txt"
    _ = (tmp_path / name).write_text("一座磨坊的报告", encoding="utf-8")
    lead = "这份报告讲述了一座磨坊。"
    extra: dict[str, int] = {}
    for fmt, flags in (("txt", []), ("md", ["--format", "md"])):
        factory = FakeFactory(result_fields={"lead": lead, "text": lead})
        result, _ = _summarize([str(tmp_path / name), *flags], factory)
        rendering = render_summary(_fixed(lead), source_name=name, fmt=fmt)
        extra[fmt] = len(result.stdout.splitlines()) - len(rendering.splitlines())
        assert result.code == EXIT_OK, result.stderr
        assert result.stdout == rendering
        assert "Done: " in result.stderr
    _ = sys.stdout.write(f"stdout lines outside the rendering: {extra}\n")
    assert extra == {"txt": 0, "md": 0}


def test_progress_and_notes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each input reports its steps, outcome and notes on stderr; the file holds no note.

    Catches a step printed twice or not at all, a note written into the
    summary file or left out of stderr, steps redrawn with a carriage return
    off a console (or not redrawn on one), and the request sent no progress
    callback.
    """
    _model_ready(tmp_path, monkeypatch)
    _ = (tmp_path / "doc.txt").write_text("some text", encoding="utf-8")
    gaps: dict[str, object] = {"parts_failed": 2, "parts_total": 14, "cut_short": True}
    factory = FakeFactory(progress_steps=4, result_fields=gaps)

    doc = str(tmp_path / "doc.txt")
    result, _ = _summarize([doc, "-o", str(tmp_path / "out.txt")], factory)
    lines = result.stderr.splitlines()
    steps = [line.strip() for line in lines if line.strip().startswith("step ")]
    written = (tmp_path / "out.txt").read_text(encoding="utf-8")
    _ = sys.stdout.write(f"stderr={result.stderr!r}\n")
    assert result.code == EXIT_OK, result.stderr
    assert "[1/1] doc.txt" in lines
    assert steps == ["step 1/4", "step 2/4", "step 3/4", "step 4/4"]
    assert any(line.strip().startswith("done in ") for line in lines)
    assert "2 of 14 parts could not be summarized" in result.stderr
    assert "the summary was cut short at the length limit" in result.stderr
    assert any(line.startswith("Done: ") for line in lines)
    assert "\r" not in result.stderr
    assert "could not be summarized" not in written
    assert "cut short" not in written
    (request,) = factory.requests
    assert callable(request["on_progress"])
    assert "should_cancel" in request

    again = str(tmp_path / "again.txt")
    console, _ = _summarize([doc, "-o", again], FakeFactory(progress_steps=4), tty=True)
    assert console.code == EXIT_OK, console.stderr
    assert "\r  step 1/4\r  step 2/4\r  step 3/4\r  step 4/4\n" in console.stderr


def test_folder_run_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An output folder inside the input is never scanned; --overwrite replaces only its plan.

    Catches `-r` scanning the summaries a first run wrote (the second run would
    summarize four inputs), and an overwrite that touches a file it did not plan.
    """
    _model_ready(tmp_path, monkeypatch)
    docs = _documents(tmp_path / "in", "a.txt", "b.md")
    out = docs / "summaries"
    first = FakeFactory()
    once, _ = _summarize([str(docs), "-o", str(out)], first)
    planned = out / "a.txt.detailed.txt"
    user_file = out / "a_summary.txt"
    _ = user_file.write_bytes(b"the user's own notes")
    before = (user_file.read_bytes(), user_file.stat().st_mtime_ns)
    second = FakeFactory(result_fields={"lead": "a second summary", "text": "a second summary"})

    again, _ = _summarize([str(docs), "-o", str(out), "-r", "--overwrite"], second)

    counts = (len(first.requests), len(second.requests))
    _ = sys.stdout.write(f"inputs scanned without -r, with -r: {counts}\n")
    assert (once.code, again.code) == (EXIT_OK, EXIT_OK), again.stderr
    assert counts == (2, 2)
    assert "a second summary" in planned.read_text(encoding="utf-8")
    assert (user_file.read_bytes(), user_file.stat().st_mtime_ns) == before


def test_a_name_too_long_for_its_summary_costs_no_model_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document whose summary name no folder takes fails before its request, alone.

    Catches a write that fails after the whole summary has run.
    """
    _model_ready(tmp_path, monkeypatch)
    docs = _documents(tmp_path / "in", "a.txt")
    monkeypatch.setattr(cli, "_NAME_MAX", len("a.txt.detailed.txt") + 1)
    _ = _documents(docs, "long.txt")

    result, factory = _summarize([str(docs), "-o", str(tmp_path / "out")])

    assert result.code == cli.EXIT_FAILED, result.stderr
    assert len(factory.requests) == 1
    assert "FAILED: could not write " in result.stderr
    assert "the file name is too long" in result.stderr
    assert "Done: 1 written · 0 skipped · 1 failed of 2" in result.stderr


def test_an_output_that_cannot_be_written_costs_no_model_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A document whose summary has no place to go fails alone, with what to do about it.

    Catches a summary made for nothing, one counted as "already exists", and a
    second run that calls the job done or loads the model for no document.
    """
    _model_ready(tmp_path, monkeypatch)
    docs, out = _documents(tmp_path / "in", "a.txt", "b.txt"), tmp_path / "out"
    (out / "a.txt.detailed.txt").mkdir(parents=True)
    why = "  FAILED: a folder has the name of its summary; rename or move that folder\n"

    first, factory = _summarize([str(docs), "-o", str(out)])
    again, unused = _summarize([str(docs), "-o", str(out)])

    _ = sys.stdout.write(f"first={first.stderr!r} again={again.stderr!r}\n")
    assert (first.code, again.code) == (cli.EXIT_FAILED, cli.EXIT_FAILED)
    assert (len(factory.requests), unused.calls) == (1, [])
    assert f"[1/2] a.txt\n{why}" in first.stderr
    assert "Done: 1 written · 0 skipped · 1 failed of 2" in first.stderr
    assert again.stderr == (
        f"a.txt\n{why}"
        "Nothing to do: 1 summaries already exist (use --overwrite), 1 cannot be written\n"
    )


@pytest.mark.parametrize("trouble", ["gone", "full", "locked", "one file", *DRIVE_ERRORS])
def test_a_lost_output_folder_ends_the_run(
    trouble: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No summary is made that could not be written; one refused file ends nothing.

    Catches every later document summarized for a drive that went away, also
    where asking for the folder is itself an error, and a final line that says
    nothing of the documents left out.
    """
    _model_ready(tmp_path, monkeypatch)
    docs, out = _documents(tmp_path / "in", *(f"{n}.txt" for n in range(4))), tmp_path / "out"

    def write(item: PlannedOutput, summary: StructuredSummary, *, fmt: str, replace: bool) -> bool:
        if item.name == "1.txt":
            if trouble == "gone" or trouble in DRIVE_ERRORS:
                shutil.rmtree(out)
            if trouble in DRIVE_ERRORS:
                break_looks(out, trouble, monkeypatch)
                raise OSError(*DRIVE_ERRORS[trouble])
            if trouble == "locked":
                monkeypatch.setattr(tempfile, "mkstemp", _failing(PermissionError("denied")))
            raise OSError(errno.ENOSPC if trouble == "full" else errno.EIO, "a write failed")
        return publish_planned(item, summary, fmt=fmt, replace=replace)

    monkeypatch.setattr(cli, "publish_planned", write)
    result, factory = _summarize([str(docs), "-o", str(out)])

    _ = sys.stdout.write(f"{trouble}: {result.stderr!r}\n")
    assert result.code == cli.EXIT_FAILED
    if trouble == "one file":
        assert len(factory.requests) == 4
        assert "Done: 3 written · 0 skipped · 1 failed of 4 in " in result.stderr
        return
    refused = f"nothing can be written to {out} any more; choose another output folder"
    why = {
        "full": f"there is no space left in {out}; make room or choose another output folder",
        "locked": refused,
        "refused": refused,
    }.get(trouble, f"the output folder {out} is gone; bring it back or choose another one")
    assert len(factory.requests) == 2
    assert result.stderr.count(why) == 1
    assert f"[2/4] 1.txt\n  FAILED: {why}\nDone: " in result.stderr
    assert "Done: 1 written · 0 skipped · 1 failed · 2 not run of 4 in " in result.stderr
    assert os.path.lexists(out) == (trouble in {"full", "locked"})


def test_a_printed_run_leaves_earlier_summaries_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder is read without this app's own summaries; a file the user names is always taken.

    Catches a summary of a summary printed beside the document's own.
    """
    _model_ready(tmp_path, monkeypatch)
    docs = _documents(tmp_path / "in", "a.txt")
    for fmt in EXPORT_FORMATS:
        written = docs / f"a.txt.detailed.{fmt}"
        assert _summarize([str(docs / "a.txt"), "-o", str(written)])[0].code == EXIT_OK

    folder, _ = _summarize([str(docs)])
    named, _ = _summarize([str(docs / "a.txt.detailed.txt")])
    (docs / "a.txt").unlink()
    nothing_new, unused = _summarize([str(docs)])

    assert (folder.code, named.code) == (EXIT_OK, EXIT_OK)
    assert "Done: 1 written · 0 skipped · 0 failed of 1 in " in folder.stderr
    assert "[1/1] a.txt\n" in folder.stderr
    assert "[1/1] a.txt.detailed.txt\n" in named.stderr
    assert nothing_new.code == EXIT_USAGE
    assert nothing_new.stderr == (
        f"Error: Every document in {docs} is a summary this app wrote; choose another folder\n"
    )
    assert unused.calls == []


def test_cli_format_resolution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The `-o` extension, in any case, or `--format` picks what the file holds.

    Catches an upper-case `.DOCX` written as text, `--format` ignored for a
    name without an extension, and a text header whose rule is not 50 `=`.
    """
    from docx import Document

    _model_ready(tmp_path, monkeypatch)
    _ = (tmp_path / "doc.txt").write_text("some text", encoding="utf-8")
    runs: dict[str, list[str]] = {"x.docx": [], "Y.DOCX": [], "x.md": [], "x.txt": []}
    runs["out"] = ["--format", "md"]
    for target, flags in runs.items():
        result, _ = _summarize([str(tmp_path / "doc.txt"), "-o", str(tmp_path / target), *flags])
        assert result.code == EXIT_OK, (target, result.stderr)

    paragraphs = [len(Document(str(tmp_path / name)).paragraphs) for name in ("x.docx", "Y.DOCX")]
    _ = sys.stdout.write(f"docx paragraphs={paragraphs}\n")
    assert all(paragraphs)
    assert (tmp_path / "x.md").read_text(encoding="utf-8").startswith("# ")
    assert (tmp_path / "out").read_text(encoding="utf-8").startswith("# ")
    assert (tmp_path / "x.txt").read_text(encoding="utf-8").splitlines()[2] == "=" * 50


def test_failure_reason_reaches_stderr_not_document_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failed input's reason reaches stderr; the log gets its class, never its text.

    Catches the exception's message logged (it can quote the document), the
    reason left off stderr, and the run exiting 0 with a failed input.
    """
    _model_ready(tmp_path, monkeypatch)
    docs = _documents(tmp_path / "in", "a.txt", "b.txt", "c.txt", text=_SENTINEL)
    factory = FakeFactory(raise_on_call={2: RuntimeError("model step failed")})

    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        result, _ = _summarize([str(docs), "-o", str(tmp_path / "out")], factory)

    logged = caplog.text
    _ = sys.stdout.write(f"stderr={result.stderr!r}\n")
    assert result.code == cli.EXIT_FAILED
    assert "FAILED: model step failed" in result.stderr
    assert "cli file 2/3 failed (RuntimeError)" in logged
    assert result.stderr.count(_SENTINEL) == 0
    assert logged.count(_SENTINEL) == 0
    assert logged.count("model step failed") == 0


def test_run_times_print_in_seconds_then_minutes() -> None:
    """Under two minutes a time prints in whole seconds, from two minutes in minutes.

    Catches the switch at the wrong bound and a fraction of a second printed.
    """
    shown = [cli._duration(seconds) for seconds in (0.4, 119.9, 120, 1080)]
    assert shown == ["0 s", "119 s", "2 min", "18 min"]


def _readme_examples() -> list[str]:
    """The commands of README's first bash block under "### Command line", comments cut."""
    lines = _README.read_text(encoding="utf-8").splitlines()
    fence = lines.index("```bash", lines.index("### Command line"))
    end = lines.index("```", fence + 1)
    return [line.split(" #", 1)[0].strip() for line in lines[fence + 1 : end]]


def _epilog_examples() -> list[str]:
    """The commands after the parser epilog's "Examples:", descriptions cut."""
    lines = (_build_parser().epilog or "").splitlines()
    listed = [line.strip() for line in lines[lines.index("Examples:") + 1 :] if line.strip()]
    return [
        re.split(r"\s{2,}", line)[0].replace("%(prog)s", "docsummarizer-cli") for line in listed
    ]


def test_readme_examples_match_epilog() -> None:
    """README's CLI block and ``--help``'s examples list the same commands in the same order.

    Every flag of a run, a listing or a download shows in at least one of them.
    Catches an example added to one list only, and a flag no example shows.
    """
    readme = _readme_examples()
    epilog = _epilog_examples()
    _ = sys.stdout.write(f"examples={len(readme)}\n")
    assert readme
    assert readme == epilog
    tokens = {token for command in readme for token in command.split()}
    missing = [flag for flag in _CLI_FLAGS if flag not in tokens]
    assert not missing, f"no example shows {missing}"
