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
import os
import re
import sys
import tempfile
from dataclasses import replace
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer import acquisition, cli, model_files, native
from docsummarizer.cli import (
    EXIT_INTERRUPTED,
    EXIT_OK,
    EXIT_USAGE,
    CliArgs,
    _build_parser,
    _is_model_path,
    _resolve_language,
)
from docsummarizer.settings import Settings, load_settings, settings_path
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import Counters, run_cli, settings_bytes, synthetic_catalog
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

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


def test_keyboard_interrupt_in_validation_exits_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ctrl-C while the inputs are checked exits 130 without a traceback."""
    source = _two_documents(tmp_path)

    def interrupted(*_args: object, **_kwargs: object) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "plan_folder_run", interrupted)

    result = run_cli([str(source), "-o", str(tmp_path / "out")])

    assert result.code == EXIT_INTERRUPTED
    assert "Traceback" not in result.stderr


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
_HOSTILE_LICENSE = "MIT\u202edesrever"
_RAW_CONTROLS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_LIST_COLUMNS = 7


def test_printed_names_cannot_steer_the_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model header or path holding control characters prints as visible escapes.

    Catches any printed field left raw: a header name's line break splits its
    row, its tab adds a column, and its escape byte or override reaches the
    terminal.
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
    assert crafted[0][1:2] == ["\\x1b[31mred\\tcell\\nrow"]
    assert crafted[0][3:4] == ["MIT\\u202edesrever"]
    assert len(refused.stderr.splitlines()) == 1
    # The stream's own line ending is "\r\n" on Windows; only that "\r" is
    # dropped. Never splitlines(): it splits on the very controls searched for.
    for text in (listed.stdout, listed.stderr, refused.stderr):
        for line in text.split("\n"):
            assert _RAW_CONTROLS.search(line.removesuffix("\r")) is None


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
