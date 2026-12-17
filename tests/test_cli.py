# SPDX-License-Identifier: MIT
"""Tests for the CLI's parser, its refusals and its runtime resolution.

These drive ``main(argv)`` in-process through ``tests.cli_support.run_cli``,
on strict cp1252 streams, and check the parser and the resolution helpers
directly. A refusal must exit 2 before any model or network step.
"""

from __future__ import annotations

import argparse
import sys
from typing import TYPE_CHECKING

from docsummarizer.cli import (
    EXIT_USAGE,
    CliArgs,
    _build_parser,
    _is_model_path,
    _resolve_language,
    _resolve_runtime,
)
from docsummarizer.settings import Settings, settings_path
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import Counters, run_cli, settings_bytes

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest

# A saved settings file each refusal must leave byte for byte as it was.
_SAVED_SETTINGS = b'{"gpu_mode": "off", "n_threads": 4, "output_language": "German"}\n'

# (case id, argv, setup run in the working folder first, or None)
_REFUSALS: list[tuple[str, list[str], Callable[[Path], object] | None]] = [
    ("no input and no action", [], None),
    ("--threads 0", ["doc.txt", "--threads", "0"], None),
    ("--threads -3", ["doc.txt", "--threads", "-3"], None),
    ("--download-only with an input", ["--download-only", "a.txt"], None),
    ("--list-models with an input", ["--list-models", "a.txt"], None),
    ("--list-models with -t", ["--list-models", "-t", "brief"], None),
    ("--list-models with -m", ["--list-models", "-m", "x"], None),
    ("--download-only with a -m path", ["--download-only", "-m", "./x.gguf"], None),
]


def test_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every refused command line exits 2 having touched no model, network or setting.

    Catches a refusal reached only after a model or network step: a check moved
    below the native selection, a download or a model build counts one here.
    """
    monkeypatch.chdir(tmp_path)
    attempts = refuse_connections(monkeypatch)
    counters = Counters.install(monkeypatch)
    _ = settings_path().write_bytes(_SAVED_SETTINGS)

    cases = 0
    for case_id, argv, setup in _REFUSALS:
        if setup is not None:
            _ = setup(tmp_path)
        result = run_cli(argv)
        assert result.code == EXIT_USAGE, case_id
        assert settings_bytes() == _SAVED_SETTINGS, case_id
        cases += 1

    reached = (len(attempts), counters.natives, counters.transfers, counters.constructions)
    _ = sys.stdout.write(
        f"cases={cases} connections={reached[0]} constructions={counters.constructions} "
        f"transfers={counters.transfers}\n"
    )
    assert cases > 0
    assert reached == (0, 0, 0, 0)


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


def test_resolve_runtime_uses_settings_without_flags() -> None:
    args = _build_parser().parse_args(["d"], namespace=CliArgs())
    assert _resolve_runtime(args, Settings(n_threads=4, gpu_mode="off")) == (4, "off")
    assert _resolve_runtime(args, Settings()) == (None, "auto")


def test_resolve_runtime_flags_override_settings() -> None:
    args = _build_parser().parse_args(["d", "--gpu", "--threads", "8"], namespace=CliArgs())
    assert _resolve_runtime(args, Settings(n_threads=4, gpu_mode="off")) == (8, "require")


def test_resolve_runtime_no_gpu_forces_cpu() -> None:
    args = _build_parser().parse_args(["d", "--no-gpu"], namespace=CliArgs())
    assert _resolve_runtime(args, Settings(gpu_mode="auto")) == (None, "off")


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
