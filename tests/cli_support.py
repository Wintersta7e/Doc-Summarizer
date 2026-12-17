# SPDX-License-Identifier: MIT
"""Helpers for the CLI tests: run ``cli.main`` in-process and count what it reached.

``run_cli`` hands ``main`` strict cp1252 streams, the code page of a Windows
console, so a CLI that does not switch them to UTF-8 raises on the first
character that code page cannot encode.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

import pytest
from typing_extensions import override

from docsummarizer import acquisition, cli, model_manager, native
from docsummarizer.settings import settings_path
from tests.acquisition_fakes import entry_for
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from docsummarizer.model_manager import ModelConfig


@dataclass(frozen=True)
class CliResult:
    """What one ``main`` call returned and wrote, each stream decoded as UTF-8."""

    code: int | str | None
    stdout: str
    stderr: str


class _TtyStream(io.TextIOWrapper):
    """A console stream: a text stream whose ``isatty()`` is true."""

    @override
    def isatty(self) -> bool:
        return True


class _Stdin:
    """Standard input holding the lines a user would type, a console or not."""

    def __init__(self, lines: Sequence[str], *, tty: bool) -> None:
        self._lines: list[str] = list(lines)
        self._tty: bool = tty

    def isatty(self) -> bool:
        return self._tty

    def readline(self) -> str:
        return self._lines.pop(0) if self._lines else ""


def _stream(raw: io.BytesIO, *, tty: bool) -> io.TextIOWrapper:
    kind = _TtyStream if tty else io.TextIOWrapper
    return kind(raw, encoding="cp1252", errors="strict")


def run_cli(
    argv: Sequence[str], *, stdin_lines: Sequence[str] | None = None, tty: bool = False
) -> CliResult:
    """Run ``cli.main(argv)`` on fresh streams; the code is its value or argparse's exit.

    With ``tty`` stderr and stdin are a console, and ``NO_COLOR`` keeps
    argparse's error output free of colour codes.
    """
    out_raw, err_raw = io.BytesIO(), io.BytesIO()
    out, err = _stream(out_raw, tty=False), _stream(err_raw, tty=tty)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.stdout", out)
        mp.setattr("sys.stderr", err)
        mp.setattr("sys.stdin", _Stdin(stdin_lines or (), tty=tty))
        if tty:
            mp.setenv("NO_COLOR", "1")
        try:
            code: int | str | None = cli.main(list(argv))
        except SystemExit as exc:
            code = exc.code
        out.flush()
        err.flush()
    return CliResult(code, out_raw.getvalue().decode("utf-8"), err_raw.getvalue().decode("utf-8"))


@dataclass
class Counters:
    """How often a run reached the native library, a model transfer or a model build.

    Each one counts, then raises ``AssertionError("reached")``.
    """

    natives: int = 0
    transfers: int = 0
    constructions: int = 0

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> Counters:
        """Patch the three entry points to count and refuse; return the counters."""
        counters = cls()

        def reached(field: str) -> Callable[..., NoReturn]:
            def call(*_args: object, **_kwargs: object) -> NoReturn:
                setattr(counters, field, getattr(counters, field) + 1)
                msg = "reached"
                raise AssertionError(msg)

            return call

        monkeypatch.setattr(native, "select_native", reached("natives"))
        monkeypatch.setattr(acquisition, "download", reached("transfers"))
        monkeypatch.setattr(model_manager, "summarizer_factory", reached("constructions"))
        # The CLI's own bindings of a download and a build, for as long as it has them.
        for name, field in (
            ("download_model", "transfers"),
            ("summarizer_factory", "constructions"),
        ):
            if hasattr(cli, name):
                monkeypatch.setattr(cli, name, reached(field))
        return counters


def settings_bytes() -> bytes | None:
    """The saved settings file's bytes, or None when there is none."""
    path = settings_path()
    return path.read_bytes() if path.exists() else None


def synthetic_catalog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[ModelConfig, bytes]:
    """Make the catalog one test entry, also the default; return it and its file's bytes.

    The bytes are a model header whose chat template renders cleanly with
    ``tests.render_fakes``; the entry is pinned to them.
    """
    source = write_model_gguf(tmp_path / "synthetic-model.gguf", chat_template="shape:ok")
    data = source.read_bytes()
    source.unlink()
    entry = entry_for(
        data,
        id="tiny-test-model",
        name="Tiny test model",
        repo_id="example/tiny",
        filename="tiny-test-model.gguf",
    )
    monkeypatch.setattr(model_manager, "CATALOG", (entry,))
    monkeypatch.setattr(model_manager, "DEFAULT_MODEL_ID", entry.id)
    return entry, data
