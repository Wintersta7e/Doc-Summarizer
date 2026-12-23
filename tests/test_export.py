# SPDX-License-Identifier: MIT
"""Tests for publishing summary files: temp file, create-if-absent, path identity.

Every summary write renders into a temp file beside its target and hands it to
``io_helpers.publish``. These tests pin that a create-if-absent publish never
replaces a file that exists, that no temp file outlives a write, and that
``same_file`` recognises every spelling of one path. The CLI tests below run
``cli.main()`` against a fake model and pin folder-run naming, skipping and
refusals.
"""

from __future__ import annotations

import errno
import logging
import os
import socket
import stat
import sys
import threading
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest
from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML

from docsummarizer import acquisition, cli, io_helpers, model_manager
from docsummarizer.document_parser import find_documents
from docsummarizer.io_helpers import (
    EXPORT_FORMATS,
    export_summary,
    format_for_path,
    publish,
    render_summary,
    same_file,
)
from docsummarizer.model_manager import (
    SUMMARY_TYPE_BRIEF,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPE_STRUCTURED,
    StructuredSummary,
    SummaryPoint,
)
from docsummarizer.provenance import SourceSpan
from tests.cli_support import fake_native, fake_report
from tests.gguf_writer import install_model

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from markdown_it.token import Token

SENTINEL = b"a file the user wrote\n"

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX filesystem semantics")


def _partials(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.partial"))


def _temp(folder: Path, content: bytes) -> Path:
    tmp = folder / "out.txt.0123456789abcdef.partial"
    _ = tmp.write_bytes(content)
    return tmp


@pytest.mark.windows
def test_publish_create_if_absent_writes_absent_target(tmp_path: Path) -> None:
    """Catches a create-if-absent publish that never moves the temp into place."""
    target = tmp_path / "out.txt"
    tmp = _temp(tmp_path, b"new summary")

    assert publish(tmp, target, replace=False) is True

    assert target.read_bytes() == b"new summary"
    assert _partials(tmp_path) == []


@pytest.mark.windows
def test_publish_create_if_absent_keeps_existing_target(tmp_path: Path) -> None:
    """Catches create-if-absent publishing done with a replacing rename."""
    target = tmp_path / "out.txt"
    _ = target.write_bytes(SENTINEL)
    before = target.stat().st_mtime_ns
    tmp = _temp(tmp_path, b"new summary")

    assert publish(tmp, target, replace=False) is False

    assert target.read_bytes() == SENTINEL
    assert target.stat().st_mtime_ns == before
    assert _partials(tmp_path) == []


@pytest.mark.windows
def test_publish_replace_swaps_existing_target(tmp_path: Path) -> None:
    """Catches a replacing publish that keeps the old file or leaves the temp."""
    target = tmp_path / "out.txt"
    _ = target.write_bytes(SENTINEL)
    tmp = _temp(tmp_path, b"new summary")

    assert publish(tmp, target, replace=True) is True

    assert target.read_bytes() == b"new summary"
    assert _partials(tmp_path) == []


@posix_only
def test_publish_without_hard_links_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches an ``except OSError`` fallback that writes the target directly."""

    def no_links(_src: object, _dst: object) -> NoReturn:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    target = tmp_path / "out.txt"
    tmp = _temp(tmp_path, b"new summary")

    with pytest.raises(PermissionError):
        _ = publish(tmp, target, replace=False)

    assert not target.exists()
    assert _partials(tmp_path) == []


@pytest.mark.windows
def test_interrupted_write_leaves_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a write path without a ``finally`` that removes its temp file."""

    def interrupted(*_args: object, **_kwargs: object) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(io_helpers, "publish", interrupted)
    target = tmp_path / "out.txt"

    with pytest.raises(KeyboardInterrupt):
        _ = export_summary(target, _brief("body"), source_name="a.txt", fmt="txt", replace=False)

    assert not target.exists()
    assert _partials(tmp_path) == []


@posix_only
def test_published_file_mode_matches_plain_open(tmp_path: Path) -> None:
    """Catches a temp created owner-only (``tempfile.mkstemp`` is 0o600)."""
    plain = tmp_path / "plain.txt"
    _ = plain.write_text("x", encoding="utf-8")
    target = tmp_path / "out.txt"

    _ = export_summary(target, _brief("body"), source_name="a.txt", fmt="txt", replace=False)

    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)


def _brief(text: str) -> StructuredSummary:
    return StructuredSummary(
        SUMMARY_TYPE_BRIEF, text, [], None, text, 1, 0, cut_short=False, degraded_reason=None
    )


def _detailed(lead: str, points: list[SummaryPoint]) -> StructuredSummary:
    return StructuredSummary(
        SUMMARY_TYPE_DETAILED, lead, points, None, lead, 1, 0, cut_short=False, degraded_reason=None
    )


def _structured(sections: dict[str, list[SummaryPoint]]) -> StructuredSummary:
    return StructuredSummary(
        SUMMARY_TYPE_STRUCTURED, None, [], sections, "", 1, 0, cut_short=False, degraded_reason=None
    )


def _cited(text: str, quote: str) -> SummaryPoint:
    return SummaryPoint(text, SourceSpan(0, len(quote), quote, 1.0))


def _docx_paragraphs(path: Path) -> list[tuple[str, str, bool]]:
    """(style name, text, every run italic) per paragraph."""
    from docx import Document

    rows: list[tuple[str, str, bool]] = []
    for paragraph in Document(str(path)).paragraphs:
        style = paragraph.style.name if paragraph.style is not None else ""
        italic = bool(paragraph.runs) and all(run.italic for run in paragraph.runs)
        rows.append((style or "", paragraph.text, italic))
    return rows


# A 1 cm left indent, in the twentieths of a point Word stores.
ONE_CM_INDENT = '<w:ind w:left="567"/>'


def _docx_body(path: Path) -> str:
    with zipfile.ZipFile(path) as package:
        return package.read("word/document.xml").decode("utf-8")


def _commonmark(source: str) -> tuple[str, list[Token]]:
    """``source`` rendered to HTML by a CommonMark viewer, and its token stream."""
    parser = MarkdownIt("commonmark")
    env: dict[str, object] = {}
    tokens = parser.parse(source, env)
    return RendererHTML().render(tokens, parser.options, env), tokens


AC_QUOTE = "see *x* and [a](http://203.0.113.9/p) <b>"
AC_NAME = "_draft_ #1.txt"
AC_MODEL = "**bold** <img src=http://203.0.113.9/i.png> ![i](http://203.0.113.9/j.png)"


def _document_text_elements(tokens: list[Token]) -> tuple[int, int]:
    """(elements, inline tokens inspected) inside the quote and the name heading."""
    elements = inspected = 0
    depth = 0
    for token in tokens:
        if token.type in {"blockquote_open", "heading_open"} and token.tag in {"blockquote", "h1"}:
            depth += 1
        elif token.type in {"blockquote_close", "heading_close"} and token.tag in {
            "blockquote",
            "h1",
        }:
            depth -= 1
        elif depth and token.type == "inline":
            for child in token.children or []:
                inspected += 1
                if child.type not in {"text", "softbreak", "hardbreak"}:
                    elements += 1
    return elements, inspected


def test_md_export_displays_document_text_literally(tmp_path: Path) -> None:
    """Catches document text or raw HTML reaching a Markdown file unescaped."""
    summary = _detailed(AC_MODEL, [_cited("A cited point.", AC_QUOTE)])
    md_path = tmp_path / "out.md"

    assert export_summary(md_path, summary, source_name=AC_NAME, fmt="md", replace=False)

    html, tokens = _commonmark(md_path.read_text(encoding="utf-8"))
    elements, inspected = _document_text_elements(tokens)
    images = html.count("<img")
    _LOG.info("img=%d document-text elements=%d inspected=%d", images, elements, inspected)
    assert images == 0
    assert elements == 0
    assert inspected > 0
    assert "see *x* and [a](http://203.0.113.9/p) &lt;b&gt;" in html
    assert "<h1>_draft_ #1.txt</h1>" in html
    assert "<strong>bold</strong>" in html
    assert "&lt;img src=http://203.0.113.9/i.png&gt;" in html
    assert '<a href="http://203.0.113.9/j.png">i</a>' in html

    txt_path = tmp_path / "out.txt"
    assert export_summary(txt_path, summary, source_name=AC_NAME, fmt="txt", replace=False)
    raw = txt_path.read_bytes()
    assert AC_QUOTE.encode() in raw
    assert AC_MODEL.encode() in raw


def test_md_model_text_never_embeds_an_image() -> None:
    """Catches an image escape that a backslash already in the model text undoes."""
    lead = (
        "![a](http://203.0.113.9/1.png) \\![b](http://203.0.113.9/2.png) "
        "\\\\![c](http://203.0.113.9/3.png)"
    )
    html, _tokens = _commonmark(render_summary(_brief(lead), source_name="a.txt", fmt="md"))

    assert "<img" not in html
    assert html.count("<a href=") == 3


RULE = "=" * 50


def test_render_layout_per_format(tmp_path: Path) -> None:
    """Catches a format whose layout drifts from the other two, or that writes run metadata."""
    detailed = StructuredSummary(
        SUMMARY_TYPE_DETAILED,
        "The lead.",
        [_cited("First point.", "Line one.\nLine two."), SummaryPoint("Uncited point.")],
        None,
        "The lead.",
        parts_total=3,
        parts_failed=1,
        cut_short=True,
        degraded_reason=None,
        language="Klingon",
    )
    structured = _structured(
        {
            "PURPOSE": [_cited("Why.", "The aim.")],
            "METHOD": [],
            "CONCLUSIONS": [SummaryPoint("So.")],
        }
    )
    degraded = StructuredSummary(
        SUMMARY_TYPE_DETAILED,
        None,
        [],
        None,
        "Fallback prose.",
        parts_total=2,
        parts_failed=2,
        cut_short=False,
        degraded_reason="all_parts",
    )

    txt = render_summary(detailed, source_name="a.txt", fmt="txt")
    assert txt == (
        f"Summary of: a.txt\nType: detailed\n{RULE}\n\nThe lead.\n\n"
        '- First point.\n    "Line one.\n    Line two."\n- Uncited point.\n'
    )
    assert render_summary(structured, source_name="a.txt", fmt="txt").endswith(
        f'{RULE}\n\nPurpose:\n- Why.\n    "The aim."\n\nConclusions:\n- So.\n'
    )
    assert render_summary(_brief("One paragraph."), source_name="a.txt", fmt="txt").endswith(
        f"Type: brief\n{RULE}\n\nOne paragraph.\n"
    )
    assert render_summary(degraded, source_name="a.txt", fmt="txt").endswith(
        f"{RULE}\n\nFallback prose.\n"
    )

    md = render_summary(detailed, source_name="a.txt", fmt="md")
    assert md == (
        "# a\\.txt\n\nType: detailed\n\nThe lead.\n\n"
        "- First point.\n  > Line one\\.\n  > Line two\\.\n- Uncited point.\n"
    )
    assert render_summary(structured, source_name="a.txt", fmt="md").endswith(
        "Type: structured\n\n## Purpose\n- Why.\n  > The aim\\.\n\n## Conclusions\n- So.\n"
    )
    assert render_summary(degraded, source_name="a.txt", fmt="md").endswith(
        "Type: detailed\n\nFallback prose.\n"
    )
    for text in (txt, md):
        lowered = text.lower()
        for metadata in ("klingon", "parts", "cut", "degraded", "language", "seconds"):
            assert metadata not in lowered

    detailed_docx = tmp_path / "detailed.docx"
    assert export_summary(detailed_docx, detailed, source_name="a.txt", fmt="docx", replace=False)
    assert _docx_paragraphs(detailed_docx) == [
        ("Title", "Summary: a.txt", False),
        ("Normal", "Type: detailed", False),
        ("Normal", "The lead.", False),
        ("List Bullet", "First point.", False),
        ("Normal", "Line one.\nLine two.", True),
        ("List Bullet", "Uncited point.", False),
    ]
    assert _docx_body(detailed_docx).count(ONE_CM_INDENT) == 1
    structured_docx = tmp_path / "structured.docx"
    assert export_summary(
        structured_docx, structured, source_name="a.txt", fmt="docx", replace=False
    )
    assert _docx_paragraphs(structured_docx)[2:] == [
        ("Heading 1", "Purpose", False),
        ("List Bullet", "Why.", False),
        ("Normal", "The aim.", True),
        ("Heading 1", "Conclusions", False),
        ("List Bullet", "So.", False),
    ]

    for fmt in ("docx", "pdf"):
        with pytest.raises(ValueError, match=fmt):
            _ = render_summary(detailed, source_name="a.txt", fmt=fmt)


@pytest.mark.parametrize("error", [KeyboardInterrupt, PermissionError])
def test_export_removes_temp_on_any_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[BaseException]
) -> None:
    """Catches a write that raises leaving its ``.partial`` temp behind."""

    def failing_write(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(Path, "write_bytes", failing_write)
    target = tmp_path / "out.docx"

    with pytest.raises(error):
        _ = export_summary(target, _brief("body"), source_name="a.txt", fmt="docx", replace=True)

    assert not target.exists()
    assert _partials(tmp_path) == []


@pytest.mark.windows
def test_a_failed_word_write_names_its_own_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``.docx`` that cannot be finished says why, and leaves no temp behind.

    Catches a temp still held open by the unfinished archive: Windows refuses
    to remove it, and that refusal replaced the real reason.
    """
    real = zipfile.ZipFile.writestr
    parts: list[None] = []

    def full_after_two(self: zipfile.ZipFile, name: str, data: bytes) -> None:
        parts.append(None)
        if len(parts) > 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        real(self, name, data)

    monkeypatch.setattr(zipfile.ZipFile, "writestr", full_after_two)

    with pytest.raises(OSError, match="No space left"):
        _ = export_summary(
            tmp_path / "out.docx", _brief("body"), source_name="a.txt", fmt="docx", replace=True
        )

    assert _tree(tmp_path) == []


@pytest.mark.windows
def test_a_temp_that_cannot_be_removed_hides_no_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a refused cleanup replacing the Ctrl-C, after which a run went on."""

    def interrupted(*_args: object, **_kwargs: object) -> NoReturn:
        raise KeyboardInterrupt

    def held(*_args: object, **_kwargs: object) -> NoReturn:
        raise PermissionError(errno.EACCES, "used by another process")

    monkeypatch.setattr(io_helpers, "publish", interrupted)
    monkeypatch.setattr(Path, "unlink", held)

    with pytest.raises(KeyboardInterrupt):
        _ = export_summary(
            tmp_path / "out.txt", _brief("body"), source_name="a.txt", fmt="txt", replace=True
        )


@posix_only
def test_the_longest_name_a_folder_takes_can_be_written(tmp_path: Path) -> None:
    """Catches a temp name longer than its target's, which failed after the whole summary."""
    target = tmp_path / f"{'n' * 251}.txt"

    assert export_summary(target, _brief("body"), source_name="a", fmt="txt", replace=True)

    assert _tree(tmp_path) == [target.name]


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_a_source_name_that_is_not_utf8_is_written(tmp_path: Path, fmt: str) -> None:
    """Catches a Linux file name with a stray byte failing the write after the summary."""
    target = tmp_path / f"out.{fmt}"
    # What Linux gives for that byte, written out: Windows refuses to decode it.
    name = "caf\udce9.txt"

    assert export_summary(target, _brief("body"), source_name=name, fmt=fmt, replace=True)

    if fmt != "docx":
        assert "caf" in target.read_text(encoding="utf-8")


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_export_create_if_absent_returns_false_when_target_exists(tmp_path: Path, fmt: str) -> None:
    """Catches create-if-absent export replacing a file that exists."""
    target = tmp_path / f"out.{fmt}"
    _ = target.write_bytes(SENTINEL)

    assert (
        export_summary(target, _brief("new"), source_name="a.txt", fmt=fmt, replace=False) is False
    )
    assert target.read_bytes() == SENTINEL
    assert export_summary(target, _brief("new"), source_name="a.txt", fmt=fmt, replace=True) is True
    assert target.read_bytes() != SENTINEL
    assert _partials(tmp_path) == []


def test_format_for_path_is_case_insensitive() -> None:
    """Catches an extension check that only knows lower case, or guesses a format."""
    assert EXPORT_FORMATS == ("txt", "md", "docx")
    assert format_for_path(Path("REPORT.DOCX")) == "docx"
    assert format_for_path(Path("report.MD")) == "md"
    assert format_for_path(Path("notes.Txt")) == "txt"
    assert format_for_path(Path("x.pdf")) is None
    assert format_for_path(Path("x")) is None


def _xml_legal(text: str) -> str:
    """``text`` without the code points XML 1.0's Char production excludes."""
    return "".join(
        c
        for c in text
        if c in "\t\n\r" or " " <= c <= "\ud7ff" or "\ue000" <= c <= "\ufffd" or c >= "\U00010000"
    )


def test_docx_drops_xml_illegal_characters(tmp_path: Path) -> None:
    """Mutation: writing model text or quotes into the Word XML unsanitized."""
    quote = "Form\x0cfeed\x00 and\ud800 tab\tkept\ufffe."
    point = "Point\x01 text\uffff with \x1fcontrol\x0b."
    summary = _detailed("Lead\x00.", [_cited(point, quote)])
    target = tmp_path / "out.docx"

    assert export_summary(target, summary, source_name="a\x07.txt", fmt="docx", replace=False)

    texts = [text for _style, text, _italic in _docx_paragraphs(target)]
    assert texts == [
        "Summary: a.txt",
        "Type: detailed",
        "Lead.",
        _xml_legal(point),
        _xml_legal(quote),
    ]
    assert _xml_legal(quote) == "Formfeed and tab\tkept."


def test_docx_core_properties_carry_no_identity(tmp_path: Path) -> None:
    """Mutation: keeping python-docx's default core properties."""
    target = tmp_path / "out.docx"
    before = datetime.now(UTC).replace(microsecond=0)

    assert export_summary(
        target, _brief("Body."), source_name="private-name.txt", fmt="docx", replace=False
    )

    with zipfile.ZipFile(target) as package:
        core = package.read("docProps/core.xml").decode("utf-8")
    assert "python-docx" not in core
    assert "private-name" not in core
    from docx import Document

    props = Document(str(target)).core_properties
    assert (props.author, props.comments, props.last_modified_by) == ("", "", "")
    assert props.created is not None
    assert props.created == props.modified
    assert abs((props.created - before).total_seconds()) < 60


def test_md_quote_lines_never_open_a_code_block(tmp_path: Path) -> None:
    """Mutation: escaping a quote line before stripping its leading whitespace.

    The escapes then render literally inside an indented code block.
    """
    quote = "    four spaces()\n\ttab *line*\n\u00a0no-break space\n        deeper_code()"
    target = tmp_path / "out.md"

    assert export_summary(
        target,
        _detailed("Lead.", [_cited("Point.", quote)]),
        source_name="a.txt",
        fmt="md",
        replace=False,
    )

    source = target.read_text(encoding="utf-8")
    quote_lines = [line for line in source.split("\n") if line.startswith("  > ")]
    _LOG.info("quote lines checked=%d: %r", len(quote_lines), quote_lines)
    assert len(quote_lines) == 4
    assert all(not line[4:5].isspace() for line in quote_lines)
    html, _tokens = _commonmark(source)
    assert "<pre" not in html
    assert "<code" not in html


@posix_only
def test_same_file_matches_every_spelling_of_one_path(tmp_path: Path) -> None:
    """Catches a plain string comparison: each spelling below names one file."""
    real = tmp_path / "doc.txt"
    _ = real.write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    symlink = tmp_path / "link.txt"
    symlink.symlink_to(real)
    hardlink = tmp_path / "hard.txt"
    os.link(real, hardlink)
    sibling = tmp_path / "other.txt"
    _ = sibling.write_text("x", encoding="utf-8")

    positives = {
        "same path": (real, real),
        "dot-dot segment": (tmp_path / "sub" / ".." / "doc.txt", real),
        "symlink": (symlink, real),
        "hard link": (hardlink, real),
    }
    for label, (a, b) in positives.items():
        _LOG.info("same_file %s: %s", label, same_file(a, b))
        assert same_file(a, b), label

    assert not same_file(sibling, real)
    missing = tmp_path / "missing"
    assert same_file(tmp_path / "sub" / ".." / "missing", missing)


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="case-insensitive paths are Windows-only")
def test_same_file_ignores_case_on_windows(tmp_path: Path) -> None:
    """Catches a comparison without ``normcase`` on a case-insensitive filesystem."""
    p = tmp_path / "Doc.txt"
    _ = p.write_text("x", encoding="utf-8")

    assert same_file(str(p).upper(), p)


# --------------------------------------------------------------------------- #
# CLI folder runs
# --------------------------------------------------------------------------- #


class _CliHarness:
    """A fake model for ``cli.main()``: counts loads and calls, never touches a network."""

    def __init__(self) -> None:
        self.constructions: int = 0
        self.calls: int = 0
        self.connections: int = 0
        self.hook: Callable[[str], str | None] | None = None


@pytest.fixture
def cli_harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[_CliHarness]:
    harness = _CliHarness()

    class FakeSummarizer:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            harness.constructions += 1

        def summarize_structured(
            self, text: str, summary_type: str, /, **_options: object
        ) -> StructuredSummary:
            harness.calls += 1
            lead = f"summary of {text}"
            if harness.hook is not None:
                lead = harness.hook(text) or lead
            return StructuredSummary(
                summary_type, lead, [], None, lead, 1, 0, cut_short=False, degraded_reason=None
            )

        def close(self) -> None:
            pass

    def no_network(*_args: object, **_kwargs: object) -> NoReturn:
        harness.connections += 1
        msg = "network access is not allowed in this test"
        raise OSError(msg)

    _ = install_model()
    # The installed header stands in for the pinned file, so its hash is never checked.
    monkeypatch.setattr(acquisition, "load_gate", _verified)
    _ = fake_native(monkeypatch, fake_report(gpu=False))
    monkeypatch.setattr(model_manager, "summarizer_factory", FakeSummarizer)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    yield harness
    assert harness.connections == 0


def _verified(*_args: object, **_kwargs: object) -> str:
    """The load gate's answer for a file the test treats as the pinned one."""
    return "verified"


def _run_cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int | str | None:
    monkeypatch.setattr(sys, "argv", ["docsummarizer-cli", *argv])
    try:
        return cli.main()
    except SystemExit as exc:
        return exc.code


def _make_inputs(folder: Path, *names: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        _ = (folder / name).write_text(f"content of {name}", encoding="utf-8")
    return folder


def _snapshot(folder: Path) -> dict[Path, bytes | None]:
    return {p: (p.read_bytes() if p.is_file() else None) for p in sorted(folder.rglob("*"))}


def test_folder_run_never_replaces_unchecked_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a folder run without the existence check: it replaces both files."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = tmp_path / "out"
    out.mkdir()
    planned = out / "c.txt.detailed.txt"
    _ = planned.write_bytes(SENTINEL)
    user_file = out / "a_summary.txt"
    _ = user_file.write_bytes(SENTINEL)
    mtimes = {p: p.stat().st_mtime_ns for p in (planned, user_file)}

    assert _run_cli(monkeypatch, str(src), "-o", str(out)) == 0
    printed = capsys.readouterr().err

    identical = sum(
        p.read_bytes() == SENTINEL and p.stat().st_mtime_ns == mtimes[p] for p in mtimes
    )
    written = sum((out / n).exists() for n in ("a.txt.detailed.txt", "b.md.detailed.txt"))
    _LOG.info("written=%s preexisting_identical=%s", written, identical)
    assert written == 2
    assert identical == 2
    assert "] c.txt\n  skipped: summary exists\n" in printed
    assert cli_harness.calls == 2


@pytest.mark.usefixtures("cli_harness")
def test_named_single_input_replaces_its_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a named single input treated like a folder run (skipped, not written)."""
    _ = _make_inputs(tmp_path, "a.txt")
    target = tmp_path / "out.txt"
    _ = target.write_bytes(SENTINEL)

    assert _run_cli(monkeypatch, str(tmp_path / "a.txt"), "-o", str(target)) == 0

    assert target.read_text(encoding="utf-8").endswith("summary of content of a.txt\n")


def test_folder_run_overwrite_replaces_planned_outputs_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_harness: _CliHarness
) -> None:
    """Catches --overwrite being ignored, or replacing a file the run did not plan."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = tmp_path / "out"
    out.mkdir()
    planned = out / "c.txt.detailed.txt"
    _ = planned.write_bytes(SENTINEL)
    user_file = out / "a_summary.txt"
    _ = user_file.write_bytes(SENTINEL)

    assert _run_cli(monkeypatch, str(src), "-o", str(out), "--overwrite") == 0

    assert planned.read_text(encoding="utf-8").endswith("summary of content of c.txt\n")
    assert user_file.read_bytes() == SENTINEL
    assert cli_harness.calls == 3


@pytest.mark.usefixtures("cli_harness")
def test_folder_run_outputs_are_distinct_per_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches stem-based names: a.txt and a.md would share one output."""
    src = _make_inputs(tmp_path / "in", "a.txt", "a.md")
    out = tmp_path / "out"

    assert _run_cli(monkeypatch, str(src), "-o", str(out)) == 0

    assert sorted(p.name for p in out.iterdir()) == ["a.md.detailed.txt", "a.txt.detailed.txt"]


@pytest.mark.parametrize("trailing_sep", [False, True], ids=["plain", "trailing-sep"])
@pytest.mark.usefixtures("cli_harness")
def test_folder_output_missing_dir_becomes_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    trailing_sep: bool,
) -> None:
    """Catches a missing -o treated as a file: every summary lands in one file."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = tmp_path / "summaries"
    out_arg = str(out) + (os.sep if trailing_sep else "")

    assert _run_cli(monkeypatch, str(src), "-o", out_arg) == 0

    assert out.is_dir()
    assert len(list(out.iterdir())) == 3


def test_folder_run_never_scans_its_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a recursive scan: the second run would summarize the summaries."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = src / "summaries"
    scanned: list[int] = []
    real_find = find_documents

    def spy(
        path: Path,
        *,
        recursive: bool,
        exclude: Path | None,
        should_cancel: Callable[[], bool] | None,
    ) -> list[Path]:
        found = real_find(path, recursive=recursive, exclude=exclude, should_cancel=should_cancel)
        scanned.append(len(found))
        return found

    monkeypatch.setattr(io_helpers, "find_documents", spy)

    assert _run_cli(monkeypatch, str(src), "-o", str(out)) == 0
    first_calls = cli_harness.calls
    _ = capsys.readouterr()
    assert _run_cli(monkeypatch, str(src), "-o", str(out)) == 0
    second = capsys.readouterr().err

    _LOG.info("scanned per run: %s", scanned)
    assert scanned == [3, 3]
    assert first_calls == 3
    assert cli_harness.calls == first_calls  # the second run wrote nothing
    assert "Nothing to do: 3 summaries already exist (use --overwrite)" in second


def _tree(folder: Path) -> list[str]:
    """Every file and folder under `folder`, by its path relative to it."""
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def _link_folder(link: Path, folder: Path) -> None:
    """Make `link` lead to `folder`: a junction on Windows, where a link needs a privilege."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)


@pytest.mark.windows
def test_folder_run_writes_nested_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a recursive run that plans outputs in subfolders nobody creates."""
    src = _make_inputs(tmp_path / "in", "a.txt", "sub/b.md", "sub/deep/c.txt")
    out = tmp_path / "out"

    first = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")
    printed = capsys.readouterr().err
    written = _snapshot(out)
    second = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")

    _LOG.info("written: %s", _tree(out))
    assert (first, second) == (0, 0), printed
    assert _tree(out) == [
        "a.txt.detailed.txt",
        "sub",
        "sub/b.md.detailed.txt",
        "sub/deep",
        "sub/deep/c.txt.detailed.txt",
    ]
    assert f"→ {out / 'sub' / 'deep' / 'c.txt.detailed.txt'}" in printed
    assert "Nothing to do: 3 summaries already exist" in capsys.readouterr().err
    assert _snapshot(out) == written
    assert cli_harness.calls == 3


@pytest.mark.windows
def test_a_nested_summary_is_replaced_only_when_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a nested output exempt from the skip rule, or from --overwrite.

    One nested summary exists before the run; another appears while its input
    is being summarized, along with its folder.
    """
    src = _make_inputs(tmp_path / "in", "late/b.md", "old/a.txt")
    out = tmp_path / "out"
    there = out / "old" / "a.txt.detailed.txt"
    appearing = out / "late" / "b.md.detailed.txt"
    there.parent.mkdir(parents=True)
    _ = there.write_bytes(SENTINEL)

    def other_writer(_text: str) -> None:
        appearing.parent.mkdir()
        _ = appearing.write_bytes(SENTINEL)

    cli_harness.hook = other_writer
    kept = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")
    printed = capsys.readouterr().err
    after_skipping = (there.read_bytes(), appearing.read_bytes())
    cli_harness.hook = None
    replaced = _run_cli(monkeypatch, str(src), "-o", str(out), "-r", "--overwrite")

    assert (kept, replaced) == (0, 0)
    assert after_skipping == (SENTINEL, SENTINEL)
    assert "] late/b.md\n  skipped (appeared during run)\n" in printed
    assert "] old/a.txt\n  skipped: summary exists\n" in printed
    assert there.read_text(encoding="utf-8").endswith("summary of content of old/a.txt\n")
    assert appearing.read_text(encoding="utf-8").endswith("summary of content of late/b.md\n")
    assert _tree(out) == ["late", "late/b.md.detailed.txt", "old", "old/a.txt.detailed.txt"]


@pytest.mark.windows
@pytest.mark.parametrize("obstacle", ["a file of that name", "no permission"])
def test_a_subfolder_that_cannot_be_made_fails_only_its_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
    obstacle: str,
) -> None:
    """Catches a blocked subfolder that ends the run, or whose reason names a temp file.

    One the plan can see is blocked costs its input no summary.
    """
    src = _make_inputs(tmp_path / "in", "a.txt", "sub/b.md", "z.txt")
    out = tmp_path / "out"
    out.mkdir()
    blocked = out / "sub"
    real_mkdir = Path.mkdir

    def denied(
        self: Path, mode: int = 0o777, *, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if self == blocked:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        real_mkdir(self, mode, parents=parents, exist_ok=exist_ok)

    if obstacle == "no permission":
        monkeypatch.setattr(Path, "mkdir", denied)
    else:
        _ = blocked.write_bytes(SENTINEL)

    code = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")

    printed = capsys.readouterr().err
    (failure,) = [line for line in printed.splitlines() if "FAILED" in line]
    _LOG.info("%s: %s", obstacle, failure)
    assert code == cli.EXIT_FAILED
    if obstacle == "no permission":
        assert f"could not write {blocked / 'b.md.detailed.txt'}: " in failure
        assert failure.endswith(repr(str(blocked)))
    else:
        assert failure == "  FAILED: sub in the output folder is not a folder; rename or move it"
    assert cli_harness.calls == (3 if obstacle == "no permission" else 2)
    assert "Done: 2 written · 0 skipped · 1 failed of 3 in " in printed
    if obstacle != "no permission":
        assert blocked.read_bytes() == SENTINEL
    assert {p.name for p in out.iterdir()} - {"sub"} == {
        "a.txt.detailed.txt",
        "z.txt.detailed.txt",
    }


@pytest.mark.windows
def test_an_input_without_a_summary_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cli_harness: _CliHarness
) -> None:
    """Catches folders made before the summary, or left behind by a failed write.

    A folder that was there before the run stays, empty or not.
    """
    src = _make_inputs(
        tmp_path / "in",
        "blank/a.txt",
        "broken/b.txt",
        "full/deep/c.txt",
        "good/d.txt",
        "there/e.txt",
    )
    _ = (src / "blank" / "a.txt").write_text("  ", encoding="utf-8")
    out = tmp_path / "out"
    (out / "there").mkdir(parents=True)
    real_publish = io_helpers.publish

    def break_one(text: str) -> None:
        if "broken" in text:
            msg = "model step failed"
            raise RuntimeError(msg)

    def refused(tmp: Path, target: Path, *, replace: bool) -> bool:
        if target.name.startswith(("c.", "e.")):
            raise OSError(errno.EIO, "a write failed")
        return real_publish(tmp, target, replace=replace)

    cli_harness.hook = break_one
    monkeypatch.setattr(io_helpers, "publish", refused)

    code = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")

    _LOG.info("left: %s", _tree(out))
    assert code == cli.EXIT_FAILED
    assert _tree(out) == ["good", "good/d.txt.detailed.txt", "there"]


@pytest.mark.windows
@pytest.mark.usefixtures("cli_harness")
def test_a_linked_subfolder_never_leads_outside_the_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catches a summary or a folder made through a link to somewhere else.

    A link that stays inside the output folder is the user's own layout and works.
    """
    src = _make_inputs(tmp_path / "in", "inner/a.txt", "sub/b.md", "sub/deep/c.txt")
    out = tmp_path / "out"
    elsewhere = tmp_path / "elsewhere"
    for folder in (out / "real", elsewhere):
        folder.mkdir(parents=True)
    _link_folder(out / "inner", out / "real")
    _link_folder(out / "sub", elsewhere)

    code = _run_cli(monkeypatch, str(src), "-o", str(out), "-r")

    printed = capsys.readouterr().err
    failures = [line for line in printed.splitlines() if "FAILED" in line]
    _LOG.info("elsewhere: %s, failures: %s", _tree(elsewhere), failures)
    assert _tree(elsewhere) == []
    assert _tree(out / "real") == ["a.txt.detailed.txt"]
    assert code == cli.EXIT_FAILED
    assert len(failures) == 2
    assert all(line.endswith("a link in the output folder leads outside it") for line in failures)


def test_a_planned_output_never_brings_its_vanished_folder_back(tmp_path: Path) -> None:
    """Catches the run's output folder made anew where a drive was unplugged."""
    src = _make_inputs(tmp_path / "in", "sub/a.txt")
    out = tmp_path / "out"
    (planned,) = io_helpers.plan_folder_run(
        src, out, summary_type=SUMMARY_TYPE_BRIEF, fmt="txt", recursive=True
    )

    with pytest.raises(FileNotFoundError):
        _ = io_helpers.publish_planned(planned, _brief("body"), fmt="txt", replace=False)

    assert not out.exists()


def test_export_never_creates_a_folder(tmp_path: Path) -> None:
    """Catches a Save that makes the folder a user mistyped."""
    target = tmp_path / "gone" / "a.txt"

    with pytest.raises(FileNotFoundError):
        _ = export_summary(target, _brief("body"), source_name="a.txt", fmt="txt", replace=True)

    assert _tree(tmp_path) == []


@pytest.mark.parametrize("case", ["folder", "folder-dot-dot", "file"])
def test_output_equal_to_input_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
    case: str,
) -> None:
    """Catches a missing output-equals-input check (the file case replaces a.txt)."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    (src / "sub").mkdir()
    argv = {
        "folder": (str(src), "-o", str(src)),
        "folder-dot-dot": (str(src), "-o", str(src / "sub" / "..")),
        "file": (str(src / "a.txt"), "-o", str(src / "a.txt")),
    }[case]
    before = _snapshot(src)

    assert _run_cli(monkeypatch, *argv) == 2

    assert cli_harness.constructions == 0
    assert _snapshot(src) == before
    assert capsys.readouterr().err.startswith("Error: ")


def test_folder_input_with_existing_file_output_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a folder input writing every summary over one existing file."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md")
    existing = tmp_path / "existing.txt"
    _ = existing.write_bytes(SENTINEL)

    assert _run_cli(monkeypatch, str(src), "-o", str(existing)) == 2

    assert f"{existing} is a file, not a folder" in capsys.readouterr().err
    assert existing.read_bytes() == SENTINEL
    assert cli_harness.constructions == 0


def test_folder_run_without_documents_exits_2_before_the_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches an empty folder run that loads the model or creates its output folder."""
    src = _make_inputs(tmp_path / "in", "notes.bin")
    out = tmp_path / "out"

    code = _run_cli(monkeypatch, str(src), "-o", str(out))

    err = capsys.readouterr().err
    _LOG.info("exit %s, stderr %r", code, err)
    assert code == cli.EXIT_USAGE
    assert err.startswith(f"Error: No supported documents found in: {src}")
    assert cli_harness.constructions == 0
    assert not out.exists()


@pytest.mark.windows
def test_two_writers_appeared_during_run_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches a folder run publishing over a file that appeared after its check."""
    src = _make_inputs(tmp_path / "in", "a.txt", "b.md", "c.txt")
    out = tmp_path / "out"
    target = out / "b.md.detailed.txt"

    def other_writer(text: str) -> None:
        if text == "content of b.md":
            _ = target.write_bytes(SENTINEL)

    cli_harness.hook = other_writer

    assert _run_cli(monkeypatch, str(src), "-o", str(out)) == 0

    assert target.read_bytes() == SENTINEL
    assert "] b.md\n  skipped (appeared during run)\n" in capsys.readouterr().err
    assert _partials(out) == []


@pytest.mark.windows
def test_two_writers_concurrent_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_harness: _CliHarness,
) -> None:
    """Catches create-if-absent publishing done with a replacing rename under a real race."""
    names = ("a.txt", "b.md", "c.txt")
    rounds = 20
    violations = 0
    checked = 0
    for round_no in range(rounds):
        src = _make_inputs(tmp_path / f"in{round_no}", *names)
        out = tmp_path / f"out{round_no}"
        barrier = threading.Barrier(2, timeout=10)

        def contested(_text: str, barrier: threading.Barrier = barrier) -> str:
            # Both writers have checked their targets before reaching here.
            _ = barrier.wait()
            return f"rendered by {threading.current_thread().name}"

        cli_harness.hook = contested
        monkeypatch.setattr(sys, "argv", ["docsummarizer-cli", str(src), "-o", str(out)])
        threads = [threading.Thread(target=cli.main, name=f"w{i}") for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        printed = capsys.readouterr().err

        # Each input is planned by both writers: one saves it, so the other's
        # outcome must be the round's one "appeared" line for that input.
        appeared = printed.count("skipped (appeared during run)")
        for name in names:
            checked += 1
            target = out / f"{name}.detailed.txt"
            saved = printed.count(f"→ {target}")
            content = target.read_text(encoding="utf-8") if target.exists() else ""
            enders = sum(content.endswith(f"rendered by w{i}\n") for i in range(2))
            if (saved, appeared, enders) != (1, len(names), 1) or _partials(out):
                violations += 1

    _LOG.info("rounds x inputs = %s, violations = %s", checked, violations)
    assert checked > 0
    assert violations == 0
