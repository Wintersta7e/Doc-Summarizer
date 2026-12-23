# SPDX-License-Identifier: MIT
"""Tests for `docsummarizer.document_parser`."""

from __future__ import annotations

import errno
import importlib.util
import io
import logging
import sys
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast
from unittest import mock

import chardet
import pytest

from docsummarizer.document_parser import (
    SUPPORTED_EXTENSION_SET,
    ExtractFailure,
    ScanCancelledError,
    analyze_document,
    count_words,
    extract,
    extract_text,
    find_documents,
)

if TYPE_CHECKING:
    import os
    from collections.abc import Callable

_LOG = logging.getLogger(__name__)


@pytest.mark.parametrize("detected", [None, "ascii"], ids=["no-guess", "too-narrow"])
def test_extract_txt_replaces_bytes_the_detected_encoding_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, detected: str | None
) -> None:
    """Not UTF-8, and the detector's guess (none means UTF-8) cannot read every byte."""

    def detect(_raw: bytes) -> dict[str, str | None]:
        return {"encoding": detected}

    monkeypatch.setattr(chardet, "detect", detect)
    target = tmp_path / "latin.txt"
    _ = target.write_bytes(b"caf\xe9")

    assert extract_text(str(target)) == ("caf�", None)
    assert analyze_document(str(target))["encoding"] == (detected or "utf-8")


def test_extract_unsupported_extension(tmp_path: Path) -> None:
    target = tmp_path / "thing.xyz"
    _ = target.write_text("doesn't matter")
    text, error = extract_text(str(target))
    assert text == ""
    assert error is not None
    assert "Unsupported" in error


def test_extract_missing_file(tmp_path: Path) -> None:
    text, error = extract_text(str(tmp_path / "nope.txt"))
    assert text == ""
    assert error is not None
    assert "not found" in error.lower()


def test_extract_txt_utf8(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    _ = target.write_text("hello world\n", encoding="utf-8")
    text, error = extract_text(str(target))
    assert error is None
    assert "hello world" in text


def test_extract_txt_latin1_encoding_detection(tmp_path: Path) -> None:
    target = tmp_path / "latin.txt"
    _ = target.write_bytes("caf\xe9 m\xfcnchen\n".encode("latin-1"))
    text, error = extract_text(str(target))
    assert error is None
    # We don't promise exact decoding — only that we got *something*
    # printable and didn't choke on the encoding mismatch.
    assert "caf" in text.lower()


# Valid UTF-8 holding a NUL, C1 controls and unassigned astral code points: the
# encoding detector reads these bytes as UTF-16-BE.
_UTF8_WITH_CONTROLS = "\xe4\x00\U00091647q\xb4\x93u\xd6\xf8\U000cef81\xa8\x9435Z\x7f"


@pytest.mark.parametrize(("encoding", "label"), [("utf-8", "utf-8"), ("utf-8-sig", "UTF-8-SIG")])
def test_extract_txt_reads_valid_utf8_with_control_characters_as_utf8(
    tmp_path: Path, encoding: str, label: str
) -> None:
    target = tmp_path / "controls.txt"
    _ = target.write_bytes(_UTF8_WITH_CONTROLS.encode(encoding))

    assert extract_text(str(target)) == (_UTF8_WITH_CONTROLS, None)
    assert analyze_document(str(target))["encoding"] == label


def test_extract_md_routes_to_txt(tmp_path: Path) -> None:
    target = tmp_path / "notes.md"
    _ = target.write_text("# heading\n\nbody\n", encoding="utf-8")
    text, error = extract_text(str(target))
    assert error is None
    assert "heading" in text


def test_extract_docx_basic(tmp_path: Path) -> None:
    if importlib.util.find_spec("docx") is None:
        pytest.skip("python-docx is not installed")
    from docx import Document

    target = tmp_path / "doc.docx"
    document = Document()
    _ = document.add_paragraph("first paragraph")
    _ = document.add_paragraph("second paragraph")
    document.save(str(target))

    text, error = extract_text(str(target))
    assert error is None
    assert "first paragraph" in text
    assert "second paragraph" in text


def test_extract_rtf_basic(tmp_path: Path) -> None:
    pytest.importorskip("striprtf")
    target = tmp_path / "doc.rtf"
    _ = target.write_text(r"{\rtf1\ansi hello rtf body}", encoding="utf-8")
    text, error = extract_text(str(target))
    assert error is None
    assert "hello rtf body" in text


def test_legacy_doc_not_supported(tmp_path: Path) -> None:
    """`.doc` (binary OLE) was dropped: python-docx can't read it."""
    target = tmp_path / "old.doc"
    _ = target.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")  # OLE magic
    text, error = extract_text(str(target))
    assert text == ""
    assert error is not None
    assert "Unsupported" in error


def test_supported_extension_set_canonical() -> None:
    """The canonical set is the single source of truth.

    Assert against it directly rather than parsing the dialog-filter strings.
    """
    assert ".doc" not in SUPPORTED_EXTENSION_SET
    assert ".docx" in SUPPORTED_EXTENSION_SET
    assert {".pdf", ".docx", ".rtf", ".txt", ".md", ".text"} == SUPPORTED_EXTENSION_SET


def test_find_documents_on_single_supported_file(tmp_path: Path) -> None:
    target = tmp_path / "report.pdf"
    _ = target.write_bytes(b"%PDF-")
    assert find_documents(target) == [target]


def test_find_documents_on_single_unsupported_file(tmp_path: Path) -> None:
    target = tmp_path / "thing.xyz"
    _ = target.write_text("nope")
    assert find_documents(target) == []


def test_find_documents_in_directory_filters_to_supported(tmp_path: Path) -> None:
    _ = (tmp_path / "a.pdf").write_bytes(b"")
    _ = (tmp_path / "b.docx").write_bytes(b"")
    _ = (tmp_path / "c.exe").write_bytes(b"")
    (tmp_path / "subdir").mkdir()
    _ = (tmp_path / "subdir" / "ignored.pdf").write_bytes(b"")  # non-recursive

    found = {p.name for p in find_documents(tmp_path)}
    assert found == {"a.pdf", "b.docx"}


def test_find_documents_stops_when_told(tmp_path: Path) -> None:
    """Catches a walk that goes on through a slow folder's tree after a Stop."""
    for name in ("one", "two", "three"):
        (tmp_path / name).mkdir()
        _ = (tmp_path / name / "a.txt").write_text("x", encoding="utf-8")
    answers = iter([False, False, True])  # the folder, its first entry, its second
    with pytest.raises(ScanCancelledError):
        _ = find_documents(tmp_path, recursive=True, should_cancel=lambda: next(answers))
    assert next(answers, None) is None


def test_find_documents_recursive_and_exclude(tmp_path: Path) -> None:
    """Catches a scan that ignores `recursive`, or enters the excluded subtree by another name."""
    for name in ("a.txt", "sub/b.md", "out/c.txt", "out/deeper/d.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        _ = (tmp_path / name).write_text(name, encoding="utf-8")

    def rel(found: list[Path]) -> list[str]:
        return [p.relative_to(tmp_path).as_posix() for p in found]

    flat = rel(find_documents(tmp_path))
    deep = rel(find_documents(tmp_path, recursive=True))
    excluded = rel(
        find_documents(tmp_path, recursive=True, exclude=tmp_path / "sub" / ".." / "out")
    )
    absent = rel(find_documents(tmp_path, recursive=True, exclude=tmp_path / "never"))

    assert flat == ["a.txt"]
    assert deep == ["a.txt", "out/c.txt", "out/deeper/d.txt", "sub/b.md"]
    assert excluded == ["a.txt", "sub/b.md"]
    assert absent == deep


if sys.platform == "win32":  # junctions are a Windows reparse point
    import _winapi

    @pytest.mark.windows
    def test_find_documents_skips_junctions(tmp_path: Path) -> None:
        """Catches a scan that descends into a junction, which is not a symlink to Python."""
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        _ = (elsewhere / "x.txt").write_text("outside", encoding="utf-8")
        root = tmp_path / "in"
        root.mkdir()
        _ = (root / "a.txt").write_text("inside", encoding="utf-8")
        _winapi.CreateJunction(str(elsewhere), str(root / "junction"))

        found = find_documents(root, recursive=True)

        assert found == [root / "a.txt"]


def _write_pdf(target: Path, *pages: str) -> None:
    """Write a minimal PDF whose pages each draw one line of text."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font = 3 + 2 * len(pages)
    for i, line in enumerate(pages):
        stream = f"BT /F1 12 Tf 72 720 Td ({line}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {4 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    _ = target.write_bytes(bytes(out))


def test_extract_pdf_joins_the_text_of_every_page(tmp_path: Path) -> None:
    target = tmp_path / "doc.pdf"
    _write_pdf(target, "first page", "second page")

    text, error = extract_text(str(target))

    assert error is None
    assert text == "first page\n\nsecond page"
    assert analyze_document(str(target), text)["pages"] == 2


def test_a_corrupt_pdf_is_an_error_message_not_a_crash(tmp_path: Path) -> None:
    target = tmp_path / "broken.pdf"
    _ = target.write_bytes(b"not a pdf at all")

    text, error = extract_text(str(target))

    assert text == ""
    assert error is not None
    assert error.startswith("Error extracting text: ")
    assert analyze_document(str(target), "")["pages"] is None


def test_extract_docx_reads_table_rows(tmp_path: Path) -> None:
    from docx import Document

    target = tmp_path / "table.docx"
    document = Document()
    table = document.add_table(rows=2, cols=2)
    for row, cells in zip(table.rows, (("name", "size"), ("report", "")), strict=True):
        for cell, value in zip(row.cells, cells, strict=True):
            cell.text = value
    _ = document.add_table(rows=1, cols=1)  # an empty row adds no line
    document.save(str(target))

    text, error = extract_text(str(target))

    assert error is None
    assert text == "name | size\n\nreport"


def test_extract_docx_keeps_document_order_and_writes_a_merged_cell_once(tmp_path: Path) -> None:
    """Catches tables moved behind the text, and a merged cell repeated per column or row."""
    from docx import Document

    target = tmp_path / "order.docx"
    document = Document()
    _ = document.add_paragraph("before")
    table = document.add_table(rows=3, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2)).text = "wide"
    table.cell(1, 0).merge(table.cell(2, 0)).text = "tall"
    for row, column, value in ((1, 1, "same"), (1, 2, "same"), (2, 1, "same"), (2, 2, "last")):
        table.cell(row, column).text = value
    _ = document.add_paragraph("after")
    document.save(str(target))

    text, error = extract_text(str(target))

    assert error is None
    # The same word in cells that are not merged stands in each.
    rows = ["wide", "tall | same | same", "same | last"]
    assert text.split("\n\n") == ["before", *rows, "after"]


@pytest.mark.parametrize("suffix", [".docx", ".rtf", ".txt"])
def test_a_refused_open_is_named_as_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    """The system's own refusal comes out, whichever library would have read the file.

    Catches a locked or forbidden document called damaged or not found: its
    `stat` succeeds, only opening it fails.
    """
    target = tmp_path / f"held{suffix}"
    _ = target.write_bytes(b"held by another program")
    denied = PermissionError(errno.EACCES, "denied")
    real_open = io.open

    def guarded(file: object, *args: object, **kwargs: object) -> object:
        if str(file) == str(target):
            raise denied
        return cast("Callable[..., object]", real_open)(file, *args, **kwargs)

    monkeypatch.setattr("io.open", guarded)
    monkeypatch.setattr("builtins.open", guarded)

    result = extract(str(target))

    assert (result.failure, result.error_class) == (ExtractFailure.unreadable, "PermissionError")
    assert result.message == f"Error extracting text: {denied}"


@pytest.mark.parametrize(
    ("content", "words"),
    [
        (b"", "the file is empty"),
        (b"no zip", "the file is not a complete .docx document, or it needs a password"),
    ],
)
def test_a_docx_that_is_no_document_is_not_called_missing(
    tmp_path: Path, content: bytes, words: str
) -> None:
    """Catches the library's "Package not found" about a file that is there, and a leaked handle."""
    target = tmp_path / "odd.docx"
    _ = target.write_bytes(content)

    result = extract(str(target))

    assert (result.failure, result.error_class) == (ExtractFailure.unreadable, "BadZipFile")
    assert result.message == f"Error extracting text: {words}"
    target.unlink()  # Windows refuses this while the file is still open


_WORD_MAIN = "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"


@pytest.mark.parametrize(
    "content_type",
    [
        "application/vnd.ms-word.document.macroEnabled.main+xml",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
        None,
    ],
    ids=["docm", "xlsx", "plain-zip"],
)
def test_another_file_renamed_to_docx_is_called_one(
    tmp_path: Path, content_type: str | None
) -> None:
    """Catches the library's own words, with a memory object's name where the file's belongs."""
    from docx import Document

    whole = tmp_path / "whole.docx"
    Document().save(str(whole))
    target = tmp_path / "renamed.docx"
    with zipfile.ZipFile(whole) as source, zipfile.ZipFile(target, "w") as renamed:
        for name in source.namelist():
            data = source.read(name)
            if name == "[Content_Types].xml":
                if content_type is None:
                    continue
                data = data.replace(_WORD_MAIN.encode(), content_type.encode())
            is_text = name == "word/document.xml"
            renamed.writestr("notes.xml" if is_text and content_type is None else name, data)

    result = extract(str(target))

    assert (result.failure, result.error_class) == (ExtractFailure.unreadable, "ValueError")
    assert result.message == "Error extracting text: the file is not a Word document (.docx)"


@pytest.mark.parametrize("missing", ["a linked picture", "[Content_Types].xml"])
def test_a_word_document_that_lost_a_part_is_still_called_one(tmp_path: Path, missing: str) -> None:
    """Catches a real document disowned for one link inside it that leads nowhere."""
    from docx import Document

    whole = tmp_path / "whole.docx"
    Document().save(str(whole))
    target = tmp_path / "holed.docx"
    link = (
        '<Relationship Id="rId99" Target="NULL" Type="http://schemas.openxmlformats.org/'
        'officeDocument/2006/relationships/image"/></Relationships>'
    )
    with zipfile.ZipFile(whole) as source, zipfile.ZipFile(target, "w") as holed:
        for name in source.namelist():
            data = source.read(name)
            if name == missing:
                continue
            if name == "word/_rels/document.xml.rels" and missing == "a linked picture":
                data = data.replace(b"</Relationships>", link.encode())
            holed.writestr(name, data)

    result = extract(str(target))

    assert (result.failure, result.error_class) == (ExtractFailure.unreadable, "ValueError")
    assert result.message == (
        "Error extracting text: a part of the document is missing; "
        "opening it in Word and saving it again may help"
    )


@pytest.mark.parametrize(
    ("head", "encoding"),
    [
        (r"{\rtf1\ansi ", "cp1252"),
        (r"{\rtf1\ansi\ansicpg1251 ", "cp1251"),
        (r"{\rtf1\ansi\ansicpg932 ", "cp932"),
        (r"{\rtf1\ansi\ansicpg99999 ", "cp1252"),
        (r"{\rtf1\ansi\ansicpg1252 ", "utf-8"),
    ],
)
def test_extract_rtf_keeps_unescaped_characters(tmp_path: Path, head: str, encoding: str) -> None:
    """Catches accents, or a whole script, dropped from an RTF written without escapes."""
    said = {"cp1251": "мельница", "cp932": "製粉所の表"}.get(encoding, "café naïve résumé")
    target = tmp_path / "raw.rtf"
    _ = target.write_bytes(f"{head}{said}}}".encode(encoding))

    assert extract_text(str(target)) == (said, None)


@pytest.mark.parametrize("end", ["\r\n", "\r", "\n"], ids=["crlf", "cr", "lf"])
def test_extract_rtf_reads_every_line_end_alike(tmp_path: Path, end: str) -> None:
    """Catches a carriage return left in the text by a paragraph break written as a line end."""
    target = tmp_path / "ends.rtf"
    _ = target.write_bytes(f"{{\\rtf1\\ansi one\\{end}two\\par{end}three}}".encode())

    assert extract_text(str(target)) == ("one\ntwo\nthree", None)


def test_analyze_document_without_a_readable_file_has_no_encoding(tmp_path: Path) -> None:
    stats = analyze_document(str(tmp_path / "gone.txt"), "")

    assert stats["encoding"] is None


def test_count_words_cjk_and_latin() -> None:
    """Catches a whitespace `split`, which reads an unspaced CJK sentence as one word."""
    japanese = "\u4eca\u65e5\u306f\u6674\u308c\u3067\u3059"
    korean = "\ud55c\uad6d\uc5b4"
    text = f"{japanese}\u3002{korean} three latin words"
    expected = len(japanese) + len(korean) + len(["three", "latin", "words"])

    _LOG.info("counted=%d, split=%d", count_words(text), len(text.split()))

    assert count_words(text) == expected


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("", []),
        ("# Title \u2014 (part) \u2026", ["Title", "part"]),
        ("don't re-count 3.14", ["don't", "re-count", "3.14"]),
        ("abc\u4e2ddef", ["abc", "\u4e2d", "def"]),
        ("\U00020000\u3400\uf900", ["\U00020000", "\u3400", "\uf900"]),
    ],
    ids=["empty", "lone-punctuation", "inner-punctuation", "mixed-run", "rare-ideographs"],
)
def test_count_words_starts_a_word_at_a_word_character(text: str, words: list[str]) -> None:
    """Catches a lone dash or heading mark counted as a word, and a dropped ideograph range."""
    assert count_words(text) == len(words)


def test_extract_classifies_every_failure(tmp_path: Path) -> None:
    """Catches a failure reported as another kind, or one that escapes as an exception."""
    folder = tmp_path / "folder.pdf"
    folder.mkdir()
    odd = tmp_path / "thing.xyz"
    _ = odd.write_text("text", encoding="utf-8")
    corrupt = tmp_path / "corrupt.pdf"
    _ = corrupt.write_bytes(b"%PDF-1.4 not a pdf")
    blank = tmp_path / "blank.txt"
    _ = blank.write_text(" \n\t\n", encoding="utf-8")
    cases = {
        str(tmp_path / "gone.txt"): ExtractFailure.not_found,
        str(blank / "below-a-file.txt"): ExtractFailure.not_found,
        str(tmp_path / "nul\0.txt"): ExtractFailure.not_found,
        str(folder): ExtractFailure.unsupported,
        str(odd): ExtractFailure.unsupported,
        str(corrupt): ExtractFailure.unreadable,
        str(blank): ExtractFailure.no_text,
    }

    results = {path: extract(path) for path in cases}

    classified = {result.failure for result in results.values()} - {None}
    _LOG.info("classified=%d", len(classified))
    assert classified == set(ExtractFailure)
    assert {path: result.failure for path, result in results.items()} == cases
    for result in results.values():
        assert result.text == ""
        assert result.message
        assert bool(result.error_class) == (result.failure is ExtractFailure.unreadable)


def test_extract_returns_the_text_without_a_failure(tmp_path: Path) -> None:
    """Catches a readable document that carries a failure, a message or an error class."""
    target = tmp_path / "ok.txt"
    _ = target.write_text("readable", encoding="utf-8")

    result = extract(str(target))

    assert (result.text, result.failure, result.message) == ("readable", None, None)
    assert result.error_class == ""


def test_extract_unreadable_is_not_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a file the user may not read being reported as missing."""
    target = tmp_path / "locked.txt"
    _ = target.write_text("secret", encoding="utf-8")
    denied = PermissionError(errno.EACCES, "denied")
    real_stat = Path.stat

    def guarded(self: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if self == target:
            raise denied
        return real_stat(self, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", guarded)

    result = extract(str(target))

    assert result.failure is ExtractFailure.unreadable
    assert result.error_class == "PermissionError"
    assert result.message == f"Error extracting text: {denied}"


@pytest.mark.parametrize("installed", [True, False], ids=["with AES", "without AES"])
@pytest.mark.parametrize(
    ("algorithm", "password"),
    [("RC4-128", "secret"), ("AES-128", ""), ("AES-256", "secret"), ("AES-256", "")],
)
def test_a_protected_pdf_is_told_from_a_broken_one(
    tmp_path: Path, algorithm: str, password: str, *, installed: bool
) -> None:
    """Without the AES library, which the app does not carry, a PDF fails while opened or read.

    One without a password to open still reads where the library is there.

    Mutation caught: only the missing password recognised; the library's own
    message, which tells the user to install a package.
    """
    from pypdf import PdfWriter

    plain, locked = tmp_path / "plain.pdf", tmp_path / "locked.pdf"
    _write_pdf(plain, "first page")
    writer = PdfWriter(clone_from=str(plain))
    writer.encrypt(password, "owner", algorithm=algorithm)
    _ = writer.write(str(locked))

    with mock.patch.dict(sys.modules), pytest.MonkeyPatch.context() as blocked:
        if not installed:
            for name in [*sys.modules]:
                if name.partition(".")[0] in {"pypdf", "cryptography"}:
                    del sys.modules[name]
            for name in ("cryptography", "Crypto"):
                blocked.setitem(sys.modules, name, None)
        result = extract(str(locked))

    if installed and not password:
        assert (result.text, result.failure) == ("first page", None)
        return
    assert (result.failure, result.error_class) == (ExtractFailure.unreadable, "ProtectedPdfError")
    assert result.message is not None
    assert "password" in result.message
    assert "cryptography" not in result.message


def test_a_missing_part_of_the_pdf_library_is_no_password(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches every missing decoder taken for encryption: a plain PDF can need one too."""
    from pypdf.errors import DependencyError

    target = tmp_path / "plain.pdf"
    _write_pdf(target, "first page")

    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        msg = "no decoder"
        raise DependencyError(msg)

    monkeypatch.setattr("pypdf.PageObject.extract_text", refuse)
    result = extract(str(target))
    assert (result.error_class, result.message) == (
        "DependencyError",
        "Error extracting text: no decoder",
    )


def _pdf_reader_raising(message: str) -> Callable[[str], NoReturn]:
    """A stand-in for the PDF library whose error message is `message`."""

    def refuse(_file_path: str) -> NoReturn:
        raise ValueError(message)

    return refuse


def test_extract_text_messages_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a reworded message: the CLI and Batch print these texts as they are."""
    monkeypatch.setattr("pypdf.PdfReader", _pdf_reader_raising("bad xref"))
    gone = tmp_path / "gone.txt"
    odd = tmp_path / "thing.XYZ"
    _ = odd.write_text("text", encoding="utf-8")
    broken = tmp_path / "broken.pdf"
    _ = broken.write_bytes(b"%PDF-1.4")
    blank = tmp_path / "blank.txt"
    _ = blank.write_text(" \n", encoding="utf-8")
    folder = tmp_path / "folder.pdf"
    folder.mkdir()

    assert extract_text(str(gone)) == ("", f"File not found: {gone}")
    assert extract_text(str(odd)) == ("", "Unsupported file format: .xyz")
    assert extract_text(str(broken)) == ("", "Error extracting text: bad xref")
    assert extract_text(str(blank)) == ("", "No text could be extracted from the document")
    assert extract_text(str(folder)) == ("", f"Error extracting text: {folder} is a folder")


def test_a_parser_error_is_logged_by_class_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Catches a log line, traceback included, that repeats what the library said."""
    caplog.set_level(logging.DEBUG, logger="DocSummarizer")
    sentinel = "sentinel-from-the-document"
    monkeypatch.setattr("pypdf.PdfReader", _pdf_reader_raising(sentinel))
    target = tmp_path / "quoted.pdf"
    _ = target.write_bytes(b"%PDF-1.4")

    _, message = extract_text(str(target))
    stats = analyze_document(str(target), "")

    assert message is not None
    assert sentinel in message
    assert stats["pages"] is None
    lines = [logging.Formatter().format(record) for record in caplog.records]
    assert lines == ["Text extraction failed: ValueError", "PDF page count failed: ValueError"]


def test_parser_labels_cover_registry() -> None:
    """Catches a format that can be read but whose parser the header strip cannot name."""
    unnamed = {
        extension
        for extension in SUPPORTED_EXTENSION_SET
        if analyze_document(f"absent{extension}", "")["parser"] == "unknown"
    }

    assert unnamed == set()


def test_extract_failure_members_are_their_names() -> None:
    """Catches a member QML would receive as anything but its own name."""
    assert [str(member) for member in ExtractFailure] == [
        "not_found",
        "unsupported",
        "unreadable",
        "no_text",
    ]
    assert all(isinstance(member, str) for member in ExtractFailure)
