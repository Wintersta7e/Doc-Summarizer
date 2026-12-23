# SPDX-License-Identifier: MIT
"""Document Parser Module.

Extracts text from various document formats: PDF, DOCX, TXT, RTF.

Legacy binary `.doc` (OLE compound) is intentionally not supported —
python-docx only reads the XML-based `.docx` format. The single
source-of-truth for "what we can parse" is `SUPPORTED_EXTENSION_SET`
below: the extractors' own keys, which `extract` dispatches on and
`find_documents` scans folders with.
"""

import codecs
import contextlib
import os
import re
import stat
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from zipfile import BadZipFile, ZipFile

import chardet

from docsummarizer.logger import get_logger

if TYPE_CHECKING:
    from docx.table import Table


class ExtractFailure(StrEnum):
    """Why a document gave no text; each value is its member's name."""

    not_found = "not_found"
    unsupported = "unsupported"
    unreadable = "unreadable"
    no_text = "no_text"


@dataclass(frozen=True)
class Extraction:
    """What reading one document gave: its text, or why there is none.

    ``message`` can quote the parsing library, and so the document: show it,
    never log it. ``error_class`` names the exception behind an ``unreadable``
    failure and is safe to log.
    """

    text: str
    failure: ExtractFailure | None
    message: str | None
    error_class: str = ""


# Kana, Han ideographs and Hangul syllables: written without spaces between
# words, or counted by the character by convention.
_CJK = (
    r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
    r"\U00020000-\U0002ffff"
)
# One CJK character, or a run without spaces from its first word character on,
# so punctuation standing alone is no word.
_WORD = re.compile(rf"[{_CJK}]|[^\W{_CJK}][^\s{_CJK}]*")


def count_words(text: str) -> int:
    """Count words, each Han ideograph, kana character and Hangul syllable as one."""
    return sum(1 for _ in _WORD.finditer(text))


class ProtectedPdfError(Exception):
    """A PDF that needs a password, or whose encryption the app cannot undo."""

    def __init__(self) -> None:
        """Say what is wrong and what helps, in words the user can be shown."""
        super().__init__(
            "The PDF is encrypted or needs a password. "
            "Save a copy without the protection in a PDF program, then use that copy."
        )


def extract_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file.

    Raises:
        ProtectedPdfError: The file needs a password, or the AES part of the
            PDF library, which the app does not carry.
    """
    from pypdf import PdfReader, errors

    text_parts: list[str] = []
    encrypted = True  # a file that does not even open for want of a part is encrypted
    try:
        reader = PdfReader(file_path)
        encrypted = reader.is_encrypted
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    except (errors.FileNotDecryptedError, errors.DependencyError) as e:
        if not encrypted:
            raise
        raise ProtectedPdfError from e

    return "\n\n".join(text_parts)


def _table_rows(table: "Table") -> Iterator[str]:
    """Each row with text, its cells joined; a merged cell's text once, where it starts."""
    written: set[object] = set()
    for row in table.rows:
        row_text: list[str] = []
        # python-docx gives a merged cell again for every column and row it spans.
        for cell in row.cells:
            text = cell.text.strip()
            if not text:
                continue
            first = cell.paragraphs[0].paragraph_format.element
            if first not in written:
                written.add(first)
                row_text.append(text)
        if row_text:
            yield " | ".join(row_text)


def extract_from_docx(file_path: str) -> str:
    """Extract text from a DOCX file, its paragraphs and tables in document order.

    Raises:
        BadZipFile: The file is empty, or no complete ``.docx`` package.
        ValueError: The package holds something else, such as a workbook, or
            lacks a part that the document names.
    """
    from docx import Document
    from docx.table import Table

    # Read here: given the path of a file it may not open, python-docx says there is none.
    data = Path(file_path).read_bytes()
    if not data:
        message = "the file is empty"
        raise BadZipFile(message)
    try:
        doc = Document(BytesIO(data))
    except BadZipFile as e:
        message = "the file is not a complete .docx document, or it needs a password"
        raise BadZipFile(message) from e
    except (KeyError, ValueError) as e:
        message = "the file is not a Word document (.docx)"
        # A missing part is a KeyError, be it the text itself or a picture nobody needs.
        if isinstance(e, KeyError) and "word/document.xml" in ZipFile(BytesIO(data)).namelist():
            message = (
                "a part of the document is missing; opening it in Word and saving it again may help"
            )
        raise ValueError(message) from e

    text_parts: list[str] = []
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            text_parts.extend(_table_rows(block))
        elif block.text.strip():
            text_parts.append(block.text)

    return "\n\n".join(text_parts)


def _rtf_encoding(raw: bytes) -> str:
    """The encoding an RTF file's unescaped characters are read with.

    UTF-8 when all of it is valid UTF-8, plain ASCII included; else the code
    page the file names, and Windows-1252 when it names none Python knows.
    """
    try:
        _ = raw.decode("utf-8")
    except UnicodeDecodeError:
        named = re.search(rb"\\ansicpg(\d+)", raw)
        encoding = f"cp{named[1].decode('ascii')}" if named else "cp1252"
        try:
            return codecs.lookup(encoding).name
        except LookupError:
            return "cp1252"
    return "utf-8"


def extract_from_rtf(file_path: str) -> str:
    """Extract text from an RTF file."""
    from striprtf.striprtf import rtf_to_text

    raw = Path(file_path).read_bytes()
    text = raw.decode(_rtf_encoding(raw), errors="replace")
    # An escaped line end is a paragraph break, and comes out as it stands in the file.
    return str(rtf_to_text(text.replace("\r\n", "\n").replace("\r", "\n")))


def _text_encoding(raw: bytes) -> str:
    """The encoding plain-text bytes are read with.

    Bytes that are valid UTF-8 are UTF-8 (``UTF-8-SIG`` when a BOM leads, the
    detector's own spelling), checked strictly before detection: the detector
    reads valid UTF-8 holding control characters or unassigned code points as
    UTF-16 or a CJK code page. Anything else gets the detector's guess.
    """
    try:
        _ = raw.decode("utf-8")
    except UnicodeDecodeError:
        return chardet.detect(raw).get("encoding") or "utf-8"
    return "UTF-8-SIG" if raw.startswith(codecs.BOM_UTF8) else "utf-8"


def extract_from_txt(file_path: str) -> str:
    """Extract text from a plain text file with encoding detection."""
    raw_data = Path(file_path).read_bytes()
    return raw_data.decode(_text_encoding(raw_data), errors="replace")


_EXTRACTORS: dict[str, Callable[[str], str]] = {
    ".pdf": extract_from_pdf,
    ".docx": extract_from_docx,
    ".rtf": extract_from_rtf,
    ".txt": extract_from_txt,
    ".md": extract_from_txt,
    ".text": extract_from_txt,
}

# Canonical set of supported extensions: the keys of the dispatch above, so
# what a folder scan finds is what `extract` can read.
SUPPORTED_EXTENSION_SET: frozenset[str] = frozenset(_EXTRACTORS.keys())


def extract(file_path: str) -> Extraction:
    """Read a document's text, or say which kind of failure left none.

    One `stat` decides absent against unreadable, so a file the user may not
    open is never reported as missing.
    """
    path = Path(file_path)
    try:
        mode = path.stat().st_mode
    except (FileNotFoundError, NotADirectoryError, ValueError):
        # ValueError: a name no file can have, such as one holding a NUL.
        return Extraction("", ExtractFailure.not_found, f"File not found: {file_path}")
    except OSError as e:
        return _unreadable(e)

    suffix = path.suffix.lower()
    extractor = _EXTRACTORS.get(suffix)
    is_folder = stat.S_ISDIR(mode)
    if is_folder or extractor is None:
        message = (
            f"Error extracting text: {file_path} is a folder"
            if is_folder
            else f"Unsupported file format: {suffix}"
        )
        return Extraction("", ExtractFailure.unsupported, message)

    try:
        text = extractor(file_path)
    except Exception as e:  # parser boundary: any library error becomes a failure
        get_logger().debug("Text extraction failed: %s", type(e).__name__)
        return _unreadable(e)

    if not text.strip():
        message = "No text could be extracted from the document"
        return Extraction("", ExtractFailure.no_text, message)
    return Extraction(text, None, None)


def _unreadable(error: Exception) -> Extraction:
    """The failure of a document that is there but cannot be read."""
    message = f"Error extracting text: {error!s}"
    return Extraction("", ExtractFailure.unreadable, message, type(error).__name__)


def extract_text(file_path: str) -> tuple[str, str | None]:
    """Extract text from a document file.

    Returns:
        Tuple of (extracted_text, error_message). error_message is None on
        success; extracted_text is empty on failure.
    """
    result = extract(file_path)
    return result.text, result.message


def _is_reparse_point(entry: os.DirEntry[str]) -> bool:
    """On Windows, a junction is a folder to `is_dir(follow_symlinks=False)`."""
    if sys.platform == "win32":
        attributes = entry.stat(follow_symlinks=False).st_file_attributes
        return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return False


class ScanCancelledError(Exception):
    """The caller asked to stop while a folder was read."""


def _stop_if(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise ScanCancelledError


def find_documents(
    path: Path,
    *,
    recursive: bool = False,
    exclude: Path | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Path]:
    """Find all supported documents at `path`.

    A file yields itself when its suffix is supported, even if it is a link.
    A folder yields its supported files, descending into subfolders only when
    `recursive`. No link or junction inside it is followed, names starting
    with `.` or `~$` are skipped (files and folders), and the folder `exclude`
    is skipped with its subtree, however it is spelled. The result is sorted
    by relative POSIX path, casefolded, ties broken by the exact string, so
    every filesystem gives one order.

    Raises:
        ScanCancelledError: `should_cancel`, asked at each folder and each
            entry of one, said so.
    """
    if not path.is_dir():
        supported = path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSION_SET
        return [path] if supported else []
    excluded: os.stat_result | None = None
    if exclude is not None:
        with contextlib.suppress(OSError):  # not there, or on a drive or share that went away
            excluded = exclude.stat()
    found: list[Path] = []
    pending = [path]
    while pending:
        _stop_if(should_cancel)
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                _stop_if(should_cancel)
                # follow_symlinks=False below drops every symlink as neither.
                if entry.name.startswith((".", "~$")) or _is_reparse_point(entry):
                    continue
                child = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    if (
                        recursive
                        and child != exclude
                        and not (excluded is not None and os.path.samestat(child.stat(), excluded))
                    ):
                        pending.append(child)
                elif (
                    entry.is_file(follow_symlinks=False)
                    and child.suffix.lower() in SUPPORTED_EXTENSION_SET
                ):
                    found.append(child)

    def order(document: Path) -> tuple[str, str]:
        relative = document.relative_to(path).as_posix()
        return relative.casefold(), relative

    return sorted(found, key=order)


class DocumentStats(TypedDict):
    """Rich metadata for the Summary/Extract header strip.

    ``pages`` is only meaningful for PDFs (``None`` otherwise); ``encoding`` is
    only detected for plain-text formats (``None`` otherwise). ``words``/``chars``
    are derived from the extracted text; ``parser`` names the engine used, and
    ``format`` is the extension in capitals without its dot.
    """

    name: str
    pages: int | None
    words: int
    chars: int
    encoding: str | None
    parser: str
    format: str


# Which extraction engine handles each extension — surfaced in the header strip.
_PARSER_LABELS: dict[str, str] = {
    ".pdf": "pypdf",
    ".docx": "python-docx",
    ".rtf": "striprtf",
    ".txt": "chardet",
    ".md": "chardet",
    ".text": "chardet",
}

# Extensions whose encoding we can meaningfully detect (chardet on raw bytes).
_TEXT_EXTENSIONS = frozenset({".txt", ".md", ".text"})


def _pdf_page_count(file_path: str) -> int | None:
    """Page count for a PDF, or ``None`` if it can't be read.

    A second, lightweight open (the extractor discards the page count); never
    raises, so a corrupt/missing PDF just yields ``None`` pages in the strip.
    """
    try:
        from pypdf import PdfReader

        return len(PdfReader(file_path).pages)
    except Exception as e:  # best-effort metadata; a bad PDF just yields None pages
        get_logger().debug("PDF page count failed: %s", type(e).__name__)
        return None


def _detect_encoding(file_path: str) -> str | None:
    """Detected text encoding for a plain-text file, or ``None`` on read error."""
    try:
        raw = Path(file_path).read_bytes()
    except OSError:
        return None
    return _text_encoding(raw)


def analyze_document(file_path: str, text: str | None = None) -> DocumentStats:
    """Gather header-strip metadata for a document.

    ``words``/``chars`` come from ``text`` when supplied (the caller usually
    already extracted it), otherwise the text is extracted here. ``pages`` is
    PDF-only and ``encoding`` is plain-text-only; both degrade to ``None``.
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    if text is None:
        text, _ = extract_text(file_path)
    return {
        "name": path.name,
        "pages": _pdf_page_count(file_path) if ext == ".pdf" else None,
        "words": count_words(text),
        "chars": len(text),
        "encoding": _detect_encoding(file_path) if ext in _TEXT_EXTENSIONS else None,
        "parser": _PARSER_LABELS.get(ext, "unknown"),
        "format": ext.removeprefix(".").upper(),
    }
