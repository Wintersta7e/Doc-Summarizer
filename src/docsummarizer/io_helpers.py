# SPDX-License-Identifier: MIT
"""I/O helpers shared between the GUI and CLI.

One item step, one renderer and one writer serve every surface: Batch, the
CLI and Save summarize through the same entry point and write the same
bytes for the same result. Every write renders into a temp file beside its
target and goes through `publish`, so no file is ever half-written or
replaced unless the caller asked for that.
"""

import codecs
import contextlib
import errno
import html
import io
import os
import re
import secrets
import stat
import string
import sys
import tempfile
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from docsummarizer.document_parser import (
    SUPPORTED_EXTENSION_SET,
    ExtractFailure,
    ScanCancelledError,
    extract,
    find_documents,
)
from docsummarizer.logger import get_logger
from docsummarizer.model_manager import (
    SUMMARY_TYPES,
    StructuredSummary,
    SummarizationCancelledError,
    SummaryPoint,
    SummaryProgress,
)

# Why a folder run left an input's output alone (shared by the CLI and GUI).
SKIPPED_EXISTS = "summary exists"
SKIPPED_APPEARED = "appeared during run"


def publish(tmp: Path, target: Path, *, replace: bool) -> bool:
    """Move the finished temp file `tmp` to `target`; `tmp` never survives.

    `replace=True` swaps it in atomically, replacing any existing target.
    `replace=False` creates `target` only if it is absent and returns
    False, leaving the existing file untouched, when it already exists.
    Any other OSError (e.g. a filesystem without hard links) propagates:
    there is deliberately no fallback that writes the target directly.
    """
    try:
        if replace:
            _ = tmp.replace(target)
            return True
        try:
            if sys.platform == "win32":
                # Windows rename refuses an existing destination.
                _ = tmp.rename(target)
            else:
                # POSIX rename replaces silently; a hard link refuses.
                os.link(tmp, target)
        except FileExistsError:
            return False
        return True
    finally:
        _remove_temp(tmp)


def _remove_temp(tmp: Path) -> None:
    """Remove `tmp` if it can go: a refusal never replaces the error or stop in flight."""
    with contextlib.suppress(OSError):
        tmp.unlink(missing_ok=True)


def _write_and_publish(target: Path, data: bytes, *, replace: bool) -> bool:
    """Write `data` to a fresh temp beside `target`, then publish it."""
    # A short name of its own: the target's may already be as long as a folder takes.
    tmp = target.with_name(f".{secrets.token_hex(8)}.partial")
    # Exclusive create with 0o666 so the umask decides the mode, as a plain
    # open() would (mkstemp would make every summary owner-only).
    os.close(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666))
    try:
        _ = tmp.write_bytes(data)
        return publish(tmp, target, replace=replace)
    finally:
        _remove_temp(tmp)


def _finds(look: Callable[[], bool]) -> bool:
    """What `look` answers; False where the look itself fails, as on a lost drive or share."""
    try:
        return look()
    except OSError:
        return False


def _mode(look: Callable[[], os.stat_result]) -> int:
    """The file mode `look` gives; 0 where nothing is there or the look itself fails."""
    try:
        return look().st_mode
    except OSError:
        return 0


def _real_paths(*paths: str | os.PathLike[str]) -> list[Path]:
    """`paths` without their links; as they are spelled when Windows cannot follow one of them.

    It cannot on a lost drive or share. Other systems take such a path as spelled by themselves.
    """
    try:
        real = [os.path.realpath(path) for path in paths]
    except OSError:
        real = [os.path.normpath(Path(path).absolute()) for path in paths]
    return [Path(os.path.normcase(path)) for path in real]


def same_file(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    """True when `a` and `b` name the same file, however each is spelled."""
    real_a, real_b = _real_paths(a, b)
    return real_a == real_b or _finds(lambda: Path(a).samefile(b))


def summary_filename(source: Path, summary_type: str, fmt: str) -> str:
    """The output name for `source`: `<source name>.<type>.<fmt>`."""
    return f"{source.name}.{summary_type}.{fmt}"


@dataclass(frozen=True)
class PlannedOutput:
    """One input of a folder run and the output it writes.

    `name` is the input's path relative to the input folder, as rows and
    progress lines show it. `exists` means the target is already there
    (a dangling link or a folder of that name counts); whether that skips
    the input or replaces the target is the caller's overwrite choice.
    `folder` is the run's output folder; `target` lies in it or in a
    subfolder that may not exist yet. `refusal` says why no summary can be
    written to `target`, for the user; the input is left out of the run.
    """

    source: Path
    name: str
    target: Path
    exists: bool
    folder: Path
    refusal: str = ""


FolderRunRefusal = Literal[
    "no_documents", "same_folder", "output_is_file", "output_inside_recursive"
]


class FolderRunRefusedError(Exception):
    """A folder run that must not start; `reason` is the message for the user."""

    def __init__(self, reason: str, *, kind: FolderRunRefusal) -> None:
        """Refuse with `reason`; `kind` lets a caller pick its exit or surface."""
        super().__init__(reason)
        self.kind: FolderRunRefusal = kind
        self.reason: str = reason


def _within(path: Path, folder: Path) -> bool:
    """`path` is `folder` or lies under it, however either is spelled."""
    resolved, container = _real_paths(path, folder)
    return resolved == container or container in resolved.parents


# Enough of a Word file's XML for its namespaces and a summary's title and type.
_WORD_HEADER_BYTES = 16 * 1024


def _has_word_header(path: Path, source_name: str, summary_type: str) -> bool:
    """Whether a Word file starts as a summary does; no more of its text is unpacked."""
    try:
        with zipfile.ZipFile(path) as archive, archive.open("word/document.xml") as body:
            start = body.read(_WORD_HEADER_BYTES).decode("utf-8", "ignore")
    except (OSError, KeyError, RuntimeError, zipfile.BadZipFile, zlib.error):
        return False  # damaged, locked with a password, or no Word file at all
    said = html.unescape("".join(re.findall(r"<w:t(?: [^>]*)?>([^<]*)</w:t>", start)))
    return said.startswith(_xml_safe(f"Summary: {source_name}Type: {summary_type}"))


def _is_summary(path: Path) -> bool:
    """Whether this app wrote `path`: it has a summary's name, and starts as that summary does."""
    source_name, _, summary_type = path.stem.rpartition(".")
    fmt = path.suffix.removeprefix(".")
    if (
        summary_type not in SUMMARY_TYPES
        or fmt not in EXPORT_FORMATS
        or Path(source_name).suffix.lower() not in SUPPORTED_EXTENSION_SET
    ):
        return False
    if fmt == "docx":
        return _has_word_header(path, source_name, summary_type)
    if fmt == "md":
        header = _md_header(source_name, summary_type)
    else:
        header = summary_txt(source_name, "", summary_type)
    start = header.encode("utf-8", errors="replace")
    # An editor may have added a byte order mark, and a byte to each line end.
    longest = len(codecs.BOM_UTF8) + len(start) + start.count(b"\n")
    try:
        with path.open("rb") as file:
            found = file.read(longest).removeprefix(codecs.BOM_UTF8)
        return found.replace(b"\r\n", b"\n").startswith(start)
    except OSError:
        return False  # the run says what is wrong with it


def _is_link(path: Path) -> bool:
    """Whether `path` stands for another place: a link, a junction or a link made by WSL."""
    try:
        found = path.lstat()
    except OSError:
        return False
    # Windows sets this bit in the tag of each of them, and not in a cloud folder's.
    tag: int = getattr(found, "st_reparse_tag", 0)
    return stat.S_ISLNK(found.st_mode) or bool(tag & 0x2000_0000)


def _place_refusal(place: Path, folder: Path) -> str:
    """Why no summary can go into `place`, in the output folder `folder` as it is, or `""`."""
    if not _within(place, folder):
        return "a link in the output folder leads outside it"
    for part in (place, *place.parents):
        if part == folder:
            break
        try:
            is_folder, opens = stat.S_ISDIR(part.stat().st_mode), os.access(part, os.X_OK)
        except OSError as error:
            if not _is_link(part):
                continue  # not there, or on a lost drive: the start of the run finds out
            if not isinstance(error, (FileNotFoundError, NotADirectoryError, PermissionError)):
                # In a circle, made by WSL, or not to be looked at just now.
                return (
                    f"{part.name} in the output folder is a link that cannot be opened; "
                    "rename or move it"
                )
            is_folder, opens = isinstance(error, PermissionError), False
        if not is_folder:
            return f"{part.name} in the output folder is not a folder; rename or move it"
        if opens:
            break
        return (
            f"{part.name} in the output folder cannot be opened; "
            "change its permissions or choose another output folder"
        )
    return ""


def _case_key(name: str) -> tuple[str, str]:
    """The same for names that differ only in capital letters.

    Not `casefold`, which also takes a sharp s for "ss": no file system does.
    A dotless i has the capital of "i", yet is another letter, so both ways count.
    """

    def capital(char: str) -> str:
        # An iota written below its letter becomes a second capital; the title form keeps one.
        upper = char.upper()
        return upper if len(upper) == 1 else char.title()

    # The two small forms of the Greek sigma are one letter to a file system.
    letters = name.replace("\N{GREEK SMALL LETTER FINAL SIGMA}", "\N{GREEK SMALL LETTER SIGMA}")

    def each(change: Callable[[str], str]) -> str:
        return "".join(new if len(new := change(char)) == 1 else char for char in letters)

    return each(capital), each(str.lower)


def folder_inputs(
    input_dir: Path,
    *,
    recursive: bool,
    exclude: Path | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Path]:
    """The documents a folder gives, without this app's own summaries of them.

    Raises `FolderRunRefusedError` when there is none, and `ScanCancelledError`
    once `should_cancel` says so.
    """
    found = find_documents(
        input_dir, recursive=recursive, exclude=exclude, should_cancel=should_cancel
    )
    sources: list[Path] = []
    for path in found:
        if should_cancel is not None and should_cancel():
            raise ScanCancelledError
        if not _is_summary(path):
            sources.append(path)
    if sources:
        return sources
    if found:
        reason = f"Every document in {input_dir} is a summary this app wrote; choose another folder"
    else:
        supported = ", ".join(sorted(SUPPORTED_EXTENSION_SET))
        reason = f"No supported documents found in: {input_dir} ({supported})"
    raise FolderRunRefusedError(reason, kind="no_documents")


def plan_folder_run(
    input_dir: Path,
    output_dir: Path,
    *,
    summary_type: str,
    fmt: str,
    recursive: bool,
    should_cancel: Callable[[], bool] | None = None,
) -> list[PlannedOutput]:
    """Scan `input_dir` and name every output, before any model step.

    Raises `FolderRunRefusedError` when the output is a file or the input folder
    itself, when the folder holds no supported document, or when an output
    would land among the inputs and be read by the next run (reachable only
    with `recursive` and `output_dir` an ancestor of `input_dir`). An output
    folder inside the input folder is left out of the scan, and so is each
    summary that an earlier run wrote elsewhere among the inputs.

    An input whose own output cannot be written is planned with a `refusal`. So
    is one whose name differs from an earlier one's only in capital letters:
    where the output's file system takes both for one name, the second summary
    would replace the first.

    Raises `ScanCancelledError` once `should_cancel` says so: a slow folder can
    take minutes.
    """
    # One look for both questions: a drive may go away between two.
    there = _mode(output_dir.stat)
    if there and not stat.S_ISDIR(there):
        reason = (
            f"{output_dir} is a file, not a folder; "
            "rename or move it, or choose another output folder"
        )
        raise FolderRunRefusedError(reason, kind="output_is_file")
    if same_file(output_dir, input_dir):
        reason = f"Choose a different output folder (default: {input_dir.resolve() / 'summaries'})"
        raise FolderRunRefusedError(reason, kind="same_folder")
    exclude = output_dir if _within(output_dir, input_dir) else None
    sources = folder_inputs(
        input_dir, recursive=recursive, exclude=exclude, should_cancel=should_cancel
    )
    planned: list[PlannedOutput] = []
    names: dict[tuple[str, str], str] = {}
    # Looked at once each: a resolved path is slow to come by, and files are many.
    places: dict[Path, str] = {}
    for source in sources:
        if should_cancel is not None and should_cancel():
            raise ScanCancelledError
        relative = source.relative_to(input_dir)
        place = output_dir / relative.parent
        if place not in places:
            if _within(place, input_dir) and not (exclude is not None and _within(place, exclude)):
                reason = (
                    "the output would land among the inputs and be read as one by the next run; "
                    "choose another output folder"
                )
                raise FolderRunRefusedError(reason, kind="output_inside_recursive")
            places[place] = _place_refusal(place, output_dir)
        target = place / summary_filename(source, summary_type, fmt)
        exists = os.path.lexists(target)
        name = relative.as_posix()
        first = names.setdefault(_case_key(name), name)
        if first != name:
            refusal = f"its name differs from {first} only in capital letters; rename one of them"
        elif exists and stat.S_ISDIR(_mode(target.lstat)):
            # A link would be replaced.
            refusal = "a folder has the name of its summary; rename or move that folder"
        else:
            refusal = places[place]
        planned.append(PlannedOutput(source, name, target, exists, output_dir, refusal))
    return planned


def prepare_output_dir(output_dir: Path, *, overwrite: bool) -> str | None:
    """Create `output_dir` and prove a run can publish into it, before any model step.

    The proof is a temp file made there and, in skip mode on a platform that
    publishes with a hard link, a hard link to it; both are removed whatever
    happens. Returns None when the folder is usable, else the line to show the
    user. Never raises `OSError`.
    """
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=output_dir, prefix=".docsummarizer-", suffix=".partial")
        os.close(handle)
    except OSError:
        return f"can't write to {output_dir}; choose another output folder"
    probe = Path(name)
    linked = output_dir / f".docsummarizer-{secrets.token_hex(8)}.partial"
    try:
        if not overwrite and sys.platform != "win32":
            os.link(probe, linked)
    except OSError:
        return (
            "this folder's filesystem cannot add files without risking an overwrite; "
            "use --overwrite / Replace, or another folder"
        )
    finally:
        with contextlib.suppress(OSError):
            probe.unlink(missing_ok=True)
            linked.unlink(missing_ok=True)
    return None


def output_lost(output_dir: Path, error: OSError, *, overwrite: bool) -> str | None:
    """Why no other summary can go into `output_dir` after a write into it gave `error`.

    None when only the one file was refused, so that a run may go on. The folder
    is never made anew: one that is gone was on a drive that went away.
    """
    there = _finds(output_dir.is_dir)
    if not there and error.errno not in {errno.EACCES, errno.EPERM}:
        return f"the output folder {output_dir} is gone; bring it back or choose another one"
    if error.errno in {errno.ENOSPC, errno.EDQUOT}:
        return f"there is no space left in {output_dir}; make room or choose another output folder"
    if not there or prepare_output_dir(output_dir, overwrite=overwrite) is not None:
        return f"nothing can be written to {output_dir} any more; choose another output folder"
    return None


def summary_txt(source_name: str, summary: str, summary_type: str | None = None) -> str:
    """Return `summary` under the standard text header.

    The header is:

        Summary of: <source_name>
        Type: <summary_type>          # omitted when summary_type is None
        ==================================================

        <summary body>
    """
    type_line = f"Type: {summary_type}\n" if summary_type else ""
    return f"Summary of: {source_name}\n{type_line}" + "=" * 50 + "\n\n" + summary


# Every summary file format, in the order the surfaces offer them.
EXPORT_FORMATS: tuple[str, ...] = ("txt", "md", "docx")

_BlockKind = Literal["para", "point", "quote", "section"]
_Block = tuple[_BlockKind, str]

# CommonMark lets a backslash escape every ASCII punctuation character.
_MD_PUNCTUATION = frozenset(string.punctuation)
# CommonMark's line endings.
_MD_LINE_END = re.compile(r"\r\n?|\n")
# An image opener whose `!` is not already escaped: an even run of backslashes
# before it only escapes itself.
_MD_IMAGE = re.compile(r"(?<!\\)((?:\\\\)*)!\[")
# What XML 1.0 cannot hold: C0 controls except tab, LF and CR, lone
# surrogates, U+FFFE and U+FFFF. Word's XML refuses the file otherwise.
_XML_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff￾￿]")


def format_for_path(path: Path) -> str | None:
    """The export format `path`'s extension names, in any case; None for any other."""
    suffix = path.suffix[1:].lower()
    return suffix if suffix in EXPORT_FORMATS else None


def export_endings() -> str:
    """The file endings a summary can have, as a message lists them."""
    return ", ".join(f".{fmt}" for fmt in EXPORT_FORMATS)


class SaveRefusedError(Exception):
    """A Save that must not write; `reason` is the sentence for the user, without its full stop."""

    def __init__(self, reason: str) -> None:
        """Refuse with `reason`."""
        super().__init__(reason)
        self.reason: str = reason


def resolve_save_target(
    path: Path, *, source: Path, proposed: str, picked: str
) -> tuple[Path, str, bool]:
    """Where a Save to the chosen `path` writes, in which format, and whether it may replace.

    A name without a file type gets the ending of the format `picked` in the
    dialog: a date or a title can have a dot in it, so only the types the app
    knows count as one. The name the dialog `proposed` changes its ending to it;
    any other name is the user's own, and its ending decides. The dialog asked
    about `path` only, so a file there under any other name must stay.

    Raises:
        SaveRefusedError: The ending is no export format, or the file is
            `source`, the summarized document, under whatever name.
    """
    target = path
    if path.suffix.lower() not in SUPPORTED_EXTENSION_SET:
        target = path.with_name(f"{path.name}.{picked}")
    elif path.name == proposed:
        target = path.with_suffix(f".{picked}")
    fmt = format_for_path(target)
    if fmt is None:
        msg = (
            f"{target.name}: a summary is written as {export_endings()}; add .{picked} to the name"
        )
        raise SaveRefusedError(msg)
    if same_file(target, source):
        msg = "A summary cannot replace the document it was made from"
        raise SaveRefusedError(msg)
    return target, fmt, target == path


def _point_blocks(points: list[SummaryPoint]) -> list[_Block]:
    blocks: list[_Block] = []
    for point in points:
        blocks.append(("point", point.text))
        if point.citation is not None:
            blocks.append(("quote", point.citation.quote))
    return blocks


def _blocks(summary: StructuredSummary) -> list[_Block]:
    """The content a file carries, in reading order; never run metadata."""
    if summary.degraded:
        return [("para", summary.text)]
    blocks: list[_Block] = []
    if summary.lead:
        blocks.append(("para", summary.lead))
    if summary.sections is not None:
        for name, points in summary.sections.items():
            if points:
                blocks.append(("section", name.title()))
                blocks.extend(_point_blocks(points))
    else:
        blocks.extend(_point_blocks(summary.points))
    return blocks


def _lines(blocks: list[_Block], render: Callable[[_BlockKind, str], str]) -> list[str]:
    """Each block rendered; a blank line before a paragraph or section, and after a paragraph."""
    lines: list[str] = []
    previous: _BlockKind | None = None
    for kind, text in blocks:
        if previous is not None and (kind in {"para", "section"} or previous == "para"):
            lines.append("")
        lines.append(render(kind, text))
        previous = kind
    return lines


def _txt_block(kind: _BlockKind, text: str) -> str:
    if kind == "point":
        return f"- {text}"
    if kind == "quote":
        return "\n".join(f"    {line}" for line in f'"{text}"'.split("\n"))
    if kind == "section":
        return f"{text}:"
    return text


def _md_literal(text: str) -> str:
    """Document text that a CommonMark renderer displays as written."""
    return "".join(f"\\{char}" if char in _MD_PUNCTUATION else char for char in text)


def _md_model(text: str) -> str:
    """Model Markdown without raw HTML, autolinks or images: a viewer fetches nothing."""
    return _MD_IMAGE.sub(r"\1\\![", text.replace("<", "&lt;"))


def _md_block(kind: _BlockKind, text: str) -> str:
    if kind == "point":
        return f"- {_md_model(text)}"
    if kind == "quote":
        # Leading whitespace goes first: four spaces after the marker would
        # open an indented code block, showing every escape backslash.
        lines = _MD_LINE_END.split(text)
        return "\n".join(f"  > {_md_literal(line.lstrip())}" for line in lines)
    if kind == "section":
        return f"## {text}"
    return _md_model(text)


def _md_header(source_name: str, summary_type: str) -> str:
    """What a Markdown summary starts with."""
    return f"# {_md_literal(source_name)}\n\nType: {summary_type}\n"


def render_summary(summary: StructuredSummary, *, source_name: str, fmt: str) -> str:
    """Render `summary` as `txt` or `md` text: one `str`, LF line ends.

    `.txt` writes model text and quotes verbatim. `.md` escapes document text
    (quotes and `source_name`) so it displays literally, and keeps model text
    as Markdown with its raw HTML and images defused.

    Raises:
        ValueError: For any other `fmt`; a `.docx` is only ever a file.
    """
    blocks = _blocks(summary)
    if fmt == "txt":
        body = "\n".join(_lines(blocks, _txt_block))
        return summary_txt(source_name, body + "\n", summary.summary_type)
    if fmt == "md":
        header = _md_header(source_name, summary.summary_type)
        return "\n".join([header, *_lines(blocks, _md_block)]) + "\n"
    msg = f"render_summary renders txt or md, not {fmt!r}"
    raise ValueError(msg)


def _xml_safe(text: str) -> str:
    return _XML_ILLEGAL.sub("", text)


def _docx_bytes(summary: StructuredSummary, source_name: str) -> bytes:
    # Imported lazily: only a Word export needs python-docx.
    from docx import Document
    from docx.shared import Cm

    doc = Document()
    _ = doc.add_heading(_xml_safe(f"Summary: {source_name}"), 0)
    _ = doc.add_paragraph(f"Type: {summary.summary_type}")
    for kind, text in _blocks(summary):
        clean = _xml_safe(text)
        if kind == "section":
            _ = doc.add_heading(clean, 1)
        elif kind == "point":
            _ = doc.add_paragraph(clean, style="List Bullet")
        elif kind == "quote":
            quote = doc.add_paragraph()
            quote.add_run(clean).italic = True
            quote.paragraph_format.left_indent = Cm(1)
        else:
            _ = doc.add_paragraph(clean)
    # python-docx's template names itself as author and description; the
    # source name belongs in the body only.
    props = doc.core_properties
    props.author = props.comments = props.last_modified_by = ""
    props.created = props.modified = datetime.now(UTC)
    # Not into the temp file: an unfinished archive holds its file open, and
    # Windows then refuses to remove it.
    archive = io.BytesIO()
    doc.save(archive)
    return archive.getvalue()


def export_summary(
    path: Path, summary: StructuredSummary, *, source_name: str, fmt: str, replace: bool
) -> bool:
    """Write `summary` to `path` as `fmt`, through a temp file and `publish`.

    `txt` and `md` are `render_summary`'s text as UTF-8 without a BOM, with `?`
    for what UTF-8 cannot hold (a stray byte in a Linux file name). A `docx`
    drops the characters XML cannot hold and blanks its identity properties.
    Returns False when `replace` is False and `path` exists.

    Raises:
        ValueError: For a `fmt` outside `EXPORT_FORMATS`.
    """
    if fmt == "docx":
        data = _docx_bytes(summary, source_name)
    else:
        text = render_summary(summary, source_name=source_name, fmt=fmt)
        data = text.encode("utf-8", errors="replace")
    return _write_and_publish(path, data, replace=replace)


def publish_planned(
    planned: PlannedOutput, summary: StructuredSummary, *, fmt: str, replace: bool
) -> bool:
    """`export_summary` to a planned target, making the subfolders it goes in.

    Only folders below `planned.folder` are made, never that folder itself: a
    run whose output drive went away must not write where the drive was. A
    folder made here goes again when no summary was written into it.

    Raises:
        OSError: A link on the way leads outside `planned.folder`, or a
            subfolder or the file cannot be made.
    """
    parent = planned.target.parent
    if not _within(parent, planned.folder):
        msg = "a link in the output folder leads outside it"
        raise OSError(msg)
    made: list[Path] = []
    written = False
    try:
        subfolder = planned.folder
        for part in parent.relative_to(planned.folder).parts:
            subfolder /= part
            try:
                subfolder.mkdir()
            except OSError:
                if not _finds(subfolder.is_dir):
                    raise
            else:
                made.append(subfolder)
        written = export_summary(
            planned.target, summary, source_name=planned.source.name, fmt=fmt, replace=replace
        )
    finally:
        if not written:
            for folder in reversed(made):
                with contextlib.suppress(OSError):  # another writer's file keeps it
                    folder.rmdir()
    return written


class ItemSummarizer(Protocol):
    """The summarizer method the item step calls; the GUI's engine and the CLI's model have it."""

    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        """The summary of `text` with a citation per point."""
        ...


ItemStatus = Literal["written", "skipped", "failed", "stopped"]


@dataclass(frozen=True)
class ItemOutcome:
    """What the item step did with one input.

    `reason` says why an input was skipped or failed, for the user. `notes`
    describe a written result's gaps; they go beside the file, never in it.
    `error_class` names the exception a failure came from, never its message.
    `failure` is set when the input gave no text, and only then; just one of
    its kinds, `unreadable`, has an exception to name.
    """

    status: ItemStatus
    reason: str
    notes: tuple[str, ...]
    result: StructuredSummary | None
    error_class: str = ""
    failure: ExtractFailure | None = None


def step_label(progress: SummaryProgress) -> str:
    """`"k/m"`, the call in progress of a request planned at more than one; else `""`."""
    if progress.steps <= 1:
        return ""
    return f"{min(progress.step + 1, progress.steps)}/{progress.steps}"


def _notes(result: StructuredSummary) -> tuple[str, ...]:
    notes: list[str] = []
    if result.parts_failed:
        notes.append(f"{result.parts_failed} of {result.parts_total} parts could not be summarized")
    if result.degraded:
        notes.append("the summary has no source sentences, because its points could not be built")
    if result.cut_short:
        notes.append("the summary was cut short at the length limit")
    return tuple(notes)


def summarize_item(
    summarizer: ItemSummarizer,
    source: Path,
    *,
    summary_type: str,
    language: str,
    publish: Callable[[StructuredSummary], bool],
    should_cancel: Callable[[], bool] | None = None,
    on_progress: Callable[[SummaryProgress], None] | None = None,
    fatal: Callable[[BaseException], bool] | None = None,
) -> ItemOutcome:
    """Extract, summarize and publish one input; the one path of Batch and the CLI.

    `publish` writes or prints the result and returns False when its target
    appeared during the run. Once `should_cancel` says so, the outcome is
    `stopped` however the call ends: a summary that finished anyway is not
    published, and an error is only logged. An input that gave no text is
    `failed` all the same, since no call was made. Without a stop an error gives
    `failed` and leaves the rest of a run going. One that `fatal` accepts is
    raised, stopped or not, for the caller to recover from.
    """

    def stopped() -> bool:
        return should_cancel is not None and should_cancel()

    nothing_kept = ItemOutcome("stopped", "", (), None)
    extraction = extract(str(source))
    if extraction.failure is not None:
        return ItemOutcome(
            "failed",
            extraction.message or "",
            (),
            None,
            extraction.error_class,
            extraction.failure,
        )
    result: StructuredSummary | None = None
    try:
        result = summarizer.summarize_structured(
            extraction.text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            on_progress=on_progress,
        )
        if stopped():
            return nothing_kept
        written = publish(result)
    except SummarizationCancelledError:
        return nothing_kept
    except Exception as exc:  # one bad input must not end the run
        if fatal is not None and fatal(exc):
            raise  # a broken model would fail every input after this one
        error_class = type(exc).__name__
        # The class only: an exception's message can carry document text.
        get_logger().warning("Summarizing an input failed (%s)", error_class)
        failed = ItemOutcome("failed", str(exc), (), result, error_class)
        return nothing_kept if stopped() else failed
    if not written:
        return ItemOutcome("skipped", SKIPPED_APPEARED, (), result)
    return ItemOutcome("written", "", _notes(result), result)
