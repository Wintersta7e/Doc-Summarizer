# SPDX-License-Identifier: MIT
"""Tests for `io_helpers.plan_folder_run`: one planner for CLI and Batch folder runs."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import sys
from typing import TYPE_CHECKING

import pytest

from docsummarizer import io_helpers
from docsummarizer.document_parser import ScanCancelledError
from docsummarizer.io_helpers import (
    EXPORT_FORMATS,
    FolderRunRefusedError,
    PlannedOutput,
    plan_folder_run,
    publish_planned,
    render_summary,
)
from docsummarizer.model_manager import StructuredSummary
from tests.drive_support import DRIVE_ERRORS, break_looks

if TYPE_CHECKING:
    from pathlib import Path

_LOG = logging.getLogger(__name__)

posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX links and case-sensitive names"
)


def _make(root: Path, *names: str) -> Path:
    """Create each relative `name` under `root` (parents included); return `root`."""
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(f"text of {name}", encoding="utf-8")
    return root


def _plan(
    input_dir: Path,
    output_dir: Path,
    *,
    summary_type: str = "detailed",
    recursive: bool = False,
) -> list[PlannedOutput]:
    return plan_folder_run(
        input_dir,
        output_dir,
        summary_type=summary_type,
        fmt="txt",
        recursive=recursive,
    )


def _link_folder(link: Path, folder: Path) -> None:
    """Make `link` lead to `folder`: a junction on Windows, where a link needs a privilege."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)


def _snapshot(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))


def test_targets_keep_the_source_extension_and_type(tmp_path: Path) -> None:
    """Catches a target that drops the source extension, the type or the relative parent."""
    src = _make(tmp_path / "in", "report.pdf", "report.txt", "sub/deep.md")
    out = tmp_path / "out"

    detailed = _plan(src, out, recursive=True)
    brief = _plan(src, out, summary_type="brief", recursive=True)

    _LOG.info("detailed: %s", [(p.name, p.target.name) for p in detailed])
    assert [(p.source, p.name, p.target) for p in detailed] == [
        (src / "report.pdf", "report.pdf", out / "report.pdf.detailed.txt"),
        (src / "report.txt", "report.txt", out / "report.txt.detailed.txt"),
        (src / "sub" / "deep.md", "sub/deep.md", out / "sub" / "deep.md.detailed.txt"),
    ]
    assert not {p.target for p in detailed} & {p.target for p in brief}
    assert {p.folder for p in detailed} == {out}
    assert len({p.target for p in detailed}) == len(detailed)
    assert not any(p.exists for p in detailed)


@posix_only
def test_exists_counts_dangling_links_and_folders(tmp_path: Path) -> None:
    """Catches an existence check that follows links or counts only regular files."""
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt.detailed.txt").symlink_to(tmp_path / "nowhere")
    (out / "b.txt.detailed.txt").mkdir()

    planned = _plan(src, out)

    _LOG.info("exists: %s", [p.exists for p in planned])
    assert [p.exists for p in planned] == [True, True, False]


@pytest.mark.parametrize("deep", [False, True])
def test_names_that_differ_only_in_case_give_one_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, deep: bool
) -> None:
    """Catches two inputs whose summaries are one file where the output ignores case."""
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    names = ["Sub/a.txt", "sub/a.txt"] if deep else ["A.txt", "a.TXT", "a.txt"]

    def found(*_args: object, **_kwargs: object) -> list[Path]:
        return [src / name for name in names]  # no Windows folder can hold them all

    monkeypatch.setattr(io_helpers, "find_documents", found)
    first, *others = _plan(src, out, recursive=deep)

    _LOG.info("refused: %s", [(p.name, p.refusal) for p in others])
    assert first.refusal == ""
    assert len(others) == len(names) - 1
    assert all(f"differs from {names[0]} only in capital letters" in p.refusal for p in others)


@pytest.mark.parametrize(
    ("names", "same"),
    [
        (("Stra\N{LATIN SMALL LETTER SHARP S}e.txt", "Strasse.txt"), False),
        (("k\N{LATIN SMALL LETTER DOTLESS I}r.txt", "kir.txt"), False),
        (("\xc9.txt", "\xe9.txt"), True),
        # Both small letters have the one capital: a folder that ignores case takes them for one.
        (("\N{GREEK CAPITAL LETTER SIGMA}.txt", "\N{GREEK SMALL LETTER FINAL SIGMA}.txt"), True),
        # Capitals of two characters in Python, of one in a file system.
        (("\u1fb3.txt", "\u1fbc.txt"), True),
        (("\u1f80.txt", "\u1f88.txt"), True),
        (("\xdf.txt", "ss.txt"), False),
    ],
)
def test_only_capital_letters_make_two_names_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, names: tuple[str, str], *, same: bool
) -> None:
    """Catches a document refused for a name that only a search would call the same."""
    src = tmp_path / "in"
    src.mkdir()

    def found(*_args: object, **_kwargs: object) -> list[Path]:
        return [src / name for name in names]  # no Windows folder can hold them all

    monkeypatch.setattr(io_helpers, "find_documents", found)
    first, second = _plan(src, tmp_path / "out")

    assert (first.refusal, second.refusal != "") == ("", same)


@posix_only
def test_a_locked_subfolder_of_the_output_refuses_only_its_own(tmp_path: Path) -> None:
    """Catches a whole run refused, or a summary made for nothing, for one folder nobody can open.

    One that lets itself be read keeps its earlier summaries on show.
    """
    src = _make(tmp_path / "in", "a.txt", "locked/b.txt", "locked/deep/c.txt", "read/d.txt")
    out = _make(tmp_path / "out", "locked/old.txt", "read/d.txt.detailed.txt")
    (out / "locked").chmod(0)
    (out / "read").chmod(0o555)
    try:
        planned = _plan(src, out, recursive=True)
    finally:
        (out / "locked").chmod(0o755)
        (out / "read").chmod(0o755)

    why = (
        "locked in the output folder cannot be opened; "
        "change its permissions or choose another output folder"
    )
    assert [(p.name, p.exists, p.refusal) for p in planned] == [
        ("a.txt", False, ""),
        ("locked/b.txt", False, why),
        ("locked/deep/c.txt", False, why),
        ("read/d.txt", True, ""),
    ]


def test_an_output_that_cannot_be_written_is_refused(tmp_path: Path) -> None:
    """Catches an input that is summarized before its output's place is seen to be taken."""
    src = _make(tmp_path / "in", "a.txt", "b.txt", "sub/c.txt", "sub/d/e.txt")
    out = _make(tmp_path / "out", "b.txt.detailed.txt", "sub")
    (out / "a.txt.detailed.txt").mkdir()

    planned = _plan(src, out, recursive=True)

    _LOG.info("refusals: %s", [(p.name, p.refusal) for p in planned])
    in_the_way = "sub in the output folder is not a folder; rename or move it"
    assert [p.refusal for p in planned] == [
        "a folder has the name of its summary; rename or move that folder",
        "",
        in_the_way,
        in_the_way,
    ]


@posix_only
def test_a_link_to_a_locked_folder_is_not_called_a_file(tmp_path: Path) -> None:
    """Catches "is not a folder" said of a link whose end nobody may look at."""
    src = _make(tmp_path / "in", "gone/a.txt", "sub/b.txt")
    out = _make(tmp_path / "out", "shut/deep/old.txt")
    (out / "gone").symlink_to(out / "nowhere", target_is_directory=True)
    (out / "sub").symlink_to(out / "shut" / "deep", target_is_directory=True)
    (out / "shut").chmod(0)
    try:
        refusals = [p.refusal for p in _plan(src, out, recursive=True)]
    finally:
        (out / "shut").chmod(0o755)

    why = (
        "sub in the output folder cannot be opened; "
        "change its permissions or choose another output folder"
    )
    assert refusals == ["gone in the output folder is not a folder; rename or move it", why]


@pytest.mark.windows
@pytest.mark.parametrize("end", ["deleted", "under a file", "circle"])
def test_a_link_that_leads_to_no_folder_is_refused_with_words_that_help(
    tmp_path: Path, end: str
) -> None:
    """Catches summaries made for a dead junction, and new permissions advised for a circle."""
    src = _make(tmp_path / "in", "sub/a.txt", "sub/deep/b.txt")
    top = tmp_path / "out" / "top"
    inner = top / "inner"
    inner.mkdir(parents=True)
    _link_folder(tmp_path / "out" / "sub", inner)
    inner.rmdir()
    if end == "circle":
        _link_folder(inner, tmp_path / "out" / "sub")
    elif end == "under a file":
        top.rmdir()
        _ = top.write_text("no folder any more", encoding="utf-8")

    refusals = [p.refusal for p in _plan(src, tmp_path / "out", recursive=True)]

    what = "is a link that cannot be opened" if end == "circle" else "is not a folder"
    assert refusals == [f"sub in the output folder {what}; rename or move it"] * 2


@posix_only
def test_a_link_out_of_the_output_folder_is_refused(tmp_path: Path) -> None:
    """Catches a summary made for a subfolder that the writer refuses; a linked target is fine."""
    src = _make(tmp_path / "in", "a.txt", "sub/b.txt")
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    (out / "sub").symlink_to(elsewhere, target_is_directory=True)
    (out / "a.txt.detailed.txt").symlink_to(elsewhere, target_is_directory=True)

    refusals = [p.refusal for p in _plan(src, out, recursive=True)]

    assert refusals == ["", "a link in the output folder leads outside it"]


@pytest.mark.parametrize("fmt", EXPORT_FORMATS)
def test_summaries_of_an_earlier_run_are_no_inputs(tmp_path: Path, fmt: str) -> None:
    """Catches summaries of summaries once the output folder is another one.

    A document that has only a summary's name, or only its start, stays one.
    """
    odd = "a & b_[1].txt"  # escaped in Markdown and in Word's XML
    mine = f"notes.txt.brief.{fmt}"
    src = _make(tmp_path / "in", odd, "sub/c.md", mine)
    summary = StructuredSummary(
        "detailed", "Lead.", [], None, "Lead.", 1, 0, cut_short=False, degraded_reason=None
    )
    earlier = src / "summaries"
    earlier.mkdir()
    plan = plan_folder_run(src, earlier, summary_type="detailed", fmt=fmt, recursive=True)
    for planned in plan:
        assert publish_planned(planned, summary, fmt=fmt, replace=False)
    renamed = src / f"my own.{fmt}"
    _ = (earlier / f"{mine}.detailed.{fmt}").rename(renamed)

    names = [p.name for p in _plan(src, tmp_path / "out", recursive=True)]

    _LOG.info("%s: %s", fmt, names)
    assert names == [odd, renamed.name, mine, "sub/c.md"]
    with pytest.raises(FolderRunRefusedError, match="is a summary this app wrote"):
        _ = _plan(earlier, tmp_path / "out", recursive=True)


@pytest.mark.parametrize("fmt", ["txt", "md"])
@pytest.mark.parametrize("mark", [b"", b"\xef\xbb\xbf"])
@pytest.mark.parametrize("line_end", [b"\n", b"\r\n"])
def test_a_summary_an_editor_saved_again_is_no_input(
    tmp_path: Path, fmt: str, mark: bytes, line_end: bytes
) -> None:
    """Catches a summary taken for a document because an editor changed its line ends."""
    src = _make(tmp_path / "in", "a.txt")
    summary = StructuredSummary(
        "brief", "Lead.", [], None, "Lead.", 1, 0, cut_short=False, degraded_reason=None
    )
    text = render_summary(summary, source_name="a.txt", fmt=fmt)
    saved = mark + text.encode().replace(b"\n", line_end)
    _ = (src / f"a.txt.brief.{fmt}").write_bytes(saved)

    assert [p.name for p in _plan(src, tmp_path / "out")] == ["a.txt"]


def test_a_stop_ends_the_look_for_earlier_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a Stop that waits until the last file on a slow drive has been opened."""
    src = _make(tmp_path / "in", "a.txt", "b.txt", "c.txt")
    opened: list[Path] = []

    def look(path: Path) -> bool:
        opened.append(path)
        return False

    monkeypatch.setattr(io_helpers, "_is_summary", look)
    with pytest.raises(ScanCancelledError):
        _ = plan_folder_run(
            src,
            tmp_path / "out",
            summary_type="brief",
            fmt="txt",
            recursive=False,
            should_cancel=lambda: bool(opened),
        )
    assert opened == [src / "a.txt"]


def test_exists_reports_an_existing_target(tmp_path: Path) -> None:
    """Catches an existence check that misses a plain file a replacing run must report."""
    src = _make(tmp_path / "in", "a.txt", "b.txt")
    out = _make(tmp_path / "out", "a.txt.detailed.txt")

    planned = _plan(src, out)

    _LOG.info("exists: %s", [(p.name, p.exists) for p in planned])
    assert [(p.name, p.exists) for p in planned] == [("a.txt", True), ("b.txt", False)]


def test_output_inside_input_is_excluded_from_the_scan(tmp_path: Path) -> None:
    """Catches a recursive run that reads its own earlier outputs as inputs."""
    src = _make(tmp_path / "in", "a.txt", "sub/b.md", "summaries/a.txt.detailed.txt")
    (src / "other").mkdir()

    for out in (src / "summaries", src / "other" / ".." / "summaries"):
        planned = _plan(src, out, recursive=True)
        _LOG.info("output %s scanned: %s", out, [p.name for p in planned])
        assert [p.name for p in planned] == ["a.txt", "sub/b.md"]


def test_no_look_reaches_a_broken_drive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a Python whose looks go past `break_looks`, so that its tests break nothing."""
    out = _make(tmp_path / "out", "sub/old.txt")
    file = out / "sub" / "old.txt"
    looks = {
        "exists": out.exists,
        "is_dir": out.is_dir,
        "is_file": file.is_file,
        "os.path.lexists": lambda: os.path.lexists(out),
    }
    break_looks(out, "stale", monkeypatch)

    found: list[str] = []
    for name, look in looks.items():
        with contextlib.suppress(OSError):
            if look():
                found.append(name)
    assert found == []


@pytest.mark.parametrize("name", ["out", "out/sub"])
def test_a_drive_that_comes_and_goes_makes_no_folder_a_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Catches "is not a folder" put together from one look that answered and one that failed."""
    src = _make(tmp_path / "in", "sub/b.txt")
    out = _make(tmp_path / "out", "sub/old.txt")
    real, looks = os.stat, 0

    def look(path: int | str | os.PathLike[str], **options: bool) -> os.stat_result:
        nonlocal looks
        if path == tmp_path / name and options.get("follow_symlinks", True):
            looks += 1
            if (looks == 1) == (name == "out/sub"):
                raise OSError(errno.EIO, "Input/output error")
        return real(path, **options)

    monkeypatch.setattr(os, "stat", look)

    assert [p.refusal for p in _plan(src, out, recursive=True)] == [""]
    assert looks


@pytest.mark.parametrize("trouble", DRIVE_ERRORS)
@pytest.mark.parametrize("inside", [False, True])
def test_an_output_folder_that_gives_only_errors_is_not_the_inputs_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, trouble: str, *, inside: bool
) -> None:
    """Catches a lost output drive reported as an input folder that cannot be read.

    The input is listed as ever; the start of the run says what is wrong.
    """
    src = _make(tmp_path / "in", "a.txt", "sub/b.txt")
    out = _make((src if inside else tmp_path) / "out", "sub/old.txt")
    break_looks(out, trouble, monkeypatch)

    planned = _plan(src, out, recursive=True)

    assert [(p.name, p.exists, p.refusal) for p in planned] == [
        ("a.txt", False, ""),
        ("sub/b.txt", False, ""),
    ]


def test_recursive_into_an_ancestor_is_allowed_when_no_output_lands_among_inputs(
    tmp_path: Path,
) -> None:
    """Catches a refusal of every ancestor output folder, which the folder rules allow."""
    top = tmp_path / "top"
    src = _make(top / "in", "a.txt", "sub/b.md")

    planned = _plan(src, top, recursive=True)

    _LOG.info("targets: %s", [p.target.relative_to(top).as_posix() for p in planned])
    assert [p.target for p in planned] == [
        top / "a.txt.detailed.txt",
        top / "sub" / "b.md.detailed.txt",
    ]


@pytest.mark.parametrize(
    "case", ["same_folder", "output_is_file", "output_inside_recursive", "no_documents"]
)
def test_refusals_raise_before_any_model_step(tmp_path: Path, case: str) -> None:
    """Catches a refusal that is missed, misnamed, or raised after something was written."""
    top = tmp_path / "top"
    src = _make(top / "in", "a.txt", "in/b.md", "skip.bin")
    _ = (tmp_path / "file.txt").write_text("not a folder", encoding="utf-8")
    empty = top / "empty"
    empty.mkdir()
    (src / "sub").mkdir()
    input_dir, output_dir, recursive = {
        "same_folder": (src, src / "sub" / "..", False),
        "output_is_file": (src, tmp_path / "file.txt", False),
        # in/b.md's target is top/in/b.md.detailed.txt: among the inputs.
        "output_inside_recursive": (src, top, True),
        "no_documents": (empty, tmp_path / "out", False),
    }[case]
    before = _snapshot(tmp_path)

    with pytest.raises(FolderRunRefusedError) as refused:
        _ = _plan(input_dir, output_dir, recursive=recursive)

    _LOG.info("%s: %s", refused.value.kind, refused.value.reason)
    assert refused.value.kind == case
    assert refused.value.reason
    assert str(refused.value) == refused.value.reason
    assert _snapshot(tmp_path) == before


def test_refusal_reasons_name_the_way_out(tmp_path: Path) -> None:
    """Catches a refusal that tells the user no folder or extension to try instead."""
    src = _make(tmp_path / "in", "a.txt")
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(FolderRunRefusedError) as same:
        _ = _plan(src, src)
    with pytest.raises(FolderRunRefusedError) as nothing:
        _ = _plan(empty, tmp_path / "out")

    _LOG.info("reasons: %r, %r", same.value.reason, nothing.value.reason)
    assert same.value.reason == (
        f"Choose a different output folder (default: {src.resolve() / 'summaries'})"
    )
    assert str(empty) in nothing.value.reason
    assert ".pdf" in nothing.value.reason
    assert ".docx" in nothing.value.reason


def test_scan_order_is_casefolded_posix(tmp_path: Path) -> None:
    """Catches an order that follows the filesystem, the case, or Path's part-wise compare."""
    src = _make(tmp_path / "in", "c.md", "B/x.txt", "b.txt", "a.txt", "A.md")

    names = [p.name for p in _plan(src, tmp_path / "out", recursive=True)]

    _LOG.info("order: %s", names)
    assert names == ["A.md", "a.txt", "b.txt", "B/x.txt", "c.md"]


@posix_only
def test_casefold_ties_break_on_the_exact_name(tmp_path: Path) -> None:
    """Catches an order that depends on the directory listing when names differ only in case."""
    src = _make(tmp_path / "in", "a.txt", "A.txt", "a.TXT")

    names = [p.name for p in _plan(src, tmp_path / "out")]

    _LOG.info("order: %s", names)
    assert names == ["A.txt", "a.TXT", "a.txt"]


def test_dot_and_tilde_names_are_skipped(tmp_path: Path) -> None:
    """Catches a scan that reads hidden files, lock files, or folders named that way."""
    src = _make(
        tmp_path / "in",
        "keep.txt",
        ".hidden.txt",
        "~$lock.docx",
        ".git/x.txt",
        "~$dir/y.txt",
        "sub/.z.md",
        "sub/ok.md",
    )

    names = [p.name for p in _plan(src, tmp_path / "out", recursive=True)]

    _LOG.info("scanned: %s", names)
    assert names == ["keep.txt", "sub/ok.md"]


@posix_only
def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    """Catches a scan that reads a linked file or descends into a linked folder."""
    outside = _make(tmp_path / "outside", "secret.txt", "deep/more.txt")
    src = _make(tmp_path / "in", "real.txt")
    (src / "link.txt").symlink_to(outside / "secret.txt")
    (src / "linkdir").symlink_to(outside / "deep", target_is_directory=True)

    names = [p.name for p in _plan(src, tmp_path / "out", recursive=True)]

    _LOG.info("scanned: %s (entries: %s)", names, sorted(p.name for p in src.iterdir()))
    assert names == ["real.txt"]
