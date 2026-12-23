# SPDX-License-Identifier: MIT
"""The models folder: its listing, the saved model's resolution and Remove."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import logging
import os
import sys
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest

from docsummarizer import non_thinking
from docsummarizer.model_files import (
    Missing,
    Resolved,
    Unset,
    list_models,
    remove_model,
    resolve_active_model,
    resolve_models_dir,
)
from docsummarizer.model_manager import CATALOG, ModelConfig, ModelRecord
from tests import render_fakes
from tests.gguf_writer import write_model_gguf
from tests.test_gguf import _dense

if TYPE_CHECKING:
    from pathlib import Path

_LOG = logging.getLogger(__name__)

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX links and permissions")


def _entry(stem: str, *, retired: bool = False) -> ModelConfig:
    return dataclasses.replace(
        CATALOG[0], id=stem, filename=f"{stem}.gguf", name=stem.upper(), retired=retired
    )


# The retired entry sits between the others, so its position is checked.
_ENTRY_A = _entry("test-model-a")
_ENTRY_OLD = _entry("test-model-old", retired=True)
_ENTRY_B = _entry("test-model-b")
_TEST_CATALOG = (_ENTRY_A, _ENTRY_OLD, _ENTRY_B)


def _model(path: Path, *, chat_template: str = "shape:ok", general_type: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_model_gguf(path, chat_template=chat_template, general_type=general_type)


def _write_folder(tmp_path: Path) -> Path:
    """The listing folder without links: what every platform can hold."""
    folder = tmp_path / "models"
    _ = _model(folder / "test-model-a.gguf")
    _ = _model(folder / "other.gguf")
    _ = _model(folder / "projector.gguf", general_type="mmproj")
    _ = _model(folder / "UPPER.GGUF")
    _ = _model(folder / ".hidden.gguf")
    _ = (folder / "notes.txt").write_text("notes", encoding="utf-8")
    _ = (folder / "test-model-a.gguf.verified.json").write_text("{}", encoding="utf-8")
    (folder / ".partial").mkdir()
    _ = (folder / ".partial" / "x.part").write_bytes(b"part")
    _ = _model(folder / ".cache" / "hub" / "y.gguf")
    return folder


def _messages(caplog: pytest.LogCaptureFixture, *, containing: str) -> list[str]:
    messages = [r.getMessage() for r in caplog.records if r.name == "DocSummarizer"]
    return [message for message in messages if containing in message]


def _by_key(rows: list[ModelRecord]) -> dict[str, ModelRecord]:
    return {row.key: row for row in rows}


@posix_only
def test_listing_rows(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Catches the listing's five rules dropped, each failing its own row.

    A case-sensitive suffix loses ``UPPER.GGUF``, no dot rule adds ``.hidden.gguf``,
    a resolved path moves ``linked.gguf`` outside, a scan of subfolders adds
    ``y.gguf``, and one render process per row logs more than 1 ready record.
    """
    folder = _write_folder(tmp_path)
    target = _model(tmp_path / "outside" / "target.gguf")
    (folder / "linked.gguf").symlink_to(target)
    (folder / "dangling.gguf").symlink_to(tmp_path / "outside" / "gone.gguf")
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        rows = list_models(folder, _TEST_CATALOG, chat_format=render_fakes)
    _LOG.info("listed rows: %d", len(rows))
    assert rows
    assert [row.path.name for row in rows] == [
        "test-model-a.gguf",
        "test-model-b.gguf",
        "linked.gguf",
        "other.gguf",
        "projector.gguf",
        "UPPER.GGUF",
    ]
    first, absent, linked, other, projector, upper = rows
    assert (first.key, first.present, first.render) == ("test-model-a", True, "ok")
    assert (absent.key, absent.present, absent.facts) == ("test-model-b", False, None)
    assert (projector.refusal, projector.facts, projector.render) == (
        "not_a_language_model",
        None,
        None,
    )
    assert [row.render for row in (linked, other, upper)] == ["ok", "ok", "ok"]
    assert linked.path.parent == folder
    assert linked.size_bytes == target.stat().st_size
    assert _messages(caplog, containing="dangling.gguf")
    assert len(_messages(caplog, containing="render check process ready")) == 1


def test_listing_template_breach_stays_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a breach that drops its row or fails the whole listing."""
    monkeypatch.setattr(non_thinking, "RENDER_TIMEOUT_S", 2.0)
    folder = tmp_path / "models"
    bomb = _model(folder / "bomb.gguf", chat_template="shape:loop")
    other = _model(folder / "other.gguf")
    rows = _by_key(list_models(folder, _TEST_CATALOG, chat_format=render_fakes))
    breached = rows[str(bomb.absolute())]
    assert (breached.present, breached.refusal, breached.facts) == (True, "template_error", None)
    assert rows[str(other.absolute())].render == "ok"


def test_listing_without_runtime(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = _write_folder(tmp_path)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    compatible = [row for row in rows if row.present and row.path.name != "projector.gguf"]
    assert [row.path.name for row in compatible] == [
        "test-model-a.gguf",
        "other.gguf",
        "UPPER.GGUF",
    ]
    assert all(row.facts is not None for row in compatible)
    assert all(row.render is None and row.refusal is None for row in compatible)
    projector = next(row for row in rows if row.path.name == "projector.gguf")
    assert projector.refusal == "not_a_language_model"
    assert _messages(caplog, containing="render check process ready") == []


def test_listing_retired_present(tmp_path: Path) -> None:
    folder = tmp_path / "models"
    _ = _model(folder / "test-model-old.gguf")
    rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    assert [(row.key, row.present) for row in rows] == [
        ("test-model-a", False),
        ("test-model-old", True),
        ("test-model-b", False),
    ]


def _in_capitals(path: Path) -> Path:
    """``path``'s file found under its name in capitals, as a folder that ignores case finds it.

    Where the folder tells the two names apart, both name the one file.
    """
    twin = path.with_name(path.name.upper())
    if twin.exists():
        _ = path.rename(twin)
    else:
        twin.hardlink_to(path)
    return twin


def test_listing_shows_a_catalog_file_once_under_any_capitals(tmp_path: Path) -> None:
    """The file of a catalog row is no second row; another file of such a name is still listed.

    Mutation caught: names compared as the system writes them, so the twin row
    offered to delete the catalog model's only file; names compared without the file.
    """
    folder = tmp_path / "models"
    _ = _in_capitals(_model(folder / "test-model-a.gguf"))
    other = _model(folder / "TEST-MODEL-B.GGUF")
    ignores_case = (folder / "test-model-b.gguf").exists()

    rows = list_models(folder, _TEST_CATALOG, chat_format=None)

    present = [row.key for row in rows if row.present]
    _LOG.info("the folder ignores case: %s; present %s", ignores_case, present)
    assert present == ["test-model-a", "test-model-b" if ignores_case else str(other)]


def test_listing_missing_folder(tmp_path: Path) -> None:
    folder = tmp_path / "set-but-absent"
    rows = list_models(folder, _TEST_CATALOG, chat_format=render_fakes)
    assert [(row.key, row.present) for row in rows] == [
        ("test-model-a", False),
        ("test-model-b", False),
    ]
    assert not folder.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root reads anything"
)
def test_listing_unreadable_catalog_file(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Catches an unreadable catalog file reported absent.

    An unreadable local file is skipped with a log line, never failing the listing.
    """
    folder = tmp_path / "models"
    _model(folder / "test-model-a.gguf").chmod(0)
    _model(folder / "locked.gguf").chmod(0)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    unreadable = rows[0]
    assert (unreadable.key, unreadable.present) == ("test-model-a", True)
    assert (unreadable.facts, unreadable.refusal, unreadable.render) == (None, None, None)
    assert [row.key for row in rows] == ["test-model-a", "test-model-b"]
    assert len(_messages(caplog, containing="test-model-a.gguf")) == 1
    assert len(_messages(caplog, containing="locked.gguf")) == 1


def test_resolve_models_dir(tmp_path: Path) -> None:
    default = resolve_models_dir(None)
    assert default == tmp_path / "DocSummarizer" / "models"
    assert default.is_dir()
    chosen = tmp_path / "chosen"
    assert resolve_models_dir(str(chosen)) == chosen
    assert not chosen.exists()


class _Case(NamedTuple):
    """One resolution case.

    ``@folder/`` and ``@outside/`` in ``saved`` stand for those folders;
    ``row:<file>`` expects that file's listed row and ``missing-entry`` a
    ``Missing`` carrying the saved id's catalog entry. A ``:cut`` file is truncated.
    """

    files: tuple[str, ...]
    saved: str | None
    expected: str
    refusal: str | None = None
    warnings: int = 0


_RESOLUTION_CASES = [
    pytest.param(
        _Case(("test-model-old.gguf",), None, "row:test-model-old.gguf"), id="unset-retired-only"
    ),
    pytest.param(
        _Case(("test-model-b.gguf", "test-model-old.gguf"), None, "row:test-model-old.gguf"),
        id="unset-catalog-order",
    ),
    pytest.param(_Case(("other.gguf",), None, "unset"), id="unset-no-catalog-file"),
    pytest.param(_Case((), "test-model-a", "missing-entry"), id="catalog-id-absent"),
    pytest.param(_Case(("other.gguf",), "@folder/other.gguf", "row:other.gguf"), id="local-inside"),
    pytest.param(_Case(("other.gguf",), "@outside/other.gguf", "missing"), id="local-outside"),
    pytest.param(_Case((), "no-such-model", "missing", warnings=1), id="unknown-id"),
    pytest.param(_Case((), "test-model-old", "missing", warnings=1), id="retired-id-absent"),
    pytest.param(
        _Case(("test-model-a.gguf:cut",), "test-model-a", "row:test-model-a.gguf", "incomplete"),
        id="catalog-id-refused",
    ),
    pytest.param(
        _Case(("test-model-b.gguf",), None, "row:test-model-b.gguf"), id="fallback-candidate"
    ),
]


def _saved_value(saved: str | None, folder: Path, outside: Path) -> str | None:
    for marker, base in (("@folder/", folder), ("@outside/", outside)):
        if saved is not None and saved.startswith(marker):
            return str(base / saved.removeprefix(marker))
    return saved


@pytest.mark.parametrize("case", _RESOLUTION_CASES)
def test_resolve_active_model(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: _Case
) -> None:
    """Catches the three wrong resolutions, each failing its own case.

    An unknown id returning ``Unset`` fails the id cases, non-retired-first
    ordering the catalog-order case, a match by file name only the outside case.
    """
    folder = tmp_path / "models"
    folder.mkdir()
    outside = _model(tmp_path / "outside" / "other.gguf").parent
    for name in case.files:
        if name.endswith(":cut"):
            _ = _dense(folder / name.removesuffix(":cut"), cut=1)
        else:
            _ = _model(folder / name)
    rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    saved = _saved_value(case.saved, folder, outside)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        result = resolve_active_model(saved, rows)
    _LOG.info("resolution cases: %d", len(_RESOLUTION_CASES))
    assert _RESOLUTION_CASES
    match case.expected.partition(":"):
        case ("row", _, file_name):
            want = Resolved(next(row for row in rows if row.path.name == file_name))
            assert want.record.refusal == case.refusal
        case ("unset", _, _):
            want = Unset()
        case ("missing-entry", _, _):
            want = Missing(cast("str", saved), next(e for e in _TEST_CATALOG if e.id == saved))
        case _:
            want = Missing(cast("str", saved), None)
    assert result == want
    assert len(_messages(caplog, containing="names no listed model")) == case.warnings


@posix_only
def test_local_active_model_survives_respelled_folder(tmp_path: Path) -> None:
    """Catches a saved local path compared by spelling, not by file.

    Plain string equality fails the ``..`` leg, ``normcase(abspath)`` the alias
    leg, and a resolved saved value the link row (its target is outside).
    """
    folder = tmp_path / "Models"
    _ = _model(folder / "MyModel.gguf")
    target = _model(tmp_path / "outside" / "target.gguf")
    (folder / "linked.gguf").symlink_to(target)
    (tmp_path / "x").mkdir()
    (tmp_path / "alias").symlink_to(folder, target_is_directory=True)
    rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    local = {row.path.name: row for row in rows if row.config is None}
    mine, linked = Resolved(local["MyModel.gguf"]), Resolved(local["linked.gguf"])
    legs = {
        "dot-dot, doubled separator": (f"{tmp_path}/x/../Models//MyModel.gguf", mine),
        "folder alias": (str(tmp_path / "alias" / "MyModel.gguf"), mine),
        "link row": (str(linked.record.path), linked),
        "link target": (str(target), Missing(str(target), None)),
    }
    for label, (saved, expected) in legs.items():
        assert resolve_active_model(saved, rows) == expected, label
    _LOG.info("respelled legs: %d", len(legs))
    assert legs
    assert all(row.key == str(row.path) for row in local.values())


def _short_name(path: Path) -> str:
    """The path's 8.3 spelling; the path itself where the volume has none."""
    if sys.platform == "win32":
        buffer = ctypes.create_unicode_buffer(32768)
        if cast("int", ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer))):
            return cast("str", buffer.value)
    return str(path)


@pytest.mark.windows
@pytest.mark.skipif(sys.platform != "win32", reason="Windows path spellings")
def test_local_active_model_survives_windows_spellings(tmp_path: Path) -> None:
    """Catches a comparison without ``normcase`` or without ``samefile``.

    The upper-case leg needs ``normcase``, the 8.3 leg ``samefile``.
    """
    folder = tmp_path / "Models"
    _ = _model(folder / "MyModel.gguf")
    (tmp_path / "x").mkdir()
    rows = list_models(folder, _TEST_CATALOG, chat_format=None)
    mine = Resolved(next(row for row in rows if row.config is None))
    legs = {
        "dot-dot, doubled separator": f"{tmp_path}/x/../Models//MyModel.gguf",
        "upper case, forward slashes": str(folder).upper().replace("\\", "/") + "/MyModel.gguf",
    }
    short = _short_name(folder)
    if short != str(folder):
        legs["8.3 name"] = short + "\\MyModel.gguf"
    for label, saved in legs.items():
        assert resolve_active_model(saved, rows) == mine, label
    _LOG.info("respelled legs: %d", len(legs))
    assert legs
    assert mine.record.key == str(mine.record.path)
    if "8.3 name" not in legs:
        pytest.skip("8.3 names are off on this volume")


def _digests(folder: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.iterdir()
        if path.is_file()
    }


def test_remove_catalog_row_and_sidecar(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = tmp_path / "models"
    _ = _model(folder / "test-model-a.gguf")
    sidecar = folder / "test-model-a.gguf.verified.json"
    _ = sidecar.write_text("{}", encoding="utf-8")
    _ = _model(folder / "other.gguf")
    _ = _model(folder / "test-model-b.gguf")
    _ = (folder / "notes.txt").write_text("notes", encoding="utf-8")
    row = _by_key(list_models(folder, _TEST_CATALOG, chat_format=None))["test-model-a"]
    before = _digests(folder)
    with caplog.at_level(logging.INFO, logger="DocSummarizer"):
        remove_model(row, sidecar=sidecar)
    after = _digests(folder)
    assert not row.path.exists()
    assert not sidecar.exists()
    untouched = {name: digest for name, digest in before.items() if name in after}
    _LOG.info("untouched files: %d", len(untouched))
    assert len(untouched) == 3
    assert untouched == after
    assert len(_messages(caplog, containing="test-model-a.gguf")) == 1


@posix_only
def test_remove_symlink_row_keeps_target(tmp_path: Path) -> None:
    """Catches ``.resolve().unlink()``, which deletes the target and keeps the link."""
    folder = tmp_path / "models"
    folder.mkdir()
    target = _model(tmp_path / "outside" / "target.gguf")
    digest = _digests(target.parent)
    (folder / "linked.gguf").symlink_to(target)
    row = next(row for row in list_models(folder, _TEST_CATALOG, chat_format=None) if row.present)
    remove_model(row, sidecar=None)
    assert not (folder / "linked.gguf").is_symlink()
    assert _digests(target.parent) == digest


def test_remove_local_row_ignores_sidecar(tmp_path: Path) -> None:
    folder = tmp_path / "models"
    other = _model(folder / "other.gguf")
    sidecar = folder / "other.gguf.verified.json"
    _ = sidecar.write_text("{}", encoding="utf-8")
    row = _by_key(list_models(folder, _TEST_CATALOG, chat_format=None))[str(other.absolute())]
    remove_model(row, sidecar=sidecar)
    assert not other.exists()
    assert sidecar.read_text(encoding="utf-8") == "{}"


def test_remove_template_breach_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(non_thinking, "RENDER_TIMEOUT_S", 2.0)
    folder = tmp_path / "models"
    bomb = _model(folder / "bomb.gguf", chat_template="shape:loop")
    rows = _by_key(list_models(folder, _TEST_CATALOG, chat_format=render_fakes))
    breached = rows[str(bomb.absolute())]
    assert breached.refusal == "template_error"
    remove_model(breached, sidecar=None)
    relisted = _by_key(list_models(folder, _TEST_CATALOG, chat_format=render_fakes))
    assert str(bomb.absolute()) not in relisted
    assert not bomb.exists()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root deletes anything"
)
def test_remove_failure_changes_nothing(tmp_path: Path) -> None:
    """Catches deleting the record before the model file.

    The model's folder refuses the delete; the record sits in a folder that
    allows it, so only the order of the two deletes keeps the record.
    """
    folder = tmp_path / "models"
    model = _model(folder / "test-model-a.gguf")
    records = tmp_path / "records"
    records.mkdir()
    sidecar = records / "test-model-a.gguf.verified.json"
    _ = sidecar.write_text("{}", encoding="utf-8")
    row = _by_key(list_models(folder, _TEST_CATALOG, chat_format=None))["test-model-a"]
    folder.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            remove_model(row, sidecar=sidecar)
    finally:
        folder.chmod(0o700)
    assert model.exists()
    assert sidecar.exists()
