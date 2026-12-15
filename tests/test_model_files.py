# SPDX-License-Identifier: MIT
"""The models folder: its listing, the saved model's resolution and Remove."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
from typing import TYPE_CHECKING

import pytest

from docsummarizer import non_thinking
from docsummarizer.model_files import list_models, resolve_models_dir
from docsummarizer.model_manager import CATALOG, ModelConfig, ModelRecord
from tests import render_fakes
from tests.gguf_writer import write_model_gguf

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
