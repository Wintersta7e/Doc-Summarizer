# SPDX-License-Identifier: MIT
"""The pinned model catalog's shape, the derived size and the model record.

``test_catalog_shape`` catches an entry that cannot identify its bytes (a
missing hash, revision or size) or a default looked up as a second literal;
``test_size_gb_is_derived`` catches a size stored beside the byte count, which
drifts; ``test_size_display_is_rounded`` catches a display that prints the
exact quotient (``2.49728112 GB``); ``test_build_model_record`` catches a
record that reads an absent or damaged file as a model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import fields
from pathlib import Path

import pytest

from docsummarizer.model_files import resolve_models_dir
from docsummarizer.model_manager import (
    CATALOG,
    DEFAULT_MODEL,
    DEFAULT_MODEL_ID,
    ModelConfig,
    build_model_record,
)
from tests.gguf_writer import install_model, write_model_gguf

_LOG = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src" / "docsummarizer"
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_REPO_ID = re.compile(r"[^/\s]+/[^/\s]+")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LICENSES = {"Apache-2.0", "MIT"}


def test_catalog_shape() -> None:
    """Every entry pins its bytes; the default is a non-retired entry, looked up."""
    _LOG.info("catalog entries checked: %s", len(CATALOG))
    assert CATALOG

    ids = [entry.id for entry in CATALOG]
    filenames = [entry.filename for entry in CATALOG]
    assert len(set(ids)) == len(ids)
    assert len(set(filenames)) == len(filenames)
    for entry in CATALOG:
        assert _ID.fullmatch(entry.id), entry.id
        assert not entry.id.endswith(".gguf")
        assert entry.filename.endswith(".gguf")
        assert "/" not in entry.filename
        assert "\\" not in entry.filename
        assert _REPO_ID.fullmatch(entry.repo_id), entry.repo_id
        assert _REVISION.fullmatch(entry.revision), entry.revision
        assert _SHA256.fullmatch(entry.sha256), entry.sha256
        assert entry.size_bytes > 0
        assert entry.license in _LICENSES
        assert entry.n_ctx > 0
        assert entry.min_ram_gb > 0
        assert entry.peak_rss_mb > 0
        assert entry.min_vram_gb is None or entry.min_vram_gb > 0

    default = next(entry for entry in CATALOG if entry.id == DEFAULT_MODEL_ID)
    assert not default.retired
    assert DEFAULT_MODEL is default


def test_size_gb_is_derived() -> None:
    """``size_gb`` is the byte count in decimal GB, never a stored literal."""
    assert "size_gb" not in {field.name for field in fields(ModelConfig)}
    for entry in CATALOG:
        assert entry.size_gb == entry.size_bytes / 10**9

    sources = sorted(_SRC.rglob("*.py"))
    literals = [path for path in sources if "size_gb=" in path.read_text(encoding="utf-8")]
    _LOG.info("source files scanned: %s, size_gb= literals: %s", len(sources), literals)
    assert sources
    assert literals == []


def test_size_display_is_rounded() -> None:
    """Every QML size label shows one decimal (the CLI's prompt: tests/test_cli_download.py)."""
    qml = sorted((_SRC / "ui" / "qml" / "App").glob("*.qml"))
    uses = [
        (path.name, match.end())
        for path in qml
        for match in re.finditer(r"modelSizeGb", path.read_text(encoding="utf-8"))
    ]
    _LOG.info("qml files: %s, modelSizeGb uses: %s", len(qml), uses)
    assert uses
    for name, end in uses:
        text = (_SRC / "ui" / "qml" / "App" / name).read_text(encoding="utf-8")
        assert text[end:].startswith(".toFixed(1)"), name


def test_build_model_record(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An absent or damaged file carries no facts; a present one carries its header's."""
    absent = build_model_record(resolve_models_dir(None) / DEFAULT_MODEL.filename, DEFAULT_MODEL)
    assert absent.key == DEFAULT_MODEL_ID
    assert not absent.present
    assert absent.facts is None
    assert absent.refusal is None
    assert absent.size_bytes == DEFAULT_MODEL.size_bytes
    assert absent.name == DEFAULT_MODEL.name
    assert absent.license == DEFAULT_MODEL.license
    assert absent.render is None

    present = build_model_record(install_model(), DEFAULT_MODEL)
    assert present.present
    assert present.facts is not None
    assert present.facts.architecture == "qwen3"
    assert present.refusal is None
    assert present.key == DEFAULT_MODEL_ID
    assert present.config is DEFAULT_MODEL

    monkeypatch.chdir(tmp_path)
    local_path = write_model_gguf(Path("local-model.gguf"), name="Local Test Model")
    local = build_model_record(local_path, None)
    assert Path(local.key).is_absolute()
    assert local.key == str(tmp_path / "local-model.gguf")
    assert local.config is None
    assert local.name == "Local Test Model"
    assert local.size_bytes == (tmp_path / "local-model.gguf").stat().st_size
    assert local.license is None

    unnamed = build_model_record(write_model_gguf(tmp_path / "plain-file.gguf"), None)
    assert unnamed.name == "plain-file"

    cut = write_model_gguf(tmp_path / "cut.gguf")
    with cut.open("r+b") as stream:
        _ = stream.truncate(cut.stat().st_size - 1)
    damaged = build_model_record(cut, None)
    assert damaged.present
    assert damaged.facts is None
    assert damaged.refusal == "incomplete"
    assert damaged.name == "cut"


@pytest.mark.parametrize(
    ("header", "shown"),
    [
        ("Two\r\n\n Lines\tand\x00a\x1b[1mcolour\x7f", "Two Lines and a [1mcolour"),
        ("one\u2028two\u2029three\u0085four", "one two three four"),
        ("left\u202etfel\u2066 end", "left tfel end"),
        ("\n\t\x00\u202e ", "plain-file"),
        ("", "plain-file"),
        ("n" * 80, "n" * 80),
        ("n" * 81, "n" * 79 + "…"),
    ],
    ids=["controls", "separators", "overrides", "blank", "empty", "longest", "too-long"],
)
def test_local_model_name_is_one_short_line(tmp_path: Path, header: str, shown: str) -> None:
    """A local file's header names it in one short line, or its file name does.

    Mutation caught: the header's name used as it stands, or a name of nothing but
    control characters shown as an empty one.
    """
    record = build_model_record(write_model_gguf(tmp_path / "plain-file.gguf", name=header), None)
    assert record.name == shown


def test_long_file_name_is_capped_as_a_model_name(tmp_path: Path) -> None:
    """The fallback obeys the same cap; the key keeps the whole path."""
    path = write_model_gguf(tmp_path / f"{'f' * 120}.gguf")
    record = build_model_record(path, None)
    assert record.name == "f" * 79 + "…"
    assert record.key == str(path)
