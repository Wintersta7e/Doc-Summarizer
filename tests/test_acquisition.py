# SPDX-License-Identifier: MIT
"""Model file status and the verification sidecar.

``test_file_status_table`` catches presence passing for verified (a 17-byte
file counted as the model) and a sidecar trusted after the file changed under
it; ``test_file_status_never_hashes`` catches a status check that reads the
whole file; ``test_file_status_unreadable_is_not_missing`` catches a denied
``stat`` read as an absent file, which would offer a download over it;
``test_read_sidecar_rules`` catches an invalid sidecar (another file's, a
malformed hash, an unknown source) accepted as a record of this file's bytes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    ERROR_KINDS,
    LOADABLE_STATUSES,
    AcquisitionError,
    FileStatus,
    Sidecar,
    TransferProgress,
    file_status,
    partial_path,
    read_sidecar,
    sidecar_path,
)
from tests.acquisition_fakes import entry_for, payload

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_DATA = payload(4096)
_ENTRY = entry_for(_DATA)
_OTHER_SHA = "f" * 64


def _model(models: Path) -> Path:
    return models / _ENTRY.filename


def _write(models: Path) -> Path:
    path = _model(models)
    _ = path.write_bytes(_DATA)
    return path


def _arrange_partial(models: Path) -> None:
    part = partial_path(_ENTRY, models)
    part.parent.mkdir()
    _ = part.write_bytes(_DATA[:100])


def _arrange_current(models: Path, sha256: str) -> None:
    """A sidecar matching the file's stat, recording ``sha256`` as measured."""
    path = _write(models)
    st = path.stat()
    record = _valid_sidecar(size_bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=sha256)
    _ = sidecar_path(path).write_text(json.dumps(record), encoding="utf-8")


def _arrange_stale(models: Path) -> None:
    path = _model(models)
    _arrange_current(models, _ENTRY.sha256)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def _arrange_invalid(models: Path) -> None:
    _ = sidecar_path(_write(models)).write_bytes(b"{")


def _arrange_dangling(models: Path) -> None:
    try:
        _model(models).symlink_to(models / "gone.gguf")
    except OSError:
        pytest.skip("this platform cannot create a symlink here")


_ARRANGE: dict[str, Callable[[Path], object]] = {
    "missing": lambda _models: None,
    "partial-only": _arrange_partial,
    "current-match": lambda models: _arrange_current(models, _ENTRY.sha256),
    "17-byte": lambda models: _model(models).write_bytes(b"x" * 17),
    "current-mismatch": lambda models: _arrange_current(models, _OTHER_SHA),
    "no-sidecar": _write,
    "stale-mtime": _arrange_stale,
    "invalid-sidecar": _arrange_invalid,
    "local": _write,
    "local-absent": lambda _models: None,
    "dangling-link": _arrange_dangling,
}
_LOCAL_ROWS = {"local", "local-absent"}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("missing", "missing"),
        ("partial-only", "partial"),
        ("current-match", "verified"),
        ("17-byte", "damaged"),
        ("current-mismatch", "damaged"),
        ("no-sidecar", "unchecked"),
        ("stale-mtime", "unchecked"),
        ("invalid-sidecar", "unchecked"),
        ("local", "imported"),
        ("local-absent", "missing"),
        ("dangling-link", "damaged"),
    ],
)
def test_file_status_table(tmp_path: Path, row: str, expected: FileStatus) -> None:
    models = tmp_path / "models"
    models.mkdir()
    _ = _ARRANGE[row](models)
    entry = None if row in _LOCAL_ROWS else _ENTRY
    status = file_status(models, entry, _model(models))
    _LOG.info("%s -> %s", row, status)
    assert status == expected, f"{row} -> {status}"


def test_file_status_never_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = payload(2 * 1024 * 1024, seed=1)
    entry = entry_for(data)
    path = tmp_path / entry.filename
    _ = path.write_bytes(data)

    def _no_hash(*_args: object, **_kwargs: object) -> object:
        msg = "file_status hashed the file"
        raise AssertionError(msg)

    monkeypatch.setattr(hashlib, "sha256", _no_hash)
    assert file_status(tmp_path, entry, path) == "unchecked"


def test_file_status_unreadable_is_not_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _deny(self: Path) -> os.stat_result:
        raise PermissionError(13, "denied", str(self))

    monkeypatch.setattr(Path, "lstat", _deny)
    with pytest.raises(PermissionError):
        _ = file_status(tmp_path, _ENTRY, _model(tmp_path))


def _valid_sidecar(**changes: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "filename": _ENTRY.filename,
        "size_bytes": len(_DATA),
        "mtime_ns": 1,
        "sha256": _ENTRY.sha256,
        "source": "download",
        "hashed_at": "2026-01-02T03:04:05Z",
    }
    fields.update(changes)
    return fields


def test_read_sidecar_rules(tmp_path: Path) -> None:
    path = tmp_path / _ENTRY.filename
    side = sidecar_path(path)
    _ = side.write_text(json.dumps(_valid_sidecar(future_key=[1, 2])), encoding="utf-8")
    assert read_sidecar(path) == Sidecar(
        filename=_ENTRY.filename,
        size_bytes=len(_DATA),
        mtime_ns=1,
        sha256=_ENTRY.sha256,
        source="download",
        hashed_at="2026-01-02T03:04:05Z",
    )
    invalid: dict[str, bytes | None] = {
        "absent": None,
        "not-json": b"{",
        "not-an-object": b"[]",
        "wrong-type": json.dumps(_valid_sidecar(size_bytes="4096")).encode(),
        "bool-as-int": json.dumps(_valid_sidecar(mtime_ns=True)).encode(),
        "upper-hex": json.dumps(_valid_sidecar(sha256=_ENTRY.sha256.upper())).encode(),
        "short-hex": json.dumps(_valid_sidecar(sha256="ab" * 31)).encode(),
        "unknown-source": json.dumps(_valid_sidecar(source="cloud")).encode(),
        "other-file": json.dumps(_valid_sidecar(filename="other.gguf")).encode(),
    }
    for shape, raw in invalid.items():
        side.unlink(missing_ok=True)
        if raw is not None:
            _ = side.write_bytes(raw)
        assert read_sidecar(path) is None, shape
    _LOG.info("sidecar shapes checked: %d", len(invalid) + 1)
    assert len(invalid) + 1 == 10


def test_error_kinds_name_every_failure() -> None:
    kinds = (
        "network",
        "http",
        "size",
        "hash",
        "offline",
        "disk",
        "folder",
        "locked",
        "in_use",
        "source",
        "incompatible",
        "exists",
        "tls",
        "unreachable",
        "busy",
    )
    for kind in kinds:
        assert kind in ERROR_KINDS, kind
    _LOG.info("error kinds: %d", len(ERROR_KINDS))
    assert len(ERROR_KINDS) == len(kinds) == 15
    assert {"verified", "imported"} == LOADABLE_STATUSES
    progress = TransferProgress(1, 2, 0.0, None)
    assert progress.attempt == 1
    assert progress.retry_in_seconds is None
    tls = AcquisitionError("tls", "clock")
    assert (tls.kind, tls.reason, str(tls)) == ("tls", "clock", "tls: clock")
    assert (AcquisitionError("disk").reason, str(AcquisitionError("disk"))) == ("", "disk")


def test_catalog_entries_satisfy_the_protocol() -> None:
    entry: ModelConfig = entry_for(_DATA)
    assert partial_path(entry, Path("m")) == Path("m") / ".partial" / f"{entry.sha256}.part"


def test_acquisition_never_reads_settings() -> None:
    source = Path(acquisition.__file__).read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
            imported.update(f"{node.module}.{alias.name}" for alias in node.names)
    _LOG.info("acquisition imports %d names: %s", len(imported), sorted(imported))
    assert imported
    assert not {"settings", "docsummarizer.settings"} & imported
