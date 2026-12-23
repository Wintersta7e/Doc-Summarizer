# SPDX-License-Identifier: MIT
"""Model file status, the verification sidecar, Verify and the load gate.

``test_file_status_table`` catches presence passing for verified (a 17-byte
file counted as the model) and a sidecar trusted after the file changed under
it; ``test_file_status_never_hashes`` catches a status check that reads the
whole file; ``test_file_status_unreadable_is_not_missing`` catches a denied
``stat`` read as an absent file, which would offer a download over it;
``test_read_sidecar_rules`` catches an invalid sidecar (another file's, a
malformed hash, an unknown source) accepted as a record of this file's bytes.
``test_load_gate_backfills_v20_file_once`` catches a file from before sidecars
re-hashed at every launch; ``test_interrupted_hash_writes_no_sidecar`` catches
a sidecar recorded for a hash that never finished or a file that changed under
it; ``test_symlinked_catalog_file_gets_its_sidecar_beside_the_link`` catches a
write through a link into the folder it points at.

Repair: ``test_repair_resumes_a_smaller_download`` catches the app's own
interrupted download fetched again from zero;
``test_repair_never_adopts_a_symlink_or_a_foreign_file`` catches a link or a
file the app did not download, whatever an unsigned record beside it says,
moved into the part and appended to;
``test_swap_refused_keeps_part_and_completes_without_a_connection`` catches a
refused replace that loses the verified part;
``test_a_stale_record_that_stays_does_not_stop_repair`` and
``test_an_os_error_is_named`` catch a bare ``OSError``, which no caller expects;
``test_a_refused_write_is_denied`` and ``test_a_read_only_folder_is_not_in_use``
catch a folder without write permission reported as missing, or as a file
another program holds open.

Import: ``test_import_table`` catches a copy made before the source is
inspected and a local copy placed without inspecting the copy;
``test_import_never_takes_a_catalog_name`` catches an unpinned file placed
under a catalog filename, where the hash check would brand the model damaged;
``test_import_cancel_and_failures_delete_the_copy`` and
``test_import_sweeps_only_unlocked_leftovers`` catch a copy left in
``.partial`` or one deleted under a running import;
``test_a_taken_name_is_refused_before_the_copy`` catches gigabytes copied before
the name is looked at, and another model called the same one.

``test_writes_stay_in_app_data_and_models_dir`` catches a write under the
user's home (a hub cache) or into the models folder used before a change.
"""

from __future__ import annotations

import ast
import errno
import functools
import hashlib
import itertools
import json
import logging
import os
import re
import shutil
import socket
from pathlib import Path
from typing import IO, TYPE_CHECKING, NamedTuple, NoReturn, Self, cast

import pytest
from PySide6.QtGui import QGuiApplication

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    ERROR_KINDS,
    LOADABLE_STATUSES,
    AcquisitionCancelledError,
    AcquisitionError,
    FileStatus,
    Sidecar,
    TransferProgress,
    adopt_interrupted,
    delete_partial,
    download,
    file_status,
    import_file,
    load_gate,
    partial_path,
    read_sidecar,
    sidecar_path,
    swap_in,
    verify,
)
from docsummarizer.gguf import IncompatibleModelError
from tests.acquisition_fakes import (
    FakeHub,
    entry_for,
    payload,
    refuse_connections,
    run_child,
    signed,
    snapshot,
)
from tests.acquisition_support import (
    ModelsRoot,
    items_of,
    make_bridge,
    model_bytes,
    model_entry,
    screen_view,
    shown_texts,
)
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_DATA = payload(4096)
_ENTRY = entry_for(_DATA)
_OTHER_SHA = "f" * 64
_MIB = 1024 * 1024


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
    _ = sidecar_path(path).write_text(json.dumps(signed(record)), encoding="utf-8")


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
    _ = side.write_text(json.dumps(signed(_valid_sidecar(future_key=[1, 2]))), encoding="utf-8")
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
        "wrong-type": json.dumps(signed(_valid_sidecar(size_bytes="4096"))).encode(),
        "bool-as-int": json.dumps(signed(_valid_sidecar(mtime_ns=True))).encode(),
        "upper-hex": json.dumps(signed(_valid_sidecar(sha256=_ENTRY.sha256.upper()))).encode(),
        "short-hex": json.dumps(signed(_valid_sidecar(sha256="ab" * 31))).encode(),
        "unknown-source": json.dumps(signed(_valid_sidecar(source="cloud"))).encode(),
        "other-file": json.dumps(signed(_valid_sidecar(filename="other.gguf"))).encode(),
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


def test_a_refused_record_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    path = _write(models)
    written = acquisition._write_sidecar(path, sha256=_ENTRY.sha256, source="download")
    assert sorted(p.name for p in models.iterdir()) == [path.name, sidecar_path(path).name]
    assert read_sidecar(path) == written
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", written.hashed_at)

    def _fail(*_args: object) -> NoReturn:
        raise OSError(28, "no space left")

    monkeypatch.setattr(os, "replace", _fail)
    newer = acquisition._write_sidecar(path, sha256=_OTHER_SHA, source="existing")
    assert not sidecar_path(path).exists()  # it named another hash for the same file
    assert read_sidecar(path) == newer
    assert not list(models.glob(".sidecar-*"))


def test_a_refused_record_spares_an_older_one_that_says_the_same(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a good model hashed again at every start until the disk has room."""
    path = _write(tmp_path)
    assert verify(_ENTRY, path, tmp_path) == "verified"
    first = path.stat()

    def full(*_args: object) -> NoReturn:
        raise OSError(errno.ENOSPC, "no space left")

    def after_a_restart() -> str:
        monkeypatch.setattr(acquisition, "_session_records", {})
        return file_status(tmp_path, _ENTRY, path)

    monkeypatch.setattr(acquisition, "_replace_text", full)
    assert verify(_ENTRY, path, tmp_path) == "verified"
    assert after_a_restart() == "verified"

    os.utime(path, ns=(first.st_atime_ns, first.st_mtime_ns + 2_000_000_000))
    assert verify(_ENTRY, path, tmp_path) == "verified"
    assert not sidecar_path(path).exists()  # it spoke for another time
    assert after_a_restart() == "unchecked"


def _spy_hashes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record every full hash; the real one still runs."""
    hashed: list[Path] = []
    real = acquisition._hash_file

    def spy(
        path: Path, *, total: int, on_progress: Callable[[TransferProgress], None] | None
    ) -> str:
        hashed.append(path)
        return real(path, total=total, on_progress=on_progress)

    monkeypatch.setattr(acquisition, "_hash_file", spy)
    return hashed


def _sidecar_keys(path: Path) -> list[str]:
    loaded = cast("object", json.loads(sidecar_path(path).read_text(encoding="utf-8")))
    assert isinstance(loaded, dict)
    return sorted(str(key) for key in cast("dict[object, object]", loaded))


def test_verify_is_network_free(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attempts = refuse_connections(monkeypatch)
    with pytest.raises(OSError, match="a connection was attempted"):
        _ = socket.getaddrinfo("example.invalid", 443)
    attempts.clear()
    good = tmp_path / "good"
    good.mkdir()
    assert verify(_ENTRY, _write(good), good) == "verified"
    _LOG.info("verified: connections=%d", len(attempts))
    bad = tmp_path / "bad"
    bad.mkdir()
    wrong = payload(len(_DATA), seed=9)
    path = _model(bad)
    _ = path.write_bytes(wrong)
    assert verify(_ENTRY, path, bad) == "damaged"
    recorded = read_sidecar(path)
    assert recorded is not None
    assert recorded.sha256 == hashlib.sha256(wrong).hexdigest() != _ENTRY.sha256
    _LOG.info("damaged: connections=%d", len(attempts))
    assert attempts == []


def test_verify_records_the_measured_hash_and_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for row, source in (("current-match", "download"), ("stale-mtime", "existing")):
        models = tmp_path / row
        models.mkdir()
        _ = _ARRANGE[row](models)
        path = _model(models)
        assert verify(_ENTRY, path, models) == "verified", row
        recorded = read_sidecar(path)
        st = path.stat()
        assert recorded is not None
        _LOG.info("%s -> source %s", row, recorded.source)
        assert (recorded.sha256, recorded.source) == (_ENTRY.sha256, source), row
        assert (recorded.size_bytes, recorded.mtime_ns) == (st.st_size, st.st_mtime_ns), row
    hashed = _spy_hashes(monkeypatch)
    short = tmp_path / "short"
    short.mkdir()
    assert verify(_ENTRY, _model(short), short) == "missing"
    _ = _ARRANGE["17-byte"](short)
    assert verify(_ENTRY, _model(short), short) == "damaged"
    assert hashed == []
    assert not sidecar_path(_model(short)).exists()


def test_hash_progress_is_throttled_and_never_fails_the_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    data = payload(5 * _MIB, seed=3)
    entry = entry_for(data)
    path = tmp_path / entry.filename
    _ = path.write_bytes(data)
    ticks = itertools.count()
    # 40 ms per clock read: one read at the start, one per 1 MiB block, one at the end.
    monkeypatch.setattr(acquisition, "_now", lambda: next(ticks) * 0.04)
    reports: list[TransferProgress] = []
    assert verify(entry, path, tmp_path, on_progress=reports.append) == "verified"
    _LOG.info("progress reports at %s bytes", [r.bytes_done for r in reports])
    assert [r.bytes_done for r in reports] == [1 * _MIB, 4 * _MIB, 5 * _MIB]
    assert {r.bytes_total for r in reports} == {5 * _MIB}
    assert reports[-1].eta_seconds == 0.0

    def _broken(_progress: TransferProgress) -> None:
        msg = "consumer bug"
        raise RuntimeError(msg)

    sidecar_path(path).unlink()
    with caplog.at_level(logging.DEBUG, logger="DocSummarizer"):
        assert verify(entry, path, tmp_path, on_progress=_broken) == "verified"
    assert any(r.exc_info and "consumer bug" in str(r.exc_info[1]) for r in caplog.records)


def test_load_gate_backfills_v20_file_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    models.mkdir()
    path = _write(models)
    cache = models / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    _ = (cache / f"{_ENTRY.filename}.metadata").write_text("0" * 40 + "\netag\n1.0\n")
    _ = (cache / f"{_ENTRY.filename}.lock").write_bytes(b"")
    cache_before = snapshot(models / ".cache")
    attempts = refuse_connections(monkeypatch)
    hashed = _spy_hashes(monkeypatch)
    status_before = file_status(models, _ENTRY, path)
    _LOG.info("read: status %s, sidecar %s", status_before, sidecar_path(path).exists())
    assert status_before == "unchecked"
    verifying: list[str] = []
    gates = [load_gate(_ENTRY, path, models, on_verifying=lambda: verifying.append("first"))]
    first = len(hashed)
    gates.append(load_gate(_ENTRY, path, models, on_verifying=lambda: verifying.append("second")))
    second = len(hashed) - first
    _LOG.info("hashes=%d then hashes=%d, connections=%d", first, second, len(attempts))
    assert (gates, first, second, verifying) == (["verified", "verified"], 1, 0, ["first"])
    recorded = read_sidecar(path)
    _LOG.info("wrote %s with keys %s", sidecar_path(path).name, _sidecar_keys(path))
    assert recorded is not None
    assert recorded.source == "existing"
    assert snapshot(models / ".cache") == cache_before
    assert attempts == []


def test_interrupted_hash_writes_no_sidecar(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    data = payload(3 * _MIB, seed=2)
    entry = entry_for(data)
    path = models / entry.filename
    _ = path.write_bytes(data)
    calls: list[int] = []

    def _interrupt(progress: TransferProgress) -> None:
        calls.append(progress.bytes_done)
        if len(calls) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _ = verify(entry, path, models, on_progress=_interrupt)
    _LOG.info("interrupted after reports at %s bytes", calls)
    assert not sidecar_path(path).exists()

    def _cancel(progress: TransferProgress) -> None:
        calls.append(progress.bytes_done)
        raise AcquisitionCancelledError

    calls.clear()
    assert verify(entry, path, models, on_progress=_cancel) == "unchecked"
    assert calls == [_MIB]
    assert [p.name for p in models.iterdir()] == [path.name]

    def _touch(_progress: TransferProgress) -> None:
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))

    assert verify(entry, path, models, on_progress=_touch) == "unchecked"
    assert [p.name for p in models.iterdir()] == [path.name]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("local", "imported"),
        ("missing", "missing"),
        ("partial-only", "partial"),
        ("17-byte", "damaged"),
    ],
)
def test_load_gate_never_hashes_a_local_or_unbuildable_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, expected: FileStatus
) -> None:
    hashed = _spy_hashes(monkeypatch)
    _ = _ARRANGE[row](tmp_path)
    entry = None if row in _LOCAL_ROWS else _ENTRY
    verifying: list[str] = []
    path = _model(tmp_path)
    status = load_gate(entry, path, tmp_path, on_verifying=lambda: verifying.append(row))
    _LOG.info("%s -> %s, hashes=%d", row, status, len(hashed))
    assert (status, hashed, verifying) == (expected, [], [])
    assert not sidecar_path(path).exists()


def test_symlinked_catalog_file_gets_its_sidecar_beside_the_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = elsewhere / "stored.gguf"
    _ = target.write_bytes(_DATA)
    models = tmp_path / "models"
    models.mkdir()
    link = _model(models)
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this platform cannot create a symlink here")
    elsewhere_before = snapshot(elsewhere)
    hashed = _spy_hashes(monkeypatch)
    assert load_gate(_ENTRY, link, models) == "verified"
    _LOG.info("models holds %s", sorted(p.name for p in models.iterdir()))
    assert hashed == [link]
    assert sorted(p.name for p in models.iterdir()) == [link.name, sidecar_path(link).name]
    assert snapshot(elsewhere) == elsewhere_before
    assert list(elsewhere_before) == [target.name]
    assert file_status(models, _ENTRY, link) == "verified"


_REPAIR = payload(_MIB, seed=7)
_REPAIR_ENTRY = entry_for(_REPAIR)
_PREFIX = 17


def _serve(monkeypatch: pytest.MonkeyPatch, hub: FakeHub) -> None:
    """Point downloads at ``hub``, past any proxy the host environment names."""
    monkeypatch.setenv("HF_ENDPOINT", hub.url)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("all_proxy", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def _repair_files() -> dict[str, bytes]:
    return {f"{_REPAIR_ENTRY.repo_id}/{_REPAIR_ENTRY.filename}": _REPAIR}


def _with_sidecar(path: Path, source: str) -> None:
    """A stale sidecar beside ``path`` naming ``source``: what an interrupted copy leaves."""
    record = signed(_valid_sidecar(source=source))
    _ = sidecar_path(path).write_text(json.dumps(record), encoding="utf-8")


def _unlocked_files(root: Path) -> dict[str, tuple[bytes, int]]:
    """``snapshot`` without the part lock files, which any locked step leaves behind."""
    return {name: data for name, data in snapshot(root).items() if not name.endswith(".lock")}


def _fetch_repair(models: Path) -> Path:
    return download(_REPAIR_ENTRY, models, on_progress=lambda _p: None, should_cancel=lambda: False)


def test_repair_resumes_a_smaller_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = tmp_path / "models"
    models.mkdir()
    dest = models / _REPAIR_ENTRY.filename
    _ = dest.write_bytes(_REPAIR[:_PREFIX])
    _with_sidecar(dest, "download")
    assert adopt_interrupted(_REPAIR_ENTRY, models, dest)
    part = partial_path(_REPAIR_ENTRY, models)
    assert not dest.exists()
    assert not sidecar_path(dest).exists()
    assert part.stat().st_size == _PREFIX
    with FakeHub(_repair_files()) as hub:
        _serve(monkeypatch, hub)
        result = _fetch_repair(models)
    ranges = [headers.get("range") for _, headers in hub.requests]
    _LOG.info("Range headers: %s", ranges)
    assert ranges == [f"bytes={_PREFIX}-"]
    assert result == dest
    assert file_status(models, _REPAIR_ENTRY, dest) == "verified"


def _arrange_unadoptable(case: str, models: Path, elsewhere: Path) -> Path:
    """A 17-byte prefix at the model's name that Repair must not adopt."""
    dest = models / _REPAIR_ENTRY.filename
    if case == "symlink":
        target = elsewhere / "stored.gguf"
        _ = target.write_bytes(_REPAIR[:_PREFIX])
        try:
            dest.symlink_to(target)
        except OSError:
            pytest.skip("this platform cannot create a symlink here")
        _with_sidecar(dest, "download")
        return dest
    _ = dest.write_bytes(_REPAIR[:_PREFIX])
    if case == "existing-sidecar":
        _with_sidecar(dest, "existing")
    if case == "foreign-sidecar":
        record = json.dumps(_valid_sidecar(source="download"))
        _ = sidecar_path(dest).write_text(record, encoding="utf-8")
    return dest


@pytest.mark.parametrize("case", ["symlink", "no-sidecar", "existing-sidecar", "foreign-sidecar"])
def test_repair_never_adopts_a_symlink_or_a_foreign_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Catches a link renamed into the part, which the resume then appends through."""
    models = tmp_path / "models"
    models.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    dest = _arrange_unadoptable(case, models, elsewhere)
    before, elsewhere_before = _unlocked_files(models), snapshot(elsewhere)
    assert not adopt_interrupted(_REPAIR_ENTRY, models, dest)
    assert (_unlocked_files(models), snapshot(elsewhere)) == (before, elsewhere_before)
    with FakeHub(_repair_files()) as hub:
        _serve(monkeypatch, hub)
        result = _fetch_repair(models)
    ranges = [headers.get("range") for _, headers in hub.requests]
    _LOG.info("%s: Range headers %s", case, ranges)
    assert ranges == [None]
    assert result == partial_path(_REPAIR_ENTRY, models)
    assert dest.read_bytes() == _REPAIR[:_PREFIX]
    assert swap_in(_REPAIR_ENTRY, models) == dest
    assert file_status(models, _REPAIR_ENTRY, dest) == "verified"
    assert not dest.is_symlink()
    assert snapshot(elsewhere) == elsewhere_before


def _refuse_replace(error: OSError) -> Callable[..., NoReturn]:
    def refuse(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    return refuse


def test_swap_refused_keeps_part_and_completes_without_a_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    dest = models / _REPAIR_ENTRY.filename
    old = payload(_MIB, seed=8)
    _ = dest.write_bytes(old)
    part = partial_path(_REPAIR_ENTRY, models)
    part.parent.mkdir()
    _ = part.write_bytes(_REPAIR)
    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", _refuse_replace(PermissionError(errno.EACCES, "in use")))
        with pytest.raises(AcquisitionError) as refused:
            _ = swap_in(_REPAIR_ENTRY, models)
    _LOG.info("refused swap -> %s", refused.value.kind)
    assert refused.value.kind == "in_use"
    assert (part.read_bytes(), dest.read_bytes()) == (_REPAIR, old)
    attempts = refuse_connections(monkeypatch)
    assert _fetch_repair(models) == part
    _LOG.info("connections on the second click: %s", attempts)
    assert attempts == []
    assert swap_in(_REPAIR_ENTRY, models) == dest
    assert file_status(models, _REPAIR_ENTRY, dest) == "verified"
    assert not part.exists()


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("no-part", "hash"),
        ("short-part", "hash"),
        ("swap-io", "folder"),
        ("adopt-in-use", "in_use"),
    ],
)
def test_repair_failures_touch_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, expected: str
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    dest = models / _REPAIR_ENTRY.filename
    _ = dest.write_bytes(_REPAIR[:_PREFIX])
    _with_sidecar(dest, "download")
    part = partial_path(_REPAIR_ENTRY, models)
    part.parent.mkdir()
    if row in {"short-part", "swap-io"}:
        _ = part.write_bytes(_REPAIR if row == "swap-io" else _REPAIR[:-1])
    before = _unlocked_files(models)
    if row == "swap-io":
        monkeypatch.setattr(os, "replace", _refuse_replace(OSError(errno.EIO, "")))
    elif row == "adopt-in-use":
        monkeypatch.setattr(os, "replace", _refuse_replace(PermissionError(errno.EACCES, "")))
    step: Callable[[], object] = functools.partial(swap_in, _REPAIR_ENTRY, models)
    if row == "adopt-in-use":
        step = functools.partial(adopt_interrupted, _REPAIR_ENTRY, models, dest)
    with pytest.raises(AcquisitionError) as failure:
        _ = step()
    _LOG.info("%s -> %s", row, failure.value.kind)
    assert failure.value.kind == expected
    assert _unlocked_files(models) == before


def _refuse_unlink(monkeypatch: pytest.MonkeyPatch, pattern: str, code: int) -> list[str]:
    """Make deleting any file named like ``pattern`` fail with ``code``; return the names asked."""
    real_unlink = Path.unlink
    refused: list[str] = []

    def unlink(path: Path, *, missing_ok: bool = False) -> None:
        if path.match(pattern):
            refused.append(path.name)
            raise OSError(code, "refused")
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    return refused


def test_a_stale_record_that_stays_does_not_stop_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    dest = models / _REPAIR_ENTRY.filename
    _ = dest.write_bytes(_REPAIR[:_PREFIX])
    _with_sidecar(dest, "download")
    refused = _refuse_unlink(monkeypatch, "*.verified.json", errno.EACCES)
    assert adopt_interrupted(_REPAIR_ENTRY, models, dest)
    assert refused == [sidecar_path(dest).name]
    assert not dest.exists()
    part = partial_path(_REPAIR_ENTRY, models)
    assert part.read_bytes() == _REPAIR[:_PREFIX]
    # The record left behind vouches for no file that comes to that name.
    _ = part.write_bytes(_REPAIR)
    _ = shutil.copyfile(part, dest)
    assert file_status(models, _REPAIR_ENTRY, dest) == "unchecked"


def _no_usage(_path: object) -> NoReturn:
    raise OSError(errno.EIO, "")


def _unreadable(_path: Path) -> NoReturn:
    raise OSError(errno.EIO, "")


def _failing_step(row: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> object:
    """Run the step ``row`` names while the system refuses one file operation inside it."""
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    part = partial_path(_REPAIR_ENTRY, models)
    part.parent.mkdir()
    if row == "adopt-stat":
        dest = models / _REPAIR_ENTRY.filename
        real_lstat = Path.lstat

        def lstat(path: Path) -> os.stat_result:
            return _unreadable(path) if path == dest else real_lstat(path)

        monkeypatch.setattr(Path, "lstat", lstat)
        return adopt_interrupted(_REPAIR_ENTRY, models, dest)
    if row in {"download-space", "import-space"}:
        monkeypatch.setattr(shutil, "disk_usage", _no_usage)
    if row in {"download-space", "wrong-part", "oversized-part"}:
        extra = {"download-space": -1, "wrong-part": 0, "oversized-part": 1}[row]
        _ = part.write_bytes(bytes(len(_REPAIR) + extra))
        _ = _refuse_unlink(monkeypatch, "*.part", errno.EACCES)
        return _fetch_repair(models)
    if row == "delete-part":
        _ = _refuse_unlink(monkeypatch, "*.part", errno.EACCES)
        return delete_partial(_REPAIR_ENTRY, models)
    return _import(source, models, _unreadable if row == "import-read" else lambda _path: None)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("adopt-stat", "folder"),
        ("download-space", "folder"),
        ("wrong-part", "folder: denied"),
        ("oversized-part", "folder: denied"),
        ("delete-part", "folder: denied"),
        ("import-space", "folder"),
        ("import-read", "source"),
    ],
)
def test_an_os_error_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, expected: str
) -> None:
    attempts = refuse_connections(monkeypatch)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with pytest.raises(AcquisitionError) as refused:
        _ = _failing_step(row, tmp_path, monkeypatch)
    _LOG.info("%s -> %s", row, refused.value)
    assert str(refused.value) == expected
    assert attempts == []


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (errno.EACCES, "denied"),
        (errno.EPERM, "denied"),
        (errno.EROFS, "denied"),
        (errno.EIO, ""),
    ],
)
def test_a_refused_write_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, reason: str
) -> None:
    """A read-only volume refuses the clean-up too; that must not hide the reason."""
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    real_mkdir = Path.mkdir

    def mkdir(
        path: Path, mode: int = 0o777, *, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path.name == ".partial":
            raise OSError(code, "refused")
        real_mkdir(path, mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    refused_deletes = _refuse_unlink(monkeypatch, "import-*", code)
    with pytest.raises(AcquisitionError) as refused:
        _ = _import(source, models, lambda _path: None)
    assert (refused.value.kind, refused.value.reason) == ("folder", reason)
    assert len(refused_deletes) == 1


@pytest.mark.parametrize("step", ["swap", "adopt"])
def test_a_read_only_folder_is_not_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    dest = models / _REPAIR_ENTRY.filename
    _ = dest.write_bytes(_REPAIR[:_PREFIX])
    _with_sidecar(dest, "download")
    part = partial_path(_REPAIR_ENTRY, models)
    part.parent.mkdir()
    if step == "swap":
        _ = part.write_bytes(_REPAIR)
    monkeypatch.setattr(os, "replace", _refuse_replace(PermissionError(errno.EACCES, "denied")))
    move: Callable[[], object] = functools.partial(swap_in, _REPAIR_ENTRY, models)
    if step == "adopt":
        move = functools.partial(adopt_interrupted, _REPAIR_ENTRY, models, dest)
    asked: list[tuple[Path, int]] = []

    def access(path: Path, mode: int) -> bool:
        asked.append((path, mode))
        return len(asked) == 1  # writable the first time, read-only the second

    monkeypatch.setattr(os, "access", access)
    with pytest.raises(AcquisitionError) as held:
        _ = move()
    with pytest.raises(AcquisitionError) as refused:
        _ = move()
    assert (str(held.value), str(refused.value)) == ("in_use", "folder: denied")
    assert asked == [(models, os.W_OK)] * 2


_IMPORT = payload(3 * _MIB, seed=11)
_IMPORT_ENTRY = entry_for(_IMPORT)
_LOCAL = payload(4096, seed=12)
_IMPORT_COPY = re.compile(r"import-[0-9a-f]{32}\.part")

# One inspector call: the path, whether the destination existed, the import copies present.
_Call = tuple[Path, bool, list[str]]


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


def _arrange_import(tmp_path: Path, name: str, data: bytes) -> tuple[Path, Path]:
    """An empty models folder and the user's file ``name`` in a folder of its own."""
    models = tmp_path / "models"
    models.mkdir()
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    source = incoming / name
    _ = source.write_bytes(data)
    return models, source


def _inspector(
    models: Path, dest: Path, *, fail_on: int = 0
) -> tuple[Callable[[Path], None], list[_Call]]:
    """A fake inspector that records each call and refuses the ``fail_on``-th file."""
    calls: list[_Call] = []

    def inspect(path: Path) -> None:
        copies = sorted(p.name for p in (models / ".partial").glob("import-*.part"))
        calls.append((path, dest.exists(), copies))
        if len(calls) == fail_on:
            reason = "not_gguf"
            raise IncompatibleModelError(reason)

    return inspect, calls


def _import(
    source: Path,
    models: Path,
    inspect: Callable[[Path], None],
    catalog: Sequence[ModelConfig] = (_IMPORT_ENTRY,),
) -> tuple[Path, ModelConfig | None]:
    return import_file(
        source,
        models,
        catalog,
        inspect=inspect,
        on_progress=lambda _p: None,
        should_cancel=lambda: False,
    )


def _import_leftovers(models: Path) -> list[str]:
    return sorted(p.name for p in (models / ".partial").glob("import-*"))


def _pin_match_row(tmp_path: Path) -> str:
    models, source = _arrange_import(tmp_path, "copied-elsewhere.gguf", _IMPORT)
    before = snapshot(source.parent)
    dest = models / _IMPORT_ENTRY.filename
    inspect, calls = _inspector(models, dest)
    result = _import(source, models, inspect)
    assert result == (dest, _IMPORT_ENTRY)
    assert file_status(models, _IMPORT_ENTRY, dest) == "verified"
    sidecar = read_sidecar(dest)
    assert sidecar is not None
    assert sidecar.source == "import"
    assert snapshot(source.parent) == before
    assert [path for path, _, _ in calls] == [source]
    assert _import_leftovers(models) == []
    return f"{result[0].name}, inspected {[path.name for path, _, _ in calls]}"


def _non_match_row(tmp_path: Path) -> str:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    before = snapshot(source.parent)
    dest = models / source.name
    inspect, calls = _inspector(models, dest)
    result = _import(source, models, inspect)
    assert result == (dest, None)
    assert file_status(models, None, dest) == "imported"
    assert not sidecar_path(dest).exists()
    assert dest.read_bytes() == _LOCAL
    assert snapshot(source.parent) == before
    assert len(calls) == 2
    (first, first_dest, _), (second, second_dest, _) = calls
    assert first == source
    assert second.parent == models / ".partial"
    assert _IMPORT_COPY.fullmatch(second.name)
    assert (first_dest, second_dest) == (False, False)
    assert _import_leftovers(models) == []
    return f"{result[0].name}, inspected {[path.name for path, _, _ in calls]}"


def _incompatible_row(tmp_path: Path) -> str:
    """Catches a copy made before the source is inspected."""
    models, source = _arrange_import(tmp_path, "broken.gguf", _LOCAL)
    inspect, calls = _inspector(models, models / source.name, fail_on=1)
    with pytest.raises(AcquisitionError) as refused:
        _ = _import(source, models, inspect)
    assert (refused.value.kind, refused.value.reason) == ("incompatible", "not_gguf")
    assert [(path, copies) for path, _, copies in calls] == [(source, [])]
    assert list(models.iterdir()) == []
    return f"{refused.value}, inspected {[path.name for path, _, _ in calls]}"


def _local_exists_row(tmp_path: Path) -> str:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    _ = (models / source.name).write_bytes(payload(100, seed=13))
    before = snapshot(models)
    inspect, calls = _inspector(models, models / source.name)
    with pytest.raises(AcquisitionError) as refused:
        _ = _import(source, models, inspect)
    assert (refused.value.kind, refused.value.reason) == ("exists", "name-taken")
    assert snapshot(models) == before
    return f"{refused.value}, inspected {[path.name for path, _, _ in calls]}"


_IMPORT_ROWS: dict[str, Callable[[Path], str]] = {
    "pin-match": _pin_match_row,
    "non-match": _non_match_row,
    "incompatible": _incompatible_row,
    "local-exists": _local_exists_row,
}


@pytest.mark.parametrize("row", list(_IMPORT_ROWS))
def test_import_table(tmp_path: Path, row: str) -> None:
    _LOG.info("%s: %s", row, _IMPORT_ROWS[row](tmp_path))


def test_import_never_takes_a_catalog_name(tmp_path: Path) -> None:
    """Catches an unpinned file placed where the hash check brands the catalog model damaged."""
    unpinned = payload(len(_DATA), seed=14)
    models, source = _arrange_import(tmp_path, _ENTRY.filename, unpinned)
    inspect, _ = _inspector(models, models / "unused")
    first, _ = _import(source, models, inspect, (_ENTRY,))
    catalog_file = file_status(models, _ENTRY, models / _ENTRY.filename)
    _LOG.info("landed as %s; the catalog name reads %s", first.name, catalog_file)
    assert catalog_file == "missing"
    assert first == models / "test-model-local.gguf"
    assert file_status(models, None, first) == "imported"
    second, _ = _import(source, models, inspect, (_ENTRY,))
    _LOG.info("again: %s", second.name)
    assert second == models / "test-model-local-2.gguf"
    assert second.read_bytes() == unpinned


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("other-size", "exists: name-taken"),
        ("other-bytes", "exists: name-taken"),
        ("dangling-link", "exists: name-taken"),
        ("same-bytes", "exists"),
    ],
)
def test_a_taken_name_is_refused_before_the_copy(tmp_path: Path, row: str, expected: str) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _IMPORT)
    dest = models / source.name
    if row == "dangling-link":
        try:
            dest.symlink_to(tmp_path / "gone")
        except OSError:
            pytest.skip("this platform cannot create a symlink here")
    else:
        held = {"other-size": _LOCAL, "other-bytes": _IMPORT[:-1] + b"?", "same-bytes": _IMPORT}
        _ = dest.write_bytes(held[row])
    before = [(p.name, p.lstat().st_mtime_ns) for p in models.iterdir()]
    inspect, calls = _inspector(models, dest)
    with pytest.raises(AcquisitionError) as refused:
        _ = _import(source, models, inspect, ())
    _LOG.info("%s -> %s", row, refused.value)
    assert str(refused.value) == expected
    assert [path for path, _, _ in calls] == [source]
    # No .partial folder either: nothing was copied.
    assert [(p.name, p.lstat().st_mtime_ns) for p in models.iterdir()] == before


def test_comparing_a_taken_name_can_be_cancelled(tmp_path: Path) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _IMPORT)
    _ = (models / source.name).write_bytes(_IMPORT)
    reports: list[int] = []
    with pytest.raises(AcquisitionCancelledError):
        _ = import_file(
            source,
            models,
            (),
            inspect=lambda _path: None,
            on_progress=lambda progress: reports.append(progress.bytes_done),
            should_cancel=lambda: bool(reports),
        )
    assert reports == [_MIB]


def test_a_name_taken_during_the_copy_is_refused_after_it(tmp_path: Path) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _IMPORT)
    dest = models / source.name

    def on_progress(_progress: TransferProgress) -> None:
        if not dest.exists():
            _ = dest.write_bytes(_LOCAL)

    with pytest.raises(AcquisitionError) as refused:
        _ = import_file(
            source,
            models,
            (),
            inspect=lambda _path: None,
            on_progress=on_progress,
            should_cancel=lambda: False,
        )
    assert (refused.value.kind, refused.value.reason) == ("exists", "name-taken")
    assert dest.read_bytes() == _LOCAL
    assert _import_leftovers(models) == []


def test_a_pinned_file_needs_no_free_name(tmp_path: Path) -> None:
    """Another file under the source's name does not stop a catalog model: it has its own name."""
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _IMPORT)
    _ = (models / source.name).write_bytes(_LOCAL)
    dest = models / _IMPORT_ENTRY.filename
    assert _import(source, models, lambda _path: None) == (dest, _IMPORT_ENTRY)
    assert (models / source.name).read_bytes() == _LOCAL


def test_a_leftover_that_cannot_be_deleted_stops_no_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    (models / ".partial").mkdir()
    _ = (models / ".partial" / "import-a.part").write_bytes(b"left by an import")
    refused = _refuse_unlink(monkeypatch, "import-a.part", errno.EACCES)
    assert _import(source, models, lambda _path: None, ()) == (models / source.name, None)
    assert refused == ["import-a.part"]
    assert _import_leftovers(models) == ["import-a.part"]


def test_import_disk_refusal_copies_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    short = len(_LOCAL) + DISK_HEADROOM_BYTES - 1

    def usage(_path: object) -> _Usage:
        return _Usage(total=10**12, used=0, free=short)

    monkeypatch.setattr(shutil, "disk_usage", usage)
    inspect, _ = _inspector(models, models / source.name)
    reports: list[TransferProgress] = []
    with pytest.raises(AcquisitionError) as refused:
        _ = import_file(
            source,
            models,
            (),
            inspect=inspect,
            on_progress=reports.append,
            should_cancel=lambda: False,
        )
    _LOG.info("%d bytes free -> %s", short, refused.value.kind)
    assert refused.value.kind == "disk"
    assert (list(models.iterdir()), reports) == ([], [])


class _FailingFile:
    """An open file whose reads and writes raise ``error``."""

    def __init__(self, file: IO[bytes], error: OSError) -> None:
        """Wrap ``file``, which is closed on exit."""
        self._file: IO[bytes] = file
        self._error: OSError = error

    def __enter__(self) -> Self:
        """Return the wrapper."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the wrapped file."""
        self._file.close()

    def read(self, _size: int = -1) -> bytes:
        """Raise the error."""
        raise self._error

    def write(self, _data: bytes) -> int:
        """Raise the error."""
        raise self._error


def _failing_opens(patched: pytest.MonkeyPatch, failing_mode: str, error: OSError) -> None:
    """Make every ``Path.open`` in ``failing_mode`` hand out a file that raises ``error``."""
    real_open = Path.open

    def open_(path: Path, mode: str = "r") -> object:
        file = cast("IO[bytes]", real_open(path, mode))
        return _FailingFile(file, error) if mode == failing_mode else file

    patched.setattr(Path, "open", open_)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("cancel", "cancelled"),
        ("source-grows", "source"),
        ("second-inspect", "incompatible"),
        ("read-error", "source"),
        ("volume-full", "disk"),
        ("place-refused", "folder"),
    ],
)
def test_import_cancel_and_failures_delete_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, expected: str
) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _IMPORT)
    before = snapshot(source.parent)
    inspect, _ = _inspector(
        models, models / source.name, fail_on=2 if row == "second-inspect" else 0
    )
    checks = itertools.count()
    grown: list[int] = []

    def on_progress(_progress: TransferProgress) -> None:
        if row == "source-grows" and not grown:
            with source.open("ab") as file:
                grown.append(file.write(b"more"))

    with monkeypatch.context() as patched:
        if row == "read-error":
            _failing_opens(patched, "rb", OSError(errno.EIO, "read failed"))
        elif row == "volume-full":
            _failing_opens(patched, "xb", OSError(errno.ENOSPC, "no space left"))
        elif row == "place-refused":
            patched.setattr(os, "replace", _refuse_replace(OSError(errno.EIO, "")))
        try:
            _ = import_file(
                source,
                models,
                (),
                inspect=inspect,
                on_progress=on_progress,
                should_cancel=lambda: row == "cancel" and next(checks) >= 1,
            )
        except AcquisitionCancelledError:
            outcome = "cancelled"
        except AcquisitionError as exc:
            outcome = exc.kind
        else:
            outcome = "imported"
    _LOG.info("%s -> %s; left %s", row, outcome, sorted(p.name for p in models.rglob("*")))
    assert outcome == expected
    assert snapshot(models) == {}
    if row != "source-grows":
        assert snapshot(source.parent) == before


def _arrange_refusal(row: str, models: Path, source: Path) -> Path:
    """Break the import's preconditions as ``row`` says; return the source to import."""
    if row == "no-folder":
        models.rmdir()
    elif row == "not-gguf":
        source = source.rename(source.with_suffix(".bin"))
    elif row == "missing":
        source.unlink()
    elif row == "directory":
        source.unlink()
        source.mkdir()
    elif row == "in-models":
        source = source.rename(models / source.name)
    return source


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ("no-folder", "folder"),
        ("not-gguf", "source"),
        ("missing", "source"),
        ("directory", "source"),
        ("in-models", "exists"),
    ],
)
def test_import_refusals_inspect_and_copy_nothing(tmp_path: Path, row: str, expected: str) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    source = _arrange_refusal(row, models, source)
    inspect, calls = _inspector(models, models / "unused")
    with pytest.raises(AcquisitionError) as refused:
        _ = _import(source, models, inspect, ())
    _LOG.info("%s -> %s", row, refused.value.kind)
    assert refused.value.kind == expected
    assert calls == []
    assert not (models / ".partial").exists()


def test_import_sweeps_only_unlocked_leftovers(tmp_path: Path) -> None:
    models, source = _arrange_import(tmp_path, "my-notes-model.gguf", _LOCAL)
    partial = models / ".partial"
    partial.mkdir()
    for name in ("import-a.part", "import-b.part"):
        _ = (partial / name).write_bytes(b"left by an import")
    inspect, _ = _inspector(models, models / source.name)
    with run_child("hold-lock", str(models), "import-b") as child:
        try:
            assert child.stdout is not None
            assert child.stdout.readline() == "held\n"
            _ = _import(source, models, inspect, ())
            left = sorted(p.name for p in partial.iterdir())
        finally:
            child.kill()
            _ = child.wait()
    _LOG.info("after the sweep: %s", left)
    assert left == ["import-b.lock", "import-b.part"]


def test_import_over_a_damaged_catalog_file_leaves_a_pending_swap(tmp_path: Path) -> None:
    models, source = _arrange_import(tmp_path, "copied-elsewhere.gguf", _IMPORT)
    dest = models / _IMPORT_ENTRY.filename
    damaged = payload(len(_IMPORT), seed=15)
    _ = dest.write_bytes(damaged)
    inspect, _ = _inspector(models, dest)
    part = partial_path(_IMPORT_ENTRY, models)
    assert _import(source, models, inspect) == (part, _IMPORT_ENTRY)
    assert (dest.read_bytes(), part.read_bytes()) == (damaged, _IMPORT)
    assert swap_in(_IMPORT_ENTRY, models, source="import") == dest
    assert file_status(models, _IMPORT_ENTRY, dest) == "verified"
    sidecar = read_sidecar(dest)
    assert sidecar is not None
    assert sidecar.source == "import"
    again = _import(source, models, inspect)
    _LOG.info("over a verified file: %s", again[0].name)
    assert again == (dest, _IMPORT_ENTRY)
    assert (dest.read_bytes(), part.exists(), _import_leftovers(models)) == (_IMPORT, False, [])


def _changed(
    before: dict[str, tuple[bytes, int]], after: dict[str, tuple[bytes, int]]
) -> list[str]:
    return sorted(name for name, state in after.items() if before.get(name) != state)


def test_writes_stay_in_app_data_and_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches a write under the user's home (a hub cache) or into the folder used before."""
    roots = {name: tmp_path / name for name in ("appdata", "home", "models", "incoming")}
    for root in roots.values():
        root.mkdir()
    for name in ("XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(roots["appdata"]))
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(roots["home"]))
    models = roots["models"]
    source = roots["incoming"] / "my-notes-model.gguf"
    _ = source.write_bytes(_LOCAL)
    dest = models / _REPAIR_ENTRY.filename
    before = snapshot(tmp_path)
    with FakeHub(_repair_files()) as hub:
        _serve(monkeypatch, hub)
        assert _fetch_repair(models) == dest
        assert _import(source, models, lambda _path: None, (_REPAIR_ENTRY,))[1] is None
        _ = dest.write_bytes(payload(_MIB, seed=16))
        assert not adopt_interrupted(_REPAIR_ENTRY, models, dest)
        assert _fetch_repair(models) == partial_path(_REPAIR_ENTRY, models)
        assert swap_in(_REPAIR_ENTRY, models) == dest
        assert verify(_REPAIR_ENTRY, dest, models) == "verified"
        changed = _changed(before, snapshot(tmp_path))
        counts = {root: sum(name.split("/")[0] == root for name in changed) for root in roots}
        _LOG.info("files written per root: %s", counts)
        models_before = snapshot(models)
        models_b = tmp_path / "models_b"
        models_b.mkdir()
        assert _fetch_repair(models_b) == models_b / _REPAIR_ENTRY.filename
    assert {name.split("/")[0] for name in changed} <= {"appdata", "models"}
    assert counts["home"] == 0
    assert counts["models"] > 0
    assert counts["appdata"] > 0
    assert not (roots["home"] / ".cache" / "huggingface").exists()
    assert snapshot(models) == models_before


# A catalog file of the wrong size: too short to parse, or one byte short of the pin.
_TRUNCATIONS = {"17-byte": 17, "one-byte-short": len(model_bytes()) - 1}


@pytest.mark.parametrize("name", list(_TRUNCATIONS))
def test_truncated_file_is_damaged(
    name: str, models_root: ModelsRoot, download_state_spy: list[str]
) -> None:
    """A catalog file whose size is not the pin's is damaged, and start-up never builds it.

    Config's model section says damaged, never VERIFIED. Fails if the gate
    builds from a file whose size differs from the pin, ``file_status`` treats
    presence as verified, or Config calls every present file verified.
    """
    _ = QGuiApplication.instance() or QGuiApplication([])
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.file(entry)
    _ = path.write_bytes(model_bytes()[: _TRUNCATIONS[name]])
    factory = _Factory()

    bridge = make_bridge(factory)
    with screen_view(bridge, "ConfigScreen.qml") as view:
        (section,) = [item for item in items_of(view) if item.objectName() == "configModel"]
        texts = shown_texts(view, section)

    _LOG.info("%s: builds %d, states %s", name, factory.builds, download_state_spy)
    _LOG.info("%s: Config's model section reads %s", name, texts)
    assert texts
    assert [text for text in texts if "VERIFIED" in text] == []
    assert any("DAMAGED" in text for text in texts)
    assert file_status(models_root.path, entry, path) == "damaged"
    assert factory.builds == 0
    assert bridge.property("modelState") == "failed"
    assert "verified" not in download_state_spy
