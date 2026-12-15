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
file the app did not download moved into the part and appended to;
``test_swap_refused_keeps_part_and_completes_without_a_connection`` catches a
refused replace that loses the verified part.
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
import socket
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

import pytest

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    ERROR_KINDS,
    LOADABLE_STATUSES,
    AcquisitionError,
    FileStatus,
    Sidecar,
    TransferProgress,
    adopt_interrupted,
    download,
    file_status,
    load_gate,
    partial_path,
    read_sidecar,
    sidecar_path,
    swap_in,
    verify,
)
from tests.acquisition_fakes import FakeHub, entry_for, payload, refuse_connections, snapshot

if TYPE_CHECKING:
    from collections.abc import Callable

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


def test_write_sidecar_leaves_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path)
    written = acquisition._write_sidecar(path, sha256=_ENTRY.sha256, source="download")
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name, sidecar_path(path).name]
    assert read_sidecar(path) == written
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", written.hashed_at)
    prior = sidecar_path(path).read_bytes()

    def _fail(*_args: object) -> NoReturn:
        raise OSError(28, "no space left")

    monkeypatch.setattr(os, "replace", _fail)
    with pytest.raises(OSError, match="no space left"):
        _ = acquisition._write_sidecar(path, sha256=_OTHER_SHA, source="existing")
    assert sidecar_path(path).read_bytes() == prior
    assert not list(tmp_path.glob(".sidecar-*"))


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
    _ = sidecar_path(path).write_text(json.dumps(_valid_sidecar(source=source)), encoding="utf-8")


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
    return dest


@pytest.mark.parametrize("case", ["symlink", "no-sidecar", "existing-sidecar"])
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
