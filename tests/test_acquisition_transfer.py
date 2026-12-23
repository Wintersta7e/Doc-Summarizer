# SPDX-License-Identifier: MIT
"""The part lock, the checks a download runs before it connects, and the transfer.

``test_part_lock_refuses_a_second_holder`` catches a second window that blocks
on (or shares) another transfer's part instead of being refused at once, and a
lock a dead holder never gives back; ``test_part_lock_failures_are_folder``
catches a share without locks reported as another transfer holding the part;
``test_disk_need_counts_the_part`` catches a resumed download asking for the
whole file again; ``test_delete_partial_needs_the_lock`` catches Delete
pulling a part out from under a running transfer.

The transfer runs against ``FakeHub`` on loopback. ``test_request_carries_no_credentials``
catches a token or netrc reaching the request; ``test_server_behaviour``'s
``etag-mismatch`` catches a skipped etag comparison;
``test_disk_precheck_refuses_before_connecting`` catches a disk check moved after
the request; ``test_transfer_client_trusts_the_os_store`` catches a client built
without the OS certificate store.

Connect failures are told apart by exception type over loopback HTTPS with
generated certificates: ``test_connect_failures_are_classified`` catches a
refused certificate or host retried as a dropped connection, and
``test_no_tls_bypass`` catches a second client or one that skips verification.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import functools
import hashlib
import itertools
import logging
import shutil
import socket
import ssl
import sys
import threading
import time
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, TYPE_CHECKING, NamedTuple, NoReturn, Self, cast

import httpcore
import httpx
import pytest
import trustme
import truststore
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    AcquisitionCancelledError,
    AcquisitionError,
    _PartLock,
    delete_partial,
    disk_need,
    download,
    download_host,
    download_url,
    downloadable_entry,
    file_status,
    is_offline,
    partial_path,
    read_sidecar,
)
from tests.acquisition_fakes import (
    FakeHub,
    count_connections,
    entry_for,
    hub_path,
    payload,
    refuse_connections,
    run_child,
    trust_ca,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from docsummarizer.acquisition import TransferProgress
    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_DATA = payload(4096)
_ENTRY = entry_for(_DATA)
_MIB = 1024 * 1024


def _try_lock(models: Path, stem: str) -> list[str]:
    """Take and release the lock in a helper thread: ``[]`` if it still waits after 1 s."""
    outcome: list[str] = []

    def attempt() -> None:
        try:
            with _PartLock(models, stem):
                outcome.append("acquired")
        except AcquisitionError as exc:
            outcome.append(exc.kind)

    thread = threading.Thread(target=attempt, daemon=True)
    thread.start()
    thread.join(1.0)
    return outcome


@pytest.mark.windows
def test_part_lock_refuses_a_second_holder(tmp_path: Path) -> None:
    stem = _ENTRY.sha256
    with _PartLock(tmp_path, stem):
        assert _try_lock(tmp_path, stem) == ["locked"]
    assert _try_lock(tmp_path, stem) == ["acquired"]

    with run_child("hold-lock", str(tmp_path), stem) as child:
        try:
            assert child.stdout is not None
            assert child.stdout.readline() == "held\n"
            started = time.monotonic()
            assert _try_lock(tmp_path, stem) == ["locked"]
            refused_in = time.monotonic() - started
            child.kill()
            _ = child.wait()
            started = time.monotonic()
            outcome = _try_lock(tmp_path, stem)
            while outcome != ["acquired"] and time.monotonic() - started < 5.0:
                time.sleep(0.1)
                outcome = _try_lock(tmp_path, stem)
            released_in = time.monotonic() - started
        finally:
            child.kill()
            _ = child.wait()
    _LOG.info("refused in %.3f s; acquired %.3f s after the holder died", refused_in, released_in)
    assert refused_in <= 1.0
    assert outcome == ["acquired"]
    assert sorted(p.name for p in (tmp_path / ".partial").iterdir()) == [f"{stem}.lock"]


def test_part_lock_failures_are_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(AcquisitionError) as absent, _PartLock(tmp_path / "absent", "x"):
        pass
    assert absent.value.kind == "folder"

    def _no_locks(_fd: int) -> NoReturn:
        raise OSError(errno.EINVAL, "locking is not supported here")

    monkeypatch.setattr(acquisition, "_lock", _no_locks)
    with pytest.raises(AcquisitionError) as unsupported, _PartLock(tmp_path, "x"):
        pass
    assert unsupported.value.kind == "folder"


def test_offline_flag_values(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = {"1": True, "true": True, "YES": True, " On ": True, "0": False, "": False, "no": False}
    for value, expected in cases.items():
        monkeypatch.setenv("HF_HUB_OFFLINE", value)
        assert is_offline() is expected, repr(value)
    monkeypatch.delenv("HF_HUB_OFFLINE")
    assert is_offline() is False
    _LOG.info("offline values checked: %d", len(cases) + 1)


def test_endpoint_and_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9/")
    assert acquisition._endpoint() == "http://127.0.0.1:9"
    assert download_host() == "127.0.0.1"
    monkeypatch.delenv("HF_ENDPOINT")
    assert acquisition._endpoint() == "https://huggingface.co"
    assert download_host() == "huggingface.co"


def test_downloadable_entry_refuses_unknown_and_retired_ids() -> None:
    retired = entry_for(_DATA, id="old-model", retired=True)
    catalog = [_ENTRY, retired]
    assert downloadable_entry("test-model", catalog) is _ENTRY
    assert downloadable_entry("old-model", catalog) is None
    assert downloadable_entry("../elsewhere", catalog) is None


class _Usage(NamedTuple):
    total: int
    used: int
    free: int


def test_disk_need_counts_the_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Path] = []

    def _usage(path: Path) -> _Usage:
        asked.append(path)
        return _Usage(total=10**12, used=0, free=123_456_789)

    monkeypatch.setattr(shutil, "disk_usage", _usage)
    entry = entry_for(_DATA, size_bytes=8 * _MIB)
    assert disk_need(entry, tmp_path) == (8 * _MIB + DISK_HEADROOM_BYTES, 123_456_789)
    part = partial_path(entry, tmp_path)
    part.parent.mkdir()
    _ = part.write_bytes(bytes(3 * _MIB))
    needed, free = disk_need(entry, tmp_path)
    _LOG.info("3 MiB part: needed %d, free %d", needed, free)
    assert (needed, free) == (8 * _MIB - 3 * _MIB + 256 * _MIB, 123_456_789)
    _ = part.write_bytes(bytes(9 * _MIB))
    assert disk_need(entry, tmp_path)[0] == 8 * _MIB + DISK_HEADROOM_BYTES
    assert asked == [tmp_path] * 3


def test_delete_partial_needs_the_lock(tmp_path: Path) -> None:
    part = partial_path(_ENTRY, tmp_path)
    part.parent.mkdir()
    _ = part.write_bytes(_DATA[:100])
    with _PartLock(tmp_path, _ENTRY.sha256), pytest.raises(AcquisitionError) as held:
        delete_partial(_ENTRY, tmp_path)
    assert held.value.kind == "locked"
    assert part.exists()
    delete_partial(_ENTRY, tmp_path)
    remaining = sorted(p.name for p in part.parent.iterdir())
    _LOG.info(".partial after delete: %s", remaining)
    assert remaining == [f"{_ENTRY.sha256}.lock"]


_BIG = payload(2 * _MIB)
_BIG_ENTRY = entry_for(_BIG)
_UNIT = 64 * 1024


def _files(data: bytes, entry: ModelConfig = _BIG_ENTRY) -> dict[str, bytes]:
    return {f"{entry.repo_id}/{entry.filename}": data}


def _use(monkeypatch: pytest.MonkeyPatch, hub: FakeHub) -> None:
    """Point downloads at ``hub``, past any proxy the host environment names."""
    _point_at(monkeypatch, hub.url)


def _point_at(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    """Point downloads at ``url``, past any proxy the host environment names."""
    monkeypatch.setenv("HF_ENDPOINT", url)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("all_proxy", raising=False)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)


def _models(tmp_path: Path) -> Path:
    models = tmp_path / "models"
    models.mkdir()
    return models


def _never() -> bool:
    return False


def _ignore(_progress: TransferProgress) -> None:
    pass


def _fetch(entry: ModelConfig, models: Path) -> Path:
    return download(entry, models, on_progress=_ignore, should_cancel=_never)


def _outcome(entry: ModelConfig, models: Path) -> str:
    """The status a download leaves, or the kind of its failure."""
    try:
        path = _fetch(entry, models)
    except AcquisitionError as exc:
        return exc.kind
    return file_status(models, entry, path)


def test_download_places_file_and_writes_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    events: list[TransferProgress] = []
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        result = download(_BIG_ENTRY, models, on_progress=events.append, should_cancel=_never)
    dest = models / _BIG_ENTRY.filename
    _LOG.info("requests %s; %d progress events", [p for p, _ in hub.requests], len(events))
    assert result == dest
    assert file_status(models, _BIG_ENTRY, dest) == "verified"
    sidecar = read_sidecar(dest)
    assert sidecar is not None
    assert sidecar.source == "download"
    assert [path for path, _ in hub.requests] == [hub_path(_BIG_ENTRY)]
    headers = hub.requests[0][1]
    assert headers["accept-encoding"] == "identity"
    assert "range" not in headers
    assert "authorization" not in headers
    assert download_url(_BIG_ENTRY) == hub.url + hub_path(_BIG_ENTRY)
    assert events[-1].bytes_done == _BIG_ENTRY.size_bytes
    assert not partial_path(_BIG_ENTRY, models).exists()


def test_transfer_client_trusts_the_os_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verify_seen: list[object] = []

    class Recording(httpx.Client):
        def __init__(
            self,
            *,
            verify: ssl.SSLContext | None = None,
            timeout: httpx.Timeout,
            follow_redirects: bool,
            trust_env: bool,
        ) -> None:
            verify_seen.append(verify)
            super().__init__(
                verify=True if verify is None else verify,
                timeout=timeout,
                follow_redirects=follow_redirects,
                trust_env=trust_env,
            )

    monkeypatch.setattr(httpx, "Client", Recording)
    models = _models(tmp_path)
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        _ = _fetch(_BIG_ENTRY, models)
    _LOG.info("%d clients; verify: %s", len(verify_seen), [type(v).__name__ for v in verify_seen])
    assert verify_seen
    assert all(isinstance(v, truststore.SSLContext) for v in verify_seen)


def test_download_source_comes_from_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    retired = entry_for(_BIG, id="old-model", retired=True)
    catalog = [_BIG_ENTRY, retired]
    with pytest.MonkeyPatch.context() as guarded:
        attempts = refuse_connections(guarded)
        assert downloadable_entry("no-such-id", catalog) is None
        assert downloadable_entry("old-model", catalog) is None
        with pytest.raises(ValueError, match="retired"):
            _ = _fetch(retired, models)
    assert attempts == []
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        _ = _fetch(_BIG_ENTRY, models)
    paths = [path for path, _ in hub.requests]
    _LOG.info("paths requested: %s", paths)
    assert paths
    assert all(path == hub_path(_BIG_ENTRY) for path in paths)


def test_offline_mode_refuses_without_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    attempts = refuse_connections(monkeypatch)
    with pytest.raises(AcquisitionError) as refused:
        _ = _fetch(_BIG_ENTRY, models)
    _LOG.info("offline: %s, connections %d", refused.value.kind, len(attempts))
    assert refused.value.kind == "offline"
    assert attempts == []
    assert list(models.iterdir()) == []


# Paths opened while a test records, one list per recording test.
_OPEN_LOGS: list[list[str]] = []


def _record_open(event: str, args: tuple[object, ...]) -> None:
    if event == "open" and _OPEN_LOGS:
        _OPEN_LOGS[-1].append(str(args[0]))


@functools.cache
def _install_open_recorder() -> None:
    """Audit every ``open``: ``builtins.open``, ``io.open`` and ``os.open``, on any thread."""
    sys.addaudithook(_record_open)


def test_request_carries_no_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    token = hf_home / "token"
    _ = token.write_text("hf_test_token")
    monkeypatch.setenv("HF_HOME", str(hf_home))
    netrc = tmp_path / ".netrc"
    _ = netrc.write_text("machine 127.0.0.1 login someone password secret\n")
    models = _models(tmp_path)
    _install_open_recorder()
    opened: list[str] = []
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        _OPEN_LOGS.append(opened)
        try:
            _ = _fetch(_BIG_ENTRY, models)
        finally:
            _ = _OPEN_LOGS.pop()
    secrets = [path for path in opened if path in {str(token), str(netrc)}]
    _LOG.info("%d opens recorded; of the token or netrc: %s", len(opened), secrets)
    assert opened
    assert secrets == []
    assert all("authorization" not in headers for _, headers in hub.requests)
    assert all("cookie" not in headers for _, headers in hub.requests)


def _usage_with_free(free: int) -> Callable[[object], _Usage]:
    def usage(_path: object) -> _Usage:
        return _Usage(total=10**12, used=0, free=free)

    return usage


def test_disk_precheck_refuses_before_connecting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", _usage_with_free(0))
    attempts = refuse_connections(monkeypatch)
    with pytest.raises(AcquisitionError) as refused:
        _ = _fetch(_BIG_ENTRY, models)
    _LOG.info("%s with connections=%d", refused.value.kind, len(attempts))
    assert attempts == []
    assert refused.value.kind == "disk"
    assert not partial_path(_BIG_ENTRY, models).exists()


_SERVER_ROWS = {
    "200-on-range": "verified",
    "wrong-total": "size",
    "etag-mismatch": "size",
    "etag-match": "verified",
    "body-past-size": "size",
    "final-hash-mismatch": "hash",
}


def _set_up_row(row: str, hub: FakeHub, part: Path) -> None:
    if row in {"200-on-range", "body-past-size"}:
        part.parent.mkdir()
        _ = part.write_bytes(_BIG[:_MIB])
    if row == "200-on-range":
        hub.ignore_range = True
    elif row == "wrong-total":
        hub.total_override = len(_BIG) + 1
    elif row == "etag-mismatch":
        hub.etag = "0" * 64
    elif row == "etag-match":
        hub.etag = _BIG_ENTRY.sha256
    elif row == "body-past-size":
        hub.files = _files(_BIG + payload(_UNIT, seed=3))
        hub.total_override = len(_BIG)
    else:
        hub.files = _files(payload(len(_BIG), seed=1))


@pytest.mark.parametrize("row", list(_SERVER_ROWS))
def test_server_behaviour(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str) -> None:
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        _set_up_row(row, hub, part)
        outcome = _outcome(_BIG_ENTRY, models)
        first = list(hub.requests)
        again = _outcome(_BIG_ENTRY, models) if row == "final-hash-mismatch" else None
    asked = [(path, headers.get("range")) for path, headers in first]
    _LOG.info("%s -> %s; requests %s; %d bytes served", row, outcome, asked, hub.bytes_served)
    assert outcome == _SERVER_ROWS[row]
    if row in {"wrong-total", "etag-mismatch", "final-hash-mismatch"}:
        assert not part.exists()
    if row == "final-hash-mismatch":
        assert again == "hash"
        assert "range" not in hub.requests[-1][1]


def test_oversized_part_restarts_from_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    part.parent.mkdir()
    oversized = _BIG + b"x" * 10
    _ = part.write_bytes(oversized)
    # Exactly one byte short of the whole file plus headroom: the part counts for nothing.
    short = len(_BIG) + DISK_HEADROOM_BYTES - 1
    with pytest.MonkeyPatch.context() as tight:
        tight.setattr(shutil, "disk_usage", _usage_with_free(short))
        assert _outcome(_BIG_ENTRY, models) == "disk"
    _ = part.write_bytes(oversized)
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        outcome = _outcome(_BIG_ENTRY, models)
    _LOG.info("oversized part -> %s; ranges %s", outcome, [h.get("range") for _, h in hub.requests])
    assert outcome == "verified"
    assert len(hub.requests) == 1
    assert "range" not in hub.requests[0][1]


def test_full_part_finishes_without_a_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    part.parent.mkdir()
    _ = part.write_bytes(_BIG)
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        outcome = _outcome(_BIG_ENTRY, models)
    _LOG.info("full part -> %s with %d requests", outcome, len(hub.requests))
    assert outcome == "verified"
    assert hub.requests == []


def test_existing_destination_keeps_the_verified_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _models(tmp_path)
    dest = models / _BIG_ENTRY.filename
    wrong = payload(len(_BIG), seed=2)
    _ = dest.write_bytes(wrong)
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        result = _fetch(_BIG_ENTRY, models)
    part = partial_path(_BIG_ENTRY, models)
    _LOG.info("returned %s", result.relative_to(models))
    assert result == part
    assert dest.read_bytes() == wrong
    assert hashlib.sha256(part.read_bytes()).hexdigest() == _BIG_ENTRY.sha256


def _point_part_at(part: Path, target: Path) -> None:
    part.parent.mkdir(exist_ok=True)
    part.unlink(missing_ok=True)
    try:
        part.symlink_to(target)
    except OSError:
        pytest.skip("this platform cannot create a symlink here")


def test_write_failures_name_disk_or_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = acquisition._write_error(tmp_path, OSError(errno.ENOSPC, "no space left"))
    denied = acquisition._write_error(tmp_path, OSError(errno.EACCES, "denied"))
    assert (str(full), str(denied)) == ("disk", "folder: denied")
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    outcomes: dict[str, str] = {}
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        _point_part_at(part, tmp_path / "gone" / "part")
        outcomes["unopenable"] = _outcome(_BIG_ENTRY, models)
        # A device that refuses every write with ENOSPC, where the OS has one.
        device_full = Path("/dev/full")
        if device_full.exists():
            _point_part_at(part, device_full)
            outcomes["volume-full"] = _outcome(_BIG_ENTRY, models)
    _LOG.info("unwritable parts: %s", outcomes)
    assert outcomes.pop("unopenable") == "folder"
    assert outcomes.pop("volume-full", "disk") == "disk"


class _FullAtClose:
    """A part file on a full volume whose close-time flush raises ENOSPC."""

    def __init__(self, file: IO[bytes], *, write_fails: bool) -> None:
        """Wrap ``file``; with ``write_fails`` its writes raise ENOSPC too."""
        self._file: IO[bytes] = file
        self._write_fails: bool = write_fails

    def __enter__(self) -> Self:
        """Return the wrapper."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close as a ``with`` block does."""
        self.close()

    def write(self, data: bytes) -> int:
        """Write ``data``, or raise ENOSPC."""
        if self._write_fails:
            raise OSError(errno.ENOSPC, "no space left")
        return self._file.write(data)

    def flush(self) -> None:
        """Flush the wrapped file."""
        self._file.flush()

    def close(self) -> None:
        """Close the wrapped file, then fail as a flush onto a full disk does."""
        self._file.close()
        raise OSError(errno.ENOSPC, "no space left")


@pytest.mark.parametrize("write_fails", [False, True], ids=["close", "write-and-close"])
def test_full_disk_at_close_names_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, write_fails: bool
) -> None:
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    real_open = Path.open

    def open_(path: Path, mode: str = "r") -> object:
        file = cast("IO[bytes]", real_open(path, mode))
        return _FullAtClose(file, write_fails=write_fails) if path == part else file

    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        monkeypatch.setattr(Path, "open", open_)
        outcome = _outcome(_BIG_ENTRY, models)
    _LOG.info("full at close (write fails: %s): %s", write_fails, outcome)
    assert outcome == "disk"


def _wait_until(condition: Callable[[], bool], seconds: float) -> float:
    """Poll ``condition`` every 0.05 s; return the seconds it took (``seconds`` at most)."""
    started = time.monotonic()
    while not condition() and time.monotonic() - started < seconds:
        time.sleep(0.05)
    return time.monotonic() - started


def _part_has(part: Path, size: int) -> Callable[[], bool]:
    def check() -> bool:
        try:
            return part.stat().st_size >= size
        except FileNotFoundError:
            return False

    return check


def _fetch_when_free(entry: ModelConfig, models: Path, seconds: float) -> tuple[str, float]:
    """Retry every 0.1 s while the part is ``locked``; return the outcome and the wait."""
    started = time.monotonic()
    outcome = _outcome(entry, models)
    while outcome == "locked" and time.monotonic() - started < seconds:
        time.sleep(0.1)
        outcome = _outcome(entry, models)
    return outcome, time.monotonic() - started


def _child_args(hub: FakeHub, models: Path, entry: ModelConfig) -> list[str]:
    fields = (entry.sha256, str(entry.size_bytes), entry.filename, entry.repo_id, entry.revision)
    return ["download", hub.url, str(models), *fields]


@pytest.mark.windows
def test_second_instance_is_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models = _models(tmp_path)
    part = partial_path(_BIG_ENTRY, models)
    with FakeHub(_files(_BIG)) as hub:
        hub.stall_at = _UNIT
        _use(monkeypatch, hub)
        with run_child(*_child_args(hub, models, _BIG_ENTRY)) as child:
            try:
                _ = _wait_until(_part_has(part, _UNIT), 30.0)
                assert part.stat().st_size == _UNIT
                connections = count_connections(monkeypatch)
                started = time.monotonic()
                refused = _outcome(_BIG_ENTRY, models)
                refused_in = time.monotonic() - started
                assert (refused, connections) == ("locked", [])
                child.kill()
                _ = child.wait()
                hub.release()
                outcome, waited = _fetch_when_free(_BIG_ENTRY, models, 5.0)
            finally:
                child.kill()
                _ = child.wait()
    ranges = [headers.get("range") for _, headers in hub.requests]
    _LOG.info("refused in %.3f s; resumed after %.3f s; ranges %s", refused_in, waited, ranges)
    assert refused_in <= 1.0
    assert outcome == "verified"
    assert hub.requests[-1][1]["range"] == f"bytes={_UNIT}-"


def test_dependencies_declare_httpx_truststore_not_hf_hub_or_tqdm() -> None:
    """The app installs what its own download uses and nothing of the old download stack."""
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    project = cast("dict[str, dict[str, list[str]]]", tomllib.loads(text))["project"]
    declared = project["dependencies"]
    names = {canonicalize_name(Requirement(line).name) for line in declared}
    _LOG.info("dependencies scanned: %d: %s", len(declared), declared)
    assert {"httpx>=0.28,<1", "truststore>=0.10,<1"} <= set(declared)
    assert not names & {"huggingface-hub", "tqdm"}


_RETRY_ROWS = {
    "404-at-revision": "verified",
    "403": "http",
    "503x4-then-206": "verified",
    "connect-timeout": "network",
}


@pytest.mark.parametrize("row", list(_RETRY_ROWS))
def test_retries_and_revision_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str
) -> None:
    models = _models(tmp_path)
    waits: list[float] = []

    def record_wait(seconds: float, *_rest: object) -> None:
        waits.append(seconds)

    monkeypatch.setattr(acquisition, "_wait", record_wait)
    connects: list[object] = []

    def time_out(address: object, *_args: object, **_kwargs: object) -> NoReturn:
        connects.append(address)
        raise TimeoutError

    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        if row == "404-at-revision":
            hub.missing_revision = _BIG_ENTRY.revision
        elif row == "403":
            hub.script = [403]
        elif row == "503x4-then-206":
            part = partial_path(_BIG_ENTRY, models)
            part.parent.mkdir()
            _ = part.write_bytes(_BIG[:_MIB])
            hub.script = [503] * 4
        else:
            monkeypatch.setattr(socket, "create_connection", time_out)
        outcome = _outcome(_BIG_ENTRY, models)
    asked = [(path, headers.get("range")) for path, headers in hub.requests]
    _LOG.info("%s -> %s; requests %s; connects %d", row, outcome, asked, len(connects))
    _LOG.info("%s waits %s", row, waits)
    assert outcome == _RETRY_ROWS[row]
    if row == "404-at-revision":
        at_main = [path for path, _ in asked if "/resolve/main/" in path]
        assert at_main == [hub_path(_BIG_ENTRY, "main")]
        assert len(asked) == 2
    elif row == "403":
        assert len(asked) == 1
    elif row == "503x4-then-206":
        assert asked == [(hub_path(_BIG_ENTRY), f"bytes={_MIB}-")] * 5
    else:
        assert len(connects) == 5
    assert waits == ([2.0, 4.0, 8.0, 16.0] if row in {"503x4-then-206", "connect-timeout"} else [])


# Per row: the kind and reason raised, the connections made, the retry waits.
_CONNECT_ROWS: dict[str, tuple[str, str, int, list[float]]] = {
    "tls-expired": ("tls", "clock", 1, []),
    "tls-not-yet-valid": ("tls", "clock", 1, []),
    "tls-untrusted": ("tls", "unverified", 1, []),
    "closed-port": ("unreachable", "", 2, [2.0]),
    "patched-resolver": ("unreachable", "", 2, [2.0]),
}
_CLOCK_ROWS = frozenset({"tls-expired", "tls-not-yet-valid"})


def _leaf(row: str, ca: trustme.CA) -> trustme.LeafCert:
    """A loopback certificate from ``ca``: expired, not yet valid, or valid now."""
    now = datetime.now(UTC)
    if row == "tls-expired":
        return ca.issue_cert(
            "127.0.0.1", not_before=now - timedelta(days=10), not_after=now - timedelta(days=1)
        )
    if row == "tls-not-yet-valid":
        return ca.issue_cert(
            "127.0.0.1", not_before=now + timedelta(days=1), not_after=now + timedelta(days=10)
        )
    return ca.issue_cert("127.0.0.1")


def _lookup_fails(*_args: object, **_kwargs: object) -> NoReturn:
    raise socket.gaierror(socket.EAI_NONAME, "name lookup refused by the test")


def _endpoint_for(row: str, stack: contextlib.ExitStack, monkeypatch: pytest.MonkeyPatch) -> str:
    """Set ``row``'s failure up and return the endpoint that meets it."""
    if row.startswith("tls-"):
        ca = trustme.CA()
        hub = stack.enter_context(FakeHub(_files(_BIG), tls=_leaf(row, ca)))
        if row in _CLOCK_ROWS:
            trust_ca(monkeypatch, ca)
        return hub.url
    if row == "closed-port":
        # Bound and never listening: refused, and no other process can take the port meanwhile.
        sock = stack.enter_context(socket.socket())
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"
    monkeypatch.setattr(socket, "getaddrinfo", _lookup_fails)
    return "http://test-host.invalid"


@pytest.mark.parametrize("row", list(_CONNECT_ROWS))
def test_connect_failures_are_classified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str
) -> None:
    """A refused certificate fails at once; a refused port or a failed lookup gets one retry.

    Catches the chain walked through ``__cause__`` alone (every row ends
    ``network`` after 5 attempts) and a reason read from the message instead of
    the certificate error's code (``tls-expired`` and ``tls-untrusted`` give the
    same reason).
    """
    if row in _CLOCK_ROWS and sys.platform == "win32":
        pytest.skip("Windows reports its own store's untrusted root for a test CA")
    models = _models(tmp_path)
    waits: list[float] = []

    def record_wait(seconds: float, *_rest: object) -> None:
        waits.append(seconds)

    monkeypatch.setattr(acquisition, "_wait", record_wait)
    attempts: list[tuple[str, int]] = []
    real_connect = socket.create_connection

    def spy(
        address: tuple[str, int],
        timeout: float | None = None,
        source_address: tuple[str, int] | None = None,
    ) -> socket.socket:
        attempts.append(address)
        return real_connect(address, timeout, source_address)

    with contextlib.ExitStack() as stack:
        _point_at(monkeypatch, _endpoint_for(row, stack, monkeypatch))
        monkeypatch.setattr(socket, "create_connection", spy)
        with pytest.raises(AcquisitionError) as failure:
            _ = _fetch(_BIG_ENTRY, models)
    kind, reason = failure.value.kind, failure.value.reason
    _LOG.info("%s: %d attempts, waits %s -> %s/%s", row, len(attempts), waits, kind, reason)
    expected_kind, expected_reason, expected_attempts, expected_waits = _CONNECT_ROWS[row]
    assert (kind, reason) == (expected_kind, expected_reason)
    assert len(attempts) == expected_attempts
    assert waits == expected_waits
    assert not partial_path(_BIG_ENTRY, models).exists()


def _cert_error(code: int) -> ssl.SSLCertVerificationError:
    error = ssl.SSLCertVerificationError(1, "certificate verify failed")
    error.verify_code = code
    return error


def _chained(error: BaseException) -> httpx.ConnectError:
    """Wrap ``error`` as a refused connect arrives: httpcore keeps it as context, not cause."""
    inner = httpcore.ConnectError("connect failed")
    inner.__context__ = error
    inner.__suppress_context__ = True
    outer = httpx.ConnectError("connect failed")
    outer.__cause__ = inner
    return outer


def _cyclic() -> OSError:
    """An error whose context chain loops back to itself."""
    first = OSError(errno.ECONNRESET, "")
    second = OSError(errno.ECONNABORTED, "")
    first.__context__ = second
    second.__context__ = first
    return first


_PLATFORM_CASES: list[tuple[str, BaseException, tuple[str, str] | None]] = [
    ("openssl 9 not yet valid", _cert_error(9), ("tls", "clock")),
    ("openssl 10 expired", _cert_error(10), ("tls", "clock")),
    ("windows 0x800B0101 expired", _cert_error(0x800B0101), ("tls", "clock")),
    ("openssl 18 self-signed", _cert_error(18), ("tls", "unverified")),
    ("openssl 20 unknown issuer", _cert_error(20), ("tls", "unverified")),
    ("openssl 64 wrong address", _cert_error(64), ("tls", "unverified")),
    ("windows 0x800B0109 untrusted root", _cert_error(0x800B0109), ("tls", "unverified")),
    ("windows 0x800B010F wrong name", _cert_error(0x800B010F), ("tls", "unverified")),
    ("refused", ConnectionRefusedError(errno.ECONNREFUSED, ""), ("unreachable", "")),
    ("lookup", socket.gaierror(socket.EAI_NONAME, ""), ("unreachable", "")),
    ("network unreachable", OSError(errno.ENETUNREACH, ""), None),
    ("looping chain", _cyclic(), None),
]


def test_tls_branch_reads_the_platform_code() -> None:
    """Each certificate code maps to its reason; refusals and failed lookups to ``unreachable``.

    The Windows codes are what Windows reports through the OS certificate store,
    and this is their only check: a test CA cannot be made trusted there.
    """
    results: dict[str, tuple[str, str] | None] = {}
    for label, error, _ in _PLATFORM_CASES:
        classified = acquisition._classify(_chained(error))
        results[label] = None if classified is None else (classified.kind, classified.reason)
        _LOG.info("%s -> %s", label, results[label])
    assert results
    assert results == {label: expected for label, _, expected in _PLATFORM_CASES}


def test_no_tls_bypass() -> None:
    source = Path(acquisition.__file__).read_text(encoding="utf-8")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)]
    clients = [call for call in calls if ast.unparse(call.func) == "httpx.Client"]
    bypasses = [
        ast.unparse(call)
        for call in calls
        for keyword in call.keywords
        if keyword.arg == "verify"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is False
    ]
    _LOG.info("%d calls; %d httpx.Client; verify=False: %s", len(calls), len(clients), bypasses)
    assert calls
    assert len(clients) == 1
    assert bypasses == []


def test_wait_ends_at_once_on_cancel() -> None:
    ticks: list[float] = []
    started = time.monotonic()
    with pytest.raises(AcquisitionCancelledError):
        acquisition._wait(16.0, lambda: time.monotonic() - started >= 0.2, ticks.append)
    took = time.monotonic() - started
    _LOG.info("cancelled after %.3f s; ticks %s", took, ticks)
    assert took <= 0.5
    assert ticks


def test_backoff_reports_attempt_and_countdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = [0.0]

    def advance(seconds: float) -> None:
        clock[0] += seconds

    monkeypatch.setattr(acquisition, "_now", lambda: clock[0])
    monkeypatch.setattr(acquisition, "_sleep", advance)
    models = _models(tmp_path)
    events: list[TransferProgress] = []
    with FakeHub(_files(_BIG)) as hub:
        _use(monkeypatch, hub)
        hub.script = [503]
        result = download(_BIG_ENTRY, models, on_progress=events.append, should_cancel=_never)
    seen = [(event.attempt, event.retry_in_seconds) for event in events]
    sequence = [pair for i, pair in enumerate(seen) if i == 0 or seen[i - 1] != pair]
    _LOG.info("attempt/countdown sequence: %s", sequence)
    assert sequence == [(1, None), (2, 2.0), (2, 1.0), (2, None)]
    assert file_status(models, _BIG_ENTRY, result) == "verified"


def test_progress_is_throttled_and_never_fails_the_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = itertools.count()
    monkeypatch.setattr(acquisition, "_now", lambda: next(calls) * 0.001)
    data = payload(8 * _MIB)
    entry = entry_for(data)
    models = _models(tmp_path)
    events: list[TransferProgress] = []

    def consumer(progress: TransferProgress) -> None:
        events.append(progress)
        if len(events) % 3 == 0:
            msg = "a consumer that fails"
            raise RuntimeError(msg)

    with FakeHub(_files(data, entry)) as hub:
        _use(monkeypatch, hub)
        result = download(entry, models, on_progress=consumer, should_cancel=_never)
    elapsed = next(calls) * 0.001
    _LOG.info("%d events over %.3f fake seconds", len(events), elapsed)
    assert file_status(models, entry, result) == "verified"
    assert len(events) <= 10 * elapsed + 2


_STALL = 3 * _MIB
_LONG = payload(8 * _MIB)
_LONG_ENTRY = entry_for(_LONG)


@pytest.mark.windows
def test_resume_across_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    served: dict[str, int] = {}
    # (a) Cancel once 3 MiB are down; a new call resumes there.
    models = tmp_path / "a"
    models.mkdir()
    part = partial_path(_LONG_ENTRY, models)
    with FakeHub(_files(_LONG, _LONG_ENTRY)) as hub:
        hub.stall_at = _STALL
        _use(monkeypatch, hub)
        with pytest.raises(AcquisitionCancelledError):
            _ = download(
                _LONG_ENTRY, models, on_progress=_ignore, should_cancel=_part_has(part, _STALL)
            )
        hub.release()
        result = _fetch(_LONG_ENTRY, models)
    served["cancelled"] = hub.bytes_served
    assert hub.requests[-1][1]["range"] == f"bytes={_STALL}-"
    assert hashlib.sha256(result.read_bytes()).hexdigest() == _LONG_ENTRY.sha256
    # (b) A child killed outright at 3 MiB; its part survives and resumes.
    models = tmp_path / "b"
    models.mkdir()
    part = partial_path(_LONG_ENTRY, models)
    with FakeHub(_files(_LONG, _LONG_ENTRY)) as hub:
        hub.stall_at = _STALL
        _use(monkeypatch, hub)
        child = run_child(*_child_args(hub, models, _LONG_ENTRY))
        _ = _wait_until(_part_has(part, _STALL), 30.0)
        child.kill()
        _ = child.wait()
        for pipe in (child.stdin, child.stdout):
            if pipe is not None:
                pipe.close()
        hub.release()
        outcome, waited = _fetch_when_free(_LONG_ENTRY, models, 5.0)
    served["killed"] = hub.bytes_served
    _LOG.info("bytes served %s; lock free after %.3f s", served, waited)
    assert outcome == "verified"
    assert hub.requests[-1][1]["range"] == f"bytes={_STALL}-"
    assert all(count <= 8 * _MIB + _UNIT for count in served.values())


def _after(moment: float) -> Callable[[], bool]:
    def flag() -> bool:
        return time.monotonic() >= moment

    return flag


def _helpers() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "model-download" and t.is_alive()}


@pytest.mark.windows
def test_cancel_is_prompt_against_a_stalled_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each stall: Cancel lands within 3 s and the part stays as it was.

    Drop ``sock.shutdown`` and (b)'s helper outlives the call on Linux, still
    blocked on its read (~29 s); drop ``response.close()`` and it does so on
    Windows; run the attempt on the calling thread and (c) holds for the 30 s
    read timeout.
    """
    latencies: dict[str, float] = {}
    for case in ("throttled", "stalled-body", "stalled-headers"):
        models = tmp_path / case
        models.mkdir()
        part = partial_path(_LONG_ENTRY, models)
        with FakeHub(_files(_LONG, _LONG_ENTRY)) as hub:
            hub.throttle = 0.05 if case == "throttled" else 0.0
            hub.stall_at = _UNIT if case == "stalled-body" else None
            hub.stall_before_headers = case == "stalled-headers"
            _use(monkeypatch, hub)
            before = _helpers()
            flag_at = time.monotonic() + 0.5
            with pytest.raises(AcquisitionCancelledError):
                _ = download(
                    _LONG_ENTRY, models, on_progress=_ignore, should_cancel=_after(flag_at)
                )
            latencies[case] = time.monotonic() - flag_at
            left_running = _helpers() - before
            size = part.stat().st_size if part.exists() else None
            time.sleep(1.0)
            assert (part.stat().st_size if part.exists() else None) == size, case
            if case != "stalled-headers":
                assert left_running == set(), case
    _LOG.info("cancel latency per case: %s", latencies)
    assert all(latency <= 3.0 for latency in latencies.values()), latencies
