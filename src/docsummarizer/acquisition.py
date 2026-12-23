# SPDX-License-Identifier: MIT
"""Model acquisition: the download states, file status, the verification sidecar and Verify.

The screens read one ``DownloadInfo`` map for the model being fetched or
imported. A model file's status comes from one ``stat`` and its sidecar, the
small JSON record a full hash leaves beside the file; status never hashes.
Only ``verify`` (and the load gate, through it) reads a whole file. A
resumable part is guarded by a sibling lock file, so a second window is
refused at once instead of waiting. Every function takes the resolved
``models_dir``: this module reads no settings. A sidecar counts only when this
install signed it, with a key it keeps in app data: a models folder may come
from someone else, records included.
Catalog entries arrive as arguments, typed by ``CatalogEntry``.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import socket
import ssl
import stat
import sys
import tempfile
import threading
import time
import typing
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http import HTTPStatus
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypedDict,
    TypeVar,
    cast,
    final,
)
from urllib.parse import urlsplit

import httpx
import truststore

from docsummarizer.gguf import IncompatibleModelError
from docsummarizer.logger import get_logger
from docsummarizer.paths import app_data_path

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence

DownloadState = Literal[
    "missing",
    "partial",
    "downloading",
    "importing",
    "verifying",
    "verified",
    "imported",
    "damaged",
    "failed",
]
DOWNLOAD_STATES: tuple[DownloadState, ...] = typing.get_args(DownloadState)


class DownloadInfo(TypedDict):
    """What QML reads about the model's file; byte counts are doubles (QML ``int`` is 32-bit)."""

    state: DownloadState
    modelId: str
    name: str
    bytesDone: float
    bytesTotal: float
    rate: float
    etaSeconds: float
    diskFree: float
    diskNeeded: float
    host: str
    hashedAt: str
    error: str
    errorKind: str
    allowed: bool
    # Declared here and nowhere else; the transfer fills them in.
    url: str
    attempt: int
    retryInSeconds: float | None
    sha256: str


def idle_download_info(
    *, state: DownloadState, model_id: str, name: str, bytes_total: float
) -> DownloadInfo:
    """Return the map for a model with no transfer running: every other key at its idle value."""
    return DownloadInfo(
        state=state,
        modelId=model_id,
        name=name,
        bytesDone=0.0,
        bytesTotal=bytes_total,
        rate=0.0,
        etaSeconds=-1.0,
        diskFree=0.0,
        diskNeeded=0.0,
        host="",
        hashedAt="",
        error="",
        errorKind="",
        allowed=True,
        url="",
        attempt=1,
        retryInSeconds=None,
        sha256="",
    )


FileStatus = Literal["missing", "partial", "verified", "damaged", "unchecked", "imported"]
# The statuses a model may be loaded from without hashing it first.
LOADABLE_STATUSES: frozenset[FileStatus] = frozenset({"verified", "imported"})

ErrorKind = Literal[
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
]
ERROR_KINDS: tuple[ErrorKind, ...] = typing.get_args(ErrorKind)

# A certificate failure: a wrong clock (the copy offers Retry) or anything else.
TlsReason = Literal["clock", "unverified"]

SidecarSource = Literal["download", "import", "existing"]
_SIDECAR_SOURCES: tuple[SidecarSource, ...] = typing.get_args(SidecarSource)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

# The clock progress is throttled by; tests replace it.
_now = time.monotonic
_PROGRESS_INTERVAL = 0.1
_HASH_BLOCK = 1024 * 1024


class CatalogEntry(Protocol):
    """What acquisition reads of a pinned catalog entry."""

    @property
    def id(self) -> str:
        """The entry's id."""
        ...

    @property
    def repo_id(self) -> str:
        """The repository the file is fetched from."""
        ...

    @property
    def filename(self) -> str:
        """The file's name, in the repository and in the models folder."""
        ...

    @property
    def revision(self) -> str:
        """The pinned commit the file is fetched at."""
        ...

    @property
    def sha256(self) -> str:
        """The pinned hash of the file's bytes."""
        ...

    @property
    def size_bytes(self) -> int:
        """The pinned size of the file."""
        ...

    @property
    def retired(self) -> bool:
        """Whether the entry is no longer offered for download."""
        ...


class AcquisitionError(Exception):
    """A failed acquisition step: ``kind`` names the failure, ``reason`` refines it.

    ``reason`` is the incompatibility code for ``incompatible``, a ``TlsReason``
    for ``tls``, ``denied`` for a ``folder`` the app may not write to,
    ``name-taken`` for an ``exists`` that is another file of that name, and
    empty otherwise.
    """

    def __init__(self, kind: ErrorKind, reason: str = "") -> None:
        """Record the failure's kind and reason."""
        super().__init__(f"{kind}: {reason}" if reason else kind)
        self.kind: ErrorKind = kind
        self.reason: str = reason


class AcquisitionCancelledError(Exception):
    """The user cancelled: not a failure, so the caller restores the prior state."""


class TransferProgress(NamedTuple):
    """One progress report.

    ``attempt`` is the 1-based attempt running or about to run;
    ``retry_in_seconds`` is the whole seconds left in a retry wait, ``None``
    outside one.
    """

    bytes_done: int
    bytes_total: int
    rate: float
    eta_seconds: float | None
    attempt: int = 1
    retry_in_seconds: float | None = None


@dataclass(frozen=True)
class Sidecar:
    """The record a full hash leaves beside a catalog-named file."""

    filename: str
    size_bytes: int
    mtime_ns: int
    sha256: str
    source: SidecarSource
    hashed_at: str


def sidecar_path(path: Path) -> Path:
    """Return where ``path``'s sidecar lives: beside it, even when ``path`` is a link."""
    return path.with_name(path.name + ".verified.json")


_KEY_FILE = "verification-key"
_KEY_BYTES = 32
# The signing key by key file: app data can be redirected, and each root has its
# own. Kept keyed into an HMAC, whose repr does not show it.
_keys: dict[Path, hmac.HMAC] = {}
# The key files already reported as unusable.
_key_faults: set[Path] = set()
# What this process hashed itself and could not leave on disk (no key to sign it
# with, or a refused write), by model file: without it, a file just hashed would
# still read as unchecked.
_session_records: dict[Path, Sidecar] = {}


def _create_key(path: Path) -> None:
    """Put a new random key at ``path``, unless another process gets there first.

    The key is complete on disk before it has its name, and a link never
    replaces a file: no reader sees half a key, and the first one stays.
    ``mkstemp`` makes the file for this user only.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".key-", suffix=".tmp")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as file:
            _ = file.write(secrets.token_bytes(_KEY_BYTES))
            file.flush()
            os.fsync(file.fileno())
        with contextlib.suppress(FileExistsError):
            path.hardlink_to(temp)
    finally:
        temp.unlink(missing_ok=True)


def _signing_key(*, create: bool) -> hmac.HMAC | None:
    """This install's key, made on first use if ``create``; ``None`` when there is none to use.

    A key file that cannot be read, made or used is reported once and left as it is.
    """
    path = app_data_path("config") / _KEY_FILE
    if path in _keys:
        return _keys[path]
    try:
        if create and not path.exists():
            _create_key(path)
        key = path.read_bytes()
    except OSError as exc:
        if create or not isinstance(exc, FileNotFoundError):
            _report_key_fault(path, type(exc).__name__)
        return None
    if len(key) != _KEY_BYTES:
        _report_key_fault(path, f"{len(key)} bytes")
        return None
    _keys[path] = hmac.new(key, digestmod="sha256")
    return _keys[path]


def _report_key_fault(path: Path, fault: str) -> None:
    if path in _key_faults:
        return
    _key_faults.add(path)
    # App data that takes no key may take no log either; the model still loads.
    with contextlib.suppress(OSError):
        logger = get_logger()
        logger.warning(
            "%s is unusable (%s): no model check is remembered after this session", path.name, fault
        )


def _signature(record: dict[str, object], key: hmac.HMAC) -> str:
    """The MAC of ``record``, every field but ``mac``: its JSON in ASCII, keys sorted."""
    mac = key.copy()
    mac.update(json.dumps(record, sort_keys=True).encode("ascii"))
    return mac.hexdigest()


def _signed_here(record: dict[str, object], mac: object) -> bool:
    if not isinstance(mac, str) or _SHA256_HEX.fullmatch(mac) is None:
        return False
    key = _signing_key(create=False)
    return key is not None and hmac.compare_digest(mac, _signature(record, key))


def _sidecar_fields(data: dict[str, object], filename: str) -> Sidecar | None:
    name, size, mtime = data.get("filename"), data.get("size_bytes"), data.get("mtime_ns")
    sha, source, hashed_at = data.get("sha256"), data.get("source"), data.get("hashed_at")
    if name != filename or type(size) is not int or type(mtime) is not int:
        return None
    if not isinstance(sha, str) or _SHA256_HEX.fullmatch(sha) is None:
        return None
    if source not in _SIDECAR_SOURCES or not isinstance(hashed_at, str):
        return None
    return Sidecar(
        filename=filename,
        size_bytes=size,
        mtime_ns=mtime,
        sha256=sha,
        source=source,
        hashed_at=hashed_at,
    )


def read_sidecar(path: Path) -> Sidecar | None:
    """Return ``path``'s sidecar, or ``None`` when it is absent, unreadable or invalid.

    One this install did not sign is invalid, and so is one naming another
    file. Unknown keys are tolerated, under the signature like the rest. A
    record this process could not write comes first: the one on disk is older.
    """
    if path in _session_records:
        return _session_records[path]
    return _stored_sidecar(path)


def _stored_sidecar(path: Path) -> Sidecar | None:
    """Return the record on disk for ``path``, or ``None`` when it does not count."""
    try:
        data = cast("object", json.loads(sidecar_path(path).read_bytes()))
        if isinstance(data, dict):
            record = cast("dict[str, object]", data)
            mac = record.pop("mac", None)
            if _signed_here(record, mac):
                return _sidecar_fields(record, path.name)
    # A record from elsewhere can be nested deeper than the parser goes.
    except (OSError, ValueError, RecursionError):
        pass
    return None


def _replace_text(path: Path, text: str) -> None:
    """Write ``text`` beside ``path``, then rename it over ``path``; no failure leaves a copy."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".sidecar-", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        _ = temp.write_text(text, encoding="utf-8")
        _ = temp.replace(path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def _write_sidecar(
    path: Path, *, sha256: str, source: SidecarSource, st: os.stat_result | None = None
) -> Sidecar:
    """Record ``sha256`` as ``path``'s measured hash, keyed on its ``stat`` (``st`` if given).

    The record is written to a temporary file beside it and renamed over the
    old one, so a reader never sees half a sidecar; the temporary file is
    removed on any failure. A link's sidecar sits beside the link and is keyed
    on the target's ``stat``. With no key to sign it, nothing is written; that,
    or a refused write, is no failure: this process alone remembers the record,
    and the next one finds the file unchecked. The older record a refused write
    could not replace is deleted, or it would speak for bytes it never saw; one
    that cannot be deleted either still counts for a file of its size and time.
    One with the same hash, size and time says nothing wrong, and stays.
    """
    if st is None:
        st = path.stat()
    sidecar = Sidecar(
        filename=path.name,
        size_bytes=st.st_size,
        mtime_ns=st.st_mtime_ns,
        sha256=sha256,
        source=source,
        hashed_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    key = _signing_key(create=True)
    if key is None:
        _session_records[path] = sidecar
        return sidecar
    record = asdict(sidecar)
    text = json.dumps({**record, "mac": _signature(record, key)})
    try:
        _replace_text(sidecar_path(path), text)
    except OSError as exc:
        older = _stored_sidecar(path)
        measured = (sha256, st.st_size, st.st_mtime_ns)
        same = older is not None and (older.sha256, older.size_bytes, older.mtime_ns) == measured
        logger = get_logger()
        logger.warning(
            "%s was not written (errno %s): %s",
            sidecar_path(path).name,
            exc.errno,
            "the older one says the same and stays"
            if same
            else "the check is remembered for this session only",
        )
        _session_records[path] = sidecar
        if not same:
            _discard(sidecar_path(path))
    else:
        _ = _session_records.pop(path, None)
    return sidecar


def partial_path(entry: CatalogEntry, models_dir: Path) -> Path:
    """Return the resumable part of ``entry``'s download, named by its pinned hash."""
    return models_dir / ".partial" / f"{entry.sha256}.part"


def _stat_or_none(path: Path, *, follow: bool) -> os.stat_result | None:
    """``path``'s stat, ``None`` only when it is absent; any other error propagates."""
    try:
        return path.stat() if follow else path.lstat()
    except FileNotFoundError:
        return None


def file_status(models_dir: Path, entry: CatalogEntry | None, path: Path) -> FileStatus:
    """Return the status of the model file at ``path`` from its stat and sidecar.

    ``entry`` is ``None`` for a local, unpinned file. Never hashes. An error
    other than the file being absent (a denied ``stat``, say) propagates:
    unreadable is not missing.
    """
    if entry is None:
        return "imported" if _stat_or_none(path, follow=True) is not None else "missing"
    st = _stat_or_none(path, follow=False)
    if st is None:
        return "partial" if partial_path(entry, models_dir).exists() else "missing"
    if stat.S_ISLNK(st.st_mode):
        st = _stat_or_none(path, follow=True)
    if st is None or st.st_size != entry.size_bytes:
        return "damaged"
    sidecar = read_sidecar(path)
    if sidecar is None or (sidecar.size_bytes, sidecar.mtime_ns) != (st.st_size, st.st_mtime_ns):
        return "unchecked"
    return "verified" if sidecar.sha256 == entry.sha256 else "damaged"


class _ProgressThrottle:
    """Pass a consumer at most one report per ``_PROGRESS_INTERVAL``, plus the last one.

    A consumer that raises is logged and ignored: progress never fails the work.
    Only ``AcquisitionCancelledError`` passes: a consumer may call the work off.
    """

    def __init__(
        self, consumer: Callable[[TransferProgress], None] | None, *, total: int, base: int = 0
    ) -> None:
        """Start the clock for ``total`` bytes, ``base`` of them already done before it."""
        self._consumer: Callable[[TransferProgress], None] | None = consumer
        self._total: int = total
        self._base: int = base
        self._start: float = _now()
        self._last: float | None = None
        # The attempt every report names; the transfer moves it on.
        self.attempt: int = 1

    def report(self, done: int, *, force: bool = False) -> None:
        """Report ``done`` bytes, unless forced or the last report is under an interval old."""
        if self._consumer is None:
            return
        now = _now()
        if not force and self._last is not None and now - self._last < _PROGRESS_INTERVAL:
            return
        self._last = now
        elapsed = now - self._start
        # A server that ignores the Range restarts the count below ``base``.
        rate = max(done - self._base, 0) / elapsed if elapsed > 0 else 0.0
        eta = (self._total - done) / rate if rate > 0 else None
        _deliver(self._consumer, TransferProgress(done, self._total, rate, eta, self.attempt))


def _deliver(consumer: Callable[[TransferProgress], None], progress: TransferProgress) -> None:
    """Hand ``progress`` to ``consumer``; it may cancel, any other error is logged and ignored."""
    try:
        consumer(progress)
    except AcquisitionCancelledError:
        raise
    except Exception:
        logger = get_logger()
        logger.debug("A progress consumer raised; the work goes on", exc_info=True)


def _hash_file(
    path: Path, *, total: int, on_progress: Callable[[TransferProgress], None] | None
) -> str:
    """Return the sha256 of ``path``'s bytes, reporting progress per block read."""
    digest = hashlib.sha256()
    throttle = _ProgressThrottle(on_progress, total=total)
    done = 0
    with path.open("rb") as file:
        while block := file.read(_HASH_BLOCK):
            digest.update(block)
            done += len(block)
            throttle.report(done)
    throttle.report(done, force=True)
    return digest.hexdigest()


def verify(
    entry: CatalogEntry,
    path: Path,
    models_dir: Path,
    *,
    on_progress: Callable[[TransferProgress], None] | None = None,
) -> FileStatus:
    """Hash ``path`` in full, record the result in its sidecar and return its status.

    A file of the wrong size is ``damaged`` without a hash. A file that changes
    while it is hashed gets no sidecar and stays ``unchecked``; so does one
    whose hash is interrupted, which ``on_progress`` can do by raising
    ``AcquisitionCancelledError``. A link is only read: its sidecar goes beside
    it. Opens no connection and builds nothing.
    """
    before = _stat_or_none(path, follow=True)
    if before is None:
        return file_status(models_dir, entry, path)
    if before.st_size != entry.size_bytes:
        return "damaged"
    prior = read_sidecar(path)
    try:
        measured = _hash_file(path, total=before.st_size, on_progress=on_progress)
    except AcquisitionCancelledError:
        return "unchecked"
    after = path.stat()
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        logger = get_logger()
        logger.info("%s changed while it was hashed; its hash is not recorded", path.name)
        return "unchecked"
    # A current sidecar keeps its source (a download stays a download).
    source: SidecarSource = "existing"
    if prior is not None and (prior.size_bytes, prior.mtime_ns) == (
        before.st_size,
        before.st_mtime_ns,
    ):
        source = prior.source
    _ = _write_sidecar(path, sha256=measured, source=source, st=after)
    return "verified" if measured == entry.sha256 else "damaged"


def load_gate(
    entry: CatalogEntry | None,
    path: Path,
    models_dir: Path,
    *,
    on_verifying: Callable[[], None] | None = None,
    on_progress: Callable[[TransferProgress], None] | None = None,
) -> FileStatus:
    """Return the status a model may be loaded on, hashing an ``unchecked`` file first.

    Blocks for a full hash when the catalog file has no current sidecar of
    this install's (a file from before sidecars existed, or a folder from
    another computer): call it off the GUI thread. The hash then records a
    sidecar, so the next call costs one ``stat``. Every other
    status, and every local file, is returned without hashing. Build the model
    only on a status in ``LOADABLE_STATUSES``.
    """
    status = file_status(models_dir, entry, path)
    if status != "unchecked" or entry is None:
        return status
    if on_verifying is not None:
        on_verifying()
    return verify(entry, path, models_dir, on_progress=on_progress)


# A lock on one byte of the lock file, refused at once when another handle
# holds it, in this process or another. The OS drops it when its holder dies.
if sys.platform == "win32":
    import msvcrt

    def _lock(fd: int) -> None:
        _ = os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        _ = os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


_DENIED_ERRNOS = frozenset({errno.EACCES, errno.EPERM, errno.EROFS})


def _folder_error(path: Path, exc: OSError) -> AcquisitionError:
    """``folder``, with the reason ``denied`` when the app has no right to write there."""
    logger = get_logger()
    logger.warning("The models folder refused %s: errno %s", path.name, exc.errno)
    return AcquisitionError("folder", "denied" if exc.errno in _DENIED_ERRNOS else "")


def _discard(path: Path) -> None:
    """Delete a file nothing needs any more; one that cannot be deleted is logged and stays."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger = get_logger()
        logger.warning("%s could not be deleted: errno %s", path.name, exc.errno)


class _PartLock:
    """Hold ``.partial/<stem>.lock``; a second holder is refused with ``locked`` at once.

    The lock sits beside the part, never on it, so the part itself can be
    renamed or deleted while the lock is held (Windows refuses both on a
    locked file). The lock file is kept after release. Any other failure
    (a share without locks, an unwritable folder) is ``folder``.
    """

    def __init__(self, models_dir: Path, stem: str) -> None:
        """Name the lock for ``stem`` inside ``models_dir``, which must exist."""
        self._path: Path = models_dir / ".partial" / f"{stem}.lock"
        self._fd: int = -1

    def __enter__(self) -> Self:
        """Take the lock, or raise ``AcquisitionError`` (``locked`` or ``folder``)."""
        try:
            self._path.parent.mkdir(exist_ok=True)
            fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            raise _folder_error(self._path, exc) from exc
        try:
            _lock(fd)
        except (BlockingIOError, PermissionError) as exc:
            os.close(fd)
            held: ErrorKind = "locked"
            raise AcquisitionError(held) from exc
        except OSError as exc:
            os.close(fd)
            raise _folder_error(self._path, exc) from exc
        self._fd = fd
        return self

    def __exit__(self, *_exc: object) -> None:
        """Release the lock and close its handle."""
        try:
            _unlock(self._fd)
        finally:
            os.close(self._fd)


_TRUE_WORDS = frozenset({"1", "true", "yes", "on"})
_DEFAULT_ENDPOINT = "https://huggingface.co"


def is_offline() -> bool:
    """Whether ``HF_HUB_OFFLINE`` forbids the network: 1, true, yes or on, in any case."""
    return os.environ.get("HF_HUB_OFFLINE", "").strip().casefold() in _TRUE_WORDS


def _endpoint() -> str:
    """The download server: ``HF_ENDPOINT`` without a trailing slash, else the default."""
    return os.environ.get("HF_ENDPOINT", "").rstrip("/") or _DEFAULT_ENDPOINT


def download_host() -> str:
    """The host name a download connects to, for the copy that names it."""
    return urlsplit(_endpoint()).hostname or ""


_Entry = TypeVar("_Entry", bound=CatalogEntry)


def downloadable_entry(model_id: str, catalog: Sequence[_Entry]) -> _Entry | None:
    """Return the catalog entry a download of ``model_id`` may fetch.

    ``None`` for an id outside ``catalog`` or a retired entry: the refusal is
    logged and nothing is opened, so a download's source is always a pinned
    entry, never a name the caller made up.
    """
    entry = next((candidate for candidate in catalog if candidate.id == model_id), None)
    if entry is not None and not entry.retired:
        return entry
    logger = get_logger()
    logger.info(
        "Download refused: %r is %s", model_id, "not in the catalog" if entry is None else "retired"
    )
    return None


# Free space a download must leave behind, beyond the bytes it still needs.
DISK_HEADROOM_BYTES = 256 * 1024 * 1024


def disk_need(entry: CatalogEntry, models_dir: Path) -> tuple[int, int]:
    """Return (bytes ``entry``'s download still needs plus headroom, bytes free in ``models_dir``).

    A part no larger than the file counts as done; a larger one is discarded
    by the transfer, so it counts as nothing.
    """
    part = _stat_or_none(partial_path(entry, models_dir), follow=True)
    part_bytes = part.st_size if part is not None and part.st_size <= entry.size_bytes else 0
    needed = entry.size_bytes - part_bytes + DISK_HEADROOM_BYTES
    return needed, shutil.disk_usage(models_dir).free


def delete_partial(entry: CatalogEntry, models_dir: Path) -> None:
    """Delete ``entry``'s resumable part under its lock; ``locked`` if a transfer holds it.

    The lock file stays. A part that cannot be deleted is ``folder``.
    """
    part = partial_path(entry, models_dir)
    with _PartLock(models_dir, entry.sha256), _refusals_named(part):
        part.unlink(missing_ok=True)


_CHUNK_BYTES = 64 * 1024
# How often the calling thread looks at ``should_cancel`` while an attempt runs.
_POLL_SECONDS = 0.1
# How long Cancel waits for an attempt to close the part before the lock goes.
_JOIN_SECONDS = 1.0
_TIMEOUT = httpx.Timeout(30.0, connect=15.0)
_CONTENT_RANGE = re.compile(r"bytes (\d+)-\d+/(\d+)")
# Attempts per consented download, and the waits before attempts 2 to 5.
MAX_ATTEMPTS = 5
RETRY_WAITS: tuple[float, ...] = (2.0, 4.0, 8.0, 16.0)
# Where a file is asked for once when its pinned revision is gone.
_FALLBACK_REVISION = "main"


def download_url(entry: CatalogEntry, revision: str | None = None) -> str:
    """Return the URL ``entry``'s file is fetched from, at ``revision`` (default: its pin)."""
    return f"{_endpoint()}/{entry.repo_id}/resolve/{revision or entry.revision}/{entry.filename}"


def _ssl_context() -> ssl.SSLContext:
    """Trust the OS certificate store, so a proxy the system trusts does not break TLS.

    Integrity rests on the pinned sha256, never on the certificate.
    """
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _write_error(path: Path, exc: OSError) -> AcquisitionError:
    """``disk`` for a full volume, ``folder`` for any other refused write."""
    if exc.errno == errno.ENOSPC:
        return AcquisitionError("disk")
    return _folder_error(path, exc)


@contextlib.contextmanager
def _refusals_named(path: Path) -> Generator[None]:
    """Raise an ``OSError`` on the app's own ``path`` as ``disk`` or ``folder``."""
    try:
        yield
    except OSError as exc:
        raise _write_error(path, exc) from exc


class _RetryableError(AcquisitionError):
    """A failure the next attempt may get past: a dropped connection, 429, 5xx, a short body."""

    def __init__(self) -> None:
        """A ``network`` failure, until the attempts run out."""
        super().__init__("network")


class _MissingRevisionError(AcquisitionError):
    """A 404 or 410: the pinned revision may be gone while its file lives on at ``main``."""

    def __init__(self) -> None:
        """An ``http`` failure, unless the fallback request finds the file."""
        super().__init__("http")


# Certificate codes that mean the clock is off: OpenSSL's not-yet-valid (9) and
# expired (10), and Windows' CERT_E_EXPIRED, which truststore reports there.
_TLS_CLOCK_CODES = frozenset({9, 10, 0x800B0101})
_CONNECT_CAUSES = (ssl.SSLCertVerificationError, socket.gaierror, ConnectionRefusedError)


def _connect_cause(exc: httpx.ConnectError) -> BaseException | None:
    """Return the certificate, lookup or refusal error behind ``exc``, else ``None``.

    Each link is followed through ``__cause__``, or ``__context__`` when there
    is no cause: httpcore keeps the OS error as context. Only types are read.
    """
    seen: set[int] = set()
    link: BaseException | None = exc
    while link is not None and id(link) not in seen:
        if isinstance(link, _CONNECT_CAUSES):
            return link
        seen.add(id(link))
        link = link.__cause__ if link.__cause__ is not None else link.__context__
    return None


def _classify(exc: httpx.ConnectError) -> AcquisitionError | None:
    """``tls`` for a refused certificate, ``unreachable`` for a refused port or failed lookup.

    ``None`` leaves every other connect failure to the ``network`` retries.
    """
    cause = _connect_cause(exc)
    if isinstance(cause, ssl.SSLCertVerificationError):
        reason: TlsReason = "clock" if cause.verify_code in _TLS_CLOCK_CODES else "unverified"
        logger = get_logger()
        logger.warning("Certificate refused: tls/%s, verify_code %d", reason, cause.verify_code)
        return AcquisitionError("tls", reason)
    if cause is None:
        return None
    return AcquisitionError("unreachable")


def _accept(response: httpx.Response, entry: CatalogEntry, part_bytes: int) -> int:
    """Return the offset ``response``'s body starts at, or raise before a byte is written.

    A redirect's ``x-linked-etag`` must be the pinned hash; a 206 must start
    where the part ends; either status must advertise the pinned size.
    """
    status = response.status_code
    if status == HTTPStatus.TOO_MANY_REQUESTS or status >= HTTPStatus.INTERNAL_SERVER_ERROR:
        raise _RetryableError
    if status in {HTTPStatus.NOT_FOUND, HTTPStatus.GONE}:
        raise _MissingRevisionError
    if status not in {HTTPStatus.OK, HTTPStatus.PARTIAL_CONTENT}:
        kind: ErrorKind = "http"
    elif _advertises_the_pin(response, entry, part_bytes):
        return part_bytes if status == HTTPStatus.PARTIAL_CONTENT else 0
    else:
        kind = "size"
    raise AcquisitionError(kind)


def _header(response: httpx.Response, name: str) -> str | None:
    return cast("str | None", response.headers.get(name))


def _advertises_the_pin(response: httpx.Response, entry: CatalogEntry, part_bytes: int) -> bool:
    """Whether a 200 or 206 names the pinned hash (when it names one) and the pinned size."""
    first = response.history[0] if response.history else response
    etag = _header(first, "x-linked-etag")
    if etag is not None and etag.strip('"') != entry.sha256:
        return False
    if response.status_code == HTTPStatus.PARTIAL_CONTENT:
        match = _CONTENT_RANGE.fullmatch(_header(response, "content-range") or "")
        return match is not None and (int(match[1]), int(match[2])) == (
            part_bytes,
            entry.size_bytes,
        )
    length = _header(response, "content-length")
    return length is None or length == str(entry.size_bytes)


class _NetworkStream(Protocol):
    """What the cancel reads of httpcore's ``network_stream`` response extension."""

    def get_extra_info(self, info: str) -> object:
        """Return the stream's ``info`` (``"socket"``: the socket), or ``None``."""
        ...


def _interrupt(response: httpx.Response) -> None:
    """End a read blocked on ``response``'s socket, on either OS.

    A socket shutdown wakes a blocked read at once on Linux and closing the
    response does so on Windows; neither does it on the other OS, so both run.
    """
    stream = cast("_NetworkStream | None", response.extensions.get("network_stream"))
    sock = stream.get_extra_info("socket") if stream is not None else None
    if isinstance(sock, socket.socket):
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(OSError, httpx.HTTPError):
        response.close()


@final
class _Transfer:
    """One download's part, its running hash, and the gate every write passes.

    The attempt's helper thread writes; the calling thread may cancel. A write
    happens under the gate only while ``cancelled`` is false, so once
    ``cancel`` returns no byte reaches the part.
    """

    def __init__(
        self,
        entry: CatalogEntry,
        part: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> None:
        """Pick up ``part`` where it ends, hashing the bytes already there."""
        self.entry: CatalogEntry = entry
        self.part: Path = part
        self.should_cancel: Callable[[], bool] = should_cancel
        self.cancelled: bool = False
        self.response: httpx.Response | None = None
        self._on_progress: Callable[[TransferProgress], None] = on_progress
        self._gate: threading.Lock = threading.Lock()
        self._digest = hashlib.sha256()
        self.done: int = 0
        st = _stat_or_none(part, follow=True)
        if st is not None and st.st_size > 0:
            with part.open("rb") as file:
                while block := file.read(_HASH_BLOCK):
                    self._digest.update(block)
                    self.done += len(block)
        self._throttle: _ProgressThrottle = _ProgressThrottle(
            on_progress, total=entry.size_bytes, base=self.done
        )

    def headers(self) -> dict[str, str]:
        """The request's headers: the body as stored, from where the part ends."""
        headers = {"Accept-Encoding": "identity"}
        if self.done:
            headers["Range"] = f"bytes={self.done}-"
        return headers

    def begin(self, attempt: int) -> None:
        """Name ``attempt`` in every report from now on, starting with one right away."""
        self._throttle.attempt = attempt
        self._throttle.report(self.done, force=True)

    def countdown(self, attempt: int, remaining: float) -> None:
        """Report the whole seconds left before ``attempt`` starts, unthrottled."""
        seconds = float(math.ceil(remaining))
        progress = TransferProgress(self.done, self.entry.size_bytes, 0.0, None, attempt, seconds)
        _deliver(self._on_progress, progress)

    def cancel(self) -> bool:
        """Stop every later write, then cut a live response off; whether there was one."""
        self._stop()
        response = self.response
        if response is None:
            return False
        _interrupt(response)
        return True

    def _stop(self) -> None:
        with self._gate:
            self.cancelled = True

    def receive(self, response: httpx.Response) -> None:
        """Check ``response`` and write its body to the part, chunk by chunk."""
        with contextlib.ExitStack() as stack:
            with self._gate:
                if self.cancelled:
                    return
                self.response = response
                if _accept(response, self.entry, self.done) == 0:
                    self._digest = hashlib.sha256()
                    self.done = 0
                try:
                    file = self.part.open("ab" if self.done else "wb")
                except OSError as exc:
                    raise _write_error(self.part, exc) from exc
                _ = stack.callback(self._close, file)
            for chunk in response.iter_bytes(chunk_size=_CHUNK_BYTES):
                if not self._write(file, chunk):
                    return
                self._throttle.report(self.done)
                if self.should_cancel():
                    self._stop()
                    return

    def _write(self, file: BinaryIO, chunk: bytes) -> bool:
        with self._gate:
            if self.cancelled:
                return False
            if self.done + len(chunk) > self.entry.size_bytes:
                past_the_end: ErrorKind = "size"
                raise AcquisitionError(past_the_end)
            try:
                _ = file.write(chunk)
                file.flush()
            except OSError as exc:
                raise _write_error(self.part, exc) from exc
            self._digest.update(chunk)
            self.done += len(chunk)
        return True

    def _close(self, file: BinaryIO) -> None:
        """Close the part; its last flush can fail like any write, so it is named like one."""
        try:
            file.close()
        except OSError as exc:
            raise _write_error(self.part, exc) from exc

    def finished(self) -> str:
        """Report the last byte and return the sha256 of the whole part."""
        self._throttle.report(self.done, force=True)
        return self._digest.hexdigest()


def _attempt(transfer: _Transfer, url: str, failures: list[Exception]) -> None:
    """The helper thread's body: one GET into the part; a failure lands in ``failures``."""
    try:
        with (
            httpx.Client(
                verify=_ssl_context(), timeout=_TIMEOUT, follow_redirects=True, trust_env=True
            ) as client,
            client.stream("GET", url, headers=transfer.headers()) as response,
        ):
            transfer.receive(response)
    except Exception as exc:
        logger = get_logger()
        logger.debug("A download attempt ended on %s", type(exc).__name__, exc_info=True)
        failures.append(exc)


def _run_attempt(transfer: _Transfer, url: str) -> None:
    """Run one attempt on a helper thread, watching ``should_cancel`` while it runs.

    On Cancel a live response is interrupted and the helper gets a moment to
    close the part before the lock goes; one still waiting for the headers
    holds no part and is left behind, so a silent server cannot hold Cancel
    for the read timeout.
    """
    failures: list[Exception] = []
    helper = threading.Thread(
        target=_attempt, args=(transfer, url, failures), name="model-download", daemon=True
    )
    helper.start()
    while helper.is_alive():
        helper.join(_POLL_SECONDS)
        if helper.is_alive() and transfer.should_cancel():
            if transfer.cancel():
                helper.join(_JOIN_SECONDS)
            raise AcquisitionCancelledError
    if transfer.cancelled:
        raise AcquisitionCancelledError
    failure = failures[0] if failures else None
    if isinstance(failure, httpx.ConnectError) and (classified := _classify(failure)) is not None:
        raise classified from failure
    if isinstance(failure, httpx.TransportError):
        raise _RetryableError from failure
    if isinstance(failure, (httpx.HTTPError, httpx.InvalidURL)):
        network: ErrorKind = "network"
        raise AcquisitionError(network) from failure
    if failure is not None:
        raise failure
    if transfer.done != transfer.entry.size_bytes:
        raise _RetryableError


# The clock a retry wait sleeps on; tests replace it.
_sleep = time.sleep


def _wait(
    seconds: float, should_cancel: Callable[[], bool], on_tick: Callable[[float], None]
) -> None:
    """Sleep ``seconds`` in steps of at most ``_POLL_SECONDS``; Cancel ends it at once.

    ``on_tick(remaining)`` runs at the start and each time the whole seconds
    left drop.
    """
    end = _now() + seconds
    shown: int | None = None
    while (remaining := end - _now()) > 0:
        if should_cancel():
            raise AcquisitionCancelledError
        if math.ceil(remaining) != shown:
            shown = math.ceil(remaining)
            on_tick(remaining)
        _sleep(min(_POLL_SECONDS, remaining))


def _may_retry(exc: AcquisitionError, attempt: int) -> bool:
    """Whether ``exc`` on ``attempt`` earns another: a network failure up to ``MAX_ATTEMPTS``.

    An unreachable host gets one retry; any other failure none.
    """
    if isinstance(exc, _RetryableError):
        return attempt < MAX_ATTEMPTS
    return exc.kind == "unreachable" and attempt == 1


def _fetch_part(transfer: _Transfer) -> None:
    """Run attempts until the part is whole.

    What may pass is retried up to ``MAX_ATTEMPTS`` with ``RETRY_WAITS``
    between them, each resuming from the part; an unreachable host is retried
    once, a refused certificate never. A missing pinned revision gets
    one request at ``main``, kept for the rest of the download: the sha256
    still decides.
    """
    entry = transfer.entry
    logger = get_logger()
    revision: str | None = None
    attempt = 1
    while True:
        transfer.begin(attempt)
        try:
            _run_attempt(transfer, download_url(entry, revision))
        except _MissingRevisionError:
            if revision is not None or entry.revision == _FALLBACK_REVISION:
                raise
            logger.info(
                "%s: the pinned revision is gone; trying %s", entry.filename, _FALLBACK_REVISION
            )
            revision = _FALLBACK_REVISION
        except AcquisitionError as exc:
            if not _may_retry(exc, attempt):
                raise
            wait = RETRY_WAITS[attempt - 1]
            cause = type(exc.__cause__).__name__ if exc.__cause__ else "a server error"
            logger.info(
                "%s: attempt %d failed (%s) on %s; retry in %.0f s",
                entry.filename,
                attempt,
                exc.kind,
                cause,
                wait,
            )
            attempt += 1
            _wait(wait, transfer.should_cancel, functools.partial(transfer.countdown, attempt))
        else:
            return


def _preflight(entry: CatalogEntry, models_dir: Path) -> int:
    """Under the part lock: drop an oversized part, check the disk, return the part's size."""
    part = partial_path(entry, models_dir)
    st = _stat_or_none(part, follow=True)
    if st is not None and st.st_size > entry.size_bytes:
        logger = get_logger()
        logger.info("%s: discarding a part larger than the file", entry.filename)
        part.unlink()
        st = None
    needed, free = disk_need(entry, models_dir)
    if free < needed:
        logger = get_logger()
        logger.info("%s: %d bytes needed, %d free", entry.filename, needed, free)
        short: ErrorKind = "disk"
        raise AcquisitionError(short)
    return 0 if st is None else st.st_size


def _put_in_place(source: Path, dest: Path) -> None:
    """Rename ``source`` to ``dest``; the record of what was there before goes with it."""
    _ = source.replace(dest)
    _discard(sidecar_path(dest))


def _finish(entry: CatalogEntry, models_dir: Path, part: Path, digest: str) -> Path:
    """Place verified bytes, or keep them as the part when a file already sits there."""
    if digest != entry.sha256:
        logger = get_logger()
        logger.warning("%s: the bytes do not match the pinned hash", entry.filename)
        part.unlink(missing_ok=True)
        mismatch: ErrorKind = "hash"
        raise AcquisitionError(mismatch)
    dest = models_dir / entry.filename
    if _stat_or_none(dest, follow=False) is not None:
        return part
    _put_in_place(part, dest)
    _ = _write_sidecar(dest, sha256=digest, source="download")
    return dest


def download(
    entry: CatalogEntry,
    models_dir: Path,
    *,
    on_progress: Callable[[TransferProgress], None],
    should_cancel: Callable[[], bool],
) -> Path:
    """Fetch ``entry``'s pinned file into ``models_dir`` and return where its bytes are.

    Checks, in order and before any connection: the offline flag, the folder,
    the part lock, the free space; a part already complete is hashed with no
    request at all. The bytes are kept only when their size and sha256 match
    the pin. Returns the placed file, or the verified part when a file already
    sits at the destination (Repair swaps it in). No token, netrc or hub cache
    is read. ``on_progress`` and ``should_cancel`` may run on a helper thread,
    so ``should_cancel`` must be thread-safe; a consumer that raises is logged
    and ignored.

    Raises ``ValueError`` for a retired entry, ``AcquisitionError`` for a
    failure and ``AcquisitionCancelledError`` when ``should_cancel`` turns true.
    """
    if entry.retired:
        msg = f"{entry.id} is retired: it is never downloaded"
        raise ValueError(msg)
    refusal: ErrorKind | None = (
        "offline" if is_offline() else None if models_dir.is_dir() else "folder"
    )
    if refusal is not None:
        raise AcquisitionError(refusal)
    logger = get_logger()
    with _PartLock(models_dir, entry.sha256):
        part = partial_path(entry, models_dir)
        with _refusals_named(part):
            part_bytes = _preflight(entry, models_dir)
        logger.info("%s: %d of %d bytes present", entry.filename, part_bytes, entry.size_bytes)
        if part_bytes == entry.size_bytes:
            with _refusals_named(part):
                digest = _hash_file(part, total=part_bytes, on_progress=on_progress)
        else:
            with _refusals_named(part):
                transfer = _Transfer(
                    entry, part, on_progress=on_progress, should_cancel=should_cancel
                )
            started = _now()
            _fetch_part(transfer)
            digest = transfer.finished()
            logger.info(
                "%s: %d bytes in %.1f s",
                entry.filename,
                transfer.done - part_bytes,
                _now() - started,
            )
        with _refusals_named(part):
            return _finish(entry, models_dir, part, digest)


def _replace_error(path: Path, exc: OSError) -> AcquisitionError:
    """``in_use`` when the OS refuses to replace a file someone holds open, else ``folder``.

    The same error in a folder the app may not write to says nothing about the file.
    """
    if isinstance(exc, PermissionError) and os.access(path.parent, os.W_OK):
        logger = get_logger()
        logger.info("%s is in use; it was not replaced", path.name)
        in_use: ErrorKind = "in_use"
        return AcquisitionError(in_use)
    return _folder_error(path, exc)


def adopt_interrupted(entry: CatalogEntry, models_dir: Path, path: Path) -> bool:
    """Move the app's own interrupted download at ``path`` into the part, so Repair resumes it.

    Only a real file (never a link) smaller than the pin, whose sidecar says
    the app downloaded it, with no part already there, is moved; its stale
    sidecar goes with it, or stays where it cannot be deleted: it fits no
    other file. Anything else is left untouched and ``False`` returned.
    Raises ``AcquisitionError`` (``locked``, ``in_use``, ``folder``).
    """
    part = partial_path(entry, models_dir)
    with _PartLock(models_dir, entry.sha256), _refusals_named(path):
        st = _stat_or_none(path, follow=False)
        sidecar = read_sidecar(path)
        if (
            st is None
            or stat.S_ISLNK(st.st_mode)
            or st.st_size >= entry.size_bytes
            or _stat_or_none(part, follow=False) is not None
            or sidecar is None
            or sidecar.source != "download"
        ):
            return False
        try:
            _ = path.replace(part)
        except OSError as exc:
            raise _replace_error(path, exc) from exc
        _discard(sidecar_path(path))
    logger = get_logger()
    logger.info("%s: resuming the interrupted download at %d bytes", entry.filename, st.st_size)
    return True


def swap_in(entry: CatalogEntry, models_dir: Path, *, source: SidecarSource = "download") -> Path:
    """Replace ``entry``'s file with the verified part that ``download`` left, and record it.

    A link at the destination is replaced itself, never its target. A refused
    replace keeps the part for the next attempt: ``in_use`` when the file is
    held open, ``folder`` for any other refusal; ``hash`` when no complete
    part is there. No ``OSError`` escapes. A record that cannot be written is
    no failure: the good file is in place.
    """
    dest = models_dir / entry.filename
    with _PartLock(models_dir, entry.sha256):
        part = partial_path(entry, models_dir)
        try:
            st = _stat_or_none(part, follow=True)
            if st is None or st.st_size != entry.size_bytes:
                missing: ErrorKind = "hash"
                raise AcquisitionError(missing)
            _put_in_place(part, dest)
            _ = _write_sidecar(dest, sha256=entry.sha256, source=source)
        except OSError as exc:
            raise _replace_error(dest, exc) from exc
    return dest


def _import_size(source: Path, models_dir: Path) -> int:
    """Refuse a missing folder, a source that is no readable ``*.gguf`` file, or one already here.

    Returns the source's size.
    """
    if not models_dir.is_dir():
        no_folder: ErrorKind = "folder"
        raise AcquisitionError(no_folder)
    unusable: ErrorKind = "source"
    if source.suffix.casefold() != ".gguf":
        raise AcquisitionError(unusable)
    try:
        st = source.stat()
        inside = source.parent.samefile(models_dir)
    except OSError as exc:
        raise AcquisitionError(unusable) from exc
    # Checked before the open: opening a pipe would block.
    if not stat.S_ISREG(st.st_mode):
        raise AcquisitionError(unusable)
    try:
        with source.open("rb"):
            pass
    except OSError as exc:
        raise AcquisitionError(unusable) from exc
    if inside:
        here: ErrorKind = "exists"
        raise AcquisitionError(here)
    return st.st_size


def _inspect(inspect: Callable[[Path], object], path: Path) -> None:
    """Run the inspector on ``path``: ``incompatible`` if the app cannot load it.

    One that cannot be read is ``source``.
    """
    try:
        _ = inspect(path)
    except OSError as exc:
        unreadable: ErrorKind = "source"
        raise AcquisitionError(unreadable) from exc
    except IncompatibleModelError as exc:
        refused: ErrorKind = "incompatible"
        raise AcquisitionError(refused, exc.reason) from exc


def _sweep_imports(models_dir: Path) -> None:
    """Delete the copies earlier imports left behind.

    One whose lock is held is in use and stays; so does one that cannot be deleted.
    """
    for part in sorted((models_dir / ".partial").glob("import-*.part")):
        try:
            with _PartLock(models_dir, part.stem):
                _discard(part)
        except AcquisitionError as exc:
            logger = get_logger()
            logger.info("%s was kept: its lock is refused (%s)", part.name, exc)
        else:
            _discard(part.with_suffix(".lock"))


def _open_for_copy(
    files: contextlib.ExitStack[bool | None], source: Path, copy: Path
) -> tuple[BinaryIO, BinaryIO]:
    """Open ``source`` to read (``source`` if refused) and create ``copy`` (a write failure)."""
    try:
        reader = files.enter_context(source.open("rb"))
    except OSError as exc:
        unreadable: ErrorKind = "source"
        raise AcquisitionError(unreadable) from exc
    try:
        writer = files.enter_context(copy.open("xb"))
    except OSError as exc:
        raise _write_error(copy, exc) from exc
    return reader, writer


def _copy_block(reader: BinaryIO, writer: BinaryIO, copy: Path) -> bytes:
    """Copy one block, empty at the end; a failed read is ``source``."""
    try:
        block = reader.read(_HASH_BLOCK)
    except OSError as exc:
        unreadable: ErrorKind = "source"
        raise AcquisitionError(unreadable) from exc
    try:
        _ = writer.write(block)
    except OSError as exc:
        raise _write_error(copy, exc) from exc
    return block


def _copy_source(
    source: Path,
    copy: Path,
    size: int,
    on_progress: Callable[[TransferProgress], None],
    should_cancel: Callable[[], bool],
) -> str:
    """Copy ``source`` into the new file ``copy``, hashing as it goes; return the sha256.

    A source whose size moves during the copy is ``source``.
    """
    digest = hashlib.sha256()
    throttle = _ProgressThrottle(on_progress, total=size)
    done = 0
    with contextlib.ExitStack() as files:
        reader, writer = _open_for_copy(files, source, copy)
        while True:
            if should_cancel():
                raise AcquisitionCancelledError
            block = _copy_block(reader, writer, copy)
            if not block:
                break
            digest.update(block)
            done += len(block)
            throttle.report(done)
    throttle.report(done, force=True)
    try:
        moved = done != size or source.stat().st_size != size
    except OSError:
        moved = True
    if moved:
        changed: ErrorKind = "source"
        raise AcquisitionError(changed)
    return digest.hexdigest()


def _place_pinned(entry: CatalogEntry, models_dir: Path, copy: Path) -> Path:
    """Place a copy of a pinned file; over an existing unverified file, leave it as the part."""
    dest = models_dir / entry.filename
    try:
        if _stat_or_none(dest, follow=False) is None:
            _put_in_place(copy, dest)
            _ = _write_sidecar(dest, sha256=entry.sha256, source="import")
            return dest
        if file_status(models_dir, entry, dest) == "verified":
            return dest
        with _PartLock(models_dir, entry.sha256):
            part = partial_path(entry, models_dir)
            _ = copy.replace(part)
    except OSError as exc:
        raise _write_error(dest, exc) from exc
    return part


def _local_name(name: str, models_dir: Path, catalog: Sequence[CatalogEntry]) -> str:
    """``name``, unless it is a catalog filename: then the first free ``<stem>-local[-n].gguf``."""
    taken = {entry.filename.casefold() for entry in catalog}
    if name.casefold() not in taken:
        return name
    stem = Path(name).stem
    candidate, n = f"{stem}-local.gguf", 1
    while (
        candidate.casefold() in taken
        or _stat_or_none(models_dir / candidate, follow=False) is not None
    ):
        n += 1
        candidate = f"{stem}-local-{n}.gguf"
    return candidate


def _same_bytes(
    path: Path,
    other: Path,
    size: int,
    on_progress: Callable[[TransferProgress], None],
    should_cancel: Callable[[], bool],
) -> bool:
    """Whether ``other`` holds the ``size`` bytes of ``path``; not when either cannot be read.

    Stops at the first block that differs, so only equal files are read whole.
    """
    throttle = _ProgressThrottle(on_progress, total=size)
    done = 0
    try:
        if other.stat().st_size != size:
            return False
        with path.open("rb") as file, other.open("rb") as other_file:
            while block := file.read(_HASH_BLOCK):
                if should_cancel():
                    raise AcquisitionCancelledError
                if other_file.read(_HASH_BLOCK) != block:
                    return False
                done += len(block)
                throttle.report(done)
    except OSError:
        return False
    return True


def _free_name(
    name: str,
    models_dir: Path,
    catalog: Sequence[CatalogEntry],
    same_bytes: Callable[[Path], bool],
) -> Path:
    """Where a local file called ``name`` goes; ``exists`` when a file is there already.

    The reason is ``name-taken`` unless ``same_bytes`` says it is the same model.
    """
    dest = models_dir / _local_name(name, models_dir, catalog)
    with _refusals_named(dest):
        is_free = _stat_or_none(dest, follow=False) is None
    if is_free:
        return dest
    taken: ErrorKind = "exists"
    raise AcquisitionError(taken, "" if same_bytes(dest) else "name-taken")


def import_file(
    source: Path,
    models_dir: Path,
    catalog: Sequence[_Entry],
    *,
    inspect: Callable[[Path], object],
    on_progress: Callable[[TransferProgress], None],
    should_cancel: Callable[[], bool],
) -> tuple[Path, _Entry | None]:
    """Copy the user's model file ``source`` into ``models_dir`` and return where it landed.

    ``inspect`` (a GGUF header check) runs on the source before a byte is
    copied, then on the copy before a local file is placed, so nothing
    unchecked is ever selectable. A taken name is refused before the copy, and
    again after it, in case it was taken meanwhile. A copy whose size and
    sha256 match an entry of ``catalog`` (retired included) becomes that entry:
    placed and recorded, or left as the entry's part when an unverified file
    sits at its name (the caller swaps it in with ``swap_in(...,
    source="import")``). Any other file keeps its name, unless that is a
    catalog filename, and gets no sidecar. The source is only read. Returns
    ``(path, entry)``, ``entry`` ``None`` for a local file.

    Raises ``AcquisitionError`` (``folder``, ``source``, ``exists``,
    ``incompatible``, ``disk``, ``locked``) or ``AcquisitionCancelledError``;
    a failed or cancelled copy is deleted.
    """
    size = _import_size(source, models_dir)
    _inspect(inspect, source)

    def same_bytes(file: Path, dest: Path) -> bool:
        return _same_bytes(file, dest, size, on_progress, should_cancel)

    # A source as large as a pinned file may be that model, which has a name of its own.
    if all(entry.size_bytes != size for entry in catalog):
        _ = _free_name(source.name, models_dir, catalog, functools.partial(same_bytes, source))
    with _refusals_named(models_dir):
        free = shutil.disk_usage(models_dir).free
    if free < size + DISK_HEADROOM_BYTES:
        short: ErrorKind = "disk"
        raise AcquisitionError(short)
    _sweep_imports(models_dir)
    stem = f"import-{uuid.uuid4().hex}"
    copy = models_dir / ".partial" / f"{stem}.part"
    try:
        with _PartLock(models_dir, stem):
            try:
                digest = _copy_source(source, copy, size, on_progress, should_cancel)
                entry = next(
                    (c for c in catalog if (c.size_bytes, c.sha256) == (size, digest)), None
                )
                if entry is None:
                    _inspect(inspect, copy)
                    placed = _free_name(
                        source.name, models_dir, catalog, functools.partial(same_bytes, copy)
                    )
                    with _refusals_named(placed):
                        _ = copy.replace(placed)
                else:
                    placed = _place_pinned(entry, models_dir, copy)
            finally:
                _discard(copy)
    finally:
        _discard(copy.with_suffix(".lock"))
    logger = get_logger()
    logger.info("Imported %d bytes as %s", size, placed.name)
    return placed, entry
