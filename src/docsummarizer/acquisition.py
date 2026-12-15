# SPDX-License-Identifier: MIT
"""Model acquisition: the download states, file status, the verification sidecar and Verify.

The screens read one ``DownloadInfo`` map for the model being fetched or
imported. A model file's status comes from one ``stat`` and its sidecar, the
small JSON record a full hash leaves beside the file; status never hashes.
Only ``verify`` (and the load gate, through it) reads a whole file. A
resumable part is guarded by a sibling lock file, so a second window is
refused at once instead of waiting. Every function takes the resolved
``models_dir``: this module reads no settings.
Catalog entries arrive as arguments, typed by ``CatalogEntry``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
import typing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, Self, TypedDict, TypeVar, cast
from urllib.parse import urlsplit

from docsummarizer.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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
    for ``tls`` and empty otherwise.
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

    Unknown keys are tolerated; a sidecar naming another file is invalid.
    """
    try:
        data = cast("object", json.loads(sidecar_path(path).read_bytes()))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return _sidecar_fields(cast("dict[str, object]", data), path.name)


def _write_sidecar(
    path: Path, *, sha256: str, source: SidecarSource, st: os.stat_result | None = None
) -> Sidecar:
    """Record ``sha256`` as ``path``'s measured hash, keyed on its ``stat`` (``st`` if given).

    The record is written to a temporary file beside it and renamed over the
    old one, so a reader never sees half a sidecar; the temporary file is
    removed on any failure. A link's sidecar sits beside the link and is keyed
    on the target's ``stat``.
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
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".sidecar-", suffix=".tmp")
    os.close(fd)
    temp = Path(name)
    try:
        _ = temp.write_text(json.dumps(asdict(sidecar)), encoding="utf-8")
        _ = temp.replace(sidecar_path(path))
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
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
    """

    def __init__(self, consumer: Callable[[TransferProgress], None] | None, *, total: int) -> None:
        """Start the clock for ``total`` bytes."""
        self._consumer: Callable[[TransferProgress], None] | None = consumer
        self._total: int = total
        self._start: float = _now()
        self._last: float | None = None

    def report(self, done: int, *, final: bool = False) -> None:
        """Report ``done`` bytes, unless the last report is under an interval old."""
        if self._consumer is None:
            return
        now = _now()
        if not final and self._last is not None and now - self._last < _PROGRESS_INTERVAL:
            return
        self._last = now
        elapsed = now - self._start
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self._total - done) / rate if rate > 0 else None
        try:
            self._consumer(TransferProgress(done, self._total, rate, eta))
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
    throttle.report(done, final=True)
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
    whose hash is interrupted. A link is only read: its sidecar goes beside it.
    Opens no connection and builds nothing.
    """
    before = _stat_or_none(path, follow=True)
    if before is None:
        return file_status(models_dir, entry, path)
    if before.st_size != entry.size_bytes:
        return "damaged"
    prior = read_sidecar(path)
    measured = _hash_file(path, total=before.st_size, on_progress=on_progress)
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

    Blocks for a full hash when the catalog file has no current sidecar (a
    file from before sidecars existed): call it off the GUI thread. The hash
    then records a sidecar, so the next call costs one ``stat``. Every other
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


def _folder_error(path: Path, exc: OSError) -> AcquisitionError:
    logger = get_logger()
    logger.warning("The models folder refused %s: errno %s", path.name, exc.errno)
    return AcquisitionError("folder")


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

    The lock file stays.
    """
    with _PartLock(models_dir, entry.sha256):
        partial_path(entry, models_dir).unlink(missing_ok=True)
