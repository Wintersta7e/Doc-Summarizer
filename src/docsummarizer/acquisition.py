# SPDX-License-Identifier: MIT
"""Model acquisition: the download states, file status and the verification sidecar.

The screens read one ``DownloadInfo`` map for the model being fetched or
imported. A model file's status comes from one ``stat`` and its sidecar, the
small JSON record a full hash leaves beside the file; status never hashes.
Every function takes the resolved ``models_dir``: this module reads no
settings. Catalog entries arrive as arguments, typed by ``CatalogEntry``.
"""

from __future__ import annotations

import json
import re
import stat
import typing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol, TypedDict, cast

if TYPE_CHECKING:
    import os
    from pathlib import Path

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
