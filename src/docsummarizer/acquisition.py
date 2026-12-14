# SPDX-License-Identifier: MIT
"""Model acquisition's types: the download states and the download map's shape.

The screens read one ``DownloadInfo`` map for the model being fetched or
imported. Only the types and their idle values live here; the transfer, the
hash check and the import that drive them come later.
"""

from __future__ import annotations

import typing
from typing import Literal, TypedDict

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
