# SPDX-License-Identifier: MIT
"""The part lock and the checks a download runs before it connects.

``test_part_lock_refuses_a_second_holder`` catches a second window that blocks
on (or shares) another transfer's part instead of being refused at once, and a
lock a dead holder never gives back; ``test_part_lock_failures_are_folder``
catches a share without locks reported as another transfer holding the part;
``test_disk_need_counts_the_part`` catches a resumed download asking for the
whole file again; ``test_delete_partial_needs_the_lock`` catches Delete
pulling a part out from under a running transfer.
"""

from __future__ import annotations

import errno
import logging
import shutil
import threading
import time
from typing import TYPE_CHECKING, NamedTuple, NoReturn

import pytest

from docsummarizer import acquisition
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    AcquisitionError,
    _PartLock,
    delete_partial,
    disk_need,
    download_host,
    downloadable_entry,
    is_offline,
    partial_path,
)
from tests.acquisition_fakes import entry_for, payload, run_child

if TYPE_CHECKING:
    from pathlib import Path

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
