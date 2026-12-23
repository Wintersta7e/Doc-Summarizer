# SPDX-License-Identifier: MIT
"""Verification records count only when this install signed them.

``test_a_record_that_came_with_the_folder_is_not_trusted`` catches a wrong file
called verified on the word of whoever prepared the folder;
``test_changing_any_field_voids_the_record`` catches a field, an unknown one
included, left out of the signature; ``test_signature_covers_the_exact_bytes``
pins what is signed; ``test_a_record_nested_too_deep_is_no_record`` catches a
crafted record that breaks the listing.

The key: ``test_the_first_key_wins`` and
``test_two_processes_starting_together_share_one_key`` catch a second starter
that replaces the key and voids the first one's records;
``test_an_unusable_key_is_left_alone`` and
``test_unwritable_app_data_still_loads`` catch a broken key used, replaced or
turned into a crash; ``test_listing_reads_the_key_once`` catches a key read per
file; ``test_the_key_follows_app_data`` catches one kept across a redirect.

``test_a_record_that_cannot_be_written_fails_nothing`` catches a good file in
place reported as a failed repair, download, import or check because the disk
had no room for its record, and that file called verified by a later session.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from docsummarizer import acquisition
from docsummarizer.acquisition import (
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
from docsummarizer.paths import app_data_dir, redirected_app_data
from tests.acquisition_fakes import entry_for, payload, release_child, run_child, snapshot

if TYPE_CHECKING:
    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_DATA = payload(4096, seed=21)
_ENTRY = entry_for(_DATA)
_KEY = bytes(range(32))


@pytest.fixture
def models(tmp_path: Path) -> Path:
    """A models folder apart from app data."""
    folder = tmp_path / "models"
    folder.mkdir()
    return folder


def _key_file() -> Path:
    return app_data_dir("config") / "verification-key"


def _record(path: Path, **changes: object) -> dict[str, object]:
    """An unsigned record that names ``path``'s own size and time and the pinned hash."""
    st = path.stat()
    fields: dict[str, object] = {
        "filename": path.name,
        "size_bytes": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "sha256": _ENTRY.sha256,
        "source": "download",
        "hashed_at": "2026-01-02T03:04:05Z",
    }
    return fields | changes


def _mac(record: dict[str, object], key: bytes) -> str:
    """The signature written out by hand, never by the code under test."""
    signed = json.dumps(record, sort_keys=True).encode("ascii")
    return hmac.new(key, signed, "sha256").hexdigest()


def _put(path: Path, record: object) -> None:
    _ = sidecar_path(path).write_text(json.dumps(record), encoding="utf-8")


def _good(models: Path, entry: ModelConfig = _ENTRY, data: bytes = _DATA) -> Path:
    path = models / entry.filename
    _ = path.write_bytes(data)
    return path


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize(
    "mac",
    [
        "absent",
        "another-install",
        "empty",
        "not-text",
        "not-ascii",
        "upper-case",
    ],
)
def test_a_record_that_came_with_the_folder_is_not_trusted(models: Path, mac: str) -> None:
    """A file of zeros with the pinned size, and a record beside it that vouches for it."""
    _ = _key_file().write_bytes(_KEY)
    path = models / _ENTRY.filename
    _ = path.write_bytes(bytes(_ENTRY.size_bytes))
    record = _record(path)
    values: dict[str, object] = {
        "another-install": _mac(record, bytes(32)),
        "empty": "",
        "not-text": 7,
        "not-ascii": "\u00e9" * 64,
        "upper-case": _mac(record, _KEY).upper(),
    }
    _put(path, record if mac == "absent" else record | {"mac": values[mac]})
    verifying: list[str] = []

    before = file_status(models, _ENTRY, path)
    status = load_gate(_ENTRY, path, models, on_verifying=lambda: verifying.append(mac))

    _LOG.info("%s: %s, then %s, hashed %s", mac, before, status, verifying)
    assert (before, status, verifying) == ("unchecked", "damaged", [mac])
    kept = read_sidecar(path)
    assert kept is not None
    assert kept.sha256 == hashlib.sha256(bytes(_ENTRY.size_bytes)).hexdigest()
    assert kept.source == "existing"  # the foreign record's "download" is not taken over
    assert file_status(models, _ENTRY, path) == "damaged"


def test_signature_covers_the_exact_bytes(models: Path) -> None:
    _ = _key_file().write_bytes(_KEY)
    path = _good(models)
    assert verify(_ENTRY, path, models) == "verified"
    kept = read_sidecar(path)
    assert kept is not None
    st = path.stat()
    signed = (
        f'{{"filename": "{path.name}", "hashed_at": "{kept.hashed_at}", '
        f'"mtime_ns": {st.st_mtime_ns}, "sha256": "{_ENTRY.sha256}", '
        f'"size_bytes": {st.st_size}, "source": "existing"}}'
    )
    written = sidecar_path(path).read_text(encoding="utf-8")
    assert f'"mac": "{hmac.new(_KEY, signed.encode(), "sha256").hexdigest()}"' in written
    # The order and spacing on disk are not part of what is signed.
    record = _record(path, source="existing", hashed_at=kept.hashed_at)
    reordered = {"mac": _mac(record, _KEY)} | dict(reversed(record.items()))
    _ = sidecar_path(path).write_text(json.dumps(reordered, indent=2), encoding="utf-8")
    assert read_sidecar(path) == kept


def test_changing_any_field_voids_the_record(models: Path) -> None:
    _ = _key_file().write_bytes(_KEY)
    path = _good(models)
    record = _record(path, future_key=[1, 2])
    signed = record | {"mac": _mac(record, _KEY)}
    _put(path, signed)
    assert read_sidecar(path) is not None
    changes: dict[str, object] = {
        "size_bytes": 1,
        "mtime_ns": 1,
        "sha256": "f" * 64,
        "source": "import",
        "hashed_at": "2027-01-02T03:04:05Z",
        "future_key": [1, 3],
        "added": 1,
    }
    for name, value in changes.items():
        _put(path, signed | {name: value})
        assert read_sidecar(path) is None, name
    _put(path, {name: value for name, value in signed.items() if name != "future_key"})
    assert read_sidecar(path) is None
    # A record moved beside another file still names the first one.
    other = models / "other.gguf"
    _ = other.write_bytes(_DATA)
    _put(other, signed)
    assert read_sidecar(other) is None


def test_a_record_nested_too_deep_is_no_record(models: Path) -> None:
    path = _good(models)
    _ = sidecar_path(path).write_text("[" * 200_000, encoding="utf-8")
    assert file_status(models, _ENTRY, path) == "unchecked"


def test_a_status_check_makes_no_key(models: Path, tmp_path: Path) -> None:
    path = _good(models)
    record = _record(path)
    _put(path, record | {"mac": _mac(record, _KEY)})
    root = tmp_path / "fresh"
    with redirected_app_data(root):
        assert file_status(models, _ENTRY, path) == "unchecked"
    assert not root.exists()


def test_each_install_makes_its_own_key(models: Path, tmp_path: Path) -> None:
    path = _good(models)
    keys: list[bytes] = []
    for name in ("first", "second"):
        with redirected_app_data(tmp_path / name):
            assert file_status(models, _ENTRY, path) == "unchecked", name
            assert verify(_ENTRY, path, models) == "verified"
            assert file_status(models, _ENTRY, path) == "verified", name
            assert [p.name for p in _key_file().parent.iterdir()] == [_key_file().name]
            keys.append(_key_file().read_bytes())
    assert [len(key) for key in keys] == [32, 32]
    assert keys[0] != keys[1]


def test_the_key_file_is_for_its_owner_only(models: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("Windows keeps no owner-only mode; the user's profile folder guards the key")
    assert verify(_ENTRY, _good(models), models) == "verified"
    assert _key_file().stat().st_mode & 0o777 == 0o600


def test_the_first_key_wins(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another starter's key lands after this one looked and before it placed its own."""
    real = os.link
    placed: list[object] = []

    def late(src: Path, dst: Path) -> None:
        placed.append(dst)
        _ = _key_file().write_bytes(_KEY)
        real(src, dst)

    monkeypatch.setattr(os, "link", late)
    path = _good(models)
    assert verify(_ENTRY, path, models) == "verified"
    assert len(placed) == 1
    assert snapshot(_key_file().parent).keys() == {_key_file().name}
    assert _key_file().read_bytes() == _KEY
    kept = read_sidecar(path)
    assert kept is not None
    record = _record(path, source="existing", hashed_at=kept.hashed_at)
    assert _mac(record, _KEY) in sidecar_path(path).read_text(encoding="utf-8")


def test_two_processes_starting_together_share_one_key(models: Path) -> None:
    paths = [_good(models, entry_for(_DATA, filename=f"model-{n}.gguf")) for n in range(2)]
    children = [run_child("record", str(path)) for path in paths]
    for child in children:
        assert child.stdout is not None
        assert child.stdout.readline() == "ready\n"
    for child in children:
        assert child.stdin is not None
        _ = child.stdin.write("go\n")
        child.stdin.flush()
    answers = [release_child(child) for child in children]
    for child in children:
        assert child.stdout is not None
        child.stdout.close()
    assert answers == ["recorded\n", "recorded\n"]
    assert [p.name for p in _key_file().parent.iterdir()] == [_key_file().name]
    # Both records read as this install's own.
    assert [read_sidecar(path) is not None for path in paths] == [True, True]


@pytest.mark.parametrize("shape", ["empty", "short", "long", "folder"])
def test_an_unusable_key_is_left_alone(
    models: Path, caplog: pytest.LogCaptureFixture, shape: str
) -> None:
    contents = {"empty": b"", "short": _KEY[:31], "long": _KEY + b"\x00"}
    key_file = _key_file()
    if shape == "folder":
        key_file.mkdir()
    else:
        _ = key_file.write_bytes(contents[shape])
    path = _good(models)
    record = _record(path)
    _put(path, record | {"mac": _mac(record, contents.get(shape, b""))})
    folder_before = snapshot(models)
    verifying: list[str] = []

    with caplog.at_level(logging.DEBUG, logger="DocSummarizer"):
        before = file_status(models, _ENTRY, path)
        gates = [
            load_gate(_ENTRY, path, models, on_verifying=lambda: verifying.append(shape))
            for _ in range(2)
        ]

    assert before == "unchecked"
    assert gates == ["verified", "verified"]
    assert verifying == [shape]  # this session remembers what it hashed itself
    assert snapshot(models) == folder_before  # nothing written, nothing deleted
    assert key_file.is_dir() if shape == "folder" else key_file.read_bytes() == contents[shape]
    assert [p.name for p in key_file.parent.iterdir()] == [key_file.name]
    assert len(_warnings(caplog)) == 1, caplog.text
    assert key_file.name in _warnings(caplog)[0]


@pytest.mark.parametrize("blocked", ["config", "root"])
def test_unwritable_app_data_still_loads(
    models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocked: str
) -> None:
    """A file where the folder must go: refused on every system, whoever runs the test."""
    root = tmp_path / "blocked"
    if blocked == "config":
        root.mkdir()
    _ = (root / "config" if blocked == "config" else root).write_text("no folder")
    path = _good(models)
    with redirected_app_data(root):
        assert load_gate(_ENTRY, path, models) == "verified"
        assert file_status(models, _ENTRY, path) == "verified"
        assert not sidecar_path(path).exists()
        # The next start remembers nothing and hashes again.
        monkeypatch.setattr(acquisition, "_session_records", {})
        assert file_status(models, _ENTRY, path) == "unchecked"
        # A file changed since is not the one this session hashed.
        assert load_gate(_ENTRY, path, models) == "verified"
        st = path.stat()
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        assert file_status(models, _ENTRY, path) == "unchecked"


def _finish_step(step: str, models: Path, tmp_path: Path) -> None:
    """Put the pinned bytes in place, or check them there, the way ``step`` does."""
    if step == "verify":
        assert verify(_ENTRY, _good(models), models) == "verified"
        return
    if step == "import":
        source = tmp_path / "mine.gguf"
        _ = source.write_bytes(_DATA)
        placed, _ = import_file(
            source,
            models,
            (_ENTRY,),
            inspect=lambda _path: None,
            on_progress=lambda _p: None,
            should_cancel=lambda: False,
        )
        assert placed == models / _ENTRY.filename
        return
    part = partial_path(_ENTRY, models)
    part.parent.mkdir()
    _ = part.write_bytes(_DATA)
    if step == "download":  # a whole part needs no connection
        _ = download(_ENTRY, models, on_progress=lambda _p: None, should_cancel=lambda: False)
    else:
        damaged = _good(models, data=_DATA[::-1])
        # Two writes within one tick of the clock leave both files the same time.
        st = damaged.stat()
        os.utime(part, ns=(st.st_atime_ns, st.st_mtime_ns))
        assert verify(_ENTRY, damaged, models) == "damaged"
        _ = swap_in(_ENTRY, models)


@pytest.mark.parametrize("step", ["swap", "download", "import", "verify"])
def test_a_record_that_cannot_be_written_fails_nothing(
    models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    path = models / _ENTRY.filename
    real_replace = os.replace
    refused: list[str] = []

    def replace(source: Path, target: Path) -> None:
        # The record of the bytes under test, not that of the damaged file before them.
        if Path(source).name.startswith(".sidecar-") and path.read_bytes() == _DATA:
            refused.append(Path(target).name)
            raise OSError(errno.ENOSPC, "no space left")
        real_replace(source, target)

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", replace)
        _finish_step(step, models, tmp_path)
    assert refused == [sidecar_path(path).name]
    assert path.read_bytes() == _DATA
    assert list(models.glob(".sidecar-*")) == []
    # This session hashed the bytes itself; the next one has no word for them.
    assert file_status(models, _ENTRY, path) == "verified"
    monkeypatch.setattr(acquisition, "_session_records", {})
    assert file_status(models, _ENTRY, path) == "unchecked"
    assert load_gate(_ENTRY, path, models) == "verified"
    assert sidecar_path(path).exists()
    monkeypatch.setattr(acquisition, "_session_records", {})
    assert file_status(models, _ENTRY, path) == "verified"


def test_new_bytes_inherit_no_record_when_none_can_be_signed(
    models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key fails for one session only: the next one reads the old records again.

    Mutation caught: the damaged file's record left beside the good file.
    """
    path = models / _ENTRY.filename
    real_replace = Path.replace

    def no_key(**_kwargs: object) -> None:
        return None

    def replace(source: Path, target: Path) -> Path:
        placed = real_replace(source, target)
        if target == path:
            patched.setattr(acquisition, "_signing_key", no_key)
        return placed

    with monkeypatch.context() as patched:
        patched.setattr(Path, "replace", replace)
        _finish_step("swap", models, tmp_path)
        assert file_status(models, _ENTRY, path) == "verified"
    monkeypatch.setattr(acquisition, "_session_records", {})

    assert path.read_bytes() == _DATA
    assert file_status(models, _ENTRY, path) == "unchecked"


def test_a_check_that_cannot_be_recorded_takes_back_the_older_verdict(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes that changed under an unchanged size and time are not verified for the next session."""
    path = _good(models)
    assert verify(_ENTRY, path, models) == "verified"
    st = path.stat()
    _ = path.write_bytes(_DATA[::-1])
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert file_status(models, _ENTRY, path) == "verified"

    def full(_path: Path, _text: str) -> None:
        raise OSError(errno.ENOSPC, "no space left")

    with monkeypatch.context() as patched:
        patched.setattr(acquisition, "_replace_text", full)
        assert verify(_ENTRY, path, models) == "damaged"
    assert file_status(models, _ENTRY, path) == "damaged"
    monkeypatch.setattr(acquisition, "_session_records", {})
    assert file_status(models, _ENTRY, path) == "unchecked"


def test_the_key_is_never_shown(models: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _good(models)
    with caplog.at_level(logging.DEBUG):
        assert verify(_ENTRY, path, models) == "verified"
        key = _key_file().read_bytes()
        _ = _key_file().write_bytes(key[:-1])
        acquisition._keys.clear()
        assert read_sidecar(path) is None
    shown = caplog.text + repr(vars(acquisition)) + sidecar_path(path).read_text(encoding="utf-8")
    assert len(_warnings(caplog)) == 1
    for form in (key[:-1].hex(), repr(key[:-1])[2:-1], str(list(key[:-1]))[1:-1]):
        assert form not in shown


def test_listing_reads_the_key_once(models: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [entry_for(_DATA, filename=f"model-{n}.gguf") for n in range(5)]
    for entry in entries:
        assert verify(entry, _good(models, entry), models) == "verified"
    acquisition._keys.clear()  # a new start
    reads: list[str] = []
    real = Path.read_bytes

    def spy(self: Path) -> bytes:
        reads.append(self.name)
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", spy)
    statuses = [file_status(models, entry, models / entry.filename) for entry in entries]
    _LOG.info("read %s", reads)
    assert statuses == ["verified"] * 5
    records = [sidecar_path(Path(entry.filename)).name for entry in entries]
    assert sorted(reads) == sorted([*records, _key_file().name])


def test_the_key_follows_app_data(models: Path, tmp_path: Path) -> None:
    path = _good(models)
    assert verify(_ENTRY, path, models) == "verified"
    with redirected_app_data(tmp_path / "elsewhere"):
        assert file_status(models, _ENTRY, path) == "unchecked"
    assert file_status(models, _ENTRY, path) == "verified"
