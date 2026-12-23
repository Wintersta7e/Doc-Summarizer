# SPDX-License-Identifier: MIT
"""The bridge as the caller of the models folder: which model starts, and what it records.

Every bridge here starts as the app does (``make_bridge``: the machine read,
then ``checkModel``) against a synthetic catalog whose files are a few
kilobytes, so a verified, missing or retired file costs nothing to set up.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from PySide6.QtCore import QCoreApplication, QUrl
from PySide6.QtGui import QGuiApplication

from docsummarizer import acquisition, model_files, native, non_thinking
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    ERROR_KINDS,
    AcquisitionError,
    TransferProgress,
    file_status,
    partial_path,
    read_sidecar,
)
from docsummarizer.gguf import IncompatibleModelError, inspect_gguf
from docsummarizer.model_manager import DEFAULT_MODEL_ID
from docsummarizer.non_thinking import RENDER_START_TIMEOUT_S, refusal_message
from docsummarizer.settings import settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests import render_fakes
from tests.acquisition_fakes import (
    FakeHub,
    count_connections,
    entry_for,
    payload,
    refuse_connections,
    release_child,
    run_child,
    snapshot,
)
from tests.acquisition_support import (
    ModelsRoot,
    default_twin,
    items_of,
    make_bridge,
    model_bytes,
    model_entry,
    screen_view,
)
from tests.gguf_writer import write_model_gguf
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

    from docsummarizer.acquisition import ErrorKind, FileStatus, SidecarSource
    from docsummarizer.gguf import GgufFacts
    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from docsummarizer.non_thinking import ChatFormatModule
    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.fake_llama import FakeLlamaPackage

# Every download state a bridge here publishes must be one of the nine.
pytestmark = pytest.mark.usefixtures("download_state_spy")

_LOG = logging.getLogger(__name__)


# An async start-up gets this many event-loop spins of up to this long to load;
# each spin ends early on the model state moving. A loaded host is slow.
_SPINS = 65
_SPIN_MS = 1000
# An acquisition job gets this long to end, then this many rounds of the pool's work.
_JOB_WAIT_S = 60.0
_SETTLE_ROUNDS = 10

# Captured at import, before the shared fixture swaps it for "no runtime".
_REAL_CHAT_FORMAT = bridge_mod._chat_format

# The settings file a v2.0.x install leaves behind, plus a key this build does not know.
_V20X_SETTINGS: dict[str, object] = {
    "n_threads": None,
    "use_gpu": True,
    "appearance": "Dark",
    "output_language": "auto",
    "x_unknown": 1,
}


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _write_settings(values: dict[str, object]) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(values), encoding="utf-8")


def _settings_bytes() -> bytes | None:
    path = settings_path()
    return path.read_bytes() if path.exists() else None


def _downloads(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Count calls to the bridge's download function; none may run at start-up."""
    calls: list[object] = []

    def download(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(bridge_mod, "download", download)
    return calls


def _info(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("downloadInfo"))


def _state(bridge: ConsoleBridge) -> object:
    return cast("object", bridge.property("modelState"))


def _loaded_key(bridge: ConsoleBridge) -> str | None:
    loaded = bridge._loaded
    return None if loaded is None else loaded.request.record.key


@dataclass(frozen=True)
class _Case:
    """One start-up: the folder and settings it finds, and what must follow."""

    setup: Callable[[ModelsRoot, Path], None]
    model_state: str
    builds: int
    loaded: str | None
    # The saved model after start-up; ``None`` = the settings file is unchanged.
    saved: str | None = None
    fail_build: bool = False
    fallback: str | None = None


def _retired_present_unset(root: ModelsRoot, _tmp: Path) -> None:
    retired = model_entry("old-model", retired=True, seed=1)
    root.use_catalog(retired, model_entry("new-model", seed=2))
    _ = root.write_verified(retired)
    _write_settings(_V20X_SETTINGS)


def _saved_id_absent(root: ModelsRoot, _tmp: Path) -> None:
    root.use_catalog(model_entry("new-model"))
    _write_settings({"active_model": "new-model"})


def _saved_path_outside_folder(root: ModelsRoot, tmp: Path) -> None:
    root.use_catalog(model_entry("new-model"))
    elsewhere = tmp / "elsewhere"
    elsewhere.mkdir()
    local = write_model_gguf(elsewhere / "mine.gguf")
    _write_settings({"active_model": str(local)})


def _saved_id_unknown(root: ModelsRoot, _tmp: Path) -> None:
    entry = model_entry("new-model")
    root.use_catalog(entry)
    _ = root.write_verified(entry)
    _write_settings({"active_model": "no-such-model"})


def _saved_model_fails(root: ModelsRoot, _tmp: Path) -> None:
    first, second = model_entry("model-a", seed=1), model_entry("model-b", seed=2)
    root.use_catalog(first, second)
    _ = root.write_verified(first)
    _ = root.write_verified(second)
    _write_settings({"active_model": "model-b"})


def _unset_model_fails(root: ModelsRoot, _tmp: Path) -> None:
    entry = model_entry("model-a")
    root.use_catalog(entry)
    _ = root.write_verified(entry)
    _write_settings(_V20X_SETTINGS)


_CASES = {
    "a-retired-file-loads": _Case(_retired_present_unset, "ready", 1, "old-model", "old-model"),
    "b-saved-id-absent": _Case(_saved_id_absent, "missing", 0, None),
    "c-saved-path-outside": _Case(_saved_path_outside_folder, "missing", 0, None),
    "d-saved-id-unknown": _Case(_saved_id_unknown, "missing", 0, None),
    "e-saved-model-fails": _Case(
        _saved_model_fails, "failed", 1, None, fail_build=True, fallback="model-a"
    ),
    "e-unset-model-fails": _Case(_unset_model_fails, "failed", 1, None, fail_build=True),
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("name", list(_CASES))
def test_startup_resolution(
    name: str, models_root: ModelsRoot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The saved model decides what starts; nothing else is built, downloaded or saved.

    Mutation caught: ``checkModel`` targeting ``DEFAULT_MODEL`` regardless of
    settings (case a builds nothing, case d builds the present default).
    """
    case = _CASES[name]
    case.setup(models_root, tmp_path)
    downloads = _downloads(monkeypatch)
    before = _settings_bytes()
    factory = _Factory()
    if case.fail_build:
        factory.error = RuntimeError("boom")

    bridge = make_bridge(factory)

    after = _settings_bytes()
    _LOG.info(
        "%s: state %s, builds %d, downloads %d, settings before %r after %r",
        name,
        _state(bridge),
        factory.builds,
        len(downloads),
        before,
        after,
    )
    assert bridge.property("modelState") == case.model_state
    assert factory.builds == case.builds
    assert _loaded_key(bridge) == case.loaded
    assert downloads == []
    if case.saved is None:
        assert after == before
    else:
        assert after is not None
        assert json.loads(after)["active_model"] == case.saved
    assert bridge.fallback_candidate() == case.fallback


@pytest.mark.usefixtures("qapp")
def test_unreadable_models_folder_shows_the_folder_error(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder that cannot be listed is a folder error, never an empty folder."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _ = models_root.write_verified(entry)

    def unreadable(*_args: object, **_kwargs: object) -> list[object]:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(bridge_mod, "list_models", unreadable)
    factory = _Factory()

    bridge = make_bridge(factory)

    info = _info(bridge)
    _LOG.info("folder error: %r", info)
    assert (info["state"], info["errorKind"]) == ("failed", "folder")
    assert str(models_root.path) in cast("str", info["error"])
    assert factory.builds == 0
    assert bridge.property("modelState") == "missing"


@pytest.mark.usefixtures("qapp")
def test_saved_unknown_model_is_never_replaced(models_root: ModelsRoot) -> None:
    """A load after a missing start-up leaves the saved choice as it was.

    Mutation caught: ``_persist_active_model`` without its ``is None`` guard.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _ = models_root.write_verified(entry)
    _write_settings({"active_model": "no-such-model"})
    before = _settings_bytes()
    factory = _Factory()
    bridge = make_bridge(factory)
    assert factory.builds == 0

    bridge.request_load(bridge._models.rows[0], "switch")

    _LOG.info("builds %d, settings before %r after %r", factory.builds, before, _settings_bytes())
    assert factory.builds == 1
    assert bridge.property("modelState") == "ready"
    assert _settings_bytes() == before


@pytest.mark.usefixtures("qapp")
def test_first_load_writes_active_model_once(models_root: ModelsRoot) -> None:
    """An upgrader's first load records the model; the next check writes nothing."""
    _write_settings(_V20X_SETTINGS)
    _ = models_root.install_verified()
    before = _settings_bytes()

    bridge = make_bridge(_Factory())

    path = settings_path()
    written = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    _LOG.info("settings before %r after %r", before, written)
    saved = cast("dict[str, object]", json.loads(written))
    assert saved["active_model"] == DEFAULT_MODEL_ID
    assert saved["x_unknown"] == 1
    assert "use_gpu" not in saved
    assert {key: saved[key] for key in ("appearance", "output_language")} == {
        "appearance": "Dark",
        "output_language": "auto",
    }

    bridge.checkModel()

    assert path.read_bytes() == written
    assert path.stat().st_mtime_ns == stamp


def test_chat_format_comes_from_the_runtime(fake_llama: FakeLlamaPackage) -> None:
    """The listing checks templates with the loaded runtime's own chat-format library."""
    assert _REAL_CHAT_FORMAT() is fake_llama.llama_chat_format


def test_chat_format_is_none_without_a_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a runtime the listing leaves every template unchecked instead of failing."""

    def absent() -> ModuleType:
        raise native.NativeLoadError(native.ERROR_IMPORT_FAILED)

    monkeypatch.setattr(native, "load_llama_cpp", absent)

    assert _REAL_CHAT_FORMAT() is None


# A download server address no test connects to: the map only names it.
_ENDPOINT = "http://127.0.0.1:9"
# The size of a resumable part, in bytes.
_PART = 100
# The fields QML reads as doubles: an int would wrap above 2 GiB there.
_BYTE_FIELDS = ("bytesDone", "bytesTotal", "rate", "etaSeconds", "diskFree", "diskNeeded")


def _no_file(_root: ModelsRoot, _entry: ModelConfig) -> None:
    """Nothing on disk: no file, no part."""


def _part(root: ModelsRoot, entry: ModelConfig) -> None:
    _ = root.write_partial(entry, _PART)


def _verified(root: ModelsRoot, entry: ModelConfig) -> None:
    _ = root.write_verified(entry)


def _damaged(root: ModelsRoot, entry: ModelConfig) -> None:
    _ = root.write_damaged(entry)


def _local(root: ModelsRoot, _entry: ModelConfig) -> None:
    local = write_model_gguf(root.path / "mine.gguf")
    _write_settings({"active_model": str(local)})


_STATUS_CASES: dict[str, tuple[Callable[[ModelsRoot, ModelConfig], None], str]] = {
    "missing": (_no_file, "missing"),
    "partial": (_part, "partial"),
    "verified": (_verified, "verified"),
    "damaged": (_damaged, "damaged"),
    "local": (_local, "imported"),
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("name", list(_STATUS_CASES))
def test_download_info_per_status(
    name: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The map reads the subject's files: status, sizes, disk need, record, address and pin.

    Mutation caught: the start-up check publishing "imported" for every model it
    resolved, so a 17-byte catalog file read as a good one.
    """
    monkeypatch.setenv("HF_ENDPOINT", _ENDPOINT)
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    setup, state = _STATUS_CASES[name]
    setup(models_root, entry)

    bridge = make_bridge(_Factory())

    info = _info(bridge)
    _LOG.info("%s: %r", name, info)
    assert info["state"] == state
    for key in _BYTE_FIELDS:
        assert type(info[key]) is float, key
    assert (info["attempt"], info["retryInSeconds"]) == (1, None)
    assert (info["hashedAt"] != "") == (name == "verified")
    if name == "local":
        assert info["bytesTotal"] == (models_root.path / "mine.gguf").stat().st_size
        assert (info["url"], info["sha256"], info["diskNeeded"]) == ("", "", 0.0)
        assert info["allowed"] is False
        return
    part = _PART if name == "partial" else 0
    assert info["bytesTotal"] == entry.size_bytes
    assert (info["bytesDone"], info["diskNeeded"]) == (
        part,
        entry.size_bytes - part + DISK_HEADROOM_BYTES,
    )
    assert info["url"] == f"{_ENDPOINT}/owner/new-model/resolve/{entry.revision}/new-model.gguf"
    assert info["sha256"] == entry.sha256
    assert info["allowed"] is True


@pytest.mark.usefixtures("qapp")
def test_download_is_not_offered_offline_or_without_a_folder(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A click that could not start is not offered: downloads off, or no models folder.

    A chosen folder that is gone also says so, as the unreadable one does.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    offline = make_bridge(_Factory())
    monkeypatch.delenv("HF_HUB_OFFLINE")
    _write_settings({"models_dir": str(tmp_path / "gone")})
    no_folder = make_bridge(_Factory())

    for bridge in (offline, no_folder):
        _LOG.info("not offered: %r", _info(bridge))
    assert (_state(offline), _info(offline)["allowed"]) == ("missing", False)
    gone = _info(no_folder)
    assert (gone["state"], gone["errorKind"]) == ("failed", "folder")
    assert str(tmp_path / "gone") in cast("str", gone["error"])
    assert (gone["diskNeeded"], gone["allowed"]) == (0.0, False)
    assert _state(no_folder) == "missing"


@pytest.mark.usefixtures("qapp")
def test_unchecked_is_never_published(
    models_root: ModelsRoot, download_state_spy: list[str]
) -> None:
    """A catalog file with no verification record is published as verifying, never unchecked.

    Mutation caught: publishing ``file_status`` raw.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _ = models_root.write_unchecked(entry)

    _ = make_bridge(_Factory())

    _LOG.info("published states: %r", download_state_spy)
    assert download_state_spy[:1] == ["verifying"]
    assert "unchecked" not in download_state_spy


def test_error_copy_covers_every_kind() -> None:
    """Every error kind has its words, and none offers to skip a check.

    A cause that changes the next step (a wrong clock, an import) has its own.
    """
    kinds = set(bridge_mod._ERROR_COPY) | {"incompatible"}
    texts = [*bridge_mod._ERROR_COPY.values(), *bridge_mod._ERROR_COPY_BY_REASON.values()]
    _LOG.info("error kinds checked: %d, texts: %d", len(kinds), len(texts))
    assert kinds == set(ERROR_KINDS)
    assert bridge_mod._error_text("tls", "clock") != bridge_mod._error_text(
        "tls", "unverified", host="hub.test"
    )
    assert "hub.test" in bridge_mod._error_text("tls", "unverified", host="hub.test")
    assert bridge_mod._error_text("busy", "import") != bridge_mod._error_text("busy")
    disk = bridge_mod._error_text("disk", needed="3 GB", free="1 GB")
    assert "3 GB" in disk
    assert "1 GB" in disk
    assert [text for text in texts if "inspect" in text.casefold()] == []


def test_a_refused_folder_and_a_taken_name_say_what_to_do() -> None:
    """Two causes the user can mend themselves: no right to write, and a file name in use."""
    denied = bridge_mod._error_text("folder", "denied", folder="models-here")
    taken = bridge_mod._error_text("exists", "name-taken")

    assert denied != bridge_mod._error_text("folder", folder="models-here")
    assert "models-here" in denied
    assert "missing" not in denied
    assert "another folder" in denied
    assert taken != bridge_mod._error_text("exists")
    assert "Rename" in taken


def _spy_hashes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the thread of every full hash the load gate runs."""
    threads: list[int] = []
    real = acquisition.verify

    def verify(
        entry: ModelConfig,
        path: Path,
        models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None] | None = None,
    ) -> FileStatus:
        threads.append(threading.get_ident())
        return real(entry, path, models_dir, on_progress=on_progress)

    monkeypatch.setattr(acquisition, "verify", verify)
    return threads


def _wait_for_model(bridge: ConsoleBridge) -> None:
    """Run the pool and queued signals until the start-up's load has an outcome, or give up.

    The pool's wait, not a signal wait: a ``QSignalSpy`` wait holds the GIL
    the listing and the load need, so on Windows they crawl a slice per spin.
    """
    _settle(bridge, lambda: _state(bridge) in {"ready", "failed"})


def _availability(bridge: ConsoleBridge) -> list[tuple[str, bool]]:
    """Each published (state, allowed) pair: a download is never offered while a hash runs."""
    seen: list[tuple[str, bool]] = []

    def record() -> None:
        info = _info(bridge)
        seen.append((cast("str", info["state"]), cast("bool", info["allowed"])))

    _ = bridge.downloadChanged.connect(record)
    return seen


@pytest.mark.usefixtures("qapp")
def test_v20x_file_hashed_once(models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch) -> None:
    """An upgrader's unrecorded file is hashed once, off the GUI thread, then loads.

    Mutation caught: the hash moved onto the GUI thread (``checkModel``), or
    re-run at every start-up because no record was written.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_unchecked(entry)
    cache = models_root.path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    _ = (cache / f"{entry.filename}.metadata").write_text("0" * 40 + "\netag\n1.0\n")
    _write_settings(_V20X_SETTINGS)
    cache_before = snapshot(models_root.path / ".cache")
    _LOG.info("read: sidecar %s", read_sidecar(path))
    attempts = refuse_connections(monkeypatch)
    hashes = _spy_hashes(monkeypatch)
    factory = _Factory()

    bridge = make_bridge(factory, synchronous=False)
    seen = _availability(bridge)
    _wait_for_model(bridge)
    first = len(hashes)
    again = _Factory()
    _ = make_bridge(again)

    recorded = read_sidecar(path)
    _LOG.info(
        "hashes %d then %d, hash threads %s (GUI %d), wrote %r, published %s",
        first,
        len(hashes) - first,
        hashes,
        threading.get_ident(),
        recorded,
        seen,
    )
    assert (first, len(hashes), factory.builds, again.builds) == (1, 1, 1, 1)
    assert hashes[0] != threading.get_ident()
    assert _state(bridge) == "ready"
    assert recorded is not None
    assert recorded.source == "existing"
    assert ("verifying", False) in seen
    assert ("verifying", True) not in seen
    assert attempts == []
    assert snapshot(models_root.path / ".cache") == cache_before


@pytest.mark.usefixtures("qapp")
def test_interrupted_gate_hash_writes_no_sidecar(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hash the disk interrupts records nothing, builds nothing and says it failed.

    Mutation caught: an unreadable file left showing a hash that never comes.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_unchecked(entry)

    def unreadable(*_args: object, **_kwargs: object) -> str:
        raise OSError(errno.EIO, "read failed")

    monkeypatch.setattr(acquisition, "_hash_file", unreadable)
    factory = _Factory()

    bridge = make_bridge(factory)

    info = _info(bridge)
    _LOG.info("builds %d, sidecar %r, map %r", factory.builds, read_sidecar(path), info)
    assert read_sidecar(path) is None
    assert factory.builds == 0
    assert (info["state"], info["errorKind"], _state(bridge)) == ("failed", "source", "failed")
    assert bridge.load_error is not None
    assert bridge.load_error[0] == "load-failed"


def _settle(bridge: ConsoleBridge, done: Callable[[], bool]) -> None:
    """Let the acquisition thread end, then run the pool and queued signals until ``done()``."""
    job = bridge._acq
    if job is not None and job.worker is not None:
        job.worker.thread.join(_JOB_WAIT_S)
        assert not job.worker.thread.is_alive()
    for _ in range(_SETTLE_ROUNDS):
        QCoreApplication.processEvents()
        if done():
            return
        assert bridge._pool.waitForDone(_SPIN_MS * _SPINS)
    pytest.fail(f"never done; download map {_info(bridge)}")


def _end_job(bridge: ConsoleBridge) -> None:
    """Cancel a job a failed test left running, so it never outlives the loopback hub."""
    job = bridge._acq
    if job is not None and job.worker is not None:
        job.cancel.set()
        job.worker.thread.join(_JOB_WAIT_S)


def _stub_download(
    monkeypatch: pytest.MonkeyPatch, step: Callable[[Callable[[TransferProgress], None]], Path]
) -> list[str]:
    """Replace the transfer with ``step(on_progress)``; return the id of every call."""
    calls: list[str] = []

    def download(
        entry: ModelConfig,
        _models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        assert not should_cancel()
        calls.append(entry.id)
        return step(on_progress)

    monkeypatch.setattr(bridge_mod, "download", download)
    return calls


# A transfer that ran out of attempts.
_NETWORK_FAILURE = AcquisitionError("network")


def _fail(error: Exception) -> Callable[[Callable[[TransferProgress], None]], Path]:
    def step(_on_progress: Callable[[TransferProgress], None]) -> Path:
        raise error

    return step


@pytest.mark.usefixtures("qapp")
def test_acquisition_bridge_members(models_root: ModelsRoot) -> None:
    """The members the screens call, found by name: the first-run map and the six slots.

    ``beginDownload`` takes the model's id; no argument-less overload remains.
    """
    models_root.use_catalog(model_entry("new-model"))
    meta = make_bridge(_Factory()).metaObject()
    first_run = meta.property(meta.indexOfProperty("firstRun"))
    signatures = {
        meta.method(index).methodSignature().toStdString()
        for index in range(meta.methodOffset(), meta.methodCount())
    }
    wanted = {
        "beginDownload(QString)",
        "cancelDownload()",
        "discardPartialDownload()",
        "importModelFile(QString)",
        "verifyModel()",
        "dismissFirstRun()",
    }
    _LOG.info(
        "firstRun %s notify %s; slots %s",
        first_run.typeName(),
        first_run.notifySignal().name(),
        sorted(signatures & wanted),
    )
    assert first_run.notifySignal().name() == b"firstRunChanged"
    assert first_run.typeName() == "QVariantMap"
    assert wanted <= signatures
    assert "beginDownload()" not in signatures


@pytest.mark.usefixtures("qapp")
def test_begin_download_refuses_unknown_or_retired(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An id outside the catalog, or retired, opens nothing and changes nothing.

    Mutation caught: the retired check dropped, so the transfer connects.
    """
    live = model_entry("new-model")
    retired = model_entry("old-model", retired=True, seed=1)
    models_root.use_catalog(live, retired)
    monkeypatch.setenv("HF_ENDPOINT", _ENDPOINT)
    connections = count_connections(monkeypatch)
    bridge = make_bridge(_Factory())
    before = _info(bridge)

    for model_id in ("no-such-model", retired.id):
        bridge.beginDownload(model_id)

    _LOG.info("connections %s, map before %r after %r", connections, before, _info(bridge))
    assert connections == []
    assert _info(bridge) == before
    assert bridge._acq is None


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("cause", ["offline", "disk"])
def test_preflight_refusal_sets_failed(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """A transfer refused before it connects says why, with the facts its words name."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    monkeypatch.setenv("HF_ENDPOINT", _ENDPOINT)
    connections = count_connections(monkeypatch)
    bridge = make_bridge(_Factory())
    if cause == "offline":
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    else:
        usage = shutil.disk_usage(models_root.path)

        def nearly_full(_path: object) -> object:
            return usage._replace(free=1000)

        monkeypatch.setattr(shutil, "disk_usage", nearly_full)

    bridge.beginDownload("")

    info = _info(bridge)
    _LOG.info("cause %s: connections %s, map %r", cause, connections, info)
    assert connections == []
    assert (info["state"], info["errorKind"], info["allowed"]) == ("failed", cause, False)
    assert _state(bridge) == "missing"
    if cause == "disk":
        needed = f"{(entry.size_bytes + DISK_HEADROOM_BYTES) / 1e9:.1f} GB"
        assert info["error"] == bridge_mod._error_text("disk", needed=needed, free="0.0 GB")
    else:
        assert info["error"] == bridge_mod._error_text("offline")


def _listed_and_ready(bridge: ConsoleBridge, entry: ModelConfig) -> bool:
    """Listed again with ``entry``'s new file, and a model ready: nothing building or waiting."""
    listed = any(row.key == entry.id and row.present for row in bridge._models.rows)
    return listed and _state(bridge) == "ready"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("loaded", [False, True])
def test_acquired_trigger(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, loaded: bool
) -> None:
    """A finished download loads only when no model is loaded, loading or waiting.

    It runs on the acquisition worker against a loopback hub. Mutation caught:
    the load requested on every success, building over the loaded model.
    """
    entry = model_entry("new-model")
    twin = default_twin()
    models_root.use_catalog(*((twin, entry) if loaded else (entry,)))
    if loaded:
        _ = models_root.write_verified(twin)
    factory = _Factory()
    bridge = make_bridge(factory, synchronous=False)
    _settle(bridge, lambda: _state(bridge) == ("ready" if loaded else "missing"))
    phases: list[str] = []
    _ = bridge.modelReadyChanged.connect(lambda: phases.append(bridge.load_phase))

    with FakeHub({f"{entry.repo_id}/{entry.filename}": model_bytes()}) as hub:
        _use_hub(monkeypatch, hub)
        try:
            bridge.beginDownload(entry.id)
            _settle(bridge, functools.partial(_listed_and_ready, bridge, entry))
        finally:
            _end_job(bridge)

    distinct = [phase for i, phase in enumerate(phases) if i == 0 or phases[i - 1] != phase]
    _LOG.info("loaded first %s: builds %d, phases %s", loaded, factory.builds, distinct)
    assert file_status(models_root.path, entry, models_root.file(entry)) == "verified"
    assert bridge._acq is None
    if loaded:
        assert (factory.builds, _loaded_key(bridge)) == (1, twin.id)
        assert "building" not in distinct
    else:
        assert (factory.builds, _loaded_key(bridge)) == (1, entry.id)
        assert _info(bridge)["state"] == "verified"
        assert "building" in distinct
        assert distinct[-1] == "idle"


@pytest.mark.usefixtures("qapp")
def test_one_acquisition_job_at_a_time(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A click while a job runs starts nothing and says why; the map does not offer one."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    offered: list[object] = []
    said: list[str] = []
    _ = bridge.toast.connect(said.append)

    def step(_on_progress: Callable[[TransferProgress], None]) -> Path:
        offered.append(_info(bridge)["allowed"])
        bridge.beginDownload("")
        bridge.beginDownload(entry.id)
        bridge.importModelFile(_file_url(tmp_path / "chosen.gguf"))
        raise _NETWORK_FAILURE

    calls = _stub_download(monkeypatch, step)

    bridge.beginDownload("")

    _LOG.info("transfers %s, offered while running %s", calls, offered)
    assert calls == [entry.id]
    assert offered == [False]
    assert said == [bridge_mod._JOB_RUNNING] * 3


# One unit of the hub's body, and a model four units long: a stall after the
# first unit leaves a resumable part behind.
_UNIT = 64 * 1024
_BIG_DATA = payload(4 * _UNIT)
_BIG = entry_for(_BIG_DATA, id="big-model", repo_id="owner/big-model", filename="big-model.gguf")


def _use_hub(monkeypatch: pytest.MonkeyPatch, hub: FakeHub) -> None:
    """Point every download at ``hub``, past any proxy the machine names."""
    monkeypatch.setenv("HF_ENDPOINT", hub.url)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("all_proxy", raising=False)


def _wait_for_part(bridge: ConsoleBridge, part: Path, size: int) -> None:
    """Join the running job in short steps until ``part`` holds ``size`` bytes.

    A join, not a signal wait: a ``QSignalSpy`` wait holds the GIL the job's
    thread needs.
    """
    job = bridge._acq
    assert job is not None
    assert job.worker is not None
    deadline = time.monotonic() + _JOB_WAIT_S
    while not (part.is_file() and part.stat().st_size >= size):
        assert time.monotonic() < deadline, f"no part of {size} bytes; map {_info(bridge)}"
        job.worker.thread.join(0.01)


@pytest.mark.usefixtures("qapp")
def test_cancel_then_discard_partial(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel keeps the part to resume from; Discard deletes it, never under a running job.

    Against a hub stalled after one unit. Mutations caught: a discard that
    ignores the running job (the part goes), a cancel that never reaches the
    transfer (the job outlives the join).
    """
    models_root.use_catalog(_BIG)
    bridge = make_bridge(_Factory(), synchronous=False)
    _settle(bridge, lambda: _info(bridge)["state"] == "missing")
    part = partial_path(_BIG, models_root.path)

    with FakeHub({f"{_BIG.repo_id}/{_BIG.filename}": _BIG_DATA}) as hub:
        hub.stall_at = _UNIT
        _use_hub(monkeypatch, hub)
        try:
            bridge.beginDownload(_BIG.id)
            _wait_for_part(bridge, part, _UNIT)
            bridge.discardPartialDownload()
            during = (part.stat().st_size, _info(bridge)["state"], _info(bridge)["allowed"])
            started = time.monotonic()
            bridge.cancelDownload()
            _settle(bridge, lambda: _info(bridge)["state"] == "partial")
            cancelled_in = time.monotonic() - started
        finally:
            _end_job(bridge)
    after_cancel = (part.stat().st_size, _info(bridge)["allowed"], _state(bridge))

    bridge.discardPartialDownload()

    _LOG.info("during %s, cancelled in %.2f s, after %s", during, cancelled_in, after_cancel)
    assert during == (_UNIT, "downloading", False)
    assert after_cancel == (_UNIT, True, "missing")  # a part is not a model yet
    assert not part.exists()
    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == ("missing", "")


@pytest.mark.usefixtures("qapp")
def test_discard_partial_held_elsewhere_is_locked(models_root: ModelsRoot) -> None:
    """A part another window is downloading stays, and the map says why; freed, it goes."""
    models_root.use_catalog(_BIG)
    part = partial_path(_BIG, models_root.path)
    part.parent.mkdir(parents=True)
    _ = part.write_bytes(_BIG_DATA[:_UNIT])
    bridge = make_bridge(_Factory())

    with run_child("hold-lock", str(models_root.path), _BIG.sha256) as child:
        try:
            assert child.stdout is not None
            assert child.stdout.readline() == "held\n"
            bridge.discardPartialDownload()
            released = release_child(child)
        finally:
            child.kill()
            _ = child.wait()
    held, kept = _info(bridge), part.stat().st_size

    bridge.discardPartialDownload()

    _LOG.info("while held: %s/%s, part kept %d bytes", held["state"], held["errorKind"], kept)
    assert (held["state"], held["errorKind"], kept) == ("failed", "locked", _UNIT)
    assert held["error"] == bridge_mod._error_text("locked")
    assert released == "released\n"
    assert not part.exists()
    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == ("missing", "")


@pytest.mark.usefixtures("qapp")
def test_backoff_reaches_download_info(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry's attempt and wait reach the map as they are; a failure resets them."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    seen: list[tuple[object, object]] = []

    def step(on_progress: Callable[[TransferProgress], None]) -> Path:
        size = entry.size_bytes
        for wait in (4.0, None):
            on_progress(TransferProgress(10, size, 0.0, None, attempt=2, retry_in_seconds=wait))
            info = _info(bridge)
            seen.append((info["attempt"], info["retryInSeconds"]))
        raise _NETWORK_FAILURE

    _ = _stub_download(monkeypatch, step)

    bridge.beginDownload("")

    info = _info(bridge)
    _LOG.info("while running %s, after the failure %r", seen, info)
    assert seen == [(2, 4.0), (2, None)]
    assert (info["state"], info["attempt"], info["retryInSeconds"]) == ("failed", 1, None)


@pytest.mark.usefixtures("qapp")
def test_connect_failures_publish_their_copy(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused certificate or an unreachable host shows its own words, one transfer a click.

    Mutation caught: the bridge retrying what the transfer already gave up on.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    host = acquisition.download_host()
    shown: list[tuple[object, object, int]] = []
    causes: tuple[tuple[ErrorKind, str], ...] = (
        ("tls", "clock"),
        ("tls", "unverified"),
        ("unreachable", ""),
    )
    for kind, reason in causes:
        calls = _stub_download(monkeypatch, _fail(AcquisitionError(kind, reason)))
        bridge.beginDownload("")
        info = _info(bridge)
        shown.append((info["errorKind"], info["error"], len(calls)))
        assert info["state"] == "failed"
        assert info["error"] == bridge_mod._error_text(kind, reason, host=host)

    _LOG.info("kind, copy, transfers per click: %s", shown)
    assert [(kind, count) for kind, _text, count in shown] == [
        ("tls", 1),
        ("tls", 1),
        ("unreachable", 1),
    ]
    assert shown[0][1] != shown[1][1]


@pytest.mark.usefixtures("qapp")
def test_unexpected_job_error_frees_the_job(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transfer that breaks unexpectedly ends the job: the map is at rest, a click works."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory(), synchronous=False)
    _settle(bridge, lambda: _info(bridge)["modelId"] == entry.id)
    _ = _stub_download(monkeypatch, _fail(ValueError("broken")))

    bridge.beginDownload("")
    _settle(bridge, lambda: bridge._acq is None)

    info = _info(bridge)
    _LOG.info("after the crash: map %r", info)
    assert (info["state"], info["allowed"]) == ("missing", True)
    assert bridge._network_active is False


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("move", ["adopt_interrupted", "swap_in"])
def test_a_repair_whose_move_breaks_frees_the_job(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, move: str
) -> None:
    """A move that ends on an unforeseen error ends the job too, and Repair works again.

    Mutation caught: the slot freed and the job kept, which refuses every later
    download, import, Verify and folder change until a restart.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _ = models_root.write_damaged(entry, smaller=False)
    bridge = make_bridge(_Factory())
    _ = _stub_download(
        monkeypatch, lambda _post: models_root.write_partial(entry, entry.size_bytes)
    )
    real = cast("object", getattr(acquisition, move))

    def broken(*_args: object, **_kwargs: object) -> NoReturn:
        message = "unforeseen"
        raise RuntimeError(message)

    monkeypatch.setattr(bridge_mod, move, broken)
    bridge.beginDownload(entry.id)
    after = (_info(bridge)["state"], bridge._acq, bridge.property("busy"))
    issue = cast("dict[str, object]", bridge.property("issue"))

    def swapped(*_args: object, **_kwargs: object) -> Path:
        return models_root.write_verified(entry)

    monkeypatch.setattr(bridge_mod, move, real)
    monkeypatch.setattr(bridge_mod, "swap_in", swapped)
    bridge.beginDownload(entry.id)

    assert after == ("damaged", None, False)
    assert (issue["kind"], issue["detail"]) == ("uncaught", "unforeseen")
    assert (_info(bridge)["state"], _loaded_key(bridge)) == ("verified", entry.id)


# -- Verify and Repair ------------------------------------------------------- #


@dataclass
class _FileOps:
    """Each ``run_model_file_op`` call (its file) and each move with whether the slot was held."""

    log: list[tuple[str, object]] = field(default_factory=list)
    answers: list[bool] = field(default_factory=list)


def _spy_file_ops(monkeypatch: pytest.MonkeyPatch, bridge: ConsoleBridge) -> _FileOps:
    """Record Repair's file operations; a move made with the slot free went around them."""
    ops = _FileOps()
    real_op = bridge.run_model_file_op

    def run_model_file_op(
        path: Path,
        op: Callable[[], object],
        *,
        on_done: Callable[[object], None] | None = None,
        on_crashed: Callable[[], None] | None = None,
        should_run: Callable[[], bool] | None = None,
    ) -> bool:
        ops.log.append(("file_op", path.name))
        ran = real_op(path, op, on_done=on_done, on_crashed=on_crashed, should_run=should_run)
        ops.answers.append(ran)
        return ran

    def mover(name: str, real: Callable[..., object]) -> Callable[..., object]:
        def move(*args: object, **kwargs: object) -> object:
            ops.log.append((name, bridge.property("busy")))
            return real(*args, **kwargs)

        return move

    monkeypatch.setattr(bridge, "run_model_file_op", run_model_file_op)
    monkeypatch.setattr(
        bridge_mod, "adopt_interrupted", mover("adopt_interrupted", acquisition.adopt_interrupted)
    )
    monkeypatch.setattr(bridge_mod, "swap_in", mover("swap_in", acquisition.swap_in))
    return ops


def _moves(ops: _FileOps) -> list[str]:
    return [name for name, _ in ops.log if name != "file_op"]


def _corrupt(path: Path) -> bytes:
    """Overwrite the model at ``path`` with as many other bytes; return them."""
    data = bytes(byte ^ 0xFF for byte in model_bytes())
    _ = path.write_bytes(data)
    return data


def _hub_for(entry: ModelConfig) -> FakeHub:
    return FakeHub({f"{entry.repo_id}/{entry.filename}": model_bytes()})


# What a refused file op may change in the map; every other key stays as before the click,
# but for the space on disk, which the copy already fetched has moved.
_REFUSAL_KEYS = ("state", "errorKind", "error", "bytesDone", "diskNeeded", "diskFree")


def _check_busy_refusal(
    before: dict[str, object], after: dict[str, object], reason: str = ""
) -> None:
    assert (after["state"], after["errorKind"]) == ("failed", "busy")
    assert after["error"] == bridge_mod._error_text("busy", reason)
    kept = {key: value for key, value in before.items() if key not in _REFUSAL_KEYS}
    assert {key: value for key, value in after.items() if key not in _REFUSAL_KEYS} == kept


@pytest.mark.usefixtures("qapp")
def test_file_op_refused_for_pending_target(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Repair whose file is about to load says so, changes nothing else and frees the job.

    Fails if a refused file op is treated as running — the panel then shows
    ``downloading`` with no job and Repair stays disabled.
    """
    entry = model_entry("new-model")
    other = model_entry("other-model", seed=1)
    models_root.use_catalog(entry, other)
    monkeypatch.setenv("HF_ENDPOINT", _ENDPOINT)
    dest = models_root.write_damaged(entry)
    _ = models_root.write_verified(other)
    _write_settings({"active_model": entry.id})
    factory = _Factory()
    bridge = make_bridge(factory)  # the damaged file is the active model; its load failed
    connections = count_connections(monkeypatch)
    ops = _spy_file_ops(monkeypatch, bridge)
    target = bridge._active
    assert target is not None
    clicks: list[tuple[dict[str, object], dict[str, object], object]] = []

    def click() -> None:
        before = _info(bridge)
        bridge.beginDownload(entry.id)
        clicks.append((before, _info(bridge), bridge._acq))

    # Step 1: another model's build holds the slot, the damaged file waits for it.
    def hold() -> None:
        bridge.request_load(target, "switch")
        click()

    factory.during_build = hold
    bridge.request_load(next(row for row in bridge._models.rows if row.key == other.id), "switch")
    factory.during_build = lambda: None
    first_moves = _moves(ops)

    # Step 3: the part verified while a summary held the slot and the file was asked for.
    def fetched(_on_progress: Callable[[TransferProgress], None]) -> Path:
        part = models_root.write_partial(entry, entry.size_bytes)
        bridge._claim_slot("summary")
        bridge.request_load(target, "switch")
        return part

    _ = _stub_download(monkeypatch, fetched)
    status_before = file_status(models_root.path, entry, dest)
    click()
    status_after = file_status(models_root.path, entry, dest)
    second_moves = _moves(ops)
    bridge._release_slot()  # the slot frees; the waiting load is refused by the gate

    # The next click swaps the complete part in: no request, then the load.
    monkeypatch.setattr(bridge_mod, "download", acquisition.download)
    bridge.beginDownload(entry.id)

    for before, after, job in clicks:
        _LOG.info("map before %r, after %r, job %r", before, after, job)
    _LOG.info("file ops %s, answers %s", ops.log, ops.answers)
    assert [job for _, _, job in clicks] == [None, None]
    for before, after, _job in clicks:
        _check_busy_refusal(before, after)
    assert first_moves == []
    assert second_moves == ["adopt_interrupted"]
    # A move nested in another answers first: step 3's answer precedes step 1's.
    assert ops.answers == [False, False, True, True, True]
    assert status_before == status_after == "damaged"
    assert partial_path(entry, models_root.path).exists() is False  # swapped in at last
    assert _moves(ops)[-1] == "swap_in"
    assert connections == []
    assert (_info(bridge)["state"], _loaded_key(bridge)) == ("verified", entry.id)


@pytest.mark.usefixtures("qapp")
def test_verify_is_network_free(models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify hashes the loaded model's file with no connection and no rebuild.

    A good file toasts once; a damaged one says so, Config's control turns
    to Repair, and the model stays loaded; one the disk cannot read fails
    with that reason. Mutation caught: a Verify that reloads, or that reads
    the stored record instead of hashing.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_verified(entry)
    factory = _Factory()
    bridge = make_bridge(factory)
    connections = count_connections(monkeypatch)
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)
    seen = _availability(bridge)

    bridge.verifyModel()
    good = (_info(bridge)["state"], len(toasts))
    _ = _corrupt(path)
    bridge.verifyModel()
    bad = (_info(bridge)["state"], _state(bridge), len(toasts))
    with screen_view(bridge, "ConfigScreen.qml") as view:
        (action,) = [item for item in items_of(view) if item.objectName() == "configModelAction"]
        control = (action.isVisible(), action.property("text"))

    def unreadable(*_args: object, **_kwargs: object) -> str:
        raise OSError(errno.EIO, "read failed")

    monkeypatch.setattr(acquisition, "_hash_file", unreadable)
    _ = path.write_bytes(model_bytes())
    bridge.verifyModel()

    info = _info(bridge)
    _LOG.info("good %s, damaged %s, unreadable %r, published %s", good, bad, info, seen)
    assert good == ("verified", 1)
    assert ("verifying", False) in seen
    assert bad == ("damaged", "ready", 1)
    assert control == (True, "Repair")
    assert (info["state"], info["errorKind"]) == ("failed", "source")
    assert (factory.builds, connections) == (1, [])
    assert bridge._acq is None


@pytest.mark.usefixtures("qapp")
def test_verify_never_requests_a_load(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify of a good file and of a damaged one asks for no load at all.

    The build count cannot show it: a request for the model already loaded is
    absorbed before anything builds. Mutation caught: a Verify that asks to
    load the file it just checked.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_verified(entry)
    factory = _Factory()
    bridge = make_bridge(factory)
    calls: list[tuple[object, ...]] = []
    real: Callable[..., None] = bridge.request_load

    def request_load(*args: object, **kwargs: object) -> None:
        calls.append(args[1:])
        real(*args, **kwargs)

    monkeypatch.setattr(bridge, "request_load", request_load)

    bridge.verifyModel()
    good = (_info(bridge)["state"], list(calls))
    _ = _corrupt(path)
    bridge.verifyModel()
    bad = (_info(bridge)["state"], list(calls))

    _LOG.info("good %s, damaged %s, builds %d", good, bad, factory.builds)
    assert good == ("verified", [])
    assert bad == ("damaged", [])
    assert (factory.builds, _loaded_key(bridge)) == (1, entry.id)


@pytest.mark.usefixtures("qapp")
def test_verify_skips_a_local_model(models_root: ModelsRoot) -> None:
    """A model with no published hash has nothing to verify against: the click changes nothing."""
    _local(models_root, default_twin())
    bridge = make_bridge(_Factory())
    before = _info(bridge)

    bridge.verifyModel()

    assert _info(bridge) == before
    assert bridge._acq is None


@pytest.mark.usefixtures("qapp")
def test_cancel_download_stops_only_a_transfer(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel never stops a Verify or a Repair's file move; Repair's transfer stops like a download.

    Mutation caught: ``cancelDownload`` setting the flag of whatever job runs.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_damaged(entry, smaller=False)
    old = path.read_bytes()
    bridge = make_bridge(_Factory())
    flags: list[tuple[str, bool]] = []

    def cancel_during(name: str, real: Callable[..., object]) -> Callable[..., object]:
        def call(*args: object, **kwargs: object) -> object:
            bridge.cancelDownload()
            bridge.verifyModel()  # one job at a time: ignored
            job = bridge._acq
            assert job is not None
            flags.append((name, job.cancel.is_set()))
            return real(*args, **kwargs)

        return call

    for name, real in (
        ("verify", acquisition.verify),
        ("adopt_interrupted", acquisition.adopt_interrupted),
        ("swap_in", acquisition.swap_in),
    ):
        monkeypatch.setattr(bridge_mod, name, cancel_during(name, real))

    def download(
        _entry: ModelConfig,
        _models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        del on_progress
        first = all(name != "download" for name, _ in flags)
        if first:
            bridge.cancelDownload()
        flags.append(("download", should_cancel()))
        if first:
            raise acquisition.AcquisitionCancelledError
        return models_root.write_partial(entry, entry.size_bytes)

    monkeypatch.setattr(bridge_mod, "download", download)

    bridge.verifyModel()
    bridge.beginDownload(entry.id)
    cancelled = (_info(bridge)["state"], path.read_bytes() == old)
    bridge.beginDownload(entry.id)

    _LOG.info("cancel flags %s, after the cancelled transfer %s", flags, cancelled)
    assert flags == [
        ("verify", False),
        ("adopt_interrupted", False),
        ("download", True),
        ("adopt_interrupted", False),
        ("download", False),
        ("swap_in", False),
    ]
    assert cancelled == ("damaged", True)
    assert path.read_bytes() == model_bytes()
    assert (_info(bridge)["state"], bridge._acq) == ("verified", None)


@pytest.mark.usefixtures("qapp")
def test_cancel_drops_a_repair_waiting_for_the_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel drops a Repair still waiting behind a summary: the map is back, nothing moves.

    Fails if Cancel ignores the waiting Repair (the map stays ``downloading``
    with a job nobody can stop), or if the dropped Repair still moves the file
    and fetches once the slot frees.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_damaged(entry, smaller=False)
    old = path.read_bytes()
    bridge = make_bridge(_Factory())
    ops = _spy_file_ops(monkeypatch, bridge)
    fetched = _stub_download(monkeypatch, lambda _p: models_root.write_partial(entry, 1))
    bridge._claim_slot("summary")  # another model's summary holds the slot
    before = _info(bridge)
    # The map is read anew at the end; another program's files must not move its figures.
    usage = shutil.disk_usage(models_root.path)._replace(
        free=int(cast("float", before["diskFree"]))
    )

    def same_disk(_path: object) -> object:
        return usage

    monkeypatch.setattr(shutil, "disk_usage", same_disk)

    bridge.beginDownload(entry.id)
    waiting = (_info(bridge)["state"], bridge._acq is not None)
    bridge.cancelDownload()
    dropped = (_info(bridge), bridge._acq)
    bridge._release_slot()  # the slot frees: the dropped move must not run

    _LOG.info("waiting %s, file ops %s, fetched %s", waiting, ops.log, fetched)
    assert before["state"] == "damaged"
    assert waiting == ("downloading", True)
    assert dropped == (before, None)
    assert (_moves(ops), fetched, path.read_bytes() == old) == ([], [], True)
    assert (_info(bridge), bridge._acq, bridge.property("busy")) == (before, None, False)


@pytest.mark.usefixtures("qapp")
def test_repair_keeps_old_file(models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Repair leaves the damaged file byte for byte until the fresh copy verifies, then loads it.

    Mutation caught: a Repair that writes the fresh bytes over the old file.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_verified(entry)
    old = _corrupt(path)
    factory = _Factory()
    bridge = make_bridge(factory)  # the gate hashes the changed file: damaged, nothing built
    connections = count_connections(monkeypatch)
    bridge.verifyModel()
    verified = (_info(bridge)["state"], list(connections))
    seen: list[tuple[str, bool]] = []

    def record() -> None:
        seen.append((cast("str", _info(bridge)["state"]), path.read_bytes() == old))

    _ = bridge.downloadChanged.connect(record)

    with _hub_for(entry) as hub:
        _use_hub(monkeypatch, hub)
        bridge.beginDownload(entry.id)

    during = [intact for state, intact in seen if state == "downloading"]
    requests = len(hub.requests)
    _LOG.info("verify %s; old file intact per event %s; %d requests", verified, seen, requests)
    assert verified == ("damaged", [])
    assert during
    assert all(during)
    assert path.read_bytes() == model_bytes()
    assert requests == 1
    assert (_info(bridge)["state"], _loaded_key(bridge), factory.builds) == (
        "verified",
        entry.id,
        1,
    )


@pytest.mark.usefixtures("qapp")
def test_repair_keeps_old_file_while_loaded(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model running from the damaged file runs on through the transfer; the swap stops it once.

    Mutation caught: the swap made outside the load entry point — no Stop,
    or the old model still alive when the new one builds.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_verified(entry)
    factory = _Factory()
    bridge = make_bridge(factory)
    old = _corrupt(path)
    bridge.verifyModel()
    stops: list[str] = []
    real_stop = bridge._stop_for_model_change

    def stop() -> None:
        stops.append(cast("str", _info(bridge)["state"]))
        real_stop()

    monkeypatch.setattr(bridge, "_stop_for_model_change", stop)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    bridge.loadDocument(str(doc))
    model = factory.models[0]
    at_return: list[tuple[bool, object]] = []

    def during_call() -> None:
        bridge.beginDownload(entry.id)
        job = bridge._acq
        at_return.append((path.read_bytes() == old, None if job is None else job.kind))

    model.during_call = during_call

    with _hub_for(entry) as hub:
        _use_hub(monkeypatch, hub)
        bridge.summarize()

    _LOG.info(
        "stops %s, at return %s, builds %d, live at build %s",
        stops,
        at_return,
        factory.builds,
        factory.live_at_build,
    )
    assert at_return == [(True, "repair")]  # the swap waits for the running call
    assert stops == ["downloading"]
    assert (factory.builds, max(factory.live_at_build)) == (2, 0)
    assert (model.closed, model.closed_in_call) == (True, False)
    assert path.read_bytes() == model_bytes()
    assert (_info(bridge)["state"], _loaded_key(bridge)) == ("verified", entry.id)


@pytest.mark.usefixtures("qapp")
def test_repair_keeps_old_file_when_held(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused swap keeps the fresh part; the next Repair swaps it in with no connection."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_damaged(entry, smaller=False)
    old = path.read_bytes()
    bridge = make_bridge(_Factory())
    part = partial_path(entry, models_root.path)
    real_replace = os.replace

    def held(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(src) == part:
            raise PermissionError(errno.EACCES, "held open")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", held)
    with _hub_for(entry) as hub:
        _use_hub(monkeypatch, hub)
        bridge.beginDownload(entry.id)
    info = _info(bridge)
    refused = (info["state"], info["errorKind"], part.stat().st_size, path.read_bytes() == old)
    monkeypatch.setattr(os, "replace", real_replace)
    connections = count_connections(monkeypatch)

    bridge.beginDownload(entry.id)

    _LOG.info("refused %s (%r), then connections %s", refused, info["error"], connections)
    assert refused == ("failed", "in_use", entry.size_bytes, True)
    assert info["error"] == bridge_mod._error_text("in_use")
    assert connections == []
    assert path.read_bytes() == model_bytes()
    assert not part.exists()
    assert _info(bridge)["state"] == "verified"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("smaller", [True, False])
def test_repair_moves_smaller_file_through_file_op(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, smaller: bool
) -> None:
    """Both of Repair's moves go through the load entry point, holding the slot.

    The app's own interrupted download moves back into the part and resumes,
    so no swap follows; a full-size damaged file is fetched beside and
    swapped in. Mutation caught: a move made outside ``run_model_file_op``.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.file(entry)
    if smaller:  # the app's own download, cut short after it was placed
        _ = models_root.write_partial(entry, entry.size_bytes)
        _ = acquisition.swap_in(entry, models_root.path)
        _ = path.write_bytes(model_bytes()[:_PART])
    else:
        _ = models_root.write_damaged(entry, smaller=False)
    factory = _Factory()
    bridge = make_bridge(factory)
    ops = _spy_file_ops(monkeypatch, bridge)

    with _hub_for(entry) as hub:
        _use_hub(monkeypatch, hub)
        bridge.beginDownload(entry.id)

    ranges = [headers.get("range") for _path, headers in hub.requests]
    _LOG.info("smaller %s: file ops %s, ranges %s", smaller, ops.log, ranges)
    if smaller:
        assert ops.log == [("file_op", path.name), ("adopt_interrupted", True)]
        assert ranges == [f"bytes={_PART}-"]
    else:
        assert ops.log == [
            ("file_op", path.name),
            ("adopt_interrupted", True),
            ("file_op", path.name),
            ("swap_in", True),
        ]
        assert ranges == [None]
    assert ops.answers == [True] * len(ops.answers)
    assert path.read_bytes() == model_bytes()
    assert (_info(bridge)["state"], _loaded_key(bridge), factory.builds) == (
        "verified",
        entry.id,
        1,
    )


# An import's wait: a render child's start allowance, plus the copy of a few kilobytes.
_IMPORT_WAIT_S = RENDER_START_TIMEOUT_S + 10.0
_IMPORT_PART = re.compile(r"import-[0-9a-f]{32}\.part")


def _source(tmp_path: Path, data: bytes, name: str = "my-model.gguf") -> Path:
    """The user's own model file, outside the models folder."""
    path = tmp_path / "elsewhere" / name
    path.parent.mkdir(exist_ok=True)
    _ = path.write_bytes(data)
    return path


def _file_url(path: Path) -> str:
    """``path`` as the model-file dialog hands it over."""
    return QUrl.fromLocalFile(str(path)).toString()


def _fingerprint(path: Path) -> tuple[int, str]:
    """What an import must never change about its source: ``mtime_ns`` and sha256."""
    return path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()


def _imported_bytes(bridge: ConsoleBridge) -> list[float]:
    """The copied byte count of every map published while an import runs."""
    seen: list[float] = []

    def record() -> None:
        info = _info(bridge)
        if info["state"] == "importing":
            seen.append(cast("float", info["bytesDone"]))

    _ = bridge.downloadChanged.connect(record)
    return seen


@pytest.mark.usefixtures("qapp")
def test_import_through_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A copy of a catalog model's pinned bytes is that model: verified under its name, loaded.

    The source is only read and keeps its own name. Mutation caught: a pinned
    copy placed as a local file (``imported``, never verified).
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    connections = count_connections(monkeypatch)
    factory = _Factory()
    bridge = make_bridge(factory)
    copied = _imported_bytes(bridge)
    source = _source(tmp_path, model_bytes(), "renamed-by-hand.gguf")
    original = _fingerprint(source)

    bridge.importModelFile(_file_url(source))

    info = _info(bridge)
    recorded = read_sidecar(models_root.file(entry))
    _LOG.info("map %r, sidecar %r, copied %s", info, recorded, copied)
    assert models_root.file(entry).read_bytes() == model_bytes()
    assert recorded is not None
    assert recorded.source == "import"
    assert (info["state"], info["modelId"], _loaded_key(bridge), factory.builds) == (
        "verified",
        entry.id,
        entry.id,
        1,
    )
    assert copied[-1] == len(model_bytes())
    assert _fingerprint(source) == original
    assert not (models_root.path / source.name).exists()
    assert list((models_root.path / ".partial").glob("import-*")) == []
    assert connections == []


@pytest.mark.usefixtures("qapp")
def test_import_through_slot_local_file(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A file no catalog model pins is imported, never verified, and inspected twice off-thread.

    The source, then its copy, both before the listing shows the row; with the
    runtime each inspection renders the template on the import's worker.
    Mutations caught: a copy placed without its own inspection; a render run
    on the GUI thread.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    factory = _Factory()
    bridge = make_bridge(factory, synchronous=False)
    _settle(bridge, lambda: _info(bridge)["state"] == "missing")
    source = _source(tmp_path, model_bytes(seed=1))
    original = _fingerprint(source)
    dest = models_root.path / source.name
    events: list[tuple[str, object]] = []
    renders: list[tuple[str, int]] = []

    def inspect(path: Path) -> object:
        events.append(("inspect", path))
        return inspect_gguf(path)

    def check_render(facts: GgufFacts, *, chat_format: ChatFormatModule) -> str:
        renders.append((threading.current_thread().name, threading.get_ident()))
        return non_thinking.check_render(facts, chat_format=chat_format)

    def list_models(
        models_dir: Path, catalog: Sequence[ModelConfig], *, chat_format: ChatFormatModule | None
    ) -> list[ModelRecord]:
        rows = model_files.list_models(models_dir, catalog, chat_format=chat_format)
        events.append(("listed", any(row.path == dest for row in rows)))
        return rows

    monkeypatch.setattr(bridge_mod, "inspect_gguf", inspect)
    monkeypatch.setattr(bridge_mod, "check_render", check_render)
    monkeypatch.setattr(bridge_mod, "list_models", list_models)
    monkeypatch.setattr(bridge_mod, "_chat_format", lambda: render_fakes)

    bridge.importModelFile(_file_url(source))
    job = bridge._acq
    assert job is not None
    assert job.worker is not None
    job.worker.thread.join(_IMPORT_WAIT_S)
    _settle(bridge, lambda: _loaded_key(bridge) is not None)

    _LOG.info("events %s, render threads %s (GUI %s)", events, renders, threading.get_ident())
    inspected = [path for kind, path in events if kind == "inspect"]
    assert len(inspected) == 2
    first, copy = cast("list[Path]", inspected)
    assert first == source
    assert copy.parent == models_root.path / ".partial"
    assert _IMPORT_PART.fullmatch(copy.name)
    assert events.index(("listed", True)) > events.index(("inspect", copy))
    assert len(renders) == 2
    assert all(ident != threading.get_ident() for _name, ident in renders)
    assert read_sidecar(dest) is None
    assert (_info(bridge)["state"], _loaded_key(bridge), factory.builds) == (
        "imported",
        str(dest.absolute()),
        1,
    )
    assert _fingerprint(source) == original


# Each refused import's source: not a model, a local file, or the pinned bytes.
_REFUSED_SOURCES: dict[str, Callable[[], bytes]] = {
    "incompatible": lambda: b"no model here " * 64,
    "exists": lambda: model_bytes(seed=1),
    "disk": lambda: model_bytes(seed=1),
    "locked": model_bytes,
}


def _hold_lock(stack: contextlib.ExitStack, root: ModelsRoot, entry: ModelConfig) -> None:
    """Hold ``entry``'s part lock from another process until ``stack`` closes."""
    child = stack.enter_context(run_child("hold-lock", str(root.path), entry.sha256))
    assert child.stdout is not None
    assert child.stdout.readline() == "held\n"
    _ = stack.callback(release_child, child)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("kind", sorted(_REFUSED_SOURCES))
def test_import_through_slot_refused(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    """A refused import fails with its kind and leaves the folder and the source as they were.

    ``incompatible`` and ``disk`` refuse before a byte is copied, so no import
    part is ever made; ``exists`` keeps the file already there; ``locked``
    (another window downloads the pinned file) keeps the damaged file.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    source = _source(tmp_path, _REFUSED_SOURCES[kind]())
    original = _fingerprint(source)
    if kind == "exists":
        _ = (models_root.path / source.name).write_bytes(model_bytes(seed=2))
    if kind == "locked":
        _ = models_root.write_damaged(entry)
    bridge = make_bridge(_Factory())
    copied = _imported_bytes(bridge)
    usage = shutil.disk_usage(models_root.path)

    def nearly_full(_path: object) -> object:
        return usage._replace(free=1000)

    before = snapshot(models_root.path)
    with contextlib.ExitStack() as stack:
        if kind == "locked":
            _hold_lock(stack, models_root, entry)
        if kind == "disk":
            monkeypatch.setattr(shutil, "disk_usage", nearly_full)

        bridge.importModelFile(_file_url(source))

    # Read once released: Windows refuses to read a held lock. The holder made it, not the import.
    after = snapshot(models_root.path)
    _ = after.pop(f".partial/{entry.sha256}.lock", None)
    info = _info(bridge)

    _LOG.info("%s: map %r, copied %s", kind, info, copied)
    assert (info["state"], info["errorKind"]) == ("failed", kind)
    assert info["error"]
    assert bridge._acq is None
    assert after == before
    assert _fingerprint(source) == original
    if kind in {"incompatible", "disk"}:
        assert copied == [0.0]
        assert not (models_root.path / ".partial").exists()


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize(
    ("kind", "says"),
    [("exists", "Another file with that name"), ("folder", "may not save files in the models")],
)
def test_a_refused_import_shows_the_words_of_its_cause(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str, says: str
) -> None:
    """The copy's own error, not a made-up one, reaches the notice and the card.

    Mutation caught: a cause spelled differently on its two sides, which falls
    back to "already in the models folder" and "missing or cannot be read".
    """
    models_root.use_catalog(model_entry("new-model"))
    source = _source(tmp_path, model_bytes(seed=1))
    bridge = make_bridge(_Factory())
    if kind == "exists":
        _ = (models_root.path / source.name).write_bytes(model_bytes(seed=2))
    else:
        real_mkdir = Path.mkdir

        def mkdir(
            path: Path, mode: int = 0o777, *, parents: bool = False, exist_ok: bool = False
        ) -> None:
            if path.name == ".partial":
                raise PermissionError(errno.EACCES, "refused")
            real_mkdir(path, mode, parents=parents, exist_ok=exist_ok)

        monkeypatch.setattr(Path, "mkdir", mkdir)

    bridge.importModelFile(_file_url(source))

    info, issue = _info(bridge), cast("dict[str, object]", bridge.property("issue"))
    assert (info["state"], info["errorKind"]) == ("failed", kind)
    assert says in str(info["error"])
    assert issue["kind"] == "download-failed"
    assert says in str(issue["detail"])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("active", [False, True], ids=["no model", "a damaged model"])
def test_a_failed_import_is_on_no_models_row(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, active: bool
) -> None:
    """With no model in use the card says why the chosen file was refused; no listed model does.

    Mutation caught: the refusal read as the fault of the model the card would
    otherwise be about.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    if active:
        _ = models_root.write_damaged(entry, smaller=False)
        _write_settings({"active_model": entry.id})
    bridge = make_bridge(_Factory())

    def errors() -> list[object]:
        rows = cast("list[dict[str, object]]", bridge.property("models"))
        return [row["lastError"] for row in rows]

    def refused(*_args: object, **_kwargs: object) -> NoReturn:
        kind = "exists"
        raise AcquisitionError(kind)

    before = errors()
    monkeypatch.setattr(bridge_mod, "import_file", refused)
    bridge.importModelFile(_file_url(_source(tmp_path, model_bytes(seed=1))))
    bridge.refreshModels()

    info = _info(bridge)
    _LOG.info("map %r, rows %s", info, errors())
    assert "already in the models folder" in str(info["error"])
    assert errors() == before


@pytest.mark.usefixtures("qapp")
def test_import_through_slot_swaps_over_a_damaged_file(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A pinned copy over a damaged file waits as the part, then is swapped in through the slot.

    Mutation caught: the swap made outside ``run_model_file_op``, or recorded
    as downloaded.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    path = models_root.write_damaged(entry, smaller=False)
    factory = _Factory()
    bridge = make_bridge(factory)  # the gate refuses the damaged file: nothing built
    ops = _spy_file_ops(monkeypatch, bridge)
    swaps: list[tuple[str, object]] = []

    def swap_in(
        entry: ModelConfig, models_dir: Path, *, source: SidecarSource = "download"
    ) -> Path:
        swaps.append((source, bridge.property("busy")))
        return acquisition.swap_in(entry, models_dir, source=source)

    monkeypatch.setattr(bridge_mod, "swap_in", swap_in)
    connections = count_connections(monkeypatch)
    source = _source(tmp_path, model_bytes())

    bridge.importModelFile(_file_url(source))

    recorded = read_sidecar(path)
    _LOG.info("file ops %s, swaps %s, sidecar %r", ops.log, swaps, recorded)
    assert ops.log == [("file_op", path.name)]
    assert (ops.answers, swaps) == ([True], [("import", True)])
    assert path.read_bytes() == model_bytes()
    assert recorded is not None
    assert recorded.source == "import"
    assert not partial_path(entry, models_root.path).exists()
    assert connections == []
    assert (_info(bridge)["state"], _loaded_key(bridge), factory.builds) == (
        "verified",
        entry.id,
        1,
    )


@pytest.mark.usefixtures("qapp")
def test_import_reinspects_copy(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A copy refused on its second inspection is never placed or listed; the source is kept.

    Mutation caught: an inspector that checks the source only.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    source = _source(tmp_path, model_bytes(seed=1))
    original = _fingerprint(source)
    inspected: list[Path] = []
    reason = "opens_reasoning"

    def inspect(path: Path) -> object:
        inspected.append(path)
        if path != source:
            raise IncompatibleModelError(reason)
        return inspect_gguf(path)

    monkeypatch.setattr(bridge_mod, "inspect_gguf", inspect)

    bridge.importModelFile(_file_url(source))
    bridge.checkModel()  # a fresh listing

    info = _info(bridge)
    _LOG.info("inspected %s, map %r", inspected, info)
    assert len(inspected) == 2
    assert (info["state"], info["errorKind"]) == ("failed", "incompatible")
    assert info["error"] == refusal_message(reason, source.name)
    assert all(row.path.name != source.name for row in bridge._models.rows)
    assert sorted(path.name for path in models_root.path.glob("*.gguf")) == []
    assert _fingerprint(source) == original


@pytest.mark.usefixtures("qapp")
def test_import_cancel_restores_prior_state(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cancel during an import deletes its copy and brings back the map before it, failure and all.

    Mutation caught: a cancelled import left as ``importing``, or one that
    forgets the earlier download's failure.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    bridge.beginDownload("")  # downloads are off: a failure the map shows
    before = _info(bridge)
    folder = snapshot(models_root.path)
    source = _source(tmp_path, model_bytes(seed=1))
    during: list[str] = []

    def inspect(path: Path) -> object:
        during.append(cast("str", _info(bridge)["state"]))
        bridge.cancelDownload()
        return inspect_gguf(path)

    monkeypatch.setattr(bridge_mod, "inspect_gguf", inspect)

    bridge.importModelFile(_file_url(source))

    after = _info(bridge)
    _LOG.info("before %r, during %s, after %r", before, during, after)
    assert (before["state"], before["errorKind"]) == ("failed", "offline")
    assert during == ["importing"]
    # Free space is the disk's own, which other programs move.
    assert {**after, "diskFree": 0.0} == {**before, "diskFree": 0.0}
    assert bridge._acq is None
    assert snapshot(models_root.path) == folder


@pytest.mark.usefixtures("qapp")
def test_import_cancel_during_copy_inspection(
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Cancel pressed while the finished copy is inspected drops it: nothing placed, nothing loads.

    The copy's inspection runs after the copy stopped polling Cancel, and with
    the runtime it renders the template in a child for up to a minute.
    Mutation caught: an import that places the copy it was told to drop.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    factory = _Factory()
    bridge = make_bridge(factory, synchronous=False)
    _settle(bridge, lambda: _info(bridge)["state"] == "missing")
    before = _info(bridge)
    source = _source(tmp_path, model_bytes(seed=1))
    original = _fingerprint(source)
    inspecting_copy = threading.Event()
    release = threading.Event()

    def inspect(path: Path) -> object:
        if path != source:
            inspecting_copy.set()
            _ = release.wait(_IMPORT_WAIT_S)
        return inspect_gguf(path)

    monkeypatch.setattr(bridge_mod, "inspect_gguf", inspect)

    caplog.set_level(logging.INFO)
    bridge.importModelFile(_file_url(source))
    try:
        assert inspecting_copy.wait(_IMPORT_WAIT_S)
        bridge.cancelDownload()
    finally:
        release.set()
    _settle(bridge, lambda: bridge._acq is None)

    after = _info(bridge)
    _LOG.info("before %r, after %r", before, after)
    # Free space is the disk's own, which other programs move.
    assert {**after, "diskFree": 0.0} == {**before, "diskFree": 0.0}
    assert "import: cancelled" in caplog.messages
    assert sorted(path.name for path in models_root.path.glob("*.gguf")) == []
    assert list((models_root.path / ".partial").glob("import-*")) == []
    assert (factory.builds, _loaded_key(bridge)) == (0, None)
    assert _fingerprint(source) == original


@pytest.mark.usefixtures("qapp")
def test_import_swap_refused_for_pending_target(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An import whose swap targets the file about to load says so in its own words.

    The damaged file stays byte for byte and the verified copy waits as the
    part, which the next Repair swaps in with no connection. Fails if the
    refused swap is treated as running, or if the import borrows Repair's words.
    """
    entry = model_entry("new-model")
    other = model_entry("other-model", seed=1)
    models_root.use_catalog(entry, other)
    monkeypatch.setenv("HF_ENDPOINT", _ENDPOINT)
    dest = models_root.write_damaged(entry, smaller=False)
    old = dest.read_bytes()
    _ = models_root.write_verified(other)
    _write_settings({"active_model": entry.id})
    factory = _Factory()
    bridge = make_bridge(factory)  # the damaged file is the active model; its load failed
    connections = count_connections(monkeypatch)
    ops = _spy_file_ops(monkeypatch, bridge)
    target = bridge._active
    assert target is not None
    source = _source(tmp_path, model_bytes())
    seen: list[tuple[dict[str, object], dict[str, object], object]] = []
    issues: list[dict[str, object]] = []

    # Another model's build holds the slot while the damaged file is asked for.
    def hold() -> None:
        bridge.request_load(target, "switch")
        before = _info(bridge)
        bridge.importModelFile(_file_url(source))
        seen.append((before, _info(bridge), bridge._acq))
        issues.append(cast("dict[str, object]", bridge.property("issue")))

    factory.during_build = hold
    bridge.request_load(next(row for row in bridge._models.rows if row.key == other.id), "switch")
    factory.during_build = lambda: None
    refused = (dest.read_bytes() == old, partial_path(entry, models_root.path).stat().st_size)

    bridge.beginDownload(entry.id)

    _LOG.info("import %s, file ops %s, answers %s", seen, ops.log, ops.answers)
    [(before, after, job)] = seen
    assert job is None
    _check_busy_refusal(before, after, "import")
    assert [(told["kind"], told["detail"]) for told in issues] == [
        ("download-failed", after["error"])
    ]
    assert after["error"] != bridge_mod._error_text("busy")
    assert ops.answers[0] is False
    assert refused == (True, entry.size_bytes)
    assert _moves(ops)[-1] == "swap_in"
    assert connections == []
    assert dest.read_bytes() == model_bytes()
    assert (_info(bridge)["state"], _loaded_key(bridge)) == ("verified", entry.id)
