# SPDX-License-Identifier: MIT
"""The bridge as the caller of the models folder: which model starts, and what it records.

Every bridge here starts as the app does (``make_bridge``: the machine read,
then ``checkModel``) against a synthetic catalog whose files are a few
kilobytes, so a verified, missing or retired file costs nothing to set up.
"""

from __future__ import annotations

import errno
import functools
import json
import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import acquisition, native
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    ERROR_KINDS,
    AcquisitionError,
    TransferProgress,
    file_status,
    partial_path,
    read_sidecar,
)
from docsummarizer.model_manager import DEFAULT_MODEL_ID
from docsummarizer.settings import settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests.acquisition_fakes import (
    FakeHub,
    count_connections,
    entry_for,
    payload,
    refuse_connections,
    run_child,
    snapshot,
)
from tests.acquisition_support import (
    ModelsRoot,
    default_twin,
    make_bridge,
    model_bytes,
    model_entry,
)
from tests.gguf_writer import write_model_gguf
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from docsummarizer.acquisition import ErrorKind, FileStatus
    from docsummarizer.model_manager import ModelConfig
    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.fake_llama import FakeLlamaPackage

# Every download state a bridge here publishes must be one of the nine.
pytestmark = pytest.mark.usefixtures("download_state_spy")

_LOG = logging.getLogger(__name__)

_SRC = Path(__file__).resolve().parents[1] / "src"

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

    bridge.request_load(bridge._records[0], "switch")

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
    """Spin the event loop until the start-up's load has an outcome, or give up."""
    spy = QSignalSpy(bridge.modelReadyChanged)
    for _ in range(_SPINS):
        if _state(bridge) in {"ready", "failed"}:
            return
        _ = spy.wait(_SPIN_MS)
    pytest.fail(f"no load outcome; model state {_state(bridge)}")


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
    listed = any(row.key == entry.id and row.present for row in bridge._records)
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
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A click while a job runs starts nothing, and the map does not offer one."""
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    bridge = make_bridge(_Factory())
    offered: list[object] = []

    def step(_on_progress: Callable[[TransferProgress], None]) -> Path:
        offered.append(_info(bridge)["allowed"])
        bridge.beginDownload("")
        bridge.beginDownload(entry.id)
        raise _NETWORK_FAILURE

    calls = _stub_download(monkeypatch, step)

    bridge.beginDownload("")

    _LOG.info("transfers %s, offered while running %s", calls, offered)
    assert calls == [entry.id]
    assert offered == [False]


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
        finally:
            child.kill()
            _ = child.wait()
    held, kept = _info(bridge), part.stat().st_size

    bridge.discardPartialDownload()

    _LOG.info("while held: %s/%s, part kept %d bytes", held["state"], held["errorKind"], kept)
    assert (held["state"], held["errorKind"], kept) == ("failed", "locked", _UNIT)
    assert held["error"] == bridge_mod._error_text("locked")
    assert not part.exists()
    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == ("missing", "")


def test_bridge_has_no_legacy_acquisition_calls() -> None:
    """The bridge acquires only through the pinned transfer, never the old hub helpers."""
    text = (_SRC / "docsummarizer" / "ui" / "bridge.py").read_text(encoding="utf-8")
    names = (
        "is_model_downloaded",
        "download_model",
        "get_model_path",
        "get_models_directory",
        "hf_hub_download",
    )
    found = {name: len(re.findall(rf"\b{name}\b", text)) for name in names}
    _LOG.info("bridge.py: %d bytes, occurrences %s", len(text), found)
    assert len(text) > 0
    assert found == dict.fromkeys(names, 0)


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
    status = cast("str", bridge.property("statusText"))
    _LOG.info("after the crash: status %r, map %r", status, info)
    assert (info["state"], info["allowed"]) == ("missing", True)
    assert bridge._network_active is False
