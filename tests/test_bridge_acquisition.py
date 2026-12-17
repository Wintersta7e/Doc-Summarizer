# SPDX-License-Identifier: MIT
"""The bridge as the caller of the models folder: which model starts, and what it records.

Every bridge here starts as the app does (``make_bridge``: the machine read,
then ``checkModel``) against a synthetic catalog whose files are a few
kilobytes, so a verified, missing or retired file costs nothing to set up.
"""

from __future__ import annotations

import errno
import json
import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import acquisition, native
from docsummarizer.acquisition import DISK_HEADROOM_BYTES, ERROR_KINDS, read_sidecar
from docsummarizer.model_manager import DEFAULT_MODEL_ID
from docsummarizer.settings import settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests.acquisition_fakes import refuse_connections, snapshot
from tests.acquisition_support import ModelsRoot, make_bridge, model_entry
from tests.gguf_writer import write_model_gguf
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import ModuleType

    from docsummarizer.acquisition import FileStatus, TransferProgress
    from docsummarizer.model_manager import ModelConfig
    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.fake_llama import FakeLlamaPackage

# Every download state a bridge here publishes must be one of the nine.
pytestmark = pytest.mark.usefixtures("download_state_spy")

_LOG = logging.getLogger(__name__)

# An async start-up gets this many event-loop spins of up to this long to load;
# each spin ends early on the model state moving. A loaded host is slow.
_SPINS = 65
_SPIN_MS = 1000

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

    def download(**kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(bridge_mod, "download_model", download)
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
