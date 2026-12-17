# SPDX-License-Identifier: MIT
"""The bridge as the caller of the models folder: which model starts, and what it records.

Every bridge here starts as the app does (``make_bridge``: the machine read,
then ``checkModel``) against a synthetic catalog whose files are a few
kilobytes, so a verified, missing or retired file costs nothing to set up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication

from docsummarizer import native
from docsummarizer.model_manager import DEFAULT_MODEL_ID
from docsummarizer.settings import settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests.acquisition_support import ModelsRoot, make_bridge, model_entry
from tests.gguf_writer import write_model_gguf
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from types import ModuleType

    from docsummarizer.ui.bridge import ConsoleBridge
    from tests.fake_llama import FakeLlamaPackage

_LOG = logging.getLogger(__name__)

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
