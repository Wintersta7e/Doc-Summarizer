# SPDX-License-Identifier: MIT
"""Pointing the models folder elsewhere, and where the app writes."""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer.acquisition import AcquisitionError
from docsummarizer.settings import load_settings, save_settings, settings_path
from docsummarizer.ui import bridge as bridge_mod
from tests.acquisition_fakes import FakeHub, snapshot
from tests.acquisition_support import (
    ModelsRoot,
    default_twin,
    make_bridge,
    model_bytes,
    model_entry,
)
from tests.models_support import (
    WAIT_S,
    FakeFactory,
    GatedFactory,
    post_spy,
    seed_models,
    wait_until,
)
from tests.test_bridge_acquisition import _file_url, _source, _use_hub
from tests.test_gpu_fallback_inference import _FATAL, _Factory, _folder, _loaded
from tests.test_models_bridge import (
    _A,
    _B,
    _C,
    _column,
    _denied,
    _HeldListings,
    _hold_summary,
    _info,
    _on_download,
    _save_active,
    _settle,
    _started,
    _state,
    _three,
    _warnings,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from docsummarizer.ui.bridge import ConsoleBridge

_LOG = logging.getLogger(__name__)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _other(
    models_root: ModelsRoot, tmp_path: Path, verified: Sequence[ModelConfig] = ()
) -> ModelsRoot:
    """A second folder, holding ``verified``."""
    root = ModelsRoot(tmp_path / "other models", models_root.monkeypatch)
    root.path.mkdir()
    _ = seed_models(root, verified=verified)
    return root


def _save_folder(folder: Path) -> None:
    """Make ``folder`` the saved models folder before the bridge starts."""
    settings = load_settings()
    settings.models_dir = str(folder)
    assert save_settings(settings, "models_dir")


def _loaded_path(bridge: ConsoleBridge) -> Path | None:
    """The file the loaded model runs from."""
    return None if bridge._loaded is None else bridge._loaded.request.record.path


def _released(bridge: ConsoleBridge, name: str) -> None:
    """The model ``name`` is reported missing, and nothing is loaded or claimed to be."""
    assert bridge.property("modelState") == "missing"
    assert (bridge._get_summarizer(), bridge.property("contextSize")) == (None, 0)
    assert (_info(bridge)["state"], _info(bridge)["name"]) == ("missing", name)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("synchronous", [True, False])
def test_set_models_dir_without_the_model(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, synchronous: bool
) -> None:
    """The loaded model is let go and reported missing, none replaces it, and the way back works.

    Mutation caught: the model kept loaded; another present model loaded in its
    place; a file moved or a record written in the old folder.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_B]])
    factory = GatedFactory()
    bridge = make_bridge(factory, synchronous=synchronous)
    wait_until(lambda: _state(bridge)[1] == "ready", "loaded")
    _settle(bridge)
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)
    flashes = QSignalSpy(bridge.savedFlash)

    bridge.setModelsDir(_file_url(new.path))
    _settle(bridge)

    _LOG.info("old folder's files compared: %d", len(before))
    assert before
    assert snapshot(models_root.path) == before
    assert factory.log == [f"build {_A}", f"close {_A}"]
    _released(bridge, entries[_A].name)
    assert _column(bridge, "present") == {_A: False, _B: True, _C: False}
    assert bridge.property("modelsDir") == str(new.path)
    saved = load_settings()
    assert (saved.models_dir, saved.active_model) == (str(new.path), _A)
    assert (bridge._previous_models_dir, flashes.count()) == ("", 1)
    assert [kind for kind, _ in posts] == ["model-file-missing"]

    bridge.setModelsDir("")
    _settle(bridge)

    assert (load_settings().models_dir, bridge._previous_models_dir) == (None, str(new.path))
    assert bridge.property("modelsDir") == str(models_root.path)
    assert factory.builds == [_A, _A]
    assert _state(bridge) == (entries[_A].name, "ready")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_set_models_dir_stops_the_running_summary(models_root: ModelsRoot, tmp_path: Path) -> None:
    """The summary is told to stop, and the model is freed only once it has returned.

    Until then nothing names, reloads or hashes the old folder's model. Mutation
    caught: the model freed under the call; a refresh, a graphics change or a
    Verify that still takes the old folder's file.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    factory = GatedFactory()
    bridge = _started(factory)
    before = snapshot(models_root.path)
    let_go = _hold_summary(bridge, factory)

    bridge.setModelsDir(str(new.path))
    wait_until(lambda: bool(bridge._queued), "listed")
    bridge.refreshModels()
    wait_until(lambda: len(bridge._active_workers) == 1, "refreshed")
    bridge.verifyModel()
    bridge.setGpuMode("off")
    during = (list(factory.log), bridge._acq, bridge._pending, bridge.property("modelName"))
    let_go.set()
    _settle(bridge)

    assert during == ([f"build {_A}"], None, None, entries[_A].name)
    assert factory.log == [f"build {_A}", f"stopped {_A}", f"close {_A}"]
    assert not factory.models[0].closed_in_call
    _released(bridge, entries[_A].name)
    assert snapshot(models_root.path) == before


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("fails", [False, True])
def test_set_models_dir_with_the_model(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, fails: bool
) -> None:
    """The summary stops and the new folder's copy loads; when it cannot, nothing else does.

    Mutation caught: the same model id taken for the same file, which waits for
    the summary to end; a fallback to the old folder.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_A]])
    factory = GatedFactory()
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)
    if fails:
        factory.failing[_A] = RuntimeError("no")
    let_go = _hold_summary(bridge, factory)

    bridge.setModelsDir(str(new.path))
    wait_until(lambda: bridge._pending is not None, "listed")
    let_go.set()
    _settle(bridge)

    again = [] if fails else [f"done {_A}"]  # the stopped summary, on the copy that loaded
    assert factory.log == [f"build {_A}", f"stopped {_A}", f"close {_A}", f"build {_A}", *again]
    assert [kind for kind, _ in posts] == (["model-load-failed"] if fails else [])
    assert factory.peak == 1
    if fails:
        assert (bridge.property("modelState"), _loaded_path(bridge)) == ("failed", None)
        return
    assert _state(bridge) == (entries[_A].name, "ready")
    assert _loaded_path(bridge) == new.file(entries[_A])
    assert bridge._active is not None
    assert bridge._active.path == new.file(entries[_A])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("target", ["missing", "relative", "file", "empty url", "denied"])
def test_set_models_dir_refuses_what_is_no_folder(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str
) -> None:
    """Nothing is saved, listed or created, and the log says why.

    Mutation caught: a missing folder created; a folder that cannot be looked
    at raising through the slot; a URL that names nothing read as the default.
    """
    _ = _three(models_root)
    bridge = make_bridge(GatedFactory())
    missing = tmp_path / "missing"
    file = tmp_path / "file"
    _ = file.write_bytes(b"")
    targets = {
        "missing": str(missing),
        "relative": "models",
        "file": _file_url(file),
        "empty url": "file:",
        "denied": str(tmp_path),
    }
    saved, listings = settings_path().read_bytes(), bridge._models.started
    lines = _warnings(monkeypatch)

    with monkeypatch.context() as patch:
        if target == "denied":

            def is_dir(_path: Path) -> bool:
                raise PermissionError

            patch.setattr(Path, "is_dir", is_dir)
        bridge.setModelsDir(targets[target])

    assert lines == ["Models folder not changed: the choice is not an existing folder"]
    assert (settings_path().read_bytes(), bridge._models.started) == (saved, listings)
    assert (missing.exists(), bridge._previous_models_dir) == (False, None)
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("use", ["job", "load"])
def test_set_models_dir_waits_for_no_job_or_load(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use: str
) -> None:
    """While a download or a load runs the change is refused, and either one ends as it would.

    Mutation caught: either half of the refusal.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    models_root.file(entries[_C]).unlink()
    factory = GatedFactory()
    bridge = _started(factory)
    release = threading.Event()
    if use == "load":
        factory.gates[_B] = release
        bridge.selectModel(_B)
        wait_until(lambda: factory.builds == [_A, _B], "building")
    else:

        def transfer() -> Path:
            assert release.wait(WAIT_S)
            return models_root.write_verified(entries[_C])

        _on_download(monkeypatch, transfer)
        bridge.beginDownload(_C)
        assert _info(bridge)["state"] == "downloading"
    saved, lines = settings_path().read_bytes(), _warnings(monkeypatch)

    bridge.setModelsDir(str(new.path))
    refused = (list(lines), settings_path().read_bytes(), bridge.property("modelsDir"))
    release.set()
    wait_until(lambda: bridge._acq is None, "the job ended")
    _settle(bridge)

    line = "Models folder not changed: a model job or a load is running"
    assert refused == ([line], saved, str(models_root.path))
    assert _column(bridge, "present")[_C] is (use == "job")
    assert bridge.property("modelState") == "ready"


@pytest.mark.usefixtures("qapp")
def test_set_models_dir_to_the_same_folder(models_root: ModelsRoot, tmp_path: Path) -> None:
    """The folder in use, by any name, changes nothing: no save, no listing, no build."""
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    saved, listings = settings_path().read_bytes(), bridge._models.started
    folder = models_root.path

    for url in ("", str(folder), _file_url(folder), str(folder / ".." / folder.name)):
        bridge.setModelsDir(url)

    assert folder.is_relative_to(tmp_path)
    assert (settings_path().read_bytes(), bridge._models.started) == (saved, listings)
    assert (factory.log, bridge._previous_models_dir) == ([f"build {_A}"], None)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("way_out", ["choose", "refresh"])
def test_a_missing_models_folder_is_reported_until_one_is_there(
    models_root: ModelsRoot, tmp_path: Path, way_out: str
) -> None:
    """A saved folder that is gone is never created; another one, or its return, clears the error.

    Mutation caught: the folder's failure kept after a folder was read.
    """
    entries = _three(models_root)
    gone = tmp_path / "gone"
    _save_folder(gone)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    assert (bridge.property("modelState"), _info(bridge)["errorKind"]) == ("missing", "folder")
    assert (gone.exists(), factory.builds) == (False, [])

    if way_out == "choose":
        bridge.setModelsDir("")
    else:
        gone.mkdir()
        _ = ModelsRoot(gone, models_root.monkeypatch).write_verified(entries[_A])
        bridge.refreshModels()

    # A refresh loads nothing, and the map says so instead of a load that never comes.
    chosen = way_out == "choose"
    shown = ("verified", "") if chosen else ("failed", "source")
    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == shown
    assert _info(bridge)["modelId"] == _A
    assert factory.builds == ([_A] if chosen else [])


def _unreadable(bridge: ConsoleBridge, folder: Path) -> None:
    """The loaded model is gone, and every place that can says the folder cannot be read."""
    info = _info(bridge)
    words = f"The models folder is missing or cannot be read: {folder}"
    assert (bridge.property("modelState"), bridge._get_summarizer()) == ("missing", None)
    assert (info["state"], info["errorKind"], info["error"]) == ("failed", "folder", words)
    assert _column(bridge, "key") == {}


@pytest.mark.usefixtures("qapp")
def test_set_models_dir_to_an_unreadable_folder(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The model is released and the folder named; no download is offered into it.

    Mutation caught: the space check's own error raising through the slot; a
    status line that still says ``Ready``.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    bridge = make_bridge(GatedFactory())

    def disk_need(_entry: ModelConfig, _models_dir: Path) -> tuple[int, int]:
        raise PermissionError

    monkeypatch.setattr(bridge_mod, "list_models", _denied)
    monkeypatch.setattr(bridge_mod, "disk_need", disk_need)

    bridge.setModelsDir(str(new.path))

    _unreadable(bridge, new.path)
    assert _info(bridge)["allowed"] is False
    words = bridge._job_error_text(entries[_A], AcquisitionError("disk"))
    assert words.endswith("0.0 GB free.")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root reads anything"
)
@pytest.mark.usefixtures("qapp")
def test_set_models_dir_to_a_folder_the_system_denies(
    models_root: ModelsRoot, tmp_path: Path
) -> None:
    """The system's own refusal ends the same way."""
    _ = _three(models_root)
    new = _other(models_root, tmp_path)
    bridge = make_bridge(GatedFactory())
    new.path.chmod(0)
    try:
        bridge.setModelsDir(str(new.path))
        _unreadable(bridge, new.path)
        assert _info(bridge)["allowed"] is False
    finally:
        new.path.chmod(0o700)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_listing_that_breaks_never_frees_the_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An error no listing expects counts as an unreadable folder; the summary keeps the slot.

    Mutation caught: the worker's default failure path, which frees the slot under the call.
    """
    _ = _three(models_root)
    new = _other(models_root, tmp_path)
    factory = GatedFactory()
    bridge = _started(factory)
    let_go = _hold_summary(bridge, factory)

    def broken(*_args: object, **_kwargs: object) -> list[ModelRecord]:
        msg = "unexpected"
        raise RuntimeError(msg)

    monkeypatch.setattr(bridge_mod, "list_models", broken)

    bridge.setModelsDir(str(new.path))
    wait_until(lambda: len(bridge._active_workers) == 1, "the listing broke")
    during = (bridge.property("busy"), list(factory.log))
    let_go.set()
    _settle(bridge)

    assert during == (True, [f"build {_A}"])
    assert not factory.models[0].closed_in_call
    _unreadable(bridge, new.path)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("old_lands_first", [True, False])
def test_a_listing_of_the_folder_left_behind_is_dropped(
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    old_lands_first: bool,
) -> None:
    """The start-up listing lands after the change: it shows no row and loads nothing.

    Mutation caught: its rows shown; its model loaded from the old folder.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    held = _HeldListings(monkeypatch)
    factory = GatedFactory()
    bridge = make_bridge(factory, synchronous=False)
    wait_until(held.read[0].is_set, "the old folder read")

    bridge.setModelsDir(str(new.path))
    assert held.read[1].wait(WAIT_S)
    if old_lands_first:
        held.finish(bridge, 0)
        assert (_column(bridge, "key"), bridge.property("modelName")) == ({}, "")
        held.finish(bridge, 1)
    else:
        held.finish(bridge, 1)
        held.finish(bridge, 0)
    _settle(bridge)

    assert _column(bridge, "present") == {_A: False, _B: False, _C: False}
    assert factory.builds == []
    _released(bridge, entries[_A].name)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_choice_in_the_new_folder_outlives_a_late_listing(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A refresh overtakes the change's own listing and a model is picked: that one loads.

    Mutation caught: the saved model asked for over the one just picked.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path, list(entries.values()))
    factory = GatedFactory()
    bridge = _started(factory)
    held = _HeldListings(monkeypatch)
    let_go = _hold_summary(bridge, factory)
    bridge.setModelsDir(str(new.path))
    assert held.read[0].wait(WAIT_S)
    held.refresh(bridge, 1)
    held.finish(bridge, 1)

    bridge.selectModel(_B)
    held.finish(bridge, 0)
    let_go.set()
    _settle(bridge)

    assert factory.builds == [_A, _B]
    assert _loaded_path(bridge) == new.file(entries[_B])
    assert load_settings().active_model == _B


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_waiting_switch_stays_behind(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model picked in the old folder and still waiting never loads; the saved one does."""
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_A]])
    factory = GatedFactory()
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)
    let_go = _hold_summary(bridge, factory)

    bridge.selectModel(_B)
    bridge.setModelsDir(str(new.path))
    waiting = bridge._pending
    wait_until(lambda: bridge._pending is not None, "listed")
    let_go.set()
    _settle(bridge)

    assert waiting is None
    assert (factory.builds, posts) == ([_A, _A], [])
    assert _loaded_path(bridge) == new.file(entries[_A])
    assert load_settings().active_model == _A


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_waiting_graphics_reload_stays_behind(models_root: ModelsRoot, tmp_path: Path) -> None:
    """The old folder's model is not rebuilt for a graphics change, and nothing says it will be."""
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    factory = GatedFactory()
    bridge = _started(factory)
    let_go = _hold_summary(bridge, factory)
    bridge.setGpuMode("off")
    waited = (bridge._pending is not None, bridge._pending_switch)

    bridge.setModelsDir(str(new.path))
    dropped = (bridge._pending, bridge._pending_switch)
    let_go.set()
    _settle(bridge)

    assert (waited, dropped) == ((True, True), (None, False))
    assert factory.builds == [_A]
    _released(bridge, entries[_A].name)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("graphics", [False, True])
def test_there_and_back_before_the_slot_frees(
    models_root: ModelsRoot, tmp_path: Path, *, graphics: bool
) -> None:
    """The model still loaded is kept; only a graphics change made meanwhile rebuilds it.

    Mutation caught: the release for the folder in between still carried out;
    the graphics reload the first change dropped never made up for.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    factory = GatedFactory()
    bridge = _started(factory)
    let_go = _hold_summary(bridge, factory)
    if graphics:
        bridge.setGpuMode("off")

    bridge.setModelsDir(str(new.path))
    wait_until(lambda: len(bridge._queued) == 1, "listed")
    bridge.setModelsDir("")
    wait_until(lambda: len(bridge._active_workers) == 1, "listed again")
    switching = bridge._pending_switch
    let_go.set()
    _settle(bridge)

    rebuilt = [f"close {_A}", f"build {_A}"] if graphics else []
    # The summary the folder in between stopped runs after all, on the model that stays.
    assert factory.log == [f"build {_A}", f"stopped {_A}", *rebuilt, f"done {_A}"]
    assert switching is graphics
    assert (bridge.property("modelName"), bridge.property("modelState")) == (
        entries[_A].name,
        "ready",
    )
    assert _column(bridge, "active") == {_A: True, _B: False, _C: False}


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
@pytest.mark.usefixtures("qapp")
def test_a_link_to_the_loaded_file_keeps_it_loaded(models_root: ModelsRoot, tmp_path: Path) -> None:
    """The new folder holds a link to the very file in use: no build, and the row there is it.

    Its twin for every system is the way there and back. Mutation caught: the
    loaded model still taken for the old folder's.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path)
    new.file(entries[_A]).symlink_to(models_root.file(entries[_A]))
    factory = GatedFactory()
    bridge = make_bridge(factory)

    bridge.setModelsDir(str(new.path))

    assert factory.log == [f"build {_A}"]
    assert _loaded_path(bridge) == new.file(entries[_A])
    bridge.setGpuMode("off")
    assert factory.builds == [_A, _A]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_waiting_removal_stays_behind(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A model due to be deleted once the summary ends survives the change, in both folders."""
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_B]])
    factory = GatedFactory()
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)
    before = (snapshot(models_root.path), snapshot(new.path))
    let_go = _hold_summary(bridge, factory)

    bridge.removeModel(_B)
    queued = len(bridge._queued)
    bridge.setModelsDir(str(new.path))
    let_go.set()
    _settle(bridge)

    assert (queued, [kind for kind, _ in posts]) == (1, ["model-file-missing"])
    assert (snapshot(models_root.path), snapshot(new.path)) == before


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("fails", [False, True])
def test_a_pick_in_the_new_folder_never_falls_back_to_the_old(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, fails: bool
) -> None:
    """A model picked while the old one is still in place replaces it, whether it loads or not.

    Mutation caught: the old folder's model brought back after a failure; the
    waiting release carried out over the new choice.
    """
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_B]])
    factory = GatedFactory()
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)
    let_go = _hold_summary(bridge, factory)
    bridge.setModelsDir(str(new.path))
    wait_until(lambda: bool(bridge._queued), "listed")
    if fails:
        factory.failing[_B] = RuntimeError("no")
    states: list[object] = []
    _ = bridge.modelReadyChanged.connect(lambda: states.append(_state(bridge)[1]))

    bridge.selectModel(_B)
    let_go.set()
    _settle(bridge)

    assert f"stopped {_A}" in factory.log
    assert "missing" not in states
    assert factory.builds == [_A, _B]
    assert [kind for kind, _ in posts] == (["model-load-failed"] if fails else [])
    assert bridge.property("modelState") == ("failed" if fails else "ready")
    assert load_settings().active_model == (_A if fails else _B)
    assert bridge.property("modelName") == ("" if fails else entries[_B].name)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("case", ["refused", "dropped", "model there"])
def test_a_batch_waiting_for_its_reload_ends(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    """The graphics card fails mid-batch around the change: the batch still ends, once.

    ``refused``: the change came first, so the old model's reload never starts.
    ``dropped``: the reload already waited behind a removal. A folder with the
    model in it is a change of model like any other: the batch ends, and that
    copy loads, on the processor. Mutation caught: a continuation nobody calls,
    which leaves the rows queued for ever.
    """
    entry = default_twin()
    _save_active(entry.id)
    _ = seed_models(models_root, refused=["broken.gguf"])
    new = _other(models_root, tmp_path, [entry] if case == "model there" else [])
    factory = _Factory()
    factory.gpu_raises["Alpha"] = RuntimeError(_FATAL)
    bridge, _ = _loaded(monkeypatch, factory)
    bridge.refreshModels()
    _settle(bridge)
    in_call, call_ends = threading.Event(), threading.Event()
    removing, removed = threading.Event(), threading.Event()

    def hold() -> bool:
        in_call.set()
        return call_ends.wait(WAIT_S)

    def remove(_record: ModelRecord, *, sidecar: Path | None) -> None:
        assert sidecar is None
        removing.set()
        assert removed.wait(WAIT_S)

    factory.gpu[0].busy = hold
    monkeypatch.setattr(bridge_mod, "remove_model", remove)
    completions = QSignalSpy(bridge.batchComplete)

    bridge.batchProcess(str(_folder(tmp_path)), str(tmp_path / "out"), {})
    wait_until(in_call.is_set, "in the call")
    if case == "dropped":
        bridge.removeModel(str(models_root.path / "broken.gguf"))
        call_ends.set()
        wait_until(removing.is_set, "removing")
        assert bridge._pending is not None
        bridge.setModelsDir(str(new.path))
    else:
        bridge.setModelsDir(str(new.path))
        wait_until(lambda: bool(bridge._queued or bridge._pending), "listed")
        call_ends.set()
    removed.set()
    _settle(bridge)

    there = case == "model there"
    rows = cast("list[dict[str, object]]", bridge.property("batchRows"))
    first = "QUEUED" if case == "dropped" else "STOPPED"  # there the card failed first
    assert [row["status"] for row in rows] == [first, "QUEUED", "QUEUED"]
    assert completions.count() == 1
    result = cast("dict[str, object]", completions.at(0)[0])
    assert (result["written"], result["total"]) == (0, 3)
    assert (len(factory.gpu), len(factory.cpu)) == (1, int(there))
    assert all(engine.calls == [] for engine in factory.cpu)
    assert bridge._resume_after_reload is None


@pytest.mark.usefixtures("qapp")
def test_set_models_dir_forgets_the_old_folders_failures(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed load, download and row of the old folder say nothing about the new one.

    Mutation caught: any one of the four kept.
    """
    entries = _three(models_root)
    _ = models_root.write_damaged(entries[_A])
    new = _other(models_root, tmp_path, [entries[_B]])
    factory = GatedFactory()
    factory.failing[_C] = RuntimeError("no")
    bridge = make_bridge(factory)

    def transfer() -> Path:
        kind = "network"
        raise AcquisitionError(kind)

    _on_download(monkeypatch, transfer)
    bridge.beginDownload(_A)
    bridge.selectModel(_C)
    assert bridge.load_error is not None
    assert (bridge._job_failure is not None, bridge.fallback_candidate()) == (True, _B)
    assert _column(bridge, "lastError")[_C]

    bridge.setModelsDir(str(new.path))

    _released(bridge, entries[_A].name)
    assert (_info(bridge)["errorKind"], bridge.fallback_candidate()) == ("", None)
    assert set(_column(bridge, "lastError").values()) == {""}


@pytest.mark.usefixtures("qapp")
def test_set_models_dir_that_cannot_be_saved(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The session uses the new folder all the same, and the failed save is reported."""
    entries = _three(models_root)
    new = _other(models_root, tmp_path, [entries[_A]])
    bridge = make_bridge(GatedFactory())
    posts, flashes = post_spy(bridge, monkeypatch), QSignalSpy(bridge.savedFlash)

    def refuse(*_args: object) -> bool:
        return False

    monkeypatch.setattr(bridge_mod, "save_settings", refuse)

    bridge.setModelsDir(str(new.path))

    assert (posts, flashes.count()) == ([("settings-save-failed", {"field": "models_dir"})], 0)
    assert (bridge.property("modelsDir"), _loaded_path(bridge)) == (
        str(new.path),
        new.file(entries[_A]),
    )


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("fails", [False, True])
def test_set_models_dir_on_a_first_launch(
    models_root: ModelsRoot, tmp_path: Path, *, fails: bool
) -> None:
    """A folder with a model ends the first run, even one that cannot load; an empty one does not.

    Mutation caught: the panel offering a download beside the model found.
    """
    entry = model_entry("test-model")
    models_root.use_catalog(entry)
    empty, full = tmp_path / "empty", ModelsRoot(tmp_path / "full", models_root.monkeypatch)
    empty.mkdir()
    full.path.mkdir()
    _ = full.write_verified(entry)
    factory = FakeFactory()
    factory.error = RuntimeError("no") if fails else None
    bridge = make_bridge(factory)
    shown: list[object] = []

    for folder in (empty, full.path):
        bridge.setModelsDir(str(folder))
        shown.append(cast("dict[str, object]", bridge.property("firstRun"))["visible"])

    assert (shown, factory.builds) == ([True, False], [entry.id])
    assert load_settings().active_model == (None if fails else entry.id)


@pytest.mark.usefixtures("qapp")
def test_write_locations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A download, a Repair, an import and a Verify write to the models folder and app data only.

    Nothing reaches the home folder, a model hub's cache included, and a folder
    left behind is never written again. The three roots are apart here, so each
    is counted alone.
    """
    app, home, models = (tmp_path / name for name in ("app data", "home", "models"))
    for folder in (app, home, models):
        folder.mkdir()
    for name, folder in (
        ("XDG_DATA_HOME", app),
        ("LOCALAPPDATA", app),
        ("HOME", home),
        ("USERPROFILE", home),
    ):
        monkeypatch.setenv(name, str(folder))
    monkeypatch.delenv("HF_HOME", raising=False)
    entries = [model_entry(f"test-model-{seed}", seed=seed) for seed in range(4)]
    fetched, repaired, imported, later = entries
    root = ModelsRoot(models, monkeypatch)
    root.use_catalog(*entries)
    _ = root.write_damaged(repaired)
    _save_folder(models)
    before = {folder: snapshot(folder) for folder in (app, models, home)}
    files = {
        f"{entry.repo_id}/{entry.filename}": model_bytes(seed) for seed, entry in enumerate(entries)
    }

    with FakeHub(files) as hub:
        _use_hub(monkeypatch, hub)
        bridge = make_bridge(FakeFactory())
        bridge.beginDownload(fetched.id)
        bridge.beginDownload(repaired.id)
        bridge.importModelFile(_file_url(_source(tmp_path, model_bytes(2))))
        bridge.verifyModel()
        after = {folder: snapshot(folder) for folder in before}
        changed = {
            folder: len(dict(after[folder].items() ^ files_before.items()))
            for folder, files_before in before.items()
        }
        statuses = _column(bridge, "status")

        new = tmp_path / "new models"
        new.mkdir()
        bridge.setModelsDir(str(new))
        bridge.beginDownload(later.id)

    _LOG.info(
        "changed under app data / models / home: %d/%d/%d",
        changed[app],
        changed[models],
        changed[home],
    )
    assert {statuses[entry.id] for entry in (fetched, repaired, imported)} == {"verified"}
    assert changed[app] > 0
    assert changed[models] > 0
    assert (changed[home], list(home.iterdir())) == (0, [])
    assert (new / later.filename).read_bytes() == model_bytes(3)
    assert snapshot(models) == after[models]
