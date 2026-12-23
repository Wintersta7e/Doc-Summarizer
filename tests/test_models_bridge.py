# SPDX-License-Identifier: MIT
"""The bridge's model list and what it says about the active model."""

from __future__ import annotations

import dataclasses
import logging
import os
import sys
import threading
import typing
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import hardware
from docsummarizer.acquisition import (
    AcquisitionCancelledError,
    AcquisitionError,
    file_status,
    sidecar_path,
)
from docsummarizer.settings import load_settings, save_settings, settings_path
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import _LAST_ERROR_COPY, ConsoleBridge, LoadErrorKind, _list_folder
from tests import render_fakes
from tests.acquisition_fakes import snapshot
from tests.acquisition_support import ModelsRoot, fake_report, make_bridge, model_entry
from tests.models_support import (
    WAIT_S,
    FakeFactory,
    GatedFactory,
    hold_document,
    post_spy,
    seed_models,
    stop_asked,
    wait_until,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from docsummarizer.acquisition import FileStatus
    from docsummarizer.model_manager import ModelConfig, ModelRecord, StructuredSummary
    from docsummarizer.ui.bridge import _Listing

_LOG = logging.getLogger(__name__)
_RAM = 16 * 2**30
_METADATA = ("modelName", "modelSizeGb", "modelQuant", "contextSize")
_ROW_KEYS = {
    "key",
    "name",
    "source",
    "path",
    "link",
    "present",
    "sizeBytes",
    "quant",
    "license",
    "status",
    "active",
    "inUse",
    "recommended",
    "retired",
    "compatible",
    "reason",
    "reasonText",
    "minRamGb",
    "minVramGb",
    "ramTotalGb",
    "vramTotalGb",
    "lastError",
}


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _entry(model_id: str, *, seed: int = 0, retired: bool = False) -> ModelConfig:
    """``model_id``'s catalog entry, its file name ending in a quantization label."""
    entry = model_entry(model_id, seed=seed, retired=retired)
    return dataclasses.replace(entry, name=f"Name {model_id}", filename=f"{model_id}-Q4_K_M.gguf")


def _card() -> hardware.GpuDevice:
    """A discrete card with 8 GiB."""
    return hardware.GpuDevice(
        index=0,
        name="Vulkan0",
        description="Example Graphics 8G",
        kind=hardware.KIND_DISCRETE,
        vram_total=8 * 2**30,
        vram_free=8 * 2**30,
        device_id=None,
    )


def _new_bridge(factory: FakeFactory) -> ConsoleBridge:
    """A synchronous bridge that has not started yet."""
    return ConsoleBridge(
        summarizer_factory=factory,
        synchronous=True,
        hardware_probe=lambda: fake_report(_RAM),
    )


def _metadata(bridge: ConsoleBridge) -> tuple[object, ...]:
    return tuple(cast("object", bridge.property(name)) for name in _METADATA)


def _rows(bridge: ConsoleBridge) -> list[dict[str, object]]:
    """The model list, as a screen reads it."""
    return cast("list[dict[str, object]]", bridge.property("models"))


def _column(bridge: ConsoleBridge, name: str) -> dict[object, object]:
    """One value of every row, by the row's key."""
    return {row["key"]: row[name] for row in _rows(bridge)}


def _info(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("downloadInfo"))


def _save_active(key: str) -> None:
    """Make ``key`` the saved model before the bridge starts."""
    settings = load_settings()
    settings.active_model = key
    assert save_settings(settings, "active_model")


def _on_download(monkeypatch: pytest.MonkeyPatch, step: Callable[[], Path]) -> None:
    """Make every transfer be ``step``: it returns where the bytes are, or raises."""

    def download(*_args: object, **_callbacks: object) -> Path:
        return step()

    monkeypatch.setattr(bridge_mod, "download", download)


def _denied(*_args: object, **_kwargs: object) -> list[ModelRecord]:
    """A listing of a folder that exists but cannot be read."""
    raise PermissionError


class _HeldListings:
    """Listings that read the folder and its statuses at once and are handed over when let go."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Hold every listing from now on."""
        self.threads: list[int] = []
        # One pair per listing, in the order they started: it has read, it may return.
        self.read: list[threading.Event] = [threading.Event(), threading.Event()]
        self.let_go: list[threading.Event] = [threading.Event(), threading.Event()]
        monkeypatch.setattr(bridge_mod, "_list_folder", self._held)

    def _held(self, models_dir: Path) -> _Listing | OSError:
        number = len(self.threads)
        self.threads.append(threading.get_ident())
        listing = _list_folder(models_dir)
        self.read[number].set()
        assert self.let_go[number].wait(WAIT_S)
        return listing

    def refresh(self, bridge: ConsoleBridge, number: int) -> None:
        """Start listing ``number`` and wait until it has read the folder."""
        bridge.refreshModels()
        assert self.read[number].wait(WAIT_S)

    def finish(self, bridge: ConsoleBridge, number: int) -> None:
        """Let listing ``number`` return and the bridge take its result."""
        workers = len(bridge._active_workers)
        self.let_go[number].set()
        wait_until(lambda: len(bridge._active_workers) < workers, f"listing {number} taken")


def _started(factory: FakeFactory) -> ConsoleBridge:
    """An asynchronous bridge once its start-up load has ended."""
    bridge = make_bridge(factory, synchronous=False)
    wait_until(lambda: bool(factory.builds) and not bridge.property("busy"), "loaded")
    return bridge


def _told(bridge: ConsoleBridge) -> list[tuple[object, object]]:
    """The model name and context size at each ``activeModelChanged``, as a screen reads them."""
    seen: list[tuple[object, object]] = []

    def record() -> None:
        name, _, _, n_ctx = _metadata(bridge)
        seen.append((name, n_ctx))

    _ = bridge.activeModelChanged.connect(record)
    return seen


@pytest.mark.usefixtures("qapp")
def test_bridge_model_members() -> None:
    """The model facts can change, and one signal says when; the list has its own.

    Mutation caught: ``constant=True`` on any of the four.
    """
    meta = _new_bridge(FakeFactory()).metaObject()
    names = {
        meta.method(index).methodSignature().toStdString()
        for index in range(meta.methodOffset(), meta.methodCount())
    }
    assert {"activeModelChanged()", "modelsChanged()", "refreshModels()"} <= names
    for name, signal in (("models", b"modelsChanged"), ("modelsDir", b"settingsChanged")):
        assert meta.property(meta.indexOfProperty(name)).notifySignal().name() == signal
    for name in _METADATA:
        member = meta.property(meta.indexOfProperty(name))
        _LOG.info("%s: constant %s", name, member.isConstant())
        assert not member.isConstant(), name
        assert member.notifySignal().name() == b"activeModelChanged", name


@pytest.mark.usefixtures("qapp")
def test_metadata_follows_the_active_model(models_root: ModelsRoot) -> None:
    """Nothing is claimed before the check; then the file found and the window loaded are.

    The window is the built model's own, not the one asked for. Freeing the
    model takes the window back and keeps the name.
    """
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = seed_models(models_root, verified=[entry])
    bridge = _new_bridge(FakeFactory(n_ctx=4096))
    told = _told(bridge)
    rows = QSignalSpy(bridge.modelsChanged)
    assert _metadata(bridge) == ("", 0.0, "", 0)

    bridge.start_up()

    assert _metadata(bridge) == (entry.name, 0.0, "Q4_K_M", 4096)
    assert told == [(entry.name, 0), (entry.name, 4096)]
    assert rows.count() == 1

    bridge.release_model()

    _LOG.info("told %s, rows changed %d", told, rows.count())
    assert told[2:] == [(entry.name, 0)]
    assert rows.count() == 2  # the row says it is no longer in use
    assert [row["inUse"] for row in _rows(bridge)] == [False]


@pytest.mark.usefixtures("qapp")
def test_size_is_the_active_files_in_decimal_gb(models_root: ModelsRoot) -> None:
    """The size shown is the active record's, to one decimal."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = seed_models(models_root, verified=[entry])
    bridge = make_bridge(FakeFactory())
    assert bridge._active is not None

    bridge._active = dataclasses.replace(bridge._active, size_bytes=4_370_000_000)

    assert bridge.property("modelSizeGb") == 4.4


@pytest.mark.usefixtures("qapp")
def test_metadata_clears_when_the_active_file_is_gone(models_root: ModelsRoot) -> None:
    """A check that no longer finds the saved model takes its name off the screens.

    Mutation caught: a check that publishes only through the load it starts.
    """
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    paths = seed_models(models_root, verified=[entry])
    bridge = make_bridge(FakeFactory())
    bridge.release_model()
    paths[entry.id].unlink()
    told = _told(bridge)

    bridge.checkModel()

    assert told == [("", 0)]


@pytest.mark.usefixtures("qapp")
def test_acquired_model_is_named_before_its_load_starts(models_root: ModelsRoot) -> None:
    """A model that arrives while the slot is held is named at once; its window comes later."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    bridge = make_bridge(FakeFactory())
    told = _told(bridge)
    source = models_root.path.parent / "download.gguf"
    _ = seed_models(models_root, verified=[entry])[entry.id].rename(source)
    bridge._claim_slot("summary")

    bridge.importModelFile(str(source))

    assert told == [(entry.name, 0)]
    bridge._release_slot()
    assert told[1:] == [(entry.name, 4096)]


@pytest.mark.usefixtures("qapp")
def test_models_rows(models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every row says what the file is, never more: verified needs a hash, not just a file.

    Mutation caught: ``verified`` for every catalog file present.
    """
    monkeypatch.setattr(bridge_mod, "_chat_format", lambda: render_fakes)
    verified = dataclasses.replace(_entry("test-model-a"), min_ram_gb=14.0)
    absent = dataclasses.replace(_entry("test-model-b", seed=1), min_ram_gb=12.0, min_vram_gb=6.0)
    old = _entry("test-model-old", seed=2, retired=True)
    models_root.use_catalog(verified, absent, old)
    paths = seed_models(
        models_root,
        verified=[verified],
        unchecked=[old],
        local=["notes-model.gguf"],
        refused=["broken.gguf"],
    )
    broken, notes = (
        str((models_root.path / name).absolute()) for name in ("broken.gguf", "notes-model.gguf")
    )

    bridge = make_bridge(FakeFactory(), report=fake_report(_RAM, gpus=(_card(),), lib_set="vulkan"))

    rows = _rows(bridge)
    _LOG.info("rows: %d", len(rows))
    assert [row["key"] for row in rows] == [verified.id, absent.id, old.id, broken, notes]
    for row in rows:
        assert set(row) == _ROW_KEYS
        assert None not in row.values()
        assert isinstance(row["sizeBytes"], float)
        assert (row["lastError"], row["ramTotalGb"], row["vramTotalGb"]) == ("", 16.0, 8.0)
    assert list(_column(bridge, "status").values()) == [
        "verified",
        "missing",
        "unchecked",
        "imported",
        "imported",
    ]
    assert list(_column(bridge, "source").values()) == ["catalog"] * 3 + ["local"] * 2
    assert list(_column(bridge, "present").values()) == [True, False, True, True, True]
    assert list(_column(bridge, "compatible").values()) == [True, False, True, False, True]
    assert [row["key"] for row in rows if row["active"]] == [verified.id]
    assert [row["key"] for row in rows if row["inUse"]] == [verified.id]
    assert [row["key"] for row in rows if row["recommended"]] == [absent.id]
    assert [row["key"] for row in rows if row["retired"]] == [old.id]
    assert [(row["minRamGb"], row["minVramGb"]) for row in rows] == [
        (14.0, -1.0),
        (12.0, 6.0),
        (old.min_ram_gb, -1.0),
        (-1.0, -1.0),
        (-1.0, -1.0),
    ]
    first, refused, local = rows[0], rows[3], rows[4]
    assert (first["name"], first["quant"], first["license"]) == (
        verified.name,
        "Q4_K_M",
        verified.license,
    )
    assert (first["path"], first["sizeBytes"]) == (str(paths[verified.id]), verified.size_bytes)
    assert refused["reason"] == "not_gguf"
    assert "broken.gguf" in cast("str", refused["reasonText"])
    assert (local["reason"], local["reasonText"], local["license"]) == ("", "", "")
    assert bridge.property("modelsDir") == str(models_root.path)


@pytest.mark.usefixtures("qapp")
def test_rows_before_the_machine_is_read(models_root: ModelsRoot) -> None:
    """Without a machine report no memory is claimed and nothing is recommended."""
    models_root.use_catalog(_entry("test-model-a"))
    bridge = _new_bridge(FakeFactory())

    bridge.checkModel()

    [row] = _rows(bridge)
    assert (row["ramTotalGb"], row["vramTotalGb"], row["recommended"]) == (-1.0, -1.0, False)

    bridge.start_up()

    [row] = _rows(bridge)
    assert (row["ramTotalGb"], row["vramTotalGb"], row["recommended"]) == (16.0, -1.0, True)


@pytest.mark.usefixtures("qapp")
def test_an_unreadable_file_is_unchecked(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One file that cannot be read costs its own row the status, not the list its rows."""
    denied, other = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(denied, other)
    _ = seed_models(models_root, verified=[denied, other])
    bridge = make_bridge(FakeFactory())

    def status(models_dir: Path, entry: ModelConfig | None, path: Path) -> FileStatus:
        if path.name == denied.filename:
            raise PermissionError
        return file_status(models_dir, entry, path)

    monkeypatch.setattr(bridge_mod, "file_status", status)

    bridge.refreshModels()

    assert _column(bridge, "status") == {denied.id: "unchecked", other.id: "verified"}


@pytest.mark.usefixtures("qapp")
def test_recommended_follows_the_graphics_mode(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The badge, the first-run card and the download offer name one model, whatever moves it."""
    cpu, gpu = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(cpu, dataclasses.replace(gpu, min_vram_gb=6.0))
    suspended = False

    def guard(_bridge: ConsoleBridge) -> bool:
        return suspended

    monkeypatch.setattr(ConsoleBridge, "_guard_suspended", guard)

    def resume(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(hardware, "resume_gpu", resume)
    bridge = make_bridge(FakeFactory(), report=fake_report(_RAM, gpus=(_card(),), lib_set="vulkan"))

    def picks() -> tuple[object, ...]:
        first_run = cast("dict[str, object]", bridge.property("firstRun"))
        badge = [row["key"] for row in _rows(bridge) if row["recommended"]]
        return (*badge, first_run["recommendedId"], _info(bridge)["modelId"])

    seen = [picks()]
    changed = QSignalSpy(bridge.modelsChanged)
    bridge.setGpuMode("off")
    seen.append(picks())
    suspended = True
    bridge.setGpuMode("auto")
    seen.append(picks())
    suspended = False
    bridge.resumeGpu()
    seen.append(picks())

    _LOG.info("picks %s", seen)
    assert seen == [(gpu.id,) * 3, (cpu.id,) * 3, (cpu.id,) * 3, (gpu.id,) * 3]
    assert changed.count() == 2


@pytest.mark.usefixtures("qapp")
def test_status_follows_the_load_that_hashed_the_file(models_root: ModelsRoot) -> None:
    """A load hashes a file nobody checked; its row says so without another listing."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = seed_models(models_root, unchecked=[entry])
    bridge = _new_bridge(FakeFactory())
    seen: list[object] = []
    _ = bridge.modelsChanged.connect(lambda: seen.extend(_column(bridge, "status").values()))

    bridge.start_up()

    assert seen == ["unchecked", "verified"]


@pytest.mark.usefixtures("qapp")
def test_status_follows_a_discarded_part(models_root: ModelsRoot) -> None:
    """Deleting the resumable part takes ``partial`` off the row."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = models_root.write_partial(entry, 40)
    bridge = make_bridge(FakeFactory())
    before = _column(bridge, "status")

    bridge.discardPartialDownload()

    assert (before, _column(bridge, "status")) == ({entry.id: "partial"}, {entry.id: "missing"})


_JOB_ENDS = {
    "verified": None,
    "download-cancelled": AcquisitionCancelledError(),
    "download-failed": AcquisitionError("network"),
    "import-cancelled": AcquisitionCancelledError(),
    "import-failed": AcquisitionError("source"),
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("end", _JOB_ENDS)
def test_every_job_end_lists_the_folder_again(
    end: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job that ends without a new file still leaves the list true to the folder.

    The words its end put on the screen stay: a listing has nothing to say there.
    """
    active, other = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(active, other)
    path = seed_models(models_root, verified=[active])[active.id]
    factory = FakeFactory()
    bridge = make_bridge(factory)
    error = _JOB_ENDS[end]

    def stopped(*_args: object, **_kwargs: object) -> Path:
        _ = models_root.write_partial(other, 40)
        assert error is not None
        raise error

    monkeypatch.setattr(bridge_mod, "import_file", stopped)
    _on_download(monkeypatch, stopped)

    if end == "verified":
        _ = models_root.write_partial(other, 40)
        bridge.verifyModel()
    elif end.startswith("download"):
        bridge.beginDownload(other.id)
    else:
        bridge.importModelFile(str(path))

    _LOG.info("%s: %s", end, _column(bridge, "status"))
    assert _column(bridge, "status") == {active.id: "verified", other.id: "partial"}
    assert factory.builds == [active.id]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_crashed_job_lists_the_folder_again(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transfer that ends on an unforeseen error says so, and leaves the list true as well."""
    active, other = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(active, other)
    _ = seed_models(models_root, verified=[active])
    bridge = _started(FakeFactory())

    def crash() -> Path:
        _ = models_root.write_partial(other, 40)
        msg = "unforeseen"
        raise RuntimeError(msg)

    _on_download(monkeypatch, crash)

    bridge.beginDownload(other.id)

    wait_until(lambda: _column(bridge, "status")[other.id] == "partial", "listed again")
    issue = cast("dict[str, object]", bridge.property("issue"))
    assert (issue["kind"], issue["detail"]) == ("uncaught", "unforeseen")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_listing_is_off_thread_and_latest_wins(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refresh never blocks the window or takes the slot, and an overtaken one shows nothing.

    Mutation caught: a listing stored whatever was stored since it started.
    """
    monkeypatch.setattr(bridge_mod, "_chat_format", lambda: render_fakes)
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = seed_models(models_root, verified=[entry])
    bridge = _started(FakeFactory())
    busy = QSignalSpy(bridge.busyChanged)
    held = _HeldListings(monkeypatch)

    held.refresh(bridge, 0)
    [added] = seed_models(models_root, local=["added.gguf"])
    held.refresh(bridge, 1)
    held.finish(bridge, 1)
    latest = [row["key"] for row in _rows(bridge)]
    held.finish(bridge, 0)

    assert latest == [entry.id, added]
    assert [row["key"] for row in _rows(bridge)] == latest
    assert threading.get_ident() not in held.threads
    assert busy.count() == 0


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_an_overtaken_listing_leaves_the_active_model_to_the_next(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file back in place before the newer listing read it is never reported gone."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    path = seed_models(models_root, verified=[entry])[entry.id]
    factory = FakeFactory()
    factory.error = RuntimeError("no build")
    bridge = _started(factory)
    told = _told(bridge)
    held = _HeldListings(monkeypatch)

    away = path.rename(path.with_suffix(".away"))
    held.refresh(bridge, 0)
    _ = away.rename(path)
    held.refresh(bridge, 1)
    held.finish(bridge, 0)
    held.finish(bridge, 1)

    assert told == []
    assert _column(bridge, "active") == {entry.id: True}


@pytest.mark.usefixtures("qapp")
def test_refresh_keeps_the_loaded_model_active(models_root: ModelsRoot) -> None:
    """The loaded model is the active one, whatever is saved and even once its file is gone."""
    saved, loaded = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(saved, loaded)
    _save_active(saved.id)
    factory = FakeFactory()
    bridge = make_bridge(factory)
    source = models_root.path.parent / "download.gguf"
    path = seed_models(models_root, verified=[loaded])[loaded.id]
    _ = path.rename(source)
    bridge.importModelFile(str(source))
    assert factory.builds == [loaded.id]
    phases = QSignalSpy(bridge.modelReadyChanged)
    told = _told(bridge)

    bridge.refreshModels()

    assert _column(bridge, "active") == {saved.id: False, loaded.id: True}
    path.unlink()
    bridge.refreshModels()
    assert _column(bridge, "present") == {saved.id: False, loaded.id: False}
    assert _column(bridge, "active") == {saved.id: False, loaded.id: True}
    assert (bridge.property("modelName"), told) == (loaded.name, [])
    assert (phases.count(), factory.builds) == (0, [loaded.id])


@pytest.mark.usefixtures("qapp")
def test_refresh_keeps_a_local_model_whose_row_is_gone(models_root: ModelsRoot) -> None:
    """A local file has no row once it is gone; the model running from it keeps its name."""
    models_root.use_catalog(_entry("test-model-a"))
    [(key, path)] = seed_models(models_root, local=["notes-model.gguf"]).items()
    _save_active(key)
    bridge = make_bridge(FakeFactory())
    before = _metadata(bridge)
    path.unlink()

    bridge.refreshModels()

    assert _column(bridge, "active") == {"test-model-a": False}
    assert (_metadata(bridge), before[0]) == (before, "notes-model")


@pytest.mark.usefixtures("qapp")
def test_refresh_names_the_waiting_model(models_root: ModelsRoot) -> None:
    """A model asked for while the slot is held is the active one at the next listing."""
    first, second = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(first, second)
    _ = seed_models(models_root, verified=[first, second])
    bridge = make_bridge(FakeFactory())
    bridge._claim_slot("summary")
    bridge.request_load(bridge._models.rows[1], "switch")

    bridge.refreshModels()

    assert _column(bridge, "active") == {first.id: False, second.id: True}
    bridge._release_slot()


@pytest.mark.usefixtures("qapp")
def test_refresh_without_a_model_reads_the_saved_one(models_root: ModelsRoot) -> None:
    """With nothing loaded the active model is the saved one's file, and gone when that is."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    path = seed_models(models_root, verified=[entry])[entry.id]
    factory = FakeFactory()
    bridge = make_bridge(factory)
    bridge.release_model()
    issues = QSignalSpy(bridge.issueChanged)

    path.unlink()
    bridge.refreshModels()

    assert (bridge.property("modelName"), _info(bridge)["state"]) == ("", "missing")
    assert bridge._active_missing is not None

    _ = seed_models(models_root, verified=[entry])
    bridge.refreshModels()

    assert bridge.property("modelName") == entry.name
    assert (issues.count(), factory.builds) == (0, [entry.id])


@pytest.mark.usefixtures("qapp")
def test_refresh_during_a_repair_leaves_its_model_alone(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Repair may move its file away for a while; the repaired model still loads after it."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    path = models_root.write_damaged(entry)
    factory = FakeFactory()
    bridge = make_bridge(factory)

    def transfer() -> Path:
        path.unlink()
        bridge.refreshModels()
        assert _column(bridge, "present") == {entry.id: False}
        return models_root.write_verified(entry)

    _on_download(monkeypatch, transfer)

    bridge.beginDownload(entry.id)

    assert (factory.builds, bridge.property("modelName")) == ([entry.id], entry.name)
    assert _column(bridge, "status") == {entry.id: "verified"}


@pytest.mark.usefixtures("qapp")
def test_refresh_of_an_unreadable_folder_changes_nothing(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The last rows stay, and the log says why they are the last."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    _ = seed_models(models_root, verified=[entry])
    bridge = make_bridge(FakeFactory())
    before = (_rows(bridge), _metadata(bridge), _info(bridge))
    monkeypatch.setattr(bridge_mod, "list_models", _denied)

    with caplog.at_level(logging.WARNING, logger="docsummarizer"):
        bridge.refreshModels()

    assert (_rows(bridge), _metadata(bridge), _info(bridge)) == before
    assert "models folder unreadable (PermissionError)" in caplog.text


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_failed_refresh_never_frees_the_slot(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing that breaks during a summary leaves it running, and a waiting load waiting.

    Mutation caught: the listing's failure handled as the running operation's.
    """
    first, second = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(first, second)
    _ = seed_models(models_root, verified=[first, second])
    factory = FakeFactory()
    bridge = _started(factory)
    rows = _rows(bridge)
    waiting = bridge._models.rows[1]
    model = bridge._get_summarizer()
    assert model is not None
    summarize: Callable[..., StructuredSummary] = model.summarize_structured
    started, release = threading.Event(), threading.Event()

    def gated(*args: object, **kwargs: object) -> StructuredSummary:
        started.set()
        assert release.wait(WAIT_S)
        return summarize(*args, **kwargs)

    monkeypatch.setattr(model, "summarize_structured", gated)
    issues = QSignalSpy(bridge.issueChanged)
    hold_document(bridge)
    bridge.summarize()
    assert started.wait(WAIT_S)
    bridge.request_load(waiting, "graphics")

    def broken(*_args: object, **_kwargs: object) -> list[ModelRecord]:
        msg = "broken listing"
        raise RuntimeError(msg)

    monkeypatch.setattr(bridge_mod, "list_models", broken)

    bridge.refreshModels()
    wait_until(lambda: len(bridge._active_workers) == 1, "the listing ended")
    seen = (bridge.property("busy"), bridge.property("summaryState"), list(factory.builds))
    release.set()
    wait_until(lambda: len(factory.builds) == 2 and not bridge.property("busy"), "loaded")

    assert seen == (True, "running", [first.id])
    assert factory.builds == [first.id, second.id]
    assert (issues.count(), bridge.property("summaryState")) == (0, "done")
    assert [row["key"] for row in _rows(bridge)] == [row["key"] for row in rows]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("job", ["download", "repair"])
def test_a_failed_listing_after_a_job_keeps_the_loaded_model(
    job: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The folder stops reading once a job placed its file: the loaded model keeps its name.

    The folder's failure shows until the folder reads again.
    """
    loaded, other = _entry("test-model-a"), _entry("test-model-b", seed=1)
    models_root.use_catalog(loaded, other)
    _ = seed_models(models_root, verified=[loaded])
    if job == "repair":
        _ = models_root.write_damaged(other)
    bridge = make_bridge(FakeFactory())
    before = (_metadata(bridge), _rows(bridge))

    def transfer() -> Path:
        path = models_root.write_verified(other)
        with_error.setattr(bridge_mod, "list_models", _denied)
        return path

    with monkeypatch.context() as with_error:
        _on_download(with_error, transfer)
        bridge.beginDownload(other.id)
        after = (_metadata(bridge), _rows(bridge))
        info = _info(bridge)

    _LOG.info("%s: metadata %s -> %s, map %s", job, before[0], after[0], info)
    assert after == before
    assert (info["state"], info["errorKind"]) == ("failed", "folder")
    assert bridge.property("modelState") == "ready"

    bridge.refreshModels()

    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == ("verified", "")
    assert _column(bridge, "status") == {loaded.id: "verified", other.id: "verified"}


@pytest.mark.usefixtures("qapp")
def test_a_job_that_lists_again_clears_the_folders_failure(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that arrives once the folder reads again is ready, not ready and failed."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    with monkeypatch.context() as with_error:
        with_error.setattr(bridge_mod, "list_models", _denied)
        bridge = make_bridge(FakeFactory())
    assert _info(bridge)["errorKind"] == "folder"
    _on_download(monkeypatch, lambda: models_root.write_verified(entry))

    bridge.beginDownload(entry.id)

    assert bridge.property("modelState") == "ready"
    assert (_info(bridge)["state"], _info(bridge)["errorKind"]) == ("verified", "")


_KEYS = ("test-model-a", "test-model-b", "test-model-c")
_A, _B, _C = _KEYS


def _three(models_root: ModelsRoot, *, unchecked: str = "") -> dict[str, ModelConfig]:
    """Three catalog models in the folder, the first one saved as the one to start with."""
    entries = {key: _entry(key, seed=seed) for seed, key in enumerate(_KEYS)}
    models_root.use_catalog(*entries.values())
    _ = seed_models(
        models_root,
        verified=[entry for key, entry in entries.items() if key != unchecked],
        unchecked=[entry for key, entry in entries.items() if key == unchecked],
    )
    _save_active(_A)
    return entries


def _hold_summary(bridge: ConsoleBridge, factory: GatedFactory) -> threading.Event:
    """Start a summary on the loaded model; it runs until the event returned is set."""
    model = factory.models[-1]
    model.let_go.clear()
    hold_document(bridge)
    bridge.summarize()
    assert model.started.wait(WAIT_S)
    return model.let_go


def _settle(bridge: ConsoleBridge) -> None:
    """Wait until nothing runs; a load that waited holds the slot at once, so it counts."""
    wait_until(lambda: not (bridge.property("busy") or bridge._active_workers), "settled")


def _state(bridge: ConsoleBridge) -> tuple[object, object]:
    """The name on show and the model state."""
    return bridge.property("modelName"), bridge.property("modelState")


def _switch_issue(
    entries: dict[str, ModelConfig], failed: str, kept: str, kind: LoadErrorKind = "load-failed"
) -> tuple[str, dict[str, object]]:
    """The report a switch that fell back makes."""
    names = {"failed": entries[failed].name, "kept": entries[kept].name}
    return "model-switch-failed", {**names, "key": failed, "kind": kind}


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("synchronous", [True, False])
def test_select_model_switch_and_rollback(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, synchronous: bool
) -> None:
    """A model that cannot load gives way to the last one; its row says why, and may be retried.

    Mutation caught: no request for the old model; the choice saved before it
    loaded; ``lastError`` cleared by any model that loads, the old one included;
    the failure's status written over the old model's ``Ready``.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    factory.failing[_B] = MemoryError("no room")
    bridge = make_bridge(factory, synchronous=synchronous)
    wait_until(lambda: _state(bridge)[1] == "ready", "loaded")
    _settle(bridge)
    posts, saved = post_spy(bridge, monkeypatch), settings_path().read_bytes()

    bridge.selectModel(_B)
    _settle(bridge)

    _LOG.info("%s posts %s", factory.log, posts)
    assert factory.builds == [_A, _B, _A]
    assert _state(bridge) == (entries[_A].name, "ready")
    assert _info(bridge)["modelId"] == _A
    assert settings_path().read_bytes() == saved
    assert posts == [_switch_issue(entries, _B, _A, "out-of-memory")]
    assert _column(bridge, "lastError") == {_A: "", _B: _LAST_ERROR_COPY["out-of-memory"], _C: ""}

    factory.failing.clear()
    signals = [QSignalSpy(bridge.activeModelChanged), QSignalSpy(bridge.modelsChanged)]
    bridge.selectModel(_B)
    _settle(bridge)

    assert factory.builds == [_A, _B, _A, _B]
    assert _state(bridge) == (entries[_B].name, "ready")
    assert all(spy.count() for spy in signals)
    assert (load_settings().active_model, len(posts)) == (_B, 1)
    assert "lastError" not in settings_path().read_text(encoding="utf-8")
    assert _column(bridge, "lastError") == dict.fromkeys(_KEYS, "")
    assert _column(bridge, "active") == {_A: False, _B: True, _C: False}
    assert factory.peak == 1


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_select_model_stops_a_running_summary(models_root: ModelsRoot) -> None:
    """The summary is told to stop; the new model is built once it returned, and summarizes."""
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    let_go = _hold_summary(bridge, factory)

    bridge.selectModel(_B)
    held = list(factory.builds)
    let_go.set()
    _settle(bridge)

    assert held == [_A]
    assert factory.log == [
        f"build {_A}",
        f"stopped {_A}",
        f"close {_A}",
        f"build {_B}",
        f"done {_B}",
    ]
    assert (factory.peak, factory.models[0].closed_in_call) == (1, False)
    assert load_settings().active_model == _B


@pytest.mark.usefixtures("qapp")
def test_a_failed_fallback_is_the_last_try(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither model loads: both rows and one problem say so, and nothing is built a fourth time."""
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    posts, saved = post_spy(bridge, monkeypatch), settings_path().read_bytes()
    factory.failing = {_A: MemoryError(), _B: RuntimeError("secret detail")}

    bridge.selectModel(_B)

    assert factory.builds == [_A, _B, _A]
    assert bridge.property("modelState") == "failed"
    assert _column(bridge, "lastError") == {
        _A: _LAST_ERROR_COPY["out-of-memory"],
        _B: _LAST_ERROR_COPY["load-failed"],
        _C: "",
    }
    assert [kind for kind, _ in posts] == ["model-out-of-memory"]
    assert settings_path().read_bytes() == saved


@pytest.mark.usefixtures("qapp")
def test_select_ignores_what_it_cannot_or_need_not_load(models_root: ModelsRoot) -> None:
    """The loaded model, an absent one, a refused file and an unknown key build nothing."""
    loaded, absent = _entry(_A), _entry(_B, seed=1)
    models_root.use_catalog(loaded, absent)
    paths = seed_models(models_root, verified=[loaded], refused=["broken.gguf"])
    factory = GatedFactory()
    bridge = make_bridge(factory)
    phases = QSignalSpy(bridge.modelReadyChanged)

    for key in (*paths, absent.id, "no-such-model"):
        bridge.selectModel(key)

    assert len(paths) == 2
    assert (factory.builds, phases.count()) == ([_A], 0)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("fails", [False, True])
def test_select_with_nothing_loaded(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, fails: bool
) -> None:
    """The active model loads when it is not loaded yet; when it cannot, no other one is tried.

    Mutation caught: the key compared with the active model, not the loaded one.
    """
    entry, other = _entry(_A), _entry(_B, seed=1)
    models_root.use_catalog(entry, other)
    _save_active(_A)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    posts, saved = post_spy(bridge, monkeypatch), settings_path().read_bytes()
    _ = seed_models(models_root, verified=[entry, other])
    bridge.refreshModels()
    assert (_column(bridge, "active"), factory.builds) == ({_A: True, _B: False}, [])
    if fails:
        factory.failing[_A] = RuntimeError("no")

    bridge.selectModel(_A)

    assert factory.builds == [_A]
    assert bridge.property("modelState") == ("failed" if fails else "ready")
    assert [kind for kind, _ in posts] == (["model-load-failed"] if fails else [])
    assert settings_path().read_bytes() == saved


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize(
    ("failing", "builds", "kept"),
    [
        ([_C], [_A, _B, _C, _B], _B),
        ([_B], [_A, _B, _C], None),
        ([_B, _C], [_A, _B, _C, _A], _A),
    ],
)
def test_select_during_another_models_build(
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    failing: list[str],
    builds: list[str],
    kept: str | None,
) -> None:
    """The newest choice wins, and falls back to the last model that did load.

    Mutation caught: the fallback read from the loaded model alone, which is
    none during a build; a fallback that replaces the newer choice, or that
    tries the model that has just failed.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    factory.failing = {key: RuntimeError("no") for key in failing}
    factory.gates[_B] = threading.Event()
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)

    bridge.selectModel(_B)
    wait_until(lambda: factory.builds == [_A, _B], "building")
    bridge.selectModel(_C)
    factory.gates[_B].set()
    _settle(bridge)

    in_place = kept or _C
    assert factory.builds == builds
    assert _state(bridge) == (entries[in_place].name, "ready")
    assert posts == ([] if kept is None else [_switch_issue(entries, _C, kept)])
    assert {key for key, text in _column(bridge, "lastError").items() if text} == set(failing)
    assert (load_settings().active_model, factory.peak) == (in_place, 1)


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_selecting_the_loaded_model_takes_back_a_waiting_switch(models_root: ModelsRoot) -> None:
    """A second thought before the slot frees: nothing is built and the name comes back."""
    entries = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    let_go = _hold_summary(bridge, factory)
    bridge.selectModel(_B)
    bridge.refreshModels()
    wait_until(lambda: _metadata(bridge)[0] == entries[_B].name, "the waiting one named")

    bridge.selectModel(_A)
    let_go.set()
    _settle(bridge)

    assert factory.builds == [_A]
    assert (bridge.property("modelName"), bridge.property("modelState")) == (
        entries[_A].name,
        "ready",
    )
    assert load_settings().active_model == _A


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_selecting_the_building_model_takes_back_a_waiting_switch(models_root: ModelsRoot) -> None:
    """B, then C, then B again while B builds: C is never built."""
    _ = _three(models_root)
    factory = GatedFactory()
    factory.gates[_B] = threading.Event()
    bridge = _started(factory)
    bridge.selectModel(_B)
    bridge.selectModel(_C)
    bridge.selectModel(_B)
    factory.gates[_B].set()
    _settle(bridge)

    assert factory.builds == [_A, _B]
    assert load_settings().active_model == _B


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("fails", [False, True])
def test_a_graphics_change_keeps_a_waiting_switch_a_switch(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, fails: bool
) -> None:
    """The waiting model still becomes the saved one, or still falls back.

    Mutation caught: the graphics reload replacing the waiting request bare.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    if fails:
        factory.failing[_B] = RuntimeError("no")
    bridge = _started(factory)
    posts = post_spy(bridge, monkeypatch)
    let_go = _hold_summary(bridge, factory)

    bridge.selectModel(_B)
    bridge.setGpuMode("off")
    let_go.set()
    _settle(bridge)

    assert factory.builds == ([_A, _B, _A] if fails else [_A, _B])
    assert posts == ([_switch_issue(entries, _B, _A)] if fails else [])
    assert load_settings().active_model == (_A if fails else _B)


@pytest.mark.usefixtures("qapp")
def test_the_strip_names_the_model_being_hashed(models_root: ModelsRoot) -> None:
    """A file nobody checked is hashed before its first load, under its own name."""
    entries = _three(models_root, unchecked=_B)
    bridge = make_bridge(GatedFactory())
    hashing: list[tuple[object, object]] = []

    def record() -> None:
        info = _info(bridge)
        if info["state"] == "verifying":
            hashing.append((info["modelId"], info["name"]))

    _ = bridge.downloadChanged.connect(record)

    bridge.selectModel(_B)

    assert set(hashing) == {(_B, entries[_B].name)}
    assert (_info(bridge)["modelId"], _info(bridge)["state"]) == (_B, "verified")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_switch_leaves_a_running_downloads_strip_alone(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The gate hashes the chosen file while another model downloads: the strip is the job's."""
    entries = _three(models_root, unchecked=_B)
    (models_root.path / entries[_C].filename).unlink()
    factory = GatedFactory()
    bridge = _started(factory)
    arrive = threading.Event()

    def transfer() -> Path:
        assert arrive.wait(WAIT_S)
        return models_root.write_verified(entries[_C])

    _on_download(monkeypatch, transfer)
    bridge.beginDownload(_C)
    seen: list[tuple[object, object]] = []

    def record() -> None:
        info = _info(bridge)
        seen.append((info["modelId"], info["state"]))

    _ = bridge.downloadChanged.connect(record)

    bridge.selectModel(_B)
    wait_until(lambda: factory.builds == [_A, _B] and not bridge.property("busy"), "switched")
    during = list(seen)
    arrive.set()
    wait_until(lambda: _column(bridge, "status")[_C] == "verified", "downloaded")
    _settle(bridge)

    assert set(during) <= {(_C, "downloading")}
    assert factory.builds == [_A, _B]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_status_read_before_the_hash_never_outlives_it(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing that read ``unchecked`` lands after the gate verified the file.

    Mutation caught: the fresh status written into rows the listing replaces.
    """
    _ = _three(models_root, unchecked=_B)
    factory = GatedFactory()
    bridge = _started(factory)
    held = _HeldListings(monkeypatch)
    held.let_go[1].set()
    held.refresh(bridge, 0)
    bridge.selectModel(_B)
    wait_until(lambda: factory.builds == [_A, _B] and not bridge.property("busy"), "switched")

    held.let_go[0].set()
    _settle(bridge)

    assert _column(bridge, "status")[_B] == "verified"


def _warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every warning the bridge logs from now on."""
    lines: list[str] = []
    monkeypatch.setattr(bridge_mod, "log_warning", lines.append)
    return lines


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_remove_model_waits_for_the_summary(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The summary runs to its end; then the file, its record and its row's error go, once.

    Mutation caught: the summary stopped for it; a second click that deletes
    again and reports a file that is gone; every row's error cleared.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    factory.failing = {_B: RuntimeError("no"), _C: RuntimeError("no")}
    bridge = _started(factory)
    for key in (_B, _C):
        bridge.selectModel(key)
        _settle(bridge)
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)
    let_go = _hold_summary(bridge, factory)

    bridge.removeModel(_B)
    bridge.removeModel(_B)
    during, stopping = snapshot(models_root.path), stop_asked(bridge)
    let_go.set()
    _settle(bridge)

    path = models_root.file(entries[_B])
    gone = {path.name, sidecar_path(path).name}
    left = {name: data for name, data in before.items() if name not in gone}
    _LOG.info("untouched: %d", len(left))
    assert (during, stopping) == (before, False)
    assert gone <= set(before)
    assert left
    assert snapshot(models_root.path) == left
    assert (factory.log[-1], posts) == (f"done {_A}", [])
    assert _column(bridge, "present") == {_A: True, _B: False, _C: True}
    assert _column(bridge, "lastError") == {_A: "", _B: "", _C: _LAST_ERROR_COPY["load-failed"]}


@pytest.mark.usefixtures("qapp")
def test_remove_model_deletes_a_local_or_refused_file(models_root: ModelsRoot) -> None:
    """A file that can never load can still go; what is no model file stays."""
    entry = _entry(_A)
    models_root.use_catalog(entry)
    paths = seed_models(
        models_root, verified=[entry], local=["notes-model.gguf"], refused=["broken.gguf"]
    )
    _ = (models_root.path / "readme.txt").write_text("mine", encoding="utf-8")
    bridge = make_bridge(GatedFactory())
    left = snapshot(models_root.path)

    for key, path in paths.items():
        if key != _A:
            del left[path.name]
            bridge.removeModel(key)

    assert "readme.txt" in left
    assert snapshot(models_root.path) == left
    assert set(_column(bridge, "key")) == {_A}


@pytest.mark.usefixtures("qapp")
def test_remove_model_ignores_what_has_no_file(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent model, an unknown key and a file already deleted by hand report nothing."""
    entries = _three(models_root)
    models_root.file(entries[_B]).unlink()
    bridge = make_bridge(GatedFactory())
    models_root.file(entries[_C]).unlink()
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)

    for key in (_B, _C, "no-such-model"):
        bridge.removeModel(key)

    assert (posts, snapshot(models_root.path)) == ([], before)


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("use", ["loaded", "active", "same file", "building", "waiting", "job"])
def test_remove_model_refuses_one_in_use(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, use: str
) -> None:
    """The model in use keeps its file, nothing is stopped or unloaded, and the refusal is told.

    Mutation caught: any one of the uses left out; a link to the loaded file
    judged by its own path.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    if use == "active":
        factory.failing[_A] = RuntimeError("no")
    if use == "job":
        _ = models_root.write_damaged(entries[_B])
    bridge = _started(factory)
    release = threading.Event()
    key = _A if use in {"loaded", "active"} else _B
    if use == "same file":  # the loaded file reached by another path, as a link's row is
        assert bridge._loaded is not None
        path = models_root.path / ".." / models_root.path.name / entries[_B].filename
        request = bridge._loaded.request
        record = dataclasses.replace(request.record, path=path)
        request = dataclasses.replace(request, record=record)
        bridge._loaded = dataclasses.replace(bridge._loaded, request=request)
    elif use == "building":
        factory.gates[_B] = release
        bridge.selectModel(_B)
        wait_until(lambda: factory.builds == [_A, _B], "building")
    elif use == "waiting":
        release = _hold_summary(bridge, factory)
        bridge.selectModel(_B)
    elif use == "job":

        def transfer() -> Path:
            assert release.wait(WAIT_S)
            raise AcquisitionCancelledError

        _on_download(monkeypatch, transfer)
        bridge.beginDownload(_B)
        wait_until(lambda: not bridge.property("busy"), "repairing")
    posts, lines = post_spy(bridge, monkeypatch), _warnings(monkeypatch)
    before, log = snapshot(models_root.path), list(factory.log)

    bridge.removeModel(key)
    refused = (list(lines), bridge._queued, list(factory.log))
    release.set()
    wait_until(lambda: bridge._acq is None, "the job ended")
    _settle(bridge)

    assert refused == ([f"Remove ignored, no model file or one in use: {key}"], [], log)
    told = {"file": entries[key].filename, "reason": "in-use"}
    assert posts == [("model-remove-failed", told)]
    assert snapshot(models_root.path) == before


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("use", ["loaded", "building"])
def test_a_second_name_of_the_file_in_use_is_in_use(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, use: str
) -> None:
    """A row whose name differs but whose file is the model's in use is refused like its own row.

    Mutation caught: the files compared by their paths' text, in Remove or in the
    load entry point, which then moves or deletes a file under a model.
    """
    entries = _three(models_root)
    key = _A if use == "loaded" else _B
    twin = models_root.path / "notes-model.gguf"
    twin.hardlink_to(models_root.file(entries[key]))
    factory = GatedFactory()
    bridge = _started(factory)
    release = threading.Event()
    if use == "building":
        factory.gates[_B] = release
        bridge.selectModel(_B)
        wait_until(lambda: factory.builds == [_A, _B], "building")
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)

    bridge.removeModel(str(twin))
    known = (
        bridge._is_loaded(twin)
        if use == "loaded"
        else not bridge.run_model_file_op(twin, lambda: None)
    )
    release.set()
    _settle(bridge)

    assert str(twin) in _column(bridge, "key")
    assert posts == [("model-remove-failed", {"file": twin.name, "reason": "in-use"})]
    assert known
    assert snapshot(models_root.path) == before


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_remove_model_gives_way_to_a_later_choice(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model picked while its removal waits for the summary keeps its file and loads."""
    _ = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)
    let_go = _hold_summary(bridge, factory)

    bridge.removeModel(_B)
    bridge.selectModel(_B)
    let_go.set()
    _settle(bridge)

    assert (factory.builds, posts) == ([_A, _B], [])
    assert snapshot(models_root.path) == before


@pytest.mark.usefixtures("qapp", "roomy_pool")
@pytest.mark.parametrize("file_goes", [False, True])
def test_remove_model_reports_a_failed_delete(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, file_goes: bool
) -> None:
    """The failure is told once, by file name and error class; the row says what is left.

    Mutation caught: the error taken for the summary's, whose issue
    shows the whole path; the row's last error dropped while the file stays.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    factory.failing[_B] = RuntimeError("no")
    bridge = _started(factory)
    bridge.selectModel(_B)
    _settle(bridge)

    def remove(record: ModelRecord, *, sidecar: Path | None) -> None:
        assert sidecar is not None
        if file_goes:
            record.path.unlink()
        raise PermissionError(str(record.path))

    monkeypatch.setattr(bridge_mod, "remove_model", remove)
    posts, rows, state = post_spy(bridge, monkeypatch), _rows(bridge), _state(bridge)

    bridge.removeModel(_B)
    _settle(bridge)

    name = entries[_B].filename
    assert posts == [("model-remove-failed", {"file": name, "error": "PermissionError"})]
    assert (bridge.property("summaryState"), _state(bridge)) == ("idle", state)
    assert (_rows(bridge) == rows) is not file_goes
    assert _column(bridge, "present")[_B] is not file_goes
    assert _column(bridge, "lastError")[_B] == (
        "" if file_goes else _LAST_ERROR_COPY["load-failed"]
    )


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions; root deletes anything"
)
@pytest.mark.usefixtures("qapp")
def test_remove_model_in_a_read_only_folder(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The system's own refusal is reported the same way, and both files stay."""
    entries = _three(models_root)
    bridge = make_bridge(GatedFactory())
    posts, before = post_spy(bridge, monkeypatch), snapshot(models_root.path)
    models_root.path.chmod(0o500)
    try:
        bridge.removeModel(_B)
    finally:
        models_root.path.chmod(0o700)

    name = entries[_B].filename
    assert posts == [("model-remove-failed", {"file": name, "error": "PermissionError"})]
    assert snapshot(models_root.path) == before


@pytest.mark.skipif(sys.platform == "win32", reason="making a link needs a privilege there")
@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("loaded", [False, True])
def test_remove_model_deletes_only_the_link(
    models_root: ModelsRoot, tmp_path: Path, *, loaded: bool
) -> None:
    """A linked file loses its link, never its target; a link to the loaded file stays."""
    entries = _three(models_root)
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    outside = folder / "target.gguf"
    _ = outside.write_bytes(models_root.file(entries[_B]).read_bytes())
    link = models_root.path / "linked.gguf"
    link.symlink_to(models_root.file(entries[_A]) if loaded else outside)
    factory = GatedFactory()
    bridge = make_bridge(factory)
    kept = snapshot(folder)

    bridge.removeModel(str(link))

    assert (link.is_symlink(), snapshot(folder)) == (loaded, kept)
    assert factory.log == [f"build {_A}"]


@pytest.mark.usefixtures("qapp")
def test_remove_model_refused_at_the_entry_point(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The load entry point has the last word: nothing runs or lists, and the refusal is told.

    Mutation caught: the refusal ignored.
    """
    entry = _entry(_A)
    models_root.use_catalog(entry)
    paths = seed_models(models_root, verified=[entry], refused=["broken.gguf"])
    bridge = make_bridge(GatedFactory())

    def refuse(_path: Path, _op: Callable[[], object], **_callbacks: object) -> bool:
        return False

    monkeypatch.setattr(bridge, "run_model_file_op", refuse)
    posts, lines = post_spy(bridge, monkeypatch), _warnings(monkeypatch)
    before, listings = snapshot(models_root.path), bridge._models.started

    bridge.removeModel(next(key for key in paths if key != _A))

    assert lines == ["Remove refused, the model file is about to load: broken.gguf"]
    told = {"file": "broken.gguf", "reason": "in-use"}
    assert posts == [("model-remove-failed", told)]
    assert (snapshot(models_root.path), bridge._models.started) == (before, listings)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("end", ["repair-cancelled", "repair-failed", "import-failed"])
def test_another_models_job_leaves_the_card_to_the_active_model(
    end: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While a job runs the map is its model's; ended, the active one's, and the row tells.

    Mutation caught: a map left at the job's model, whose damage then reads as
    the active model's; a failure that shows nowhere once its notice is gone.
    """
    entries = _three(models_root)
    path = models_root.write_damaged(entries[_B], smaller=False)
    bridge = make_bridge(GatedFactory())
    before, during = _info(bridge), list[tuple[object, object, object]]()

    def stopped(*_args: object, **_kwargs: object) -> Path:
        info = _info(bridge)
        during.append((info["modelId"], info["name"], info["state"]))
        raise AcquisitionCancelledError if end == "repair-cancelled" else AcquisitionError("source")

    monkeypatch.setattr(bridge_mod, "import_file", stopped)
    _on_download(monkeypatch, stopped)
    if end == "import-failed":
        bridge.importModelFile(str(path))
    else:
        bridge.beginDownload(_B)
    after, errors = _info(bridge), _column(bridge, "lastError")
    bridge.removeModel(_C)

    words = bridge_mod._error_text("source") if end == "repair-failed" else ""
    assert (before["modelId"], before["state"]) == (_A, "verified")
    if end == "import-failed":
        assert during == [(path.name, path.name, "importing")]
    else:
        assert during == [(_B, entries[_B].name, "downloading")]
    # Free space is the disk's own, which other programs move.
    assert {**after, "diskFree": 0.0} == {**before, "diskFree": 0.0}
    assert errors == {_A: "", _B: words, _C: ""}
    assert (_info(bridge)["modelId"], _state(bridge)) == (_A, (entries[_A].name, "ready"))
    assert _column(bridge, "lastError") == {_A: "", _B: words, _C: ""}


@pytest.mark.usefixtures("qapp")
def test_the_card_is_the_active_models_before_the_folder_is_listed(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another model's finished download no longer reads as running while the folder is read."""
    entries = _three(models_root)
    models_root.file(entries[_B]).unlink()
    bridge = make_bridge(GatedFactory())
    shown: list[tuple[object, object]] = []

    def listing(models_dir: Path) -> _Listing | OSError:
        shown.append((_info(bridge)["modelId"], _info(bridge)["state"]))
        return _list_folder(models_dir)

    _on_download(monkeypatch, lambda: models_root.write_verified(entries[_B]))
    monkeypatch.setattr(bridge_mod, "_list_folder", listing)

    bridge.beginDownload(_B)

    assert shown == [(_A, "verified")]
    assert _column(bridge, "status")[_B] == "verified"


@pytest.mark.usefixtures("qapp")
def test_the_part_on_show_is_the_one_deleted(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no model at all the strip keeps the stopped download, and its button deletes that part.

    Mutation caught: a button that looks for the recommended model's part instead.
    """
    first, other = _entry(_A), _entry(_B, seed=1)
    models_root.use_catalog(first, other)
    bridge = make_bridge(GatedFactory())

    def stopped() -> Path:
        _ = models_root.write_partial(other, 40)
        raise AcquisitionCancelledError

    _on_download(monkeypatch, stopped)
    bridge.beginDownload(_B)
    shown = _info(bridge)

    bridge.discardPartialDownload()

    assert (shown["modelId"], shown["state"]) == (_B, "partial")
    assert (_info(bridge)["modelId"], _info(bridge)["state"]) == (_B, "missing")
    assert _column(bridge, "status") == {_A: "missing", _B: "missing"}


@pytest.mark.usefixtures("qapp")
def test_a_failed_repair_of_the_loaded_model_can_be_repeated(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The card goes on saying that the file is damaged, which is what offers Repair.

    Mutation caught: ``failed``, for which the card has no button.
    """
    entries = _three(models_root)
    bridge = make_bridge(GatedFactory())
    _ = models_root.write_damaged(entries[_A], smaller=False)
    bridge.verifyModel()

    def refused() -> Path:
        reason = "source"
        raise AcquisitionError(reason)

    _on_download(monkeypatch, refused)

    bridge.beginDownload(_A)

    info = _info(bridge)
    assert (info["modelId"], info["state"], info["errorKind"]) == (_A, "damaged", "source")
    assert _column(bridge, "lastError")[_A] == bridge_mod._error_text("source")
    assert _state(bridge)[1] == "ready"


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("saved", ["missing", "damaged"])
@pytest.mark.parametrize("loads", [True, False])
def test_the_model_the_user_got_is_the_one_to_start_with(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, saved: str, *, loads: bool
) -> None:
    """A downloaded model that loads takes the place of a saved one that is of no use.

    Mutation caught: a session that works, then a start that asks for the lost
    model again; a model saved though it does not load.
    """
    entries = _three(models_root)
    models_root.file(entries[_B]).unlink()
    if saved == "missing":
        models_root.file(entries[_A]).unlink()
    else:
        _ = models_root.write_damaged(entries[_A], smaller=False)
    factory = FakeFactory()
    factory.error = None if loads else RuntimeError("no")
    bridge = make_bridge(factory)
    _on_download(monkeypatch, lambda: models_root.write_verified(entries[_B]))

    bridge.beginDownload(_B)

    assert factory.builds == [_B]
    assert load_settings().active_model == (_B if loads else _A)
    if loads:
        assert _state(make_bridge(FakeFactory())) == (entries[_B].name, "ready")


@pytest.mark.usefixtures("qapp")
def test_a_file_put_there_by_hand_is_checked_and_loaded_by_download(
    models_root: ModelsRoot,
) -> None:
    """The button still offers a download when the file has come by itself: the click loads it.

    Mutation caught: a click that only the log hears of.
    """
    entries = _three(models_root, unchecked=_A)
    path = models_root.file(entries[_A])
    data = path.read_bytes()
    path.unlink()
    factory = FakeFactory()
    bridge = make_bridge(factory)
    assert (_info(bridge)["state"], factory.builds) == ("missing", [])
    _ = path.write_bytes(data)

    bridge.beginDownload(_A)

    assert factory.builds == [_A]
    assert (_info(bridge)["state"], _state(bridge)) == ("verified", (entries[_A].name, "ready"))


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("click", ["beginDownload", "verifyModel"])
@pytest.mark.parametrize("checked", [False, True])
def test_a_file_found_by_a_refresh_says_that_nothing_loads_it(
    models_root: ModelsRoot, click: str, *, checked: bool
) -> None:
    """Listing the folder loads nothing, so the model must not read as on its way.

    Mutation caught: ``verifying`` or ``verified`` with nothing running, which
    reads as a load that never ends and locks the folder.
    """
    entries = _three(models_root, unchecked="" if checked else _A)
    path = models_root.file(entries[_A])
    aside = path.rename(path.with_suffix(".aside"))
    factory = FakeFactory()
    bridge = make_bridge(factory)
    _ = aside.rename(path)

    bridge.refreshModels()
    info, state, builds = _info(bridge), _state(bridge), list(factory.builds)
    if click == "beginDownload":
        bridge.beginDownload(_A)
    else:
        bridge.verifyModel()

    words = "This model file has not been loaded yet." if checked else "not been checked yet"
    assert (info["state"], info["errorKind"], info["allowed"]) == ("failed", "source", True)
    assert words in str(info["error"])
    assert (state, builds) == ((entries[_A].name, "missing"), [])
    assert (_info(bridge)["state"], _info(bridge)["error"]) == ("verified", "")
    assert (_state(bridge)[1], factory.builds) == ("ready", [_A])


def _no_connection() -> Path:
    reason = "tls"
    raise AcquisitionError(reason)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("way", ["retry", "refresh", "select", "check"])
@pytest.mark.parametrize("checked", [False, True])
def test_a_failed_download_is_over_once_its_model_loads(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, way: str, *, checked: bool
) -> None:
    """The file came another way: the card, the row and the notice all stop asking for it.

    Mutation caught: a model that works, under the red words of the download it did not need.
    """
    entries = _three(models_root, unchecked="" if checked else _A)
    path = models_root.file(entries[_A])
    aside = path.rename(path.with_suffix(".aside"))
    factory = FakeFactory()
    bridge = make_bridge(factory)
    _on_download(monkeypatch, _no_connection)
    bridge.beginDownload(_A)
    failed = _info(bridge)["errorKind"], bool(_column(bridge, "lastError")[_A])
    _ = aside.rename(path)

    if way in {"refresh", "select"}:
        bridge.refreshModels()
    if way == "select":
        bridge.selectModel(_A)
    elif way == "check":
        bridge.checkModel()
    else:
        bridge.beginDownload(_A)

    info = _info(bridge)
    assert failed == ("tls", True)
    assert (factory.builds, _state(bridge)[1]) == ([_A], "ready")
    assert (info["modelId"], info["state"], info["error"]) == (_A, "verified", "")
    assert _column(bridge, "lastError")[_A] == ""
    assert _told(bridge) == []


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("in_use", [False, True])
def test_a_failed_download_is_over_once_its_file_is_good(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, *, in_use: bool
) -> None:
    """A look at the folder finds the file: nothing on the screens says it did not come.

    Mutation caught: the notice gone, the row still red; a card left at the old
    words, or at another model than the one that is missing.
    """
    entries = _three(models_root)
    path = models_root.file(entries[_B])
    aside = path.rename(path.with_suffix(".aside"))
    if not in_use:
        models_root.file(entries[_A]).unlink()
    bridge = make_bridge(FakeFactory())
    _on_download(monkeypatch, _no_connection)
    bridge.beginDownload(_B)
    bridge.refreshModels()
    kept = bool(_column(bridge, "lastError")[_B])
    _ = aside.rename(path)

    bridge.refreshModels()

    info = _info(bridge)
    assert kept
    assert _column(bridge, "lastError")[_B] == ""
    assert (info["modelId"], info["error"]) == (_A, "")
    assert info["state"] == ("verified" if in_use else "missing")
    assert "download-failed" not in [kind for kind, _ in _told(bridge)]


@pytest.mark.usefixtures("qapp")
def test_a_check_that_could_not_finish_outlives_the_listing_after_it(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record of an earlier check is no answer to the one the user just asked for.

    Mutation caught: the failed check forgotten, since the file's old status is good.
    """
    _ = _three(models_root)
    bridge = make_bridge(FakeFactory())

    def held(*_args: object, **_kwargs: object) -> str:
        raise PermissionError

    monkeypatch.setattr(bridge_mod, "verify", held)
    bridge.verifyModel()
    bridge.refreshModels()

    info = _info(bridge)
    assert _column(bridge, "status")[_A] == "verified"
    assert (info["state"], info["errorKind"]) == ("failed", "source")
    assert _column(bridge, "lastError")[_A] == info["error"]


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("key", [_A, _B])
def test_a_refused_import_is_not_the_fault_of_the_model_that_loads(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, key: str
) -> None:
    """The card spoke of the chosen file while no model was in use; now it is the model's own.

    Mutation caught: the model at work shown as failed, for a file it never met.
    """
    _ = _three(models_root)
    factory = FakeFactory()
    factory.error = MemoryError()
    bridge = make_bridge(factory)

    def refused(*_args: object, **_kwargs: object) -> tuple[Path, ModelConfig | None]:
        reason = "source"
        raise AcquisitionError(reason)

    monkeypatch.setattr(bridge_mod, "import_file", refused)
    bridge.importModelFile(str(tmp_path / "chosen.gguf"))
    before = _info(bridge)["state"], _info(bridge)["errorKind"]
    factory.error = None

    if key == _A:
        bridge.beginDownload(key)
    else:
        bridge.selectModel(key)

    info = _info(bridge)
    assert before == ("failed", "source")
    assert _state(bridge)[1] == "ready"
    assert (info["modelId"], info["state"], info["error"]) == (key, "verified", "")


@pytest.mark.usefixtures("qapp")
def test_the_changed_file_of_the_loaded_model_waits_for_a_check(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model runs and nothing hashes its file: the card offers Verify, which does.

    Mutation caught: ``verifying`` with no job, which locks Config until a restart.
    """
    entries = _three(models_root)
    models_root.file(entries[_B]).unlink()
    factory = FakeFactory()
    bridge = make_bridge(factory)
    path = models_root.file(entries[_A])
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    _on_download(monkeypatch, _no_connection)

    bridge.beginDownload(_B)
    info = _info(bridge)
    bridge.verifyModel()

    assert (info["modelId"], info["state"], info["errorKind"]) == (_A, "failed", "source")
    assert "not been checked yet" in str(info["error"])
    assert (_info(bridge)["state"], _info(bridge)["error"]) == ("verified", "")
    assert (_state(bridge)[1], factory.builds) == ("ready", [_A])


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("click", ["beginDownload", "verifyModel"])
def test_the_model_a_second_try_loads_is_the_one_to_start_with(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, click: str
) -> None:
    """The first load of a downloaded model could not read its file; the user's next click can.

    Mutation caught: a model that works, then a start that asks for the lost one again.
    """
    entries = _three(models_root)
    models_root.file(entries[_A]).unlink()
    models_root.file(entries[_B]).unlink()
    bridge = make_bridge(FakeFactory())
    _on_download(monkeypatch, lambda: models_root.write_unchecked(entries[_B]))

    def held(*_args: object, **_kwargs: object) -> str:
        raise PermissionError

    with monkeypatch.context() as patched:
        patched.setattr(bridge_mod, "load_gate", held)
        bridge.beginDownload(_B)
    first = _state(bridge)[1], load_settings().active_model

    if click == "beginDownload":
        bridge.beginDownload(_B)
    else:
        bridge.verifyModel()

    assert first == ("failed", _A)
    assert (_state(bridge)[1], load_settings().active_model) == ("ready", _B)
    assert _state(make_bridge(FakeFactory())) == (entries[_B].name, "ready")


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_removal_the_close_drops_was_told_and_is_logged(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that waits to be deleted needs the app open: the message says so, the log its loss.

    Mutation caught: a promise that closing the window breaks without a trace.
    """
    entries = _three(models_root)
    factory = GatedFactory()
    bridge = _started(factory)
    said, lines = list[str](), _warnings(monkeypatch)
    _ = bridge.toast.connect(said.append)
    let_go = _hold_summary(bridge, factory)

    bridge.removeModel(_B)
    bridge.begin_quit()
    bridge.begin_quit()
    let_go.set()
    bridge.shutdown()

    assert models_root.file(entries[_B]).exists()
    assert len(said) == 1
    assert "Keep the app open" in said[0]
    assert [line for line in lines if "dropped" in line] == [
        "UI closing: 1 waiting operations dropped; any model file waiting for removal stays"
    ]


def test_last_error_copy_total() -> None:
    """Every kind of load failure has words for its row."""
    kinds = typing.get_args(LoadErrorKind)
    _LOG.info("%d kinds", len(kinds))
    assert kinds
    assert set(_LAST_ERROR_COPY) == set(kinds)
    assert all(_LAST_ERROR_COPY.values())


@pytest.mark.usefixtures("qapp")
def test_a_reported_model_path_is_logged_by_its_file_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A local model's key is its whole path; the log names the file only.

    A model's display name comes from inside its file, so it is not logged at all.
    """
    lines: list[str] = []
    monkeypatch.setattr(bridge_mod, "log_warning", lines.append)

    _new_bridge(FakeFactory())._post_issue(
        "model-switch-failed",
        {
            "failed": "Notes Model",
            "key": str(tmp_path / "notes.gguf"),
            "kind": "refused",
            "kept": "Kept Model",
        },
    )

    assert lines == ["Issue model-switch-failed: key=notes.gguf kind=refused"]
