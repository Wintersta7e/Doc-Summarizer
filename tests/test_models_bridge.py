# SPDX-License-Identifier: MIT
"""The bridge's model list and what it says about the active model."""

from __future__ import annotations

import dataclasses
import logging
import threading
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QCoreApplication, QThreadPool
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer import hardware
from docsummarizer.acquisition import AcquisitionCancelledError, AcquisitionError, file_status
from docsummarizer.model_files import list_models
from docsummarizer.settings import load_settings, save_settings
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge
from tests import render_fakes
from tests.acquisition_support import ModelsRoot, fake_report, make_bridge, model_entry
from tests.models_support import WAIT_S, FakeFactory, seed_models, wait_until

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from docsummarizer.acquisition import FileStatus
    from docsummarizer.model_manager import ModelConfig, ModelRecord, StructuredSummary
    from docsummarizer.non_thinking import ChatFormatModule

_LOG = logging.getLogger(__name__)
_RAM = 16 * 2**30
_METADATA = ("modelName", "modelSizeGb", "modelQuant", "contextSize")
_ROW_KEYS = {
    "key",
    "name",
    "source",
    "path",
    "present",
    "sizeBytes",
    "quant",
    "license",
    "status",
    "active",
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


@pytest.fixture
def roomy_pool() -> Iterator[QThreadPool]:
    """The bridge's pool with room for two held listings and a third job, whatever the host has."""
    pool = QThreadPool.globalInstance()
    threads = pool.maxThreadCount()
    pool.setMaxThreadCount(max(threads, 3))
    yield pool
    assert pool.waitForDone(int(WAIT_S * 1000))
    pool.setMaxThreadCount(threads)
    QCoreApplication.processEvents()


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


def _text(bridge: ConsoleBridge) -> object:
    return cast("object", bridge.property("statusText"))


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
    """``list_models`` reading the folder at once and handing each result over when let go."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Hold every listing from now on."""
        self.threads: list[int] = []
        # One pair per listing, in the order they started: it has read, it may return.
        self.read: list[threading.Event] = [threading.Event(), threading.Event()]
        self.let_go: list[threading.Event] = [threading.Event(), threading.Event()]
        monkeypatch.setattr(bridge_mod, "list_models", self._held)

    def _held(
        self,
        models_dir: Path,
        catalog: Sequence[ModelConfig],
        *,
        chat_format: ChatFormatModule | None,
    ) -> list[ModelRecord]:
        number = len(self.threads)
        self.threads.append(threading.get_ident())
        rows = list_models(models_dir, catalog, chat_format=chat_format)
        self.read[number].set()
        assert self.let_go[number].wait(WAIT_S)
        return rows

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
    assert rows.count() == 1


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
    bridge._set_busy(busy=True)

    bridge.importModelFile(str(source))

    assert told == [(entry.name, 0)]
    bridge._set_busy(busy=False)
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
    status_text: list[object] = []
    _ = bridge.statusChanged.connect(lambda: status_text.append(_text(bridge)))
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

    _LOG.info("%s: %s, said %s", end, _column(bridge, "status"), status_text)
    assert _column(bridge, "status") == {active.id: "verified", other.id: "partial"}
    assert len(status_text) == 2
    assert factory.builds == [active.id]


@pytest.mark.usefixtures("qapp", "roomy_pool")
def test_a_crashed_job_lists_the_folder_again(
    models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transfer that ends on an unforeseen error leaves the list true as well."""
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
    assert _text(bridge) == "Error: unforeseen"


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
    status = QSignalSpy(bridge.statusChanged)
    told = _told(bridge)

    bridge.refreshModels()

    assert _column(bridge, "active") == {saved.id: False, loaded.id: True}
    path.unlink()
    bridge.refreshModels()
    assert _column(bridge, "present") == {saved.id: False, loaded.id: False}
    assert _column(bridge, "active") == {saved.id: False, loaded.id: True}
    assert (bridge.property("modelName"), told) == (loaded.name, [])
    assert (status.count(), factory.builds) == (0, [loaded.id])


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
    bridge._set_busy(busy=True)
    bridge.request_load(bridge._models.rows[1], "switch")

    bridge.refreshModels()

    assert _column(bridge, "active") == {first.id: False, second.id: True}
    bridge._set_busy(busy=False)


@pytest.mark.usefixtures("qapp")
def test_refresh_without_a_model_reads_the_saved_one(models_root: ModelsRoot) -> None:
    """With nothing loaded the active model is the saved one's file, and gone when that is."""
    entry = _entry("test-model-a")
    models_root.use_catalog(entry)
    path = seed_models(models_root, verified=[entry])[entry.id]
    factory = FakeFactory()
    bridge = make_bridge(factory)
    bridge.release_model()
    status = QSignalSpy(bridge.statusChanged)

    path.unlink()
    bridge.refreshModels()

    assert (bridge.property("modelName"), _info(bridge)["state"]) == ("", "missing")
    assert bridge._active_missing is not None

    _ = seed_models(models_root, verified=[entry])
    bridge.refreshModels()

    assert bridge.property("modelName") == entry.name
    assert (status.count(), factory.builds) == (0, [entry.id])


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
    errors = QSignalSpy(bridge.summaryError)
    bridge._extracted_text = "text"
    bridge.summarize()
    assert started.wait(WAIT_S)
    bridge.request_load(waiting, "graphics")

    def broken(*_args: object, **_kwargs: object) -> list[ModelRecord]:
        msg = "broken listing"
        raise RuntimeError(msg)

    monkeypatch.setattr(bridge_mod, "list_models", broken)
    text = _text(bridge)

    bridge.refreshModels()
    wait_until(lambda: len(bridge._active_workers) == 1, "the listing ended")
    seen = (bridge.property("busy"), _text(bridge), list(factory.builds))
    release.set()
    wait_until(lambda: len(factory.builds) == 2 and not bridge.property("busy"), "loaded")

    assert seen == (True, text, [first.id])
    assert factory.builds == [first.id, second.id]
    assert errors.count() == 0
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
