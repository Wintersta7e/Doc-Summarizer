# SPDX-License-Identifier: MIT
"""The bridge's model list and what it says about the active model."""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QSignalSpy

from docsummarizer.ui.bridge import ConsoleBridge
from tests.acquisition_support import ModelsRoot, fake_report, make_bridge, model_entry
from tests.models_support import FakeFactory, seed_models

if TYPE_CHECKING:
    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)
_RAM = 16 * 2**30
_METADATA = ("modelName", "modelSizeGb", "modelQuant", "contextSize")


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _entry(model_id: str, *, seed: int = 0) -> ModelConfig:
    """``model_id``'s catalog entry, its file name ending in a quantization label."""
    entry = model_entry(model_id, seed=seed)
    return dataclasses.replace(entry, filename=f"{model_id}-Q4_K_M.gguf")


def _new_bridge(factory: FakeFactory) -> ConsoleBridge:
    """A synchronous bridge that has not started yet."""
    return ConsoleBridge(
        summarizer_factory=factory,
        synchronous=True,
        hardware_probe=lambda: fake_report(_RAM),
    )


def _metadata(bridge: ConsoleBridge) -> tuple[object, ...]:
    return tuple(cast("object", bridge.property(name)) for name in _METADATA)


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
    assert {"activeModelChanged()", "modelsChanged()"} <= names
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
