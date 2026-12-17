# SPDX-License-Identifier: MIT
"""Tests for the one model state the screens read, and the download map beside it.

``modelState`` is derived from the load phase, the last load error, whether a
model is loaded and the download state; ``downloadInfo`` carries the download
details, with byte counts that stay exact past 2 GiB in QML.
"""

from __future__ import annotations

import itertools
import logging
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QByteArray
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlComponent, QQmlEngine

from docsummarizer.acquisition import (
    DOWNLOAD_STATES,
    AcquisitionError,
    DownloadInfo,
    TransferProgress,
    idle_download_info,
)
from docsummarizer.model_manager import DEFAULT_MODEL, DEFAULT_MODEL_ID
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge, LoadError, LoadPhase, model_state
from tests.acquisition_support import default_twin, install_verified
from tests.test_load_entry import _Factory

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from docsummarizer.acquisition import DownloadState
    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

_PHASES: tuple[LoadPhase, ...] = ("idle", "building", "warming")
_ERRORS: tuple[LoadError | None, ...] = (None, ("load-failed", "x"))
# Every key the screens read, by name: the download's fourteen, then the
# transfer's four.
_DOWNLOAD_KEYS = (
    "state",
    "modelId",
    "name",
    "bytesDone",
    "bytesTotal",
    "rate",
    "etaSeconds",
    "diskFree",
    "diskNeeded",
    "host",
    "hashedAt",
    "error",
    "errorKind",
    "allowed",
    "url",
    "attempt",
    "retryInSeconds",
    "sha256",
)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _expected(
    *, loaded: bool, load_phase: LoadPhase, load_error: LoadError | None, state: DownloadState
) -> str:
    """The mapping's rows, written out on their own: the first row that matches wins."""
    rows: list[tuple[bool, str]] = [
        (load_phase == "building", "loading"),
        (load_phase == "warming", "preparing"),
        (loaded, "ready"),
        (state == "downloading", "downloading"),
        (state in {"importing", "verifying"}, "loading"),
        (load_error is not None, "failed"),
        (state == "damaged", "failed"),
        (state in {"verified", "imported"}, "loading"),
        (state in {"missing", "partial", "failed"}, "missing"),
    ]
    return next(value for matches, value in rows if matches)


def test_model_state_mapping_is_total() -> None:
    """A state added to ``DownloadState`` without a row fails here (``KeyError``)."""
    _LOG.info("download states: %d", len(DOWNLOAD_STATES))
    assert len(DOWNLOAD_STATES) > 0
    combos = list(itertools.product(DOWNLOAD_STATES, (True, False), _PHASES, _ERRORS))
    wrong = [
        (state, loaded, phase, error, got, want)
        for state, loaded, phase, error in combos
        if (
            got := model_state(
                loaded=loaded, load_phase=phase, load_error=error, download_state=state
            )
        )
        != (want := _expected(loaded=loaded, load_phase=phase, load_error=error, state=state))
    ]
    _LOG.info("combinations checked: %d", len(combos))
    assert wrong == []


def test_tables_cover_every_state_once() -> None:
    active = set(bridge_mod._ACTIVE_DOWNLOAD_STATES)
    at_rest = set(bridge_mod._AT_REST_DOWNLOAD_STATES)

    assert active.isdisjoint(at_rest)
    assert active | at_rest == set(DOWNLOAD_STATES)


def _bridge(factory: _Factory) -> ConsoleBridge:
    return ConsoleBridge(summarizer_factory=factory, synchronous=True)


def _info(bridge: ConsoleBridge) -> DownloadInfo:
    info = cast("DownloadInfo", bridge.property("downloadInfo"))
    assert isinstance(info, dict)
    return info


@pytest.mark.usefixtures("qapp", "models_root")
def test_bridge_publishes_model_state() -> None:
    absent = _bridge(_Factory())
    absent.checkModel()
    assert absent.property("modelState") == "missing"

    _ = install_verified()
    factory = _Factory()
    bridge = _bridge(factory)
    during: list[str] = []
    factory.during_build = lambda: during.append(cast("str", bridge.property("modelState")))
    assert bridge.property("modelState") == "loading"

    bridge.checkModel()

    assert during == ["loading"]
    assert bridge.property("modelState") == "ready"

    failing = _Factory()
    failing.error = RuntimeError("boom")
    broken = _bridge(failing)
    broken.checkModel()
    assert broken.property("modelState") == "failed"

    # The startup check publishes what is on disk then, not at construction.
    stale = _bridge(_Factory())
    assert stale.property("modelState") == "loading"
    install_verified().unlink()
    stale.checkModel()
    assert stale.property("modelState") == "missing"


def _download_stub(
    bridge: ConsoleBridge, seen: list[DownloadInfo], error: AcquisitionError | None
) -> Callable[..., Path]:
    def download(
        entry: ModelConfig,
        _models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        assert not should_cancel()
        seen.append(_info(bridge))
        on_progress(TransferProgress(entry.size_bytes // 2, entry.size_bytes, 1.0, 2.0))
        seen.append(_info(bridge))
        if error is not None:
            raise error
        return install_verified()

    return download


# The models folder's catalog is the default's few-byte twin, so the disk
# check never depends on the free space of the machine running the test.
@pytest.mark.usefixtures("qapp", "models_root")
def test_download_info_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = set(DownloadInfo.__annotations__)
    for name in _DOWNLOAD_KEYS:
        assert name in keys, name
    idle = idle_download_info(state="missing", model_id="m", name="M", bytes_total=1.0)
    assert set(idle) == keys
    assert idle["url"] == ""
    assert idle["attempt"] == 1
    assert idle["retryInSeconds"] is None
    assert idle["sha256"] == ""

    factory = _Factory()
    bridge = _bridge(factory)
    # Before the start-up check nothing is known: the model reads as loading.
    unknown = _info(bridge)
    assert (unknown["state"], unknown["modelId"], unknown["allowed"]) == ("verifying", "", False)
    bridge.checkModel()
    info = _info(bridge)
    assert set(info) == keys
    twin = default_twin()
    assert (info["state"], info["modelId"], info["name"]) == (
        "missing",
        DEFAULT_MODEL_ID,
        twin.name,
    )
    for field in ("bytesDone", "bytesTotal", "rate", "etaSeconds", "diskFree", "diskNeeded"):
        assert type(info[field]) is float, field
    assert info["bytesTotal"] == twin.size_bytes
    assert info["allowed"] is True

    failed_seen: list[DownloadInfo] = []
    monkeypatch.setattr(
        bridge_mod, "download", _download_stub(bridge, failed_seen, AcquisitionError("network"))
    )
    bridge.beginDownload("")
    failed = _info(bridge)
    assert (failed["state"], failed["errorKind"], failed["allowed"]) == ("failed", "network", True)
    assert failed["error"] == bridge_mod._error_text("network")

    building: list[bool] = []
    factory.during_build = lambda: building.append(_info(bridge)["allowed"])
    seen: list[DownloadInfo] = []
    monkeypatch.setattr(bridge_mod, "download", _download_stub(bridge, seen, None))
    bridge.beginDownload("")
    half = float(twin.size_bytes // 2)
    assert [(i["state"], i["bytesDone"], i["allowed"], i["error"]) for i in seen] == [
        ("downloading", 0.0, False, ""),
        ("downloading", half, False, ""),
    ]
    # A load holds the slot, not a download: the download stays on offer.
    assert building == [True]
    done = _info(bridge)
    # The load that follows publishes the file's gate verdict.
    assert (done["state"], done["allowed"], done["error"]) == ("verified", True, "")


@pytest.mark.usefixtures("qapp")
def test_download_info_reaches_qml_as_double() -> None:
    """A size above 2**31 - 1 reaches QML whole: the map carries it as a double float."""
    engine = QQmlEngine()
    component = QQmlComponent(engine)
    component.setData(
        QByteArray(
            b"import QtQuick\n"
            b"QtObject {\n"
            b"    required property var bridge\n"
            b"    property double total: bridge.downloadInfo.bytesTotal\n"
            b"}\n"
        ),
        "",
    )
    bridge = ConsoleBridge(synchronous=True, parent=engine)
    # The check publishes the real default model, missing, as the subject.
    bridge.checkModel()
    obj = component.createWithInitialProperties({"bridge": bridge}, engine.rootContext())
    assert obj is not None, component.errorString()

    total = _info(bridge)["bytesTotal"]
    in_qml = cast("object", obj.property("total"))
    _LOG.info("bytesTotal %r (%s) reads %r in QML", total, type(total).__name__, in_qml)
    assert type(total) is float
    assert in_qml == 2497281120
    assert DEFAULT_MODEL.size_bytes == 2497281120 > 2**31 - 1


@pytest.mark.usefixtures("qapp")
def test_bridge_property_delta() -> None:
    meta = _bridge(_Factory()).metaObject()
    model = meta.property(meta.indexOfProperty("modelState"))
    download = meta.property(meta.indexOfProperty("downloadInfo"))

    assert model.notifySignal().name() == b"modelReadyChanged"
    assert model.typeName() == "QString"
    assert download.notifySignal().name() == b"downloadChanged"
    assert download.typeName() == "QVariantMap"
