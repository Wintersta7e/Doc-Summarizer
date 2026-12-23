# SPDX-License-Identifier: MIT
"""Headless QML smoke test: every component must compile AND instantiate.

Runs under the offscreen platform (set in conftest). ``status == Ready`` means
the QML parsed and all types resolved; ``component.create()`` returning non-null
means it instantiated (catches binding/type errors a bare parse misses). Nothing
visual is asserted — that needs a display.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent

from docsummarizer.ui.bridge import ConsoleBridge

_LOG = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[1]
_QML_DIR = _ROOT / "src" / "docsummarizer" / "ui" / "qml"
_APP_DIR = _QML_DIR / "App"
# Bridge members that were deleted, never to be redefined: the screens read
# the download map, the model state, the summary and the issue instead.
_REMOVED_BRIDGE_MEMBERS = (
    "modelDownloaded",
    "downloadPercent",
    "modelReady",
    "statusText",
    "statusColor",
)
_REMOVED_BRIDGE_SIGNALS = (
    "summaryReady(QVariant)",
    "summaryError(QString)",
    "statusChanged()",
    "loadComplete(bool,QString)",
)

# Every QML file in the App module.
_COMPONENTS = [
    "Main",
    "TopBar",
    "Rail",
    "SegmentedControl",
    "Hex",
    "ConsoleButton",
    "ConsoleToggle",
    "ScrollList",
    "SectionLabel",
    "StatusChip",
    "CutPanel",
    "GlowEffect",
    "Skeleton",
    "SummaryScreen",
    "ExtractScreen",
    "BatchScreen",
    "ConfigScreen",
    "FirstRunOverlay",
    "AcquisitionActions",
    "ModelStrip",
    "ModelRow",
    "IssueBanner",
]
# A row of the model list, as the bridge describes one.
_ROW = {
    "key": "test-model-a",
    "name": "Test model",
    "source": "catalog",
    "path": "test-model-a.gguf",
    "link": False,
    "present": False,
    "sizeBytes": 1.0,
    "quant": "",
    "license": "",
    "status": "missing",
    "active": False,
    "inUse": False,
    "recommended": False,
    "retired": False,
    "compatible": False,
    "reason": "",
    "reasonText": "",
    "minRamGb": 14.0,
    "minVramGb": -1.0,
    "ramTotalGb": -1.0,
    "vramTotalGb": -1.0,
    "lastError": "",
}
# The components that declare `required property var bridge`.
_TAKES_BRIDGE = frozenset(
    {
        "Main",
        "TopBar",
        "SummaryScreen",
        "ExtractScreen",
        "BatchScreen",
        "ConfigScreen",
        "FirstRunOverlay",
        "AcquisitionActions",
        "ModelStrip",
        "ModelRow",
        "IssueBanner",
    }
)


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@pytest.fixture
def engine(qapp: QGuiApplication) -> QQmlApplicationEngine:
    # The engine needs the application object to exist first.
    assert qapp is QGuiApplication.instance()
    eng = QQmlApplicationEngine()
    eng.addImportPath(str(_QML_DIR))
    return eng


@pytest.mark.parametrize("name", _COMPONENTS)
def test_component_compiles_and_instantiates(engine: QQmlApplicationEngine, name: str) -> None:
    component = QQmlComponent(engine, QUrl.fromLocalFile(str(_APP_DIR / f"{name}.qml")))
    assert component.status() == QQmlComponent.Status.Ready, component.errorString()
    # The engine owns the bridge, so it outlives every binding that reads it.
    bridge = ConsoleBridge(parent=engine)
    initial: dict[str, object] = {"bridge": bridge} if name in _TAKES_BRIDGE else {}
    if name == "ModelRow":
        initial |= {"modelData": _ROW, "jobRunning": False}
    obj = component.createWithInitialProperties(initial, engine.rootContext())
    assert obj is not None, f"{name}.qml failed to instantiate: {component.errorString()}"


@pytest.mark.usefixtures("qapp")
def test_removed_bridge_members_absent() -> None:
    """Fails if a removed Property or the percent signal is re-added, or QML still uses it.

    The scan covers the app's screens and every QML file under ``scripts``.
    """
    meta = ConsoleBridge().metaObject()
    files = sorted([*_APP_DIR.glob("*.qml"), *(_ROOT / "scripts").rglob("*.qml")])
    _LOG.info("properties scanned: %d, QML files scanned: %d", meta.propertyCount(), len(files))
    _LOG.info("names checked: %s", (*_REMOVED_BRIDGE_MEMBERS, *_REMOVED_BRIDGE_SIGNALS))
    assert meta.propertyCount() > 0
    assert files
    assert [name for name in _REMOVED_BRIDGE_MEMBERS if meta.indexOfProperty(name) != -1] == []
    assert meta.indexOfSignal("progress(double,QString)") == -1
    assert [name for name in _REMOVED_BRIDGE_SIGNALS if meta.indexOfSignal(name) != -1] == []
    assert meta.indexOfSignal("modelReadyChanged()") != -1  # the model state's NOTIFY stays
    uses = [
        f"{path.name}:{number}"
        for path in files
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "onProgress" in line or any(f"bridge.{name}" in line for name in _REMOVED_BRIDGE_MEMBERS)
    ]
    assert uses == []
