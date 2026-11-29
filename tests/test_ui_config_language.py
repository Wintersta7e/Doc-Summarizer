# SPDX-License-Identifier: MIT
"""The summary-language picker, driven through the production ConfigScreen.qml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from PySide6.QtCore import Q_ARG, QMetaObject, QObject, QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QJSValue, QQmlApplicationEngine, QQmlComponent

from docsummarizer.settings import settings_path
from docsummarizer.ui.bridge import ConsoleBridge

_QML_DIR = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "ui" / "qml"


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


def _stored_language() -> str:
    stored = cast("dict[str, object]", json.loads(settings_path().read_text(encoding="utf-8")))
    language = stored["output_language"]
    assert isinstance(language, str)
    return language


def test_picker_labels_and_stores_chinese_scripts(engine: QQmlApplicationEngine) -> None:
    """Catches: a label leaking into the stored value, or Traditional Chinese missing.

    Traditional Chinese must sit in the picker right after Chinese.
    """
    path = settings_path()
    _ = path.write_text(json.dumps({"output_language": "Chinese"}), encoding="utf-8")
    before = path.read_bytes()

    bridge = ConsoleBridge(parent=engine)
    component = QQmlComponent(
        engine, QUrl.fromLocalFile(str(_QML_DIR / "App" / "ConfigScreen.qml"))
    )
    assert component.status() == QQmlComponent.Status.Ready, component.errorString()
    root = component.createWithInitialProperties({"bridge": bridge}, engine.rootContext())
    assert root is not None, component.errorString()

    assert bridge.property("outputLanguage") == "Chinese"
    assert path.read_bytes() == before
    names = cast("list[str]", bridge.property("outputLanguages"))
    traditional = names.index("Traditional Chinese")
    assert traditional == names.index("Chinese") + 1

    box = root.findChild(QObject, "languageBox")
    hint = root.findChild(QObject, "languageHint")
    assert box is not None
    assert hint is not None
    assert box.property("displayText") == "Chinese (Simplified)"
    assert "Chinese (Simplified)" in cast("str", hint.property("text"))
    labels = cast("list[str]", cast("QJSValue", box.property("labels")).toVariant())
    assert labels[names.index("auto")] == "Auto — match the document"

    _ = QMetaObject.invokeMethod(box, "activated", Q_ARG(int, traditional))
    assert _stored_language() == "Traditional Chinese"
    _ = QMetaObject.invokeMethod(box, "activated", Q_ARG(int, names.index("Chinese")))
    assert _stored_language() == "Chinese"
