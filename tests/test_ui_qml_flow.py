# SPDX-License-Identifier: MIT
"""Behavioural QML tests through the production engine (``create_engine`` + ``Main.qml``).

Runs offscreen (conftest). Each test drives the real bridge and the real screens;
nothing here instantiates a QML file on its own.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import (
    QCoreApplication,
    QEventLoop,
    QMargins,
    QMessageLogContext,
    QMetaObject,
    QMimeData,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QtMsgType,
    QUrl,
    Slot,
    qInstallMessageHandler,
)
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragLeaveEvent,
    QDragMoveEvent,
    QDropEvent,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QScreen,
    QTextDocument,
)
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest
from PySide6.QtQml import QQmlApplicationEngine, QQmlComponent, QQmlEngine, QQmlExpression
from PySide6.QtQuick import QQuickItem, QQuickWindow
from PySide6.QtTest import QTest
from typing_extensions import override

from docsummarizer import document_parser, hardware, io_helpers, model_manager, native
from docsummarizer.acquisition import (
    AcquisitionCancelledError,
    AcquisitionError,
    TransferProgress,
    idle_download_info,
)
from docsummarizer.model_manager import (
    RunStats,
    StructuredSummary,
    SummaryPoint,
    SummaryProgress,
    build_model_record,
)
from docsummarizer.provenance import SourceSpan
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.app import (
    LocalOnlyNetworkAccessManagerFactory,
    create_engine,
    initial_window_size,
)
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import ISSUE_ACTION_LABELS
from tests.acquisition_support import fake_report, make_bridge, model_entry
from tests.models_support import (
    WAIT_S,
    FakeClock,
    FakeFactory,
    GatedFactory,
    GatedModel,
    ReportingModel,
    hold_document,
    seed_models,
    show_summary,
    stop_asked,
    wait_until,
)
from tests.qml_fit import fit_report
from tests.test_e2e_flow import _WRITERS
from tests.test_models_bridge import _save_active
from tests.test_ui_bridge import _FakeSummarizer
from tests.test_ui_startup import _REPORT as _GPU_MACHINE

_LOG = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from docsummarizer.acquisition import DownloadInfo, DownloadState
    from docsummarizer.model_manager import ModelConfig
    from tests.acquisition_support import ModelsRoot

_APP_QML = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "ui" / "qml" / "App"

# QML's Text.textFormat values (AutoText is 2).
_PLAIN, _RICH, _MARKDOWN = 0, 1, 3

# Where each payload is shown, and the format its renderer must use.
_EXPECTED_FORMAT = {
    "LEADMARK": _MARKDOWN,
    "POINTMARK": _MARKDOWN,
    "SECTIONMARK": _MARKDOWN,
    "PROSEMARK": _MARKDOWN,
    "FILEMARK": _PLAIN,
    "ROWMARK": _PLAIN,
    "WHYMARK": _PLAIN,
    "MESSAGEMARK": _PLAIN,
    "REFUSALMARK": _PLAIN,
    "INPUTMARK": _PLAIN,
    "OUTDIRMARK": _PLAIN,
    "TOASTMARK": _PLAIN,
    "DOCMARK": _RICH,  # escaped before it is rendered; plain in the source pane
    "MODELMARK": _PLAIN,
    "QUANTMARK": _PLAIN,
    "ERRORMARK": _PLAIN,
    "LICENCEMARK": _PLAIN,
    "REASONMARK": _PLAIN,
    "LASTMARK": _PLAIN,
    "FOLDERMARK": _PLAIN,
}

# How many texts show each fact about the active model.
_MODEL_TEXTS = {
    "MODELMARK": 6,  # top bar, Config and its list, model strip, first-run panel, banner
    "QUANTMARK": 3,  # Config: the model line, the list and the Advanced line
    "ERRORMARK": 3,  # Config, model strip, first-run panel
    "LICENCEMARK": 1,  # Config's list, as the three below
    "REASONMARK": 1,
    "LASTMARK": 1,
    "FOLDERMARK": 1,
}


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@pytest.fixture
def console(
    qapp: QGuiApplication,
) -> Iterator[tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow]]:
    engine, bridge = create_engine(qapp)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    yield engine, bridge, window
    # Destroy the engine (and its window) while the bridge its bindings read is alive.
    shiboken6.delete(engine)


def _spin(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


def _items(window: QQuickWindow) -> Iterator[QQuickItem]:
    stack = [window.contentItem()]
    while stack:
        item = stack.pop()
        stack.extend(item.childItems())
        yield item


def _payload(port: int, tag: str) -> str:
    """Text carrying a remote image as HTML and as Markdown, plus Markdown emphasis."""
    base = f"http://127.0.0.1:{port}/{tag}"
    return f'{tag} <img src="{base}-html.png"> ![x]({base}-md.png) **{tag}**'


def _render_everything(
    bridge: ConsoleBridge, window: QQuickWindow, port: int, after_each: Callable[[], None]
) -> None:
    """Show a payload in every renderer of model output, document text and names.

    Covers the Summary, Extract and Batch screens and the toast through today's
    production paths, then every text that names the active model, calling
    ``after_each`` once each view has laid out and painted.
    """

    def settle() -> None:
        _ = window.grabWindow()
        _spin(500)  # loader threads issue image requests after layout
        after_each()

    hold_document(bridge, _payload(port, "FILEMARK"), f"{_payload(port, 'DOCMARK')}\nsecond line")
    _ = window.setProperty("activeScreen", "summary")
    for summary in (
        StructuredSummary(
            "detailed",
            _payload(port, "LEADMARK"),
            [SummaryPoint(_payload(port, "POINTMARK"))],
            None,
            "t",
            parts_total=1,
            parts_failed=0,
            cut_short=False,
            degraded_reason=None,
        ),
        StructuredSummary(
            "structured",
            None,
            [],
            {"PURPOSE": [SummaryPoint(_payload(port, "SECTIONMARK"))]},
            "t",
            parts_total=1,
            parts_failed=0,
            cut_short=False,
            degraded_reason=None,
        ),
        StructuredSummary(
            "brief",
            _payload(port, "PROSEMARK"),
            [],
            None,
            "t",
            parts_total=1,
            parts_failed=0,
            cut_short=False,
            degraded_reason=None,
        ),
    ):
        show_summary(bridge, summary)
        settle()
    _ = window.setProperty("activeScreen", "extract")
    settle()
    row: dict[str, object] = {"status": "FAILED", "seconds": 0.0, "step": ""}
    for name, tag in (("name", "ROWMARK"), ("reason", "WHYMARK"), ("detail", "MESSAGEMARK")):
        row[name] = _payload(port, tag)
    bridge._batch_rows = [row]
    bridge.batchRowsChanged.emit()
    batch = _batch_screen(window)
    _ = batch.setProperty("folder", _payload(port, "INPUTMARK"))
    _ = batch.setProperty("outDir", _payload(port, "OUTDIRMARK"))
    # Batch reads the folder as it opens; what is shown from here on stays.
    _ = window.setProperty("activeScreen", "batch")
    wait_until(lambda: not bridge._active_workers, "read")
    bridge._batch_refusal = _payload(port, "REFUSALMARK")
    bridge.batchRowsChanged.emit()
    _ = window.grabWindow()
    (shown,) = [item for item in _items_under(batch) if item.objectName() == "batchRow"]
    hover = shown.findChild(QObject, "batchRowDetail")
    assert hover is not None
    assert QMetaObject.invokeMethod(hover, "open")
    bridge.toast.emit(_payload(port, "TOASTMARK"))
    settle()
    # Config lists the folder as it opens; what is shown from here on stays.
    _ = window.setProperty("activeScreen", "config")
    wait_until(lambda: not bridge._active_workers, "listed")
    # A label comes from a file name, so its image tag can hold no slash.
    bridge._active = dataclasses.replace(
        build_model_record(Path("local.gguf"), None),
        name=_payload(port, "MODELMARK"),
        path=Path("local-Q4 QUANTMARK <img src=x>.gguf"),
        license=f"{_payload(port, 'LICENCEMARK')}\nsecond line",
        refusal="not_gguf",
    )
    # A row shows its reason only when refused, whose words name the file.
    refused = dataclasses.replace(
        bridge._active, key="refused", name="refused", license=None, path=Path("REASONMARK <b>")
    )
    bridge._active = dataclasses.replace(bridge._active, refusal=None)
    bridge._settings.models_dir = _payload(port, "FOLDERMARK")
    bridge.settingsChanged.emit()
    bridge._models.rows = [bridge._active, refused]
    bridge._models.statuses = dict.fromkeys((bridge._active.key, refused.key), "imported")
    bridge._models.last_errors = {bridge._active.key: _payload(port, "LASTMARK")}
    bridge._publish_active()
    info = idle_download_info(
        state="failed", model_id="", name=_payload(port, "MODELMARK"), bytes_total=1.0
    )
    info["error"] = _payload(port, "ERRORMARK")
    bridge._set_download_info(info)
    bridge._post_issue(
        "model-switch-failed",
        {
            "failed": _payload(port, "MODELMARK"),
            "key": "failed.gguf",
            "kind": "refused",
            "kept": "Kept Model",
        },
    )
    settle()


def test_rendered_text_fetches_nothing(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    loopback: tuple[int, list[str]],
) -> None:
    """Rendering model output, document text, file and model names opens no socket.

    The text renderers no longer issue any request, so an ``Image`` with a remote
    source, created in the same engine, keeps the guard under test.

    Mutation caught: ``create_engine`` building a plain ``QQmlApplicationEngine``
    (no local-only factory). The ``Image`` then GETs its source from the loopback
    server, as would any ``Text`` left on ``AutoText`` (its ``<img>``) or any
    ``MarkdownText`` whose image syntax is not escaped (its ``![x](...)``).
    """
    engine, bridge, window = console
    port, hits = loopback
    component = QQmlComponent(engine)
    component.setData(
        f'import QtQuick\nImage {{ source: "http://127.0.0.1:{port}/IMAGEMARK.png" }}'.encode(),
        QUrl(),
    )
    image = component.create()
    assert isinstance(image, QQuickItem), component.errorString()
    image.setParentItem(window.contentItem())
    _render_everything(bridge, window, port, lambda: None)
    _LOG.info("requests=%s %s", len(hits), sorted(hits))
    assert hits == [], f"rendering fetched {sorted(hits)}"
    guard = engine.networkAccessManagerFactory()
    assert isinstance(guard, LocalOnlyNetworkAccessManagerFactory)
    _LOG.info("refused=%s", guard.refused)
    assert guard.refused > 0, "no payload reached a renderer: the test proves nothing"


@pytest.mark.usefixtures("qapp")
def test_local_only_manager_refuses_remote_schemes(
    loopback: tuple[int, list[str]], tmp_path: Path
) -> None:
    """Every scheme but ``file:`` and ``qrc:`` is refused before a socket opens.

    Mutation caught: a scheme check that lets ``http`` through (the loopback
    server records the GET) or one that refuses ``file:`` (the local read fails).
    """
    port, hits = loopback
    local = tmp_path / "local.txt"
    _ = local.write_text("local bytes", encoding="utf-8")
    factory = LocalOnlyNetworkAccessManagerFactory()
    parent = QObject()
    manager = factory.create(parent)

    def fetch(url: QUrl) -> QNetworkReply:
        reply = manager.get(QNetworkRequest(url))
        if not reply.isFinished():
            loop = QEventLoop()
            _ = reply.finished.connect(loop.quit)
            QTimer.singleShot(5000, loop.quit)
            _ = loop.exec()
        return reply

    remote = [fetch(QUrl(f"{scheme}://127.0.0.1:{port}/x.png")) for scheme in ("http", "https")]
    local_reply = fetch(QUrl.fromLocalFile(str(local)))
    _LOG.info("requests=%s refused=%s", len(hits), factory.refused)
    assert hits == []
    assert factory.refused == 2
    assert all(r.error() != QNetworkReply.NetworkError.NoError for r in remote)
    assert local_reply.error() == QNetworkReply.NetworkError.NoError
    assert bytes(local_reply.readAll().data()) == b"local bytes"


def _text_format(item: QQuickItem) -> int:
    # PySide has no converter for QQuickText::TextFormat; QML evaluates it to a number.
    expr = QQmlExpression(QQmlEngine.contextForObject(item), item, "textFormat")
    value, undefined = cast("tuple[object, bool]", expr.evaluate())
    assert not undefined
    assert isinstance(value, int | float)
    return int(value)


def test_content_text_formats_are_explicit(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    loopback: tuple[int, list[str]],
) -> None:
    """Model output renders as Markdown, names and errors as plain text, documents as rich text.

    Document text is escaped first, and is plain text in the source pane; none of the
    renderers is left on ``AutoText``.

    Mutation caught: deleting ``textFormat`` from the lead, a point, a section point,
    a file-name line, a Batch row or its hover text, the Batch output line, the toast or any text
    showing the active model's name, label or error - that ``Text`` reads ``AutoText``.
    """
    _engine, bridge, window = console
    port, _hits = loopback
    seen = dict.fromkeys(_EXPECTED_FORMAT, 0)
    wrong: list[str] = []

    def check() -> None:
        for item in _items(window):
            # An edit field shows what the user types, and has no format to set.
            if not (item.inherits("QQuickText") or item.inherits("QQuickTextEdit")):
                continue
            text = str(item.property("text") or "")
            for tag, expected in _EXPECTED_FORMAT.items():
                if tag not in text:
                    continue
                seen[tag] += 1
                actual = _text_format(item)
                source = tag == "DOCMARK" and item.inherits("QQuickTextEdit")
                due = _PLAIN if source else expected
                if actual != due or (due == _RICH and "<img" in text):
                    wrong.append(f"{tag} in {text[:60]!r}: textFormat {actual}, expected {due}")

    _render_everything(bridge, window, port, check)
    _LOG.info("renderers checked per payload: %s", seen)
    assert all(seen.values()), f"a payload reached no renderer: {seen}"
    assert {tag: seen[tag] for tag in _MODEL_TEXTS} == _MODEL_TEXTS
    assert wrong == []


def test_no_qml_opens_a_link() -> None:
    """No QML handler reacts to a link, so a Markdown link in model text stays inert.

    Mutation caught: ``onLinkActivated: link => Qt.openUrlExternally(link)`` on
    any ``Text``.
    """
    files = sorted(_APP_QML.glob("*.qml"))
    offenders = [
        f"{path.name}:{n}"
        for path in files
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "LinkActivated" in line
    ]
    _LOG.info("qml files scanned=%s offenders=%s", len(files), offenders)
    assert files, "scanned no QML file"
    assert offenders == []


def _local_image_payload(tag: str) -> str:
    """Text carrying an inline, a reference-style and a raw HTML image at a file URL with a host."""
    base = f"file://example.invalid/share/{tag}"
    ref = tag.lower()
    raw = f'inside <img src="{base}-raw.png"> a sentence'
    return f"{tag} ![a]({base}-inline.png) ![b][{ref}] {raw}\n\n[{ref}]: {base}-ref.png"


def test_summary_text_loads_no_local_file_image(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """Model output never makes Qt open a ``file://<host>/`` image, in Markdown or raw HTML.

    Qt opens a Markdown image's file URL itself, outside the engine's network
    access, and a host in that URL is a network share on Windows. The summary
    screen escapes image syntax, so the characters show and nothing is opened.

    Mutation caught: rendering the lead, a Detailed point or a Structured section
    point without ``escapeImages`` - Qt then tries to open that payload's image
    (the log names its tag) and the ``![`` no longer shows.
    """
    _engine, bridge, window = console
    tags = ("LEADMARK", "POINTMARK", "SECTIONMARK")
    messages: list[str] = []

    def handler(_mode: QtMsgType, _context: QMessageLogContext, message: str) -> None:
        messages.append(message)

    shown: dict[str, list[str]] = {tag: [] for tag in tags}
    hold_document(bridge, "local.txt", "document text")
    _ = window.setProperty("activeScreen", "summary")
    previous = qInstallMessageHandler(handler)
    try:
        for summary in (
            StructuredSummary(
                "detailed",
                _local_image_payload("LEADMARK"),
                [SummaryPoint(_local_image_payload("POINTMARK"))],
                None,
                "t",
                parts_total=1,
                parts_failed=0,
                cut_short=False,
                degraded_reason=None,
            ),
            StructuredSummary(
                "structured",
                None,
                [],
                {"PURPOSE": [SummaryPoint(_local_image_payload("SECTIONMARK"))]},
                "t",
                parts_total=1,
                parts_failed=0,
                cut_short=False,
                degraded_reason=None,
            ),
        ):
            show_summary(bridge, summary)
            _ = window.grabWindow()
            _spin(500)
            for item in _items(window):
                if not (item.inherits("QQuickText") or item.inherits("QQuickTextEdit")):
                    continue
                text = str(item.property("text") or "")
                for tag in tags:
                    if tag in text and _text_format(item) == _MARKDOWN:
                        document = QTextDocument()
                        document.setMarkdown(text)
                        shown[tag].append(document.toPlainText())
    finally:
        _ = qInstallMessageHandler(previous)
    opened = sorted({m for m in messages if "example.invalid" in m})
    _LOG.info("opened=%s shown=%s", opened, shown)
    assert opened == []
    assert all(shown.values()), f"a payload reached no Markdown renderer: {shown}"
    hidden = [tag for tag, texts in shown.items() for t in texts if t.count("![") != 2]
    assert hidden == [], f"image syntax rendered as an image for {hidden}"


def _reason_hint(item: QQuickItem, reason: str, lib_reason: str) -> str:
    expr = QQmlExpression(
        QQmlEngine.contextForObject(item), item, f'reasonHint("{reason}", "{lib_reason}")'
    )
    value, undefined = cast("tuple[object, bool]", expr.evaluate())
    assert not undefined
    assert isinstance(value, str)
    return value


def test_reason_hint_total(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """Every plan reason, and every library reason behind an unavailable runtime, has a hint.

    Catches a plan or library reason added in Python with no hint in Config
    (the UI would show a blank line).
    """
    _, _, window = console
    (performance,) = [item for item in _items(window) if item.objectName() == "configPerformance"]
    assert hardware.PLAN_REASONS
    assert native.LIB_REASONS
    checks = [(reason, "") for reason in hardware.PLAN_REASONS] + [
        (hardware.REASON_GPU_RUNTIME_UNAVAILABLE, lib) for lib in native.LIB_REASONS
    ]
    blank = [pair for pair in checks if _reason_hint(performance, *pair) == ""]
    _LOG.info("reason hints checked: %d", len(checks))
    assert checks
    assert blank == []
    assert _reason_hint(performance, "", "") == ""


def _property(item: QObject, name: str) -> str:
    return str(cast("object", item.property(name)))


def _progress(bridge: ConsoleBridge) -> dict[str, object]:
    return cast("dict[str, object]", bridge.property("summaryProgress"))


def _banner(window: QQuickWindow) -> QQuickItem:
    (banner,) = [item for item in _items(window) if item.objectName() == "issueBanner"]
    return banner


def _inside(item: QQuickItem, window: QQuickWindow) -> bool:
    """Whether the whole of ``item`` lies in the window."""
    placed = item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))
    return QRectF(0, 0, window.width(), window.height()).contains(placed)


def test_issue_banner_on_every_screen(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """A problem shows on every screen, whole and as plain text, until it is dismissed.

    The words are longer than the smallest window is wide. Mutation caught: the
    banner left out of the shell, or its text squeezing the buttons off the edge.
    """
    _, bridge, window = console
    window.resize(window.minimumWidth(), window.minimumHeight())
    banner = _banner(window)
    before = banner.isVisible()
    bridge._raise_issue(
        "summary-failed",
        "<b>A title</b> " + "that goes on " * 20,
        "<b>A detail</b> " + "that goes on " * 200,
        [bridge._action("summarize-again"), bridge._action("open-log-folder")],
    )
    wait_until(lambda: banner.width() == window.minimumWidth(), "laid out at the smallest size")
    checked: list[str] = []
    for screen in ("summary", "extract", "batch", "config"):
        _ = window.setProperty("activeScreen", screen)
        _ = window.grabWindow()
        texts = [i for i in _items_under(banner) if i.inherits("QQuickText")]
        content = [t for t in texts if "<b>" in _property(t, "text")]
        assert banner.isVisible(), screen
        assert _inside(banner, window), screen
        assert [_text_format(text) for text in content] == [_PLAIN, _PLAIN]
        buttons = [i for i in _items_under(banner) if i.inherits("QQuickAbstractButton")]
        assert [_property(b, "text") for b in buttons if b.isVisible()] == [
            "Summarize again",
            "Open the log folder",
            "Dismiss",
        ]
        assert all(_inside(button, window) for button in buttons), screen
        assert banner.height() < window.height() / 3, screen
        checked.append(screen)
    _LOG.info("screens checked: %d", len(checked))
    bridge.dismissIssue()
    assert (before, len(checked), banner.isVisible()) == (False, 4, False)


def _items_under(root: QQuickItem) -> Iterator[QQuickItem]:
    for child in root.childItems():
        yield child
        yield from _items_under(child)


class _RecordingBridge(ConsoleBridge):
    """A bridge whose action slots only write down that they were called, and with what."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, ...]] = []

    @Slot(str)
    @override
    def beginDownload(self, model_id: str) -> None:
        self.calls.append(("beginDownload", model_id))

    @Slot(str)
    @override
    def selectModel(self, key: str) -> None:
        self.calls.append(("selectModel", key))

    @Slot(str)
    @override
    def setModelsDir(self, url: str) -> None:
        self.calls.append(("setModelsDir", url))

    @Slot()
    @override
    def summarize(self) -> None:
        self.calls.append(("summarize",))

    @Slot()
    @override
    def openLogFolder(self) -> None:
        self.calls.append(("openLogFolder",))

    @Slot(str, result=str)
    @Slot(str, str, result=str)
    @override
    def beginSave(self, fmt: str, what: str = "") -> str:
        """As with a summary on show: without one no dialog opens."""
        return f"file:///summary.{fmt}"


def _evaluate(scope: QObject, expression: str) -> object:
    evaluated = QQmlExpression(QQmlEngine.contextForObject(scope), scope, expression)
    value, _undefined = cast("tuple[object, bool]", evaluated.evaluate())
    assert not evaluated.hasError(), evaluated.error().toString()
    return value


# What each action does: the slot it reaches with "ARG", the screen or the dialog it opens.
_DISPATCH: dict[str, tuple[str, ...]] = {
    "choose-file": ("dialog", "summary", "openDialog"),
    "save-elsewhere": ("dialog", "summary", "saveDialog"),
    "choose-folder": ("dialog", "batch", "folderDialog"),
    "choose-model": ("screen", "config"),
    "open-config": ("screen", "config"),
    "download-model": ("beginDownload", "ARG"),
    "retry-download": ("beginDownload", "ARG"),
    "repair-model": ("beginDownload", "ARG"),
    "use-model": ("selectModel", "ARG"),
    "summarize-again": ("summarize",),
    "open-log-folder": ("openLogFolder",),
    "use-default-folder": ("setModelsDir", ""),
    "use-previous-folder": ("setModelsDir", "ARG"),
}


def test_issue_actions_dispatch(qapp: QGuiApplication) -> None:
    """Every action the table offers reaches its slot, its screen or its dialog.

    Mutation caught: an action id added in Python that ``Main.qml`` does not
    know, so its button does nothing.
    """
    bridge = _RecordingBridge()
    engine, used = create_engine(qapp, bridge=bridge)
    assert used is bridge
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    summary = _summary_screen(window)
    scopes: dict[str, QObject] = {
        "openDialog": summary.childItems()[0],
        "saveDialog": summary.childItems()[0],
        "folderDialog": window,
    }
    dispatched: list[str] = []
    for action in ISSUE_ACTION_LABELS:
        bridge.calls.clear()
        _ = window.setProperty("activeScreen", "batch")
        assert _evaluate(window, f'runIssueAction("{action}", "ARG")') is True, action
        screen = _property(window, "activeScreen")
        match _DISPATCH[action]:
            case ("dialog", expected, dialog):
                assert _evaluate(scopes[dialog], f"{dialog}.visible") is True, action
                assert (screen, bridge.calls) == (expected, [])
                _ = _evaluate(scopes[dialog], f"{dialog}.close()")
            case ("screen", expected):
                assert (screen, bridge.calls) == (expected, [])
            case call:
                assert bridge.calls == [call], action
        dispatched.append(action)
    _LOG.info("ids dispatched=%d", len(dispatched))
    assert len(dispatched) == len(_DISPATCH) == 13
    assert _evaluate(window, 'runIssueAction("no-such-action", "")') is False
    shiboken6.delete(engine)


def test_banner_buttons_run_their_actions(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """A click on the banner's button carries out its action, and Dismiss ends the problem."""
    _, bridge, window = console
    bridge._post_issue("gpu-fallback", {"reason": "fallback_load"})
    _ = window.grabWindow()
    for name in ("issueAction_open-config", "issueDismiss"):
        (button,) = [i for i in _items_under(_banner(window)) if i.objectName() == name]
        center = button.mapToScene(button.boundingRect().center()).toPoint()
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, center)
        if name != "issueDismiss":
            assert _property(window, "activeScreen") == "config"
            assert bridge.property("issue") != {}
    assert bridge.property("issue") == {}


@pytest.mark.parametrize("opened_from", ["config", "summary"])
@pytest.mark.parametrize(
    ("kind", "shown"),
    [
        ("model-refused", "modelRowSelect"),
        ("model-out-of-memory", "modelRowSelect"),
        ("gpu-fallback", "graphicsMode_automatic"),
    ],
)
def test_a_problem_that_leads_to_config_shows_the_place(
    qapp: QGuiApplication,
    models_root: ModelsRoot,
    kind: str,
    shown: str,
    opened_from: str,
) -> None:
    """In the smallest window, with Config open or not, the control is in sight with the keyboard.

    Mutation caught: a button that only opens the screen it is pressed on.
    """
    entries = [model_entry("test-model-a"), model_entry("test-model-b", seed=1)]
    models_root.use_catalog(*entries)
    _ = seed_models(models_root, verified=entries)
    facts = {"model-refused": {"message": "No."}, "model-out-of-memory": {"name": "It"}}
    engine, bridge = create_engine(qapp, bridge=make_bridge(FakeFactory()))
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    window.resize(1000, 520)
    window.requestActivate()
    _ = window.setProperty("activeScreen", opened_from)
    bridge._post_issue(kind, facts.get(kind, {"reason": "fallback_load"}))
    _ = window.grabWindow()
    actions = cast("dict[str, list[dict[str, str]]]", bridge.property("issue"))["actions"]
    offered = f"issueAction_{actions[0]['id']}"
    (button,) = [i for i in _items(window) if i.objectName() == offered]
    center = button.mapToScene(button.boundingRect().center()).toPoint()
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=center)
    _spin(50)
    _ = window.grabWindow()
    held = window.activeFocusItem()
    assert held is not None
    (config,) = [i for i in _items(window) if i.objectName() == "configScreen"]
    place = held.mapRectToScene(held.boundingRect())
    sight = config.mapRectToScene(config.boundingRect())
    names = {held.objectName(), held.parentItem().objectName()}
    seen = (_property(window, "activeScreen"), sight.contains(place), held.isVisible())
    _LOG.info("%s: %s at %s in %s", kind, names, place, sight)
    shiboken6.delete(engine)

    assert shown in names
    assert seen == ("config", True, True)


@pytest.mark.parametrize(
    ("failed", "offered"),
    [
        (("test-model-a",), "test-model-b"),
        (("test-model-b",), "test-model-a"),
        (("test-model-b", "test-model-a"), "test-model-a"),
    ],
)
def test_choose_a_model_offers_one_that_has_not_just_failed(
    qapp: QGuiApplication, models_root: ModelsRoot, failed: tuple[str, ...], offered: str
) -> None:
    """The model that did not load is offered only when no other can be selected.

    Mutation caught: the first Select of the list, which loads the failed one again.
    """
    entries = [model_entry("test-model-a"), model_entry("test-model-b", seed=1)]
    models_root.use_catalog(*entries)
    _ = seed_models(models_root, verified=entries)
    _save_active(failed[0])
    factory = FakeFactory()
    factory.error = RuntimeError("no")
    engine, bridge = create_engine(qapp, bridge=make_bridge(factory))
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    window.requestActivate()
    for key in failed[1:]:
        bridge.selectModel(key)
    assert _evaluate(window, 'runIssueAction("choose-model", "")') is True
    _spin(50)
    held = window.activeFocusItem()
    place = (held.objectName(), _property(held.parentItem(), "rowKey"))
    shiboken6.delete(engine)
    assert factory.builds == list(failed)
    assert place == ("modelRowSelect", offered)


def _batch_screen(window: QQuickWindow) -> QQuickItem:
    (screen,) = [item for item in _items(window) if item.property("outDir") is not None]
    return screen


def _summary_screen(window: QQuickWindow) -> QQuickItem:
    (screen,) = [item for item in _items(window) if item.objectName() == "summaryScreen"]
    return screen


# Asked for by class name: after walks that read each item's ``metaObject()``, an item of
# a later window has come back as a ``QMetaObject``.
_TEXT_ITEMS = ("QQuickText", "QQuickTextEdit", "QQuickTextInput")


def _shown_texts(root: QQuickItem) -> list[str]:
    """Every text under ``root`` that is on show."""
    return [
        _property(item, "text")
        for item in _items_under(root)
        if any(item.inherits(name) for name in _TEXT_ITEMS)
        and item.isVisible()
        and _property(item, "text")
    ]


def test_file_filters_derive_from_registry(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The open dialog and both lines of the drop zone name every format the app reads.

    Mutation caught: a hard-coded filter or line without ``.text``.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    extensions = sorted(document_parser.SUPPORTED_EXTENSION_SET)
    filters = str(_evaluate(screen.childItems()[0], "openDialog.nameFilters.join('|')"))
    lines = [text for text in _shown_texts(screen) if "DOCX" in text]
    _LOG.info("extensions=%d filters=%s lines=%s", len(extensions), filters, lines)
    assert extensions
    assert bridge.property("supportedExtensions") == extensions
    assert set(document_parser._PARSER_LABELS) == set(extensions)
    documents, everything = filters.split("|")
    assert re.findall(r"\*(\.\w+)", documents) == extensions
    assert everything == "All files (*)"
    assert len(lines) == 2
    names = [extension.removeprefix(".").upper() for extension in extensions]
    assert [re.findall(r"\b(?:DOCX|MD|PDF|RTF|TEXT|TXT)\b", line) for line in lines] == [names] * 2


# The sign of a figure on screen.
_MINUS = "\N{MINUS SIGN}"
# What the headers and the strip once showed for every document, whatever it was.
_FAKE_METADATA = (
    "0x7F",
    "NOMINAL",
    "SOURCE · ABSTRACT",
    "UTF-8 · pypdf",
    *(f"{_MINUS}{figure}%" for figure in (96, 99, 94)),
    "0 POINTS",
    "ONLINE",
    "AIRGAPPED",
)


def test_no_fake_metadata_on_screen(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """Both screens say what each format's document really is, and nothing made up.

    Mutation caught: a literal back in a header; a chip that says PDF for every
    file; one format's encoding shown for another; the library that read it named.
    """
    _, bridge, window = console
    scanned = 0
    hits = dict.fromkeys(_FAKE_METADATA, 0)
    encoded = {".txt", ".md", ".text"}
    for suffix, write in _WRITERS.items():
        source = tmp_path / f"notes{suffix}"
        write(source)
        bridge.loadDocument(str(source))
        wait_until(lambda: _property(bridge, "docState") == "ready", f"{suffix} read")
        text = _property(bridge, "extractedText")
        size = f"{document_parser.count_words(text)} WORDS · {len(text)} CHARS"
        shown: dict[str, list[str]] = {}
        for screen in ("summary", "extract"):
            _ = window.setProperty("activeScreen", screen)
            _ = window.grabWindow()
            shown[screen] = _shown_texts(window.contentItem())
            scanned += len(shown[screen])
            for literal in _FAKE_METADATA:
                hits[literal] += sum(literal in line for line in shown[screen])
        assert suffix.removeprefix(".").upper() in shown["summary"], suffix
        assert ("1 PAGE · " if suffix == ".pdf" else "") + size in shown["summary"], suffix
        encoding = " · UTF-8" if suffix in encoded else ""
        assert f"{size}{encoding}" in shown["extract"], suffix
        library = document_parser._PARSER_LABELS[suffix]
        assert library not in "\n".join(shown["summary"] + shown["extract"]), suffix
    _LOG.info("texts scanned=%d hits=%s", scanned, hits)
    assert set(_WRITERS) == document_parser.SUPPORTED_EXTENSION_SET
    assert scanned
    assert hits == dict.fromkeys(_FAKE_METADATA, 0)


def test_headers_are_blank_without_a_document(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """With nothing read, no screen counts words, and no binding fails on the empty map."""
    _, bridge, window = console
    warnings: list[str] = []

    def handler(_mode: QtMsgType, _context: QMessageLogContext, message: str) -> None:
        warnings.append(message)

    previous = qInstallMessageHandler(handler)
    try:
        bridge.loadDocument(str(tmp_path / "gone.txt"))
        wait_until(lambda: _property(bridge, "docState") == "failed", "looked for")
        texts: list[str] = []
        for screen in ("summary", "extract"):
            _ = window.setProperty("activeScreen", screen)
            _ = window.grabWindow()
            texts += _shown_texts(window.contentItem())
        bridge.unloadDocument()
    finally:
        _ = qInstallMessageHandler(previous)
    assert texts
    assert [text for text in texts if "WORDS" in text] == []
    assert warnings == []


def _placed(item: QQuickItem) -> QRectF:
    """Where ``item`` lies in its window."""
    return item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))


# What a window can be: as small as it goes, and as it opens.
_WINDOW_SIZES = ((1000, 520), (1240, 760))
# QML's ScrollBar.AlwaysOn.
_ALWAYS_ON = 2


# The top bar's height; everything it shows lies above this line. Its badge has a dot.
_BAR_HEIGHT = 66
_DOT = 6
_SEPARATOR = "   |   "


def _bar(window: QQuickWindow) -> list[QQuickItem]:
    """Everything on show in the top bar, laid out."""
    _ = window.grabWindow()
    return [
        item
        for item in _items(window)
        if item.isVisible()
        and 0 < item.height() <= _BAR_HEIGHT
        and _placed(item).bottom() <= _BAR_HEIGHT
    ]


def _bar_texts(window: QQuickWindow) -> list[QQuickItem]:
    """The top bar's texts left to right, without the lines between them.

    The app's name, the version, the badge, then the model and where it runs
    where they are known, its state, and the theme button's glyph.
    """
    texts = [
        item
        for item in _bar(window)
        if item.inherits("QQuickText") and _property(item, "text").strip(" |")
    ]
    return sorted(texts, key=lambda item: _placed(item).left())


def _bar_words(window: QQuickWindow) -> list[str]:
    """What the top bar's texts say, in the order ``_bar_texts`` has them."""
    return [_property(item, "text") for item in _bar_texts(window)]


def _download(state: DownloadState, done: float, total: float) -> DownloadInfo:
    """A model file's map: its state and how many of its bytes are done."""
    info = idle_download_info(state=state, model_id="m", name="M", bytes_total=total)
    info["bytesDone"] = done
    return info


def test_topbar_identity(qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    """The version is the package's own, and each of the six model states has its own word.

    Mutation caught: a version written into the bar; one word for two states.
    """
    monkeypatch.setattr(bridge_mod, "__version__", "9.9.9")
    engine, bridge = create_engine(qapp)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    words: dict[str, str] = {}
    try:

        def look() -> None:
            words[_property(bridge, "modelState")] = _bar_words(window)[-2]  # the toggle is last

        bridge._set_download_info(_download("missing", 0, 100))
        look()
        identity = _bar_words(window)
        bridge._set_download_info(_download("downloading", 42, 100))
        look()
        bridge._set_download_info(_download("verified", 0, 100))
        bridge._set_load_phase("building")
        look()
        bridge._set_load_phase("warming")
        look()
        bridge._set_load_phase("idle")
        bridge._set_load_error(("load-failed", "no"))
        look()
        bridge._set_load_error(None)
        bridge._set_summarizer(_FakeSummarizer())
        look()
    finally:
        shiboken6.delete(engine)
    _LOG.info("%d states: %s, identity %s", len(words), words, identity)
    assert "ABSTRACT CONSOLE · v9.9.9" in identity
    assert words == {
        "missing": "NO MODEL",
        "downloading": "DOWNLOADING 42%",
        "loading": "LOADING",
        "preparing": "PREPARING",
        "failed": "LOAD FAILED",
        "ready": "READY",
    }


@pytest.mark.parametrize(
    ("state", "done", "total", "word"),
    [
        ("downloading", 0, 100, "DOWNLOADING 0%"),
        ("downloading", 100, 100, "DOWNLOADING 100%"),
        ("downloading", 0, 0, "DOWNLOADING"),
        ("verifying", 30, 100, "LOADING 30%"),
        ("importing", 71.6, 100, "LOADING 72%"),
        # Every byte is read, and the model still has to be built.
        ("verifying", 100, 100, "LOADING"),
        # The file waits for its turn: nothing is being read.
        ("verifying", 0, 100, "LOADING"),
    ],
)
def test_the_state_counts_only_bytes_that_move(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    state: DownloadState,
    done: float,
    total: float,
    word: str,
) -> None:
    """A download and a file being read tell how far they are, and nothing else does.

    Mutation caught: "NaN%" of an unknown size; "LOADING 100%" while the model is built.
    """
    _, bridge, window = console
    bridge._set_download_info(_download(state, done, total))
    assert _bar_words(window)[-2] == word


_IDLE_BADGE = "OFFLINE · LOCAL CORE"
_NETWORK_BADGE = "MODEL DOWNLOAD · NETWORK"
# How a transfer ends: it fails, the user cancels it, it breaks, or the file arrives.
_ENDINGS: dict[str, Exception | None] = {
    "fails": AcquisitionError("network"),
    "cancelled": AcquisitionCancelledError(),
    "breaks": ValueError("broken"),
    "arrives": None,
}


class _HeldDownload:
    """A download held before it connects and again in a retry's wait, half the file done."""

    def __init__(self, models_root: ModelsRoot, ending: str) -> None:
        self._root: ModelsRoot = models_root
        self._error: Exception | None = _ENDINGS[ending]
        self.connecting: threading.Event = threading.Event()
        self.waiting: threading.Event = threading.Event()
        self.go_on: threading.Event = threading.Event()
        self.end: threading.Event = threading.Event()

    def __call__(
        self,
        entry: ModelConfig,
        _models_dir: Path,
        *,
        on_progress: Callable[[TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        del should_cancel
        self.connecting.set()
        assert self.go_on.wait(WAIT_S)
        size = entry.size_bytes
        on_progress(TransferProgress(size // 2, size, 0.0, None, 2, 8.0))
        self.waiting.set()
        assert self.end.wait(WAIT_S)
        if self._error is not None:
            raise self._error
        return self._root.write_verified(entry)

    def let_go(self) -> None:
        self.go_on.set()
        self.end.set()


def _networked(bridge: ConsoleBridge) -> bool:
    return cast("bool", bridge.property("networkActive"))


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("ending", list(_ENDINGS))
def test_the_badge_names_the_network_while_a_transfer_runs(
    qapp: QGuiApplication, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    """From before the first connection until the worker is back, a retry's wait included.

    The badge says so and holds still; then it is offline again and breathes.
    Mutation caught: the badge offline during a transfer; the network still named
    after one that failed, was cancelled or broke.
    """
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    download = _HeldDownload(models_root, ending)
    monkeypatch.setattr(bridge_mod, "download", download)
    bridge = make_bridge(GatedFactory(), synchronous=False)
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    badges: list[str] = []
    pulses: list[bool] = []

    def look() -> None:
        badges.append(_bar_words(window)[2])
        (dot,) = [item for item in _bar(window) if item.width() == item.height() == _DOT]
        _spin(120)  # so that a pulse is on its way
        pulses.append(cast("float", dot.property("opacity")) != 1)

    changes: list[bool] = []
    try:
        wait_until(lambda: _allowed(bridge), "the model can be downloaded")
        look()
        _ = bridge.networkActiveChanged.connect(lambda: changes.append(_networked(bridge)))
        bridge.beginDownload(entry.id)
        assert download.connecting.wait(WAIT_S)
        look()
        download.go_on.set()
        assert download.waiting.wait(WAIT_S)
        wait_until(lambda: "50%" in _bar_words(window)[-2], "the wait shown")
        look()
        download.end.set()
        wait_until(lambda: bridge._acq is None, "the worker is back")
        look()
        wait_until(lambda: not bridge.property("busy"), "settled")
        bridge._set_network_active(active=False)  # nothing changes, so nothing is told
    finally:
        download.let_go()
        wait_until(lambda: bridge._acq is None, "ended")
        shiboken6.delete(engine)
    _LOG.info("%s: badges %s, breathing %s, changes %s", ending, badges, pulses, changes)
    assert badges == [_IDLE_BADGE, _NETWORK_BADGE, _NETWORK_BADGE, _IDLE_BADGE]
    assert not re.search("air.?gapped|offline", _NETWORK_BADGE, re.IGNORECASE)
    assert pulses == [True, False, False, True]
    assert changes == [True, False]


def _allowed(bridge: ConsoleBridge) -> bool:
    return bool(cast("dict[str, object]", bridge.property("downloadInfo"))["allowed"])


def test_the_bar_claims_no_card_before_a_model_runs_on_it(
    qapp: QGuiApplication, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a card and no model yet the bar names neither the card nor the processor.

    Once the model runs, it names the card and the layers on it. Mutation
    caught: the processor named while the card warms up; a line with nothing before it.
    """
    bars: list[list[str]] = []
    bridge = make_bridge(GatedFactory(), report=_GPU_MACHINE)
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)

    def look(_model: GatedModel | None = None) -> None:
        lines = sum(_property(item, "text") == _SEPARATOR for item in _bar(window))
        bars.append([*_bar_words(window)[3:-1], str(lines)])

    monkeypatch.setattr(GatedModel, "warm_up", look)
    try:
        look()
        _ = models_root.install_verified()
        bridge.checkModel()
        name = _property(bridge, "modelName").upper()
        look()
        compute = cast("dict[str, object]", bridge.property("compute"))
    finally:
        shiboken6.delete(engine)
    layers = f"{compute['layersOnGpu']}/{compute['layersTotal']}"
    _LOG.info("without a model, warming up, ready: %s", bars)
    assert bars == [
        ["NO MODEL", "0"],
        [name, "PREPARING", "1"],
        [name, f"GPU · Test GPU A · {layers} LAYERS", "READY", "2"],
    ]


_MODEL = "Mill 4B Instruct 2507"
# A model file's and a card's name as long as they come.
_LONG_MODEL = "a-local-model-with-a-very-long-file-name-instruct-Q4_K_M"
_LONG_CARD = "Example Graphics Accelerator 9999 Ti OEM"


@pytest.mark.parametrize(("width", "height"), _WINDOW_SIZES)
@pytest.mark.parametrize("names", ["longest", "short"])
def test_the_top_bar_never_runs_into_itself(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    width: int,
    height: int,
    names: str,
) -> None:
    """The model's and the card's name give way; version, badge and state are always whole.

    Of the compute text the middle goes, so "GPU" and the layer count stay.
    Mutation caught: texts drawn over one another, or a button pushed out of the
    window; a shortened state; names shortened with room to spare.
    """
    _, bridge, window = console
    longest = names == "longest"
    window.resize(width, height)
    record = build_model_record(Path("m.gguf"), None)
    bridge._active = dataclasses.replace(record, name=_LONG_MODEL if longest else _MODEL)
    bridge._publish_active()
    if longest:
        card = dataclasses.replace(_GPU_MACHINE.gpus[0], description=_LONG_CARD)
        plan = hardware.plan_from_layers(100, 8, request="auto", reason=hardware.REASON_GPU_FULL)
        bridge._loaded_plan = dataclasses.replace(
            plan, device=card, layers_on_gpu=100, layers_total=100
        )
        bridge._set_download_info(_download("downloading", 100, 100))
        bridge._set_network_active(active=True)
    else:
        bridge._set_summarizer(_FakeSummarizer())
        bridge._keep_report(fake_report(16 * 2**30))
    bridge.computeChanged.emit()
    wait_until(lambda: window.contentItem().width() == width, "laid out")

    texts = _bar_texts(window)
    places = [_placed(item) for item in texts]
    cut = [_property(item, "text") for item in texts if item.property("truncated")]
    lines = [_placed(item) for item in _bar(window) if _property(item, "text") == _SEPARATOR]
    spans = [(round(at.left()), round(at.right())) for at in places]
    _LOG.info("%d wide: %s at %s, cut short: %s", width, _bar_words(window), spans, cut)
    everything = places + lines
    assert [
        (one, other)
        for one, other in itertools.combinations(everything, 2)
        if one.intersects(other) and one.intersected(other).width() > 0.01
    ] == []
    assert all(at.left() >= 22 and at.right() <= width - 22 for at in everything)
    if not longest:
        assert cut == []
        return
    assert [_property(item, "text") for item in texts[3:-2]] == [
        _LONG_MODEL.upper(),
        f"GPU · {_LONG_CARD} · 100/100 LAYERS",
    ]
    assert set(cut) <= {_property(item, "text") for item in texts[3:-2]}
    compute = texts[4]
    drawn = QFontMetricsF(cast("QFont", compute.property("font"))).elidedText(
        _property(compute, "text"),
        Qt.TextElideMode(cast("int", _evaluate(compute, "elide"))),
        compute.width(),
    )
    _LOG.info("the compute text as drawn: %s", drawn)
    assert drawn.startswith("GPU · ")
    assert drawn.endswith(" 100/100 LAYERS")
    assert texts[3].width() > 40  # some of the model's name is left


@pytest.mark.parametrize(("width", "height"), _WINDOW_SIZES)
def test_no_text_runs_under_a_scroll_bar_that_is_always_there(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], width: int, height: int
) -> None:
    """Every text of a scroll area ends before the bar drawn over that area.

    Mutation caught: a line as wide as its list, whose last letters lie under the bar.
    """
    _, bridge, window = console
    window.resize(width, height)
    hold_document(bridge, "mill.txt", "\n".join(["The wheel of the old mill turned. " * 12] * 40))
    wait_until(lambda: window.contentItem().width() == width, "laid out")
    checked: dict[str, int] = {}
    under: list[str] = []
    for screen in ("summary", "extract", "batch", "config"):
        _ = window.setProperty("activeScreen", screen)
        _ = window.grabWindow()
        for bar in [i for i in _items(window) if i.inherits("QQuickScrollBar") and i.isVisible()]:
            if _evaluate(bar, "policy") != _ALWAYS_ON:
                continue
            texts = [
                item
                for item in _items_under(bar.parentItem())
                if any(item.inherits(name) for name in _TEXT_ITEMS)
            ]
            checked[screen] = checked.get(screen, 0) + len(texts)
            under += [
                f"{screen}: {_property(item, 'text')[:20]} by {overlap.width():.0f} px"
                for item in texts
                if (overlap := _placed(item).intersected(_placed(bar))).isValid()
            ]
    _LOG.info("%dx%d: texts beside a bar %s, under it %s", width, height, checked, under)
    assert checked.get("extract")
    assert under == []


def _button(root: QQuickItem, *labels: str) -> QQuickItem:
    """The one button under ``root`` with one of ``labels``."""
    (button,) = [
        item
        for item in _items_under(root)
        if item.inherits("QQuickButton") and _property(item, "text") in labels
    ]
    return button


@pytest.mark.usefixtures("roomy_pool")
def test_preparing_offers_no_stop(
    qapp: QGuiApplication,
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """While the graphics card warms up a new document waits, and no Stop pretends to end that.

    The summary starts in the turn that makes the model ready. Mutation caught:
    Stop shown for every waiting summary.
    """
    gate, warming = threading.Event(), threading.Event()

    def warm_up(_model: GatedModel) -> None:
        warming.set()
        assert gate.wait(WAIT_S)

    monkeypatch.setattr(GatedModel, "warm_up", warm_up)
    _ = models_root.install_verified()
    document = tmp_path / "doc.txt"
    _ = document.write_text("A river mill.", encoding="utf-8")
    factory = GatedFactory()
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    _ = window.setProperty("activeScreen", "summary")
    try:
        wait_until(lambda: _property(bridge, "modelState") == "preparing", "preparing")
        assert warming.wait(WAIT_S)
        bridge.loadDocument(str(document))
        wait_until(lambda: _property(bridge, "docState") == "ready", "read")
        stop = _button(_summary_screen(window), "Stop", "Stopping…")
        waiting = (
            _property(bridge, "modelState"),
            _property(bridge, "summaryState"),
            _progress(bridge)["reason"],
        )
        shown = stop.isVisible()
        factory.models[0].let_go.clear()
        gate.set()
        wait_until(lambda: _property(bridge, "modelState") == "ready", "ready")
        started = (_property(bridge, "summaryState"), stop.isVisible())
        factory.models[0].let_go.set()
        wait_until(lambda: _property(bridge, "summaryState") == "done", "summarized")
    finally:
        gate.set()
        shiboken6.delete(engine)
    _LOG.info("stop visible=%s, waiting=%s, at ready=%s", shown, waiting, started)
    assert waiting == ("preparing", "queued", "model-loading")
    assert (shown, started) == (False, ("running", True))


def test_copy_and_save_disabled_without_summary(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """Whether a summary can start is told on every change of what it hangs on.

    Summarize follows it on screen, and Copy and Save stay off with nothing to
    copy or save. Mutation caught: ``canSummarize`` that one of its inputs moves
    without a word.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge)
    told: list[bool] = []
    _ = bridge.busyChanged.connect(
        lambda: told.append(cast("bool", bridge.property("canSummarize")))
    )
    changes: list[tuple[str, Callable[[], None], bool]] = [
        ("model", lambda: bridge._set_summarizer(_FakeSummarizer()), True),
        ("slot", lambda: bridge._claim_slot("batch"), False),
        ("slot freed", bridge._release_slot, True),
        ("summary state", lambda: bridge._set_summary_state("stopping"), False),
        ("summary state back", lambda: bridge._set_summary_state("stopped"), True),
        ("document", lambda: bridge._set_doc_state("extracting"), False),
    ]
    seen: dict[str, tuple[list[bool], bool]] = {}
    for name, change, _ in changes:
        told.clear()
        change()
        seen[name] = (told[-1:], _button(screen, "Summarize").isEnabled())
        assert not _button(screen, "Copy").isEnabled(), name
        assert not _button(screen, "Save Summary").isEnabled(), name
    _LOG.info("told and shown: %s", seen)
    assert seen == {name: ([expected], expected) for name, _, expected in changes}


def test_process_all_reads_model_state(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """Process All is on exactly while a model is ready, and no binding reads a missing name.

    Mutation caught: the button left on the property that went away.
    """
    _, bridge, window = console
    warnings: list[str] = []

    def handler(_mode: QtMsgType, _context: QMessageLogContext, message: str) -> None:
        warnings.append(message)

    previous = qInstallMessageHandler(handler)
    try:
        _ = window.setProperty("activeScreen", "batch")
        batch = _batch_screen(window)
        _ = (tmp_path / "a.txt").write_text("text", encoding="utf-8")
        _ = _evaluate(batch, f"chooseFolder({json.dumps(str(tmp_path))})")
        wait_until(lambda: not bridge._active_workers, "the folder read")
        button = _button(batch, "Process All")
        shown = {_property(bridge, "modelState"): button.isEnabled()}
        bridge._set_summarizer(_FakeSummarizer())
        shown[_property(bridge, "modelState")] = button.isEnabled()
        bridge._set_summarizer(None)
        back = button.isEnabled()
    finally:
        _ = qInstallMessageHandler(previous)
    _LOG.info("enabled by model state: %s, warnings: %s", shown, warnings)
    assert (shown.pop("ready"), list(shown.values()), back) == (True, [False], False)
    assert warnings == []


@pytest.fixture
def reporting(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> Iterator[tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem]]:
    """The Summary screen while a summary runs, whose worker reports what the test says."""
    _, bridge, window = console
    model, clock = ReportingModel(), FakeClock()
    bridge._clock = clock
    bridge._wall_clock = lambda: 1000.0
    bridge._set_summarizer(model)
    hold_document(bridge)
    _ = window.setProperty("activeScreen", "summary")
    bridge.summarize()
    yield bridge, model, clock, _summary_screen(window)
    _finish(bridge, model)


def _finish(bridge: ConsoleBridge, model: ReportingModel) -> None:
    """End the running call, if one runs, and wait for its result."""
    if bridge.property("busy"):
        model.finish()
    wait_until(lambda: not bridge.property("busy"), "ended")


def _text_item(screen: QQuickItem, name: str) -> QQuickItem:
    (item,) = [item for item in _items_under(screen) if item.objectName() == name]
    return item


def _said(screen: QQuickItem, name: str) -> str:
    """The words of the text called ``name``; nothing while it is hidden."""
    item = _text_item(screen, name)
    return _property(item, "text") if item.isVisible() else ""


def test_progress_through_production_path(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """The worker's reports reach the pane on the GUI thread, at most four times a second.

    Forty reports, 50 ms apart, of five steps that grow to six. Mutation caught:
    every report passed on; an estimate before a step has finished.
    """
    bridge, model, clock, screen = reporting
    told: list[tuple[float, dict[str, object]]] = []
    _ = bridge.summaryProgressChanged.connect(lambda: told.append((clock.now, _progress(bridge))))
    for tick in range(1, 41):
        clock.now = 100.0 + tick / 20
        stage = "writing" if tick % 2 else "reading"
        model.report(SummaryProgress(stage, min(tick // 7, 5), 5 if tick < 20 else 6))
    words = _said(screen, "progressText")

    times = [at for at, _ in told]
    rate = max(sum(first <= at < first + 1 for at in times) for first in times)
    _LOG.info("emissions=%d of 40 reports, most in one second=%d, %r", len(told), rate, words)
    assert rate <= 4
    assert {shown["steps"] for _, shown in told} == {5, 6}
    assert all((shown["etaSec"] == -1) is (shown["step"] == 0) for _, shown in told)
    assert "part 6 of 6" in words
    assert clock.readers == {threading.get_ident()}


def test_the_pane_says_what_a_running_summary_does(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """Each stage has its words; a part needs a second step, an estimate a finished one.

    Mutation caught: "part 1 of 1"; an estimate still shown for a summary told to stop.
    """
    bridge, model, clock, screen = reporting
    seen = [_said(screen, "progressText")]
    # One a minute: the stage, the steps finished and the steps planned.
    for report in (
        SummaryProgress("reading", 0, 1),
        SummaryProgress("writing", 0, 1),
        SummaryProgress("fallback", 1, 2),
        SummaryProgress("reading", 1, 12),
        SummaryProgress("combining", 11, 12),
    ):
        clock.now += 60
        model.report(report)
        seen.append(_said(screen, "progressText"))
    bridge.cancelSummarize()
    seen.append(_said(screen, "progressText"))
    timed = _said(screen, "elapsedText")
    _finish(bridge, model)
    seen.append(_said(screen, "progressText"))

    assert (seen, timed) == (
        [
            "Starting the summary",
            "Reading the document",
            "Writing the summary",
            "Writing a plain summary · part 2 of 2 · about 3 min left",
            "Reading the document · part 2 of 12 · about 33 min left",
            "Putting the summary together · part 12 of 12 · less than a minute left",
            "Stopping the summary",
            "",
        ],
        "",
    )


def test_progress_times_in_words(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """Seconds left and seconds passed, from none to more than an hour."""
    scope = reporting[3].childItems()[0]
    left = {sec: _evaluate(scope, f"screen.leftText({sec})") for sec in (-1, 0, 59, 60, 3599, 4500)}
    passed = {
        sec: _evaluate(scope, f"screen.elapsedText({sec})")
        for sec in (-5, 0, 59.9, 60, 3599, 3600, 3840)
    }
    assert left == {
        -1: "",
        0: "less than a minute left",
        59: "less than a minute left",
        60: "about 1 min left",
        3599: "about 1 h left",
        4500: "about 1 h 15 min left",
    }
    assert passed == {
        -5: "0 s elapsed",
        0: "0 s elapsed",
        59.9: "59 s elapsed",
        60: "1 min 0 s elapsed",
        3599: "59 min 59 s elapsed",
        3600: "1 h elapsed",
        3840: "1 h 4 min elapsed",
    }


def test_the_elapsed_time_ticks_only_while_it_is_on_show(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """Mutation caught: a timer that runs behind another screen, or after the summary."""
    window = console[2]
    bridge, model, _, screen = reporting
    timer = screen.findChild(QObject, "elapsedTimer")
    assert timer is not None
    ticks = {"runs": timer.property("running")}
    _ = window.setProperty("activeScreen", "batch")
    ticks["behind"] = timer.property("running")
    _ = window.setProperty("activeScreen", "summary")
    ticks["back"] = timer.property("running")
    # The summary started at 1000 s on the wall clock.
    assert _text_item(screen, "elapsedText").setProperty("now", 1_065_000.0)
    words = _said(screen, "elapsedText")
    _finish(bridge, model)
    ticks["done"] = timer.property("running")
    assert ticks == {"runs": True, "behind": False, "back": True, "done": False}
    assert words == "1 min 5 s elapsed"


def test_a_running_summary_hides_the_one_before_it(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """Its points can be neither read, clicked nor reached with Tab until the new one is there.

    Mutation caught: the old points only made transparent, so a click still traces one.
    """
    bridge, model, _, screen = reporting
    _finish(bridge, model)
    seen = ["a point" in _shown_texts(screen)]
    bridge.regenerate()
    seen.append("a point" in _shown_texts(screen))
    _finish(bridge, model)
    seen.append("a point" in _shown_texts(screen))
    assert seen == [True, False, True]


@pytest.mark.usefixtures("roomy_pool")
def test_a_document_being_read_is_named(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """While its text is extracted the drop zone names the file, as it is and cut to fit.

    Mutation caught: a file name read as markup; the invitation to drop one left up.
    """
    _, bridge, window = console
    screen = _summary_screen(window)
    gate = threading.Event()
    extract = document_parser.extract

    def held(path: str) -> document_parser.Extraction:
        assert gate.wait(WAIT_S)
        return extract(path)

    monkeypatch.setattr(document_parser, "extract", held)
    name = "<b>" + "notes" * 60 + ".txt"
    invitation = "Drop a document to summarize"
    seen = [(_said(screen, "extractingText"), invitation in _shown_texts(screen))]
    bridge.loadDocument(str(tmp_path / name))
    line = _text_item(screen, "extractingText")
    seen.append((_said(screen, "extractingText"), invitation in _shown_texts(screen)))
    _ = window.grabWindow()  # lays the line out
    fits = (_text_format(line), line.height() < 100, line.property("truncated"))
    gate.set()
    wait_until(lambda: _property(bridge, "docState") == "failed", "read")
    seen.append((_said(screen, "extractingText"), invitation in _shown_texts(screen)))
    assert seen == [("", True), (f"Extracting text from {name}…", False), ("", True)]
    assert fits == (_PLAIN, True, True)


# The document behind each summary below: twelve sentences, one for each point to quote.
_MILL = [f"In year {n} the miller dressed stone number {n} by hand." for n in range(1, 13)]
_MILL_TEXT = " ".join(_MILL)
_MILL_WORDS = document_parser.count_words(_MILL_TEXT)
_PLAIN_TEXT = "The mill by the river ground corn for the whole valley. "


def _filled(start: str, chars: int) -> str:
    """``start`` and enough plain sentences after it to be ``chars`` long."""
    return (start + " " + _PLAIN_TEXT * (chars // len(_PLAIN_TEXT) + 1))[:chars].rstrip()


def _mill_point(number: int, chars: int, *, cited: bool = True) -> SummaryPoint:
    """Point ``number``, ``chars`` long, which quotes the document's sentence of that number."""
    quote = _MILL[number - 1]
    start = _MILL_TEXT.index(quote)
    text = _filled(f"Finding {number}.", chars)
    return SummaryPoint(text, SourceSpan(start, start + len(quote), quote, 1.0) if cited else None)


def _plain_result(
    summary_type: str, text: str, *, degraded: bool = False, cut_short: bool = False
) -> StructuredSummary:
    """A summary that is one text: a Brief one, or one whose every part gave no points."""
    return StructuredSummary(
        summary_type,
        text,
        [],
        None,
        text,
        parts_total=2,
        parts_failed=2 if degraded else 0,
        cut_short=cut_short,
        degraded_reason="all_parts" if degraded else None,
    )


def _mill_summary(kind: str, chars: int = 600) -> StructuredSummary:
    """A summary of the mill document whose lead and points are ``chars`` long."""
    if kind == "degraded":
        return _plain_result("detailed", _filled("Finding 0.", 4000), degraded=True)
    if kind == "brief":
        return _plain_result("brief", _filled("Finding 0.", chars))
    if kind == "detailed":
        points = [_mill_point(number, chars) for number in range(1, 8)]
        return model_manager._make_structured(
            "detailed", _filled("Finding 0.", chars), points, None
        )
    sections = {
        name: [_mill_point(3 * nth + number, chars) for number in (1, 2, 3)]
        for nth, name in enumerate(("PURPOSE", "METHOD", "RESULTS", "CONCLUSIONS"))
    }
    return model_manager._make_structured("structured", None, [], sections)


def _clip(item: QQuickItem) -> QRectF:
    """The part of ``item``'s place in the window that nothing above it cuts off."""
    seen = _placed(item)
    # The window's root item has no parent: the binding says QQuickItem, Qt says None.
    parent = cast("QQuickItem | None", item.parentItem())
    while parent is not None:
        if parent.clip():
            seen = seen.intersected(_placed(parent))
        parent = parent.parentItem()
    return seen


def _findings(screen: QQuickItem) -> list[QQuickItem]:
    """The texts on show of the mill summary's lead and points, from the top."""
    texts = [
        item
        for item in _items_under(screen)
        if item.inherits("QQuickText")
        and item.isVisible()
        and _property(item, "text").startswith("Finding ")
    ]
    return sorted(texts, key=lambda item: _placed(item).y())


def _scroll_area(item: QQuickItem) -> QQuickItem | None:
    """The scroll area ``item`` is in, when that has more to show than fits."""
    parent = cast("QQuickItem | None", item.parentItem())
    while parent is not None:
        if parent.inherits("QQuickFlickable"):
            taller = cast("float", parent.property("contentHeight")) > parent.height()
            return parent if taller else None
        parent = parent.parentItem()
    return None


@pytest.mark.parametrize(("width", "height"), _WINDOW_SIZES)
@pytest.mark.parametrize("kind", ["degraded", "detailed", "structured"])
def test_long_summary_never_covers_footer(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    kind: str,
    width: int,
    height: int,
) -> None:
    """However long the summary, its footer stays whole and clear, and all of it can be read.

    Lead and points scroll as one, down to the last line, and end before the bar.
    Mutation caught: the lead outside the scroll area; sections that do not scroll.
    """
    _, bridge, window = console
    window.resize(width, height)
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    wait_until(lambda: window.contentItem().width() == width, "laid out")
    show_summary(bridge, _mill_summary(kind))
    bridge.dismissIssue()
    _ = window.grabWindow()

    texts = _findings(screen)
    buttons = [_button(screen, "Copy"), _button(screen, "Summarize", "Regenerate")]
    buttons.append(_button(screen, "Save Summary"))
    covered = [
        f"{_property(button, 'text')} by {_property(text, 'text')[:10]}"
        for button in buttons
        for text in texts
        if _placed(button).intersects(_clip(text))
    ]
    outside = [_property(button, "text") for button in buttons if not _inside(button, window)]
    _LOG.info(
        "%s at %dx%d: %d texts, covered=%s outside=%s",
        kind,
        width,
        height,
        len(texts),
        covered,
        outside,
    )
    assert len(texts) == {"degraded": 1, "detailed": 8, "structured": 12}[kind]
    assert (covered, outside) == ([], [])

    areas = [_scroll_area(text) for text in texts]
    area = areas[0]
    assert area is not None
    assert all(other == area for other in areas)
    bars = [i for i in area.childItems() if i.inherits("QQuickScrollBar") and i.isVisible()]
    assert len(bars) == 1
    assert not any(_placed(text).intersects(_placed(bars[0])) for text in texts)
    end = cast("float", area.property("contentHeight")) - area.height()
    assert area.setProperty("contentY", end)
    last = _placed(texts[-1])
    assert _clip(texts[-1]).bottom() == pytest.approx(last.bottom())

    show_summary(bridge, dataclasses.replace(_mill_summary(kind), language="English"))
    assert area.property("contentY") == 0


@pytest.mark.parametrize("kind", ["detailed", "structured"])
def test_every_cited_point_traces_to_its_own_source(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], kind: str
) -> None:
    """The keyboard brings each point into view and Space highlights the sentence it came from.

    At the smallest window most points start out of sight. Mutation caught: a
    section that traces only its first point; a point focused where nobody sees it.
    """
    _, bridge, window = console
    window.resize(window.minimumWidth(), window.minimumHeight())
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    summary = _mill_summary(kind, 160)
    show_summary(bridge, summary)
    _ = window.grabWindow()

    points = [*summary.points, *(p for pts in (summary.sections or {}).values() for p in pts)]
    unseen: list[str] = []
    traced: list[str] = []
    for text in _findings(screen)[-len(points) :]:
        said = _property(text, "text")
        targets = [
            item
            for item in _items_under(screen)
            if item.inherits("QQuickMouseArea") and _property(item, "name").endswith(said)
        ]
        assert len(targets) == 1, said[:10]
        targets[0].forceActiveFocus(Qt.FocusReason.TabFocusReason)
        if _clip(text) != _placed(text):
            unseen.append(said[:10])
        QTest.keyClick(window, Qt.Key.Key_Space)
        start, end = (int(_property(screen, name)) for name in ("hlStart", "hlEnd"))
        traced.append(_MILL_TEXT[start:end])
    _LOG.info("%s: %d points traced, out of sight when focused: %s", kind, len(traced), unseen)
    assert points
    assert traced == [point.citation.quote for point in points if point.citation is not None]
    assert unseen == []


# Repeated before and after the cited sentence: more of it than the pane shows at once.
_CITED = "The cited sentence stands here."
_LAYOUTS = {
    "blank lines": "A paragraph.\n\n",
    "a break after each line": "A line.\n",
    "several spaces": "Two  spaces   and  more.\n",
    "tabs": "a\tb\t\tc\n",
    "leading spaces": "    An indented line.\n",
    "emoji": "\N{EAR OF RICE} and \N{EAR OF MAIZE}\n",
    "Chinese": "磨坊主人在河边磨面粉。\n",
    "rare Chinese": "\U00020000\U00020001磨坊。\n",
    "line ends of Windows": "A line.\r\n",
    "markup": "<b>1 < 2</b> &amp; <i>x</i><br>\n",
}


def _cite(bridge: ConsoleBridge, text: str, quote: str, name: str = "report.txt") -> None:
    """Show ``text`` and a summary whose one point comes from ``quote``."""
    hold_document(bridge, name, text)
    start = text.index(quote)
    point = SummaryPoint("A point.", SourceSpan(start, start + len(quote), quote, 1.0))
    show_summary(bridge, model_manager._make_structured("detailed", "Lead.", [point], None))


def _source_picture(window: QQuickWindow, area: QRectF) -> QImage:
    # The scroll bar at the edge fades by itself.
    return window.grabWindow().copy(area.adjusted(0, 0, -16, 0).toRect())


def _apart(one: QImage, other: QImage) -> QRect:
    """What holds every pixel the two pictures differ in, but for a shade of rounding."""
    shades = (16, 8, 0)
    apart = [
        (x, y)
        for y in range(one.height())
        for x in range(one.width())
        if (a := one.pixel(x, y)) != (b := other.pixel(x, y))
        and any(abs((a >> shade & 255) - (b >> shade & 255)) > 2 for shade in shades)
    ]
    if not apart:
        return QRect()
    across, down = [x for x, _ in apart], [y for _, y in apart]
    return QRect(QPoint(min(across), min(down)), QPoint(max(across), max(down)))


def _drawn_apart(window: QQuickWindow, inner: QQuickItem, area: QRectF) -> QRect:
    """Where the source pane looks different with the highlight than without it."""
    lit = _source_picture(window, area)
    top = _evaluate(inner, "srcFlick.contentY")
    _ = _evaluate(inner, "screen.resetProvenance()")
    _ = _evaluate(inner, f"srcFlick.contentY = {top}")
    return _apart(lit, _source_picture(window, area))


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_the_source_pane_shows_the_text_as_it_is_and_finds_the_cited_sentence(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], layout: str
) -> None:
    """Breaks and blanks stay, and what a point goes to is lit, whole, alone and in view.

    Mutation caught: line breaks or blanks folded into one; markup in the text
    obeyed; the highlight moved on by each emoji, or back by each Windows line end.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    inner = screen.childItems()[0]
    text = _LAYOUTS[layout] * 60 + _CITED + "\r\n" + _LAYOUTS[layout] * 60
    _cite(bridge, text, _CITED)
    _ = window.grabWindow()
    shown = str(_evaluate(inner, "srcText.getText(0, srcText.length)")).replace("\u2029", "\n")

    _ = _evaluate(screen, "trace('POINT 1', points[0])")
    area = _placed(cast("QQuickItem", _evaluate(inner, "srcFlick")))
    found = f"srcText.getText(0, srcText.length).indexOf({json.dumps(_CITED)})"
    first = cast("QRectF", _evaluate(inner, f"srcText.positionToRectangle({found})"))
    after = f"srcText.positionToRectangle({found} + {len(_CITED)})"
    last = cast("QRectF", _evaluate(inner, after))
    top = cast("float", _evaluate(inner, "srcFlick.contentY"))
    due = QRectF(first.left(), first.top() - top, last.left() - first.left(), first.height())
    lit = _drawn_apart(window, inner, area)

    _LOG.info("%s: lit %s, the sentence at %s, the pane %s", layout, lit, due, area)
    assert shown == text.replace("\r\n", "\n")
    assert due.top() >= 0
    assert due.bottom() <= area.height()
    edges = (lit.left(), lit.top(), lit.right() + 1, lit.bottom() + 1)
    assert edges == pytest.approx((due.left(), due.top(), due.right(), due.bottom()), abs=2)


# Printed lines of a PDF around a cited sentence that runs over a line's end.
_PRINTED = {
    "Latin": (
        "The mill by the river ground its flour all night. ",
        "The cited sentence stands\nright here.",
    ),
    "emoji": (
        "The \N{EAR OF RICE} mill by the river ground all night. ",
        "The cited sentence stands\nhere.",
    ),
    "line ends of Windows": (
        "The mill by the river ground its flour\r\nwhile the baker slept by the oven until dawn. ",
        "The cited sentence, rather a long one, stands\r\nhere.",
    ),
    "Chinese": ("磨坊主人整夜在河边磨面粉。", "这一句话是被引用\n的句子。"),
}


@pytest.mark.parametrize("script", _PRINTED)
def test_the_source_pane_joins_the_printed_lines_of_a_pdf_and_finds_the_cited_sentence(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], script: str
) -> None:
    """A sentence over a break taken out is lit, whole, alone and in view.

    Mutation caught: a break removed, not replaced, so every place after it is off.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    inner = screen.childItems()[0]
    filler, cited = _PRINTED[script]
    around = (filler * 3 + "\n") * 40
    text = around + filler * 2 + cited + filler * 2 + "\n" + around
    _cite(bridge, text, cited, "report.pdf")
    _ = window.grabWindow()
    _ = _evaluate(screen, "trace('POINT 1', points[0])")
    area = _placed(cast("QQuickItem", _evaluate(inner, "srcFlick")))
    lit_text = str(_evaluate(inner, "srcText.selectedText"))
    first, last = (
        cast("QRectF", _evaluate(inner, f"srcText.positionToRectangle(srcText.selection{end})"))
        for end in ("Start", "End")
    )
    top = cast("float", _evaluate(inner, "srcFlick.contentY"))
    lit = _drawn_apart(window, inner, area)

    _LOG.info("%s: %r lit at %s, from %s to %s", script, lit_text, lit, first, last)
    assert not {"\n", "\u2029"} & set(lit_text)
    assert "".join(lit_text.replace("\u200b", "").split()) == "".join(cited.split())
    assert (lit.top(), lit.bottom() + 1) == pytest.approx(
        (first.top() - top, last.bottom() - top), abs=2
    )
    assert lit.top() >= 0
    assert lit.bottom() < area.height()


def test_the_highlight_stays_until_there_is_another(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """A click into the text and the keyboard gone elsewhere leave it; a new document ends it.

    Mutation caught: a highlight that lasts only as long as the pane has the keyboard.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    inner = screen.childItems()[0]
    _cite(bridge, _MILL_TEXT, _MILL[1])
    _ = window.grabWindow()
    area = _placed(cast("QQuickItem", _evaluate(inner, "srcFlick")))
    before = _source_picture(window, area)
    _ = _evaluate(screen, "trace('POINT 1', points[0])")
    lit = _source_picture(window, area)
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=area.center().toPoint())
    clicked = _source_picture(window, area)
    _button(screen, "Copy").forceActiveFocus(Qt.FocusReason.TabFocusReason)
    left = _source_picture(window, area)
    hold_document(bridge, "report.txt", _MILL_TEXT)
    ended = _source_picture(window, area)
    changed = [not _apart(*pair).isNull() for pair in ((lit, before), (clicked, lit), (left, lit))]
    assert changed == [True, False, False]
    assert _apart(ended, before).isNull()


@pytest.mark.parametrize("kind", ["brief", "detailed", "structured", "degraded"])
def test_copy_copies_displayed_text(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], kind: str
) -> None:
    """Copy takes every text of the summary, and neither a quoted sentence nor a notice.

    Mutation caught: only the lead copied; the sentences behind the points copied too.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    summary = dataclasses.replace(_mill_summary(kind, 160), cut_short=True)
    show_summary(bridge, summary)
    _ = window.grabWindow()
    QTest.mouseClick(
        window, Qt.MouseButton.LeftButton, pos=_placed(_button(screen, "Copy")).center().toPoint()
    )

    copied = QGuiApplication.clipboard().text()
    shown = [_property(text, "text") for text in _findings(screen)]
    notices = [text for text in _shown_texts(screen) if "length limit" in text]
    notices += _shown_texts(_banner(window))
    quoted = [quote for quote in _MILL if quote in copied]
    _LOG.info("%s: %d texts, %d characters copied", kind, len(shown), len(copied))
    assert shown
    assert copied == summary.text
    assert [text for text in shown if text not in copied] == []
    assert quoted == []
    assert [notice for notice in notices if notice in copied] == []


def _strip(screen: QQuickItem) -> list[str]:
    """What the compression strip says; nothing while it is hidden."""
    texts = _shown_texts(screen)
    if "COMPRESSION" not in texts:
        return []
    at = texts.index("COMPRESSION")
    figures = [text for text in texts if re.fullmatch(rf"[{_MINUS}+]?\d+%", text)]
    return [texts[at - 1] if "  →  " in texts[at - 1] else texts[at + 1], *figures]


def _made(screen: QQuickItem) -> list[str]:
    """What the footer says of how the summary on show was made."""
    return [text for text in _shown_texts(screen) if text.startswith("GENERATED LOCALLY")]


# A summary's shape, and what the strip calls it.
_SHAPES: dict[str, tuple[StructuredSummary, str]] = {
    "brief": (_mill_summary("brief", 160), "1 PARAGRAPH"),
    "one point": (
        model_manager._make_structured("detailed", None, [_mill_point(1, 160)], None),
        "1 POINT",
    ),
    "points": (_mill_summary("detailed", 60), "7 POINTS"),
    "one section": (
        model_manager._make_structured(
            "structured", None, [], {"PURPOSE": [_mill_point(1, 160)], "METHOD": []}
        ),
        "1 SECTION",
    ),
    "sections": (_mill_summary("structured", 30), "4 SECTIONS"),
    "longer than its document": (_mill_summary("degraded"), "1 PARAGRAPH"),
}


@pytest.mark.parametrize("shape", list(_SHAPES))
def test_the_strip_and_the_footer_tell_this_summary(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path, shape: str
) -> None:
    """The figure and the bar are the two word counts' share, the time is the result's own.

    Without a summary neither says anything. Mutation caught: a figure or a bar
    fixed per type; "0 POINTS" for one paragraph; the time on another clock.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    source = tmp_path / "mill.txt"
    _ = source.write_text(_MILL_TEXT, encoding="utf-8")
    bridge.loadDocument(str(source))
    wait_until(lambda: _property(bridge, "docState") == "ready", "read")
    bridge.cancelSummarize()
    before = (_property(bridge, "summaryState"), _strip(screen), _made(screen))
    summary, label = _SHAPES[shape]
    stats = RunStats(1, 0, None, None, None, 40, None, 65.2)
    show_summary(bridge, dataclasses.replace(summary, run_stats=stats))
    _ = window.grabWindow()

    share = document_parser.count_words(summary.text) / _MILL_WORDS
    figure = round(100 * (1 - share))
    told = f"{_MINUS}{figure}%" if figure > 0 else f"+{-figure}%"
    _LOG.info("%s: %s %s, share %.3f", shape, _strip(screen), _made(screen), share)
    assert before == ("stopped", [], [])
    assert _strip(screen) == [f"{_MILL_WORDS}  →  {label}", told]
    (bar,) = [item for item in _items_under(screen) if item.objectName() == "compressionBar"]
    assert bar.width() / bar.parentItem().width() == pytest.approx(min(1, share), abs=0.001)
    assert _made(screen) == ["GENERATED LOCALLY · 1 MIN 5 S"]


def test_a_summary_on_show_never_reads_as_nothing_left(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """A summary under half a percent of its document is 99 % shorter, not 100 %.

    Mutation caught: the plain rounding, which leaves nothing of a text that is on show.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    source = tmp_path / "mill.txt"
    _ = source.write_text("\n".join([_MILL_TEXT] * 200), encoding="utf-8")
    bridge.loadDocument(str(source))
    wait_until(lambda: _property(bridge, "docState") == "ready", "read")
    bridge.cancelSummarize()
    summary = _mill_summary("brief", 160)
    show_summary(bridge, summary)
    share = document_parser.count_words(summary.text) / (200 * _MILL_WORDS)
    _LOG.info("share %.4f: %s", share, _strip(screen))
    assert round(100 * share) == 0
    assert _strip(screen)[1:] == [f"{_MINUS}99%"]


def test_an_unknown_word_count_gives_no_figure(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The strip then says what there is and compares it with nothing; so does the footer.

    Mutation caught: "0 → 7 POINTS" and a percentage of nothing; a time below zero.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    show_summary(bridge, _mill_summary("detailed", 60))
    _ = window.grabWindow()
    texts = _shown_texts(screen)
    assert "7 POINTS" in texts
    assert [text for text in texts if "%" in text or "→  " in text] == []
    (bar,) = [item for item in _items_under(screen) if item.objectName() == "compressionBar"]
    assert not bar.isVisible()
    assert _made(screen) == ["GENERATED LOCALLY"]


def test_the_pane_without_a_summary_offers_nothing_to_trace(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The hint on tracing shows only with a point that has a source.

    Nor is there a scroll bar beside a pane that shows everything. Mutation
    caught: an empty pane that asks for a click on a point, or to be scrolled.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    uncited = model_manager._make_structured(
        "detailed", None, [_mill_point(1, 60, cited=False)], None
    )
    seen: dict[str, tuple[bool, bool]] = {}

    def look(name: str) -> None:
        texts = _shown_texts(screen)
        hints = any("TRACE" in text or "→ SOURCE" in text for text in texts)
        seen[name] = (hints, "No summary yet." in texts)

    look("none")
    _ = window.grabWindow()
    (pane,) = [item for item in _items_under(screen) if item.objectName() == "summaryPane"]
    bars = [item for item in pane.childItems() if item.inherits("QQuickScrollBar")]
    assert [bar.isVisible() for bar in bars] == [False]
    for name, summary in (
        ("cited", _mill_summary("detailed", 60)),
        ("uncited", uncited),
        ("one text", _mill_summary("degraded")),
    ):
        show_summary(bridge, summary)
        look(name)
    assert seen == {
        "none": (False, True),
        "cited": (True, False),
        "uncited": (False, False),
        "one text": (False, False),
    }


def test_a_summary_cut_short_says_so(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The words stand by the text that ends early, and go with it.

    Mutation caught: a cut summary shown as a whole one; the notice kept for the next.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "summary")
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    seen: list[list[str]] = []
    for cut_short in (True, False):
        show_summary(bridge, _plain_result("brief", _PLAIN_TEXT, cut_short=cut_short))
        seen.append([text for text in _shown_texts(screen) if "length limit" in text])
    assert [len(told) for told in seen] == [1, 0]


def test_the_accent_and_the_dimming_follow_what_is_on_show(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """Summarize carries the accent until a summary is on show, then Save does.

    A button that is off never carries it and dims its words too; a Save that is
    off opens no dialog. Mutation caught: Save accented with nothing to save; the
    accent on a Summarize that cannot be pressed; only the ring dimmed.
    """
    bridge, model, _, screen = reporting
    window = screen.window()
    assert isinstance(window, QQuickWindow)
    labels = {
        "Copy": ("Copy",),
        "Summarize": ("Summarize", "Regenerate"),
        "Save": ("Save Summary",),
    }
    scope = screen.childItems()[0]
    seen: dict[str, dict[str, tuple[bool, bool, bool]]] = {}
    dialogs: dict[str, object] = {}

    def look(state: str) -> None:
        _ = window.grabWindow()
        seen[state] = {}
        for name, texts in labels.items():
            button = _button(screen, *texts)
            dimmed = cast("float", _evaluate(button, "contentItem.opacity")) < 1
            accented = cast("bool", button.property("primary"))
            seen[state][name] = (button.isEnabled(), accented, dimmed)
        at = _placed(_button(screen, "Save Summary")).center().toPoint()
        QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=at)
        dialogs[state] = _evaluate(scope, "saveDialog.visible")
        _ = _evaluate(scope, "saveDialog.close()")

    look("first runs")
    _finish(bridge, model)
    look("on show")
    bridge.regenerate()
    look("next runs")
    _finish(bridge, model)
    bridge.unloadDocument()
    hold_document(bridge)
    look("none")
    bridge._set_summarizer(None)
    look("no model")

    off, on, on_next = (
        (False, False, True),
        (True, False, False),
        (True, True, False),
    )
    assert seen == {
        "first runs": {"Copy": off, "Summarize": off, "Save": off},
        "on show": {"Copy": on, "Summarize": on, "Save": on_next},
        "next runs": {"Copy": off, "Summarize": off, "Save": off},
        "none": {"Copy": off, "Summarize": on_next, "Save": off},
        "no model": {"Copy": off, "Summarize": off, "Save": off},
    }
    assert [state for state, opened in dialogs.items() if opened] == ["on show"]


def test_a_running_summary_is_told_once_and_without_old_figures(
    reporting: tuple[ConsoleBridge, ReportingModel, FakeClock, QQuickItem],
) -> None:
    """The line on its stage is the only one, and the summary before it leaves no numbers.

    Mutation caught: the strip still up with the last summary's figures; a
    second "summarizing" beside the stage or in the footer.
    """
    bridge, model, _, screen = reporting
    _finish(bridge, model)
    seen = [(bool(_strip(screen)), len(_made(screen)))]
    bridge.regenerate()
    texts = _shown_texts(screen)
    seen.append((bool(_strip(screen)), len(_made(screen))))
    _finish(bridge, model)
    seen.append((bool(_strip(screen)), len(_made(screen))))
    telling = [text for text in texts if re.search(r"summar|generat", text, re.IGNORECASE)]
    assert seen == [(True, 1), (False, 0), (True, 1)]
    assert telling == ["Starting the summary", "Regenerate", "Save Summary"]


# As long as a file system lets a name be, or nearly.
_LONG_NAME = "minutes-of-the-river-mill-" * 8 + "final.txt"


def _fit_loaded(bridge: ConsoleBridge) -> None:
    text = "\n".join([_MILL_TEXT] * 20)
    words = document_parser.count_words(text)
    bridge._doc_stats = {
        "format": "TXT",
        "pages": 1200,
        "words": words,
        "chars": len(text),
        "encoding": "utf-8",
        "parser": "plain text",
    }
    hold_document(bridge, _LONG_NAME, text)


def _fit_waiting(bridge: ConsoleBridge) -> None:
    _fit_loaded(bridge)
    bridge.summarize()


def _fit_shown(bridge: ConsoleBridge) -> None:
    _fit_loaded(bridge)
    bridge._set_summarizer(_FakeSummarizer())  # no strip above: the model is there
    show_summary(bridge, _mill_summary("structured"))
    bridge.dismissIssue()


def _fit_told(bridge: ConsoleBridge) -> None:
    _fit_shown(bridge)
    actions = [bridge._action("summarize-again"), bridge._action("open-log-folder")]
    bridge._raise_issue("summary-failed", "A title " * 20, "A detail " * 200, actions)


def _fit_batch(bridge: ConsoleBridge) -> None:
    bridge._set_summarizer(_FakeSummarizer())
    bridge._set_summary_state("running")  # its Stop is on show too
    row = {"status": "QUEUED", "reason": "", "detail": "", "seconds": 0.0, "step": ""}
    bridge._batch_rows = [{"name": f"{number}-{_LONG_NAME}", **row} for number in range(40)]
    bridge.batchRowsChanged.emit()


def _fit_batch_told(bridge: ConsoleBridge) -> None:
    _fit_batch(bridge)
    actions = [bridge._action("summarize-again"), bridge._action("open-log-folder")]
    bridge._raise_issue("summary-failed", "A title " * 20, "A detail " * 200, actions)


# What each case has on show, and on which screen.
_FIT_CASES: dict[str, tuple[str, Callable[[ConsoleBridge], None] | None]] = {
    "summary, empty": ("summary", None),
    "summary, a document that waits": ("summary", _fit_waiting),
    "summary, one on show": ("summary", _fit_shown),
    "summary, one on show and a problem": ("summary", _fit_told),
    "extract": ("extract", _fit_loaded),
    "extract and a problem": ("extract", _fit_told),
    "batch": ("batch", _fit_batch),
    "batch and a problem": ("batch", _fit_batch_told),
    "config": ("config", None),
}


@pytest.mark.usefixtures("models_root")
def test_every_screen_fits_minimum_size(qapp: QGuiApplication) -> None:
    """At the smallest window every control of every screen is in it, or can be scrolled to.

    The first run counts as a screen. Mutation caught: a minimum height the
    footer needs but a small laptop does not have.
    """
    reports: dict[str, tuple[int, tuple[str, ...]]] = {}
    smallest: set[tuple[int, int]] = set()
    for name, (screen, prepare) in {**_FIT_CASES, "first run": ("summary", None)}.items():
        bridge = make_bridge(GatedFactory()) if name == "first run" else ConsoleBridge()
        engine, _ = create_engine(qapp, bridge=bridge)
        try:
            window = engine.rootObjects()[0]
            assert isinstance(window, QQuickWindow)
            smallest.add((window.minimumWidth(), window.minimumHeight()))
            window.resize(1000, 520)
            _ = window.setProperty("activeScreen", screen)
            if prepare is not None:
                prepare(bridge)
            for item in _items(window):
                if "BatchScreen" in item.metaObject().className():
                    assert item.setProperty("folder", f"/{_LONG_NAME}")
                    assert item.setProperty("outDir", f"/{_LONG_NAME}")
                    assert item.setProperty("lastResult", {"outUrl": "file:///out"})
            wait_until(lambda w=window: w.contentItem().height() == 520, f"{name} laid out")
            _ = window.grabWindow()
            (panel,) = [i for i in _items(window) if i.objectName() == "firstRunOverlay"]
            assert panel.isVisible() is (name == "first run"), name
            report = fit_report(window)
            reports[name] = (report.controls, report.offenders)
        finally:
            shiboken6.delete(engine)
    _LOG.info("controls and those out of reach: %s", reports)
    assert smallest == {(1000, 520)}
    assert all(controls for controls, _ in reports.values())
    assert {name: out for name, (_, out) in reports.items() if out} == {}


def test_initial_window_size() -> None:
    """The window opens at its design size, or at what the screen has, never under its minimum."""
    sizes = {room: initial_window_size(*room) for room in ((1093, 535), (2560, 1400), (800, 400))}
    assert sizes == {(1093, 535): (1093, 535), (2560, 1400): (1240, 760), (800, 400): (1000, 520)}


@pytest.mark.parametrize("told", [True, False], ids=["frame known", "frame not known yet"])
def test_the_window_opens_inside_the_screen(
    qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch, *, told: bool
) -> None:
    """On a 1366x768 laptop at 125 % the whole window, frame included, is above the task bar.

    Some systems tell the frame's size only once the window is on show; a title
    bar is allowed for there. Mutation caught: the frame left out of the sum, a
    window that opens as tall as its design, one that is never shown.
    """
    frame = QMargins(1, 31, 1, 1) if told else QMargins()
    room = _small_room()

    def margins(_window: QQuickWindow) -> QMargins:
        return frame

    monkeypatch.setattr(QScreen, "availableGeometry", _small_room)
    monkeypatch.setattr(QQuickWindow, "frameMargins", margins)
    engine, _ = create_engine(qapp)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        inside, shown = window.geometry(), window.isVisible()
    finally:
        shiboken6.delete(engine)
    outside = inside.marginsAdded(QMargins(1, 31, 1, 1))
    _LOG.info("room %s, window %s, with its frame %s", room, inside, outside)
    assert shown
    assert inside.width() >= 1000
    assert inside.height() >= 520
    assert room.contains(outside if told else inside.marginsAdded(QMargins(0, 31, 0, 0)))
    if told:
        assert (inside.width(), inside.height()) == initial_window_size(1091, 534)


def test_a_window_that_was_never_shown_knows_its_frame(
    qapp: QGuiApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size fits the frame the system really draws, not the one assumed without it.

    Mutation caught: the frame read before the window exists, when it is always nothing.
    """
    monkeypatch.setattr(QScreen, "availableGeometry", _small_room)
    engine, _ = create_engine(qapp)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        frame, height = window.frameMargins(), window.height()
    finally:
        shiboken6.delete(engine)
    _LOG.info("frame %s, height %d of %d", frame, height, _small_room().height())
    assert not frame.isNull()
    assert height == _small_room().height() - frame.top() - frame.bottom()


def _small_room(_screen: QScreen | None = None) -> QRect:
    """What a 1366x768 laptop at 125 % leaves above its task bar."""
    return QRect(40, 0, 1093, 566)


class _Drag:
    """What the desktop drags over the middle of ``window``; with ``shift`` it means to move it."""

    def __init__(
        self, window: QQuickWindow, *files: Path | str, text: str = "", shift: bool = False
    ) -> None:
        self._window: QQuickWindow = window
        self._mime: QMimeData = QMimeData()
        if files:
            self._mime.setUrls(
                [QUrl.fromLocalFile(str(f)) if isinstance(f, Path) else QUrl(f) for f in files]
            )
        if text:
            self._mime.setText(text)
        self._at: QPointF = QPointF(window.width() / 2, window.height() / 2)
        self._keys: Qt.KeyboardModifier = (
            Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier
        )

    def _send(self, kind: type[QDropEvent]) -> QDropEvent:
        event = kind(
            self._at,
            Qt.DropAction.CopyAction | Qt.DropAction.MoveAction,
            self._mime,
            Qt.MouseButton.LeftButton,
            self._keys,
        )
        _ = QCoreApplication.sendEvent(self._window, event)
        return event

    def enter(self) -> bool:
        """Come over the window; whether it would take a drop there."""
        return [self._send(kind).isAccepted() for kind in (QDragEnterEvent, QDragMoveEvent)][-1]

    def leave(self) -> None:
        """Go away again."""
        _ = QCoreApplication.sendEvent(self._window, QDragLeaveEvent())

    def drop(self) -> Qt.DropAction | None:
        """Let go; what the window says it did with it, or None when it took nothing."""
        event = self._send(QDropEvent)
        return event.dropAction() if event.isAccepted() else None


def _both_screens(window: QQuickWindow) -> str:
    """Every text on show on the Summary and the Extract screen, in lower case."""
    texts: list[str] = []
    for screen in ("extract", "summary"):
        _ = window.setProperty("activeScreen", screen)
        _ = window.grabWindow()
        texts += _shown_texts(window.contentItem())
    return "\n".join(texts).lower()


def _hold_files(
    monkeypatch: pytest.MonkeyPatch, read_on: threading.Event, write_on: threading.Event
) -> None:
    """Have every document but the old one read after ``read_on``, every save after ``write_on``."""
    extract, export = document_parser.extract, io_helpers.export_summary

    def held(path: str) -> document_parser.Extraction:
        assert "old" in path or read_on.wait(WAIT_S)
        return extract(path)

    def exported(*args: object, **kwargs: object) -> object:
        assert write_on.wait(WAIT_S)
        return cast("Callable[..., object]", export)(*args, **kwargs)

    monkeypatch.setattr(document_parser, "extract", held)
    monkeypatch.setattr(bridge_mod, "export_summary", exported)


def _open_and_trace(window: QQuickWindow, bridge: ConsoleBridge, document: Path) -> str:
    """Summarize ``document``, trace a point and scroll its text; what both screens said."""
    bridge.loadDocument(str(document))
    wait_until(lambda: _property(bridge, "summaryState") == "done", "summarized")
    said = _both_screens(window)
    screen = _summary_screen(window)
    _ = _evaluate(screen, "trace('POINT 1', points[0])")
    _ = _evaluate(screen.childItems()[0], "srcFlick.contentY = 40")
    return said


def _called_off_once(window: QQuickWindow, bridge: ConsoleBridge) -> str:
    """What both screens say once a summary that waits is stopped; it is then asked for again."""
    waits = _property(bridge, "summaryState") == "queued"
    if waits:
        bridge.cancelSummarize()
    said = _both_screens(window)
    if waits:
        bridge.summarize()
    return said


def _begin(
    during: str, bridge: ConsoleBridge, factory: GatedFactory, saved: Path, let_go: threading.Event
) -> None:
    """Have ``bridge``, whose document is summarized, busy with ``during`` until ``let_go``."""
    if during == "a summary":
        model = factory.models[0]
        model.started.clear()
        model.let_go = let_go
        bridge.regenerate()
        assert model.started.wait(WAIT_S)
    elif during == "a save":
        bridge.saveSummary(saved.as_uri())
    elif during == "a load":
        factory.gates[factory.builds[0]] = let_go
        bridge.setGpuMode("off")  # the model is built anew for the processor
        wait_until(lambda: _property(bridge, "modelState") == "loading", "loading")


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("during", ["nothing", "a summary", "a save", "a load"])
def test_drop_on_loaded_document_replaces_it(
    qapp: QGuiApplication,
    models_root: ModelsRoot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    during: str,
) -> None:
    """A file dropped on the document takes its place, whatever runs, and is summarized unasked.

    From the drop on nothing of the old document is on show. A save goes on with
    the summary it began with. Mutation caught: a drop taken only while no
    document is open; the old summary, trace or place in the text left behind.
    """
    traces = ("miller", "old-mill")
    let_go, read_on, saves = threading.Event(), threading.Event(), during == "a save"
    _hold_files(monkeypatch, read_on, let_go)
    _ = models_root.install_verified()
    old, new, saved = (tmp_path / name for name in ("old-mill.txt", "new #1 100%.txt", "kept.txt"))
    _ = old.write_text("The miller of the past.\n" * 200, encoding="utf-8")
    _ = new.write_text("The baker of today.\n" * 200, encoding="utf-8")
    factory = GatedFactory()
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    engine, _ = create_engine(qapp, bridge=bridge)
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)
    try:
        window = engine.rootObjects()[0]
        assert isinstance(window, QQuickWindow)
        screen = _summary_screen(window)
        inner = screen.childItems()[0]
        before = _open_and_trace(window, bridge, old)
        _begin(during, bridge, factory, saved, let_go)

        drag = _Drag(window, new, shift=True)
        taken = (drag.enter(), drag.drop())
        stopped = stop_asked(bridge)
        reading = _both_screens(window)
        read_on.set()
        wait_until(lambda: _property(bridge, "docState") == "ready", "the new one read")
        waiting = _called_off_once(window, bridge)
        place = (_property(screen, "activePoint"), _evaluate(inner, "srcFlick.contentY"))
        let_go.set()
        wait_until(lambda: _property(bridge, "summaryState") == "done", "the new one summarized")
        wait_until(lambda: not bridge._active_workers, "everything ended")
        after = _both_screens(window)
    finally:
        let_go.set()
        read_on.set()
        shiboken6.delete(engine)

    _LOG.info("during %s: taken=%s, stopped=%s, toasts=%s", during, taken, stopped, toasts)
    assert all(trace in before for trace in (*traces, "the lead"))
    assert taken == (True, Qt.DropAction.CopyAction)  # a move would delete the user's file
    assert stopped is (during == "a summary")
    assert [t for t in (*traces, "the lead") if t in reading] == []
    assert f"extracting text from {new.name}" in reading
    assert [t for t in traces if t in waiting + after] == []
    assert "the lead" not in waiting or during in {"nothing", "a save"}
    assert place == ("", 0)
    assert all(trace in after for trace in ("baker", "the lead"))
    assert [text for model in factory.models for text in model.texts][-1].startswith("The baker")
    assert (toasts, saved.exists()) == (["Saved: kept.txt"] * saves, saves)


def test_a_drop_of_several_takes_the_first_and_says_so(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """Of several files the first is read, one line names Batch for the rest; one file needs none.

    Mutation caught: the last file read, or no word about the others.
    """
    _, bridge, window = console
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)
    files = [tmp_path / name for name in ("first.txt", "second.pdf", "third.docx")]
    for file in files:
        _ = file.write_text(file.stem, encoding="utf-8")
    read: list[str] = []
    for count, loaded in itertools.product((1, 3), (False, True)):
        bridge.unloadDocument()
        if loaded:
            hold_document(bridge, "mill.txt", _MILL_TEXT)
        drag = _Drag(window, "https://example.com/page", *files[:count])
        assert drag.enter()
        assert drag.drop() is not None
        wait_until(lambda: _property(bridge, "docState") == "ready", "read")
        read.append(_property(bridge, "extractedText"))
    _LOG.info("read %s, told %s", read, toasts)
    assert read == ["first"] * 4
    assert toasts == ["Only the first of 3 files is read here; use Batch for a whole folder"] * 2


@pytest.mark.parametrize("loaded", [True, False])
def test_what_is_no_file_cannot_be_dropped(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], *, loaded: bool
) -> None:
    """Text and a web address are refused while they are dragged, and change nothing if let go.

    Mutation caught: a web address opened as a file, which throws the document away.
    """
    _, bridge, window = console
    if loaded:
        hold_document(bridge, "mill.txt", _MILL_TEXT)
    before = _both_screens(window)
    toasts: list[str] = []
    _ = bridge.toast.connect(toasts.append)
    for drag in (_Drag(window, text="some words"), _Drag(window, "https://example.com/a.txt")):
        assert not drag.enter()
        assert _both_screens(window) == before
        assert drag.drop() is None
    assert _both_screens(window) == before
    assert (toasts, bridge.property("issue"), bridge.property("hasDoc")) == ([], {}, loaded)


@pytest.mark.parametrize("what", ["a folder", "an unsupported file"])
def test_a_drop_that_gives_no_text_says_so(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path, what: str
) -> None:
    """A folder or a file of another kind is told like one that was selected, by its own name.

    No document is open, so nothing keeps its place. Mutation caught: the
    refusal that spares an open document applied without one.
    """
    _, bridge, window = console
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    bridge.unloadDocument()
    dropped = tmp_path / ("reports" if what == "a folder" else "photo.png")
    if what == "a folder":
        dropped.mkdir()
    else:
        _ = dropped.write_bytes(b"no text")
    drag = _Drag(window, dropped)
    assert drag.enter()
    _ = drag.drop()
    wait_until(lambda: _property(bridge, "docState") == "failed", "looked at")
    issue = cast("dict[str, object]", bridge.property("issue"))
    seen = _both_screens(window)
    _LOG.info("%s: %s", what, issue)
    assert issue["kind"] == "file-unsupported"
    assert dropped.name in seen
    assert [trace for trace in ("mill", "miller") if trace in seen] == []


@dataclasses.dataclass
class _Held:
    """A running app whose reads, saves and model wait for the test's word."""

    window: QQuickWindow
    bridge: ConsoleBridge
    factory: GatedFactory
    read_on: threading.Event = dataclasses.field(default_factory=threading.Event)
    let_go: threading.Event = dataclasses.field(default_factory=threading.Event)

    def let_all_go(self) -> None:
        """Hold nothing any more."""
        self.read_on.set()
        self.let_go.set()

    def ended(self) -> None:
        """Wait for the document's summary, and for everything else that runs."""
        wait_until(lambda: _property(self.bridge, "summaryState") == "done", "summarized")
        wait_until(lambda: not self.bridge._active_workers, "everything ended")

    def kept(self) -> tuple[list[str], bool]:
        """What the bridge says of the document and its summary, and whether that was stopped."""
        facts = ("currentFileName", "docState", "extractedText", "summaryState", "summary")
        return [_property(self.bridge, fact) for fact in facts], stop_asked(self.bridge)

    def problem(self) -> object:
        """The kind of the problem on show, if there is one."""
        return cast("dict[str, object]", self.bridge.property("issue")).get("kind")

    def offer(self, how: str, path: Path) -> None:
        """Give the Summary screen ``path``: dropped on it, or chosen in its file dialog."""
        if how == "a drop":
            drag = _Drag(self.window, path)
            assert (drag.enter(), drag.drop()) == (True, Qt.DropAction.CopyAction)
            return
        inner = _summary_screen(self.window).childItems()[0]
        _ = _evaluate(inner, f"openDialog.selectedFile = {json.dumps(path.as_uri())}")
        _ = _evaluate(inner, "openDialog.accepted()")


@pytest.fixture
def held(
    qapp: QGuiApplication, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch
) -> Iterator[_Held]:
    """An app with a verified model, on show, until the test ends."""
    _ = models_root.install_verified()
    factory = GatedFactory()
    bridge = make_bridge(factory, synchronous=False, report=_GPU_MACHINE)
    engine, _ = create_engine(qapp, bridge=bridge)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    app = _Held(window, bridge, factory)
    _hold_files(monkeypatch, app.read_on, app.let_go)
    yield app
    app.let_all_go()
    shiboken6.delete(engine)


@pytest.mark.usefixtures("roomy_pool")
@pytest.mark.parametrize("how", ["a drop", "Select File"])
@pytest.mark.parametrize("what", ["a folder", "an unsupported file"])
@pytest.mark.parametrize("during", ["nothing", "a summary", "the reading"])
def test_a_file_the_app_cannot_read_costs_no_open_document(
    held: _Held, tmp_path: Path, during: str, what: str, how: str
) -> None:
    """A folder or a file of another kind is told, and the document and what runs for it stay.

    The problem outlives the end of a reading that began before it; a file the
    app reads still replaces the document and ends it. Mutation caught: the
    name not looked at first; the running summary stopped for nothing.
    """
    reads = during == "the reading"
    # Only a name with "old" in it is read at once.
    old, new = tmp_path / ("mill.txt" if reads else "old-mill.txt"), tmp_path / "new.TXT"
    _ = old.write_text("The miller of the past.\n" * 200, encoding="utf-8")
    _ = new.write_text("The baker of today.\n" * 200, encoding="utf-8")
    refused = tmp_path / ("reports" if what == "a folder" else "photo.png")
    if what == "a folder":
        refused.mkdir()
    else:
        _ = refused.write_bytes(b"no text")
    if reads:
        held.bridge.loadDocument(str(old))
    else:
        _ = _open_and_trace(held.window, held.bridge, old)
        _begin(during, held.bridge, held.factory, tmp_path / "kept.txt", held.let_go)
    before, calls = held.kept(), sum(len(model.texts) for model in held.factory.models)

    held.offer(how, refused)
    assert held.kept() == before
    told, seen = [held.problem()], _both_screens(held.window)
    held.let_all_go()
    held.ended()
    told.append(held.problem())
    ended = _both_screens(held.window)
    asked = sum(len(model.texts) for model in held.factory.models) - calls
    held.offer(how, new)
    held.ended()
    told.append(held.problem())

    _LOG.info("during %s, %s by %s: %s, told %s", during, what, how, before[0][:2], told)
    assert before[0][:2] == [old.name, "extracting" if reads else "ready"]
    assert told == ["file-unsupported", "file-unsupported", None]
    assert all(name in seen for name in (old.name, refused.name))
    assert "miller" in ended
    assert asked == reads
    assert _property(held.bridge, "extractedText").startswith("The baker")


def test_a_drag_over_a_document_shows_where_the_file_goes(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """While a file is over the document the screen says what a drop replaces, and only then.

    Mutation caught: a mark that stays after the drag left, or shows without a document.
    """
    _, bridge, window = console
    screen = _summary_screen(window)
    mark = _text_item(screen, "dropReplaces")
    drag = _Drag(window, tmp_path / "next.txt")
    seen: list[tuple[str, bool, object]] = []
    for name in ("", "<b>mill.txt"):
        if name:
            hold_document(bridge, name, _MILL_TEXT)
        for step in (drag.enter, drag.leave):
            _ = step()
            zone = _evaluate(screen.childItems()[0], "dropZone.visible && dropZone.dragging")
            seen.append((_said(screen, "dropReplaces"), mark.isVisible(), zone))
    _ = drag.enter()
    _ = window.grabWindow()
    inside, form = _inside(mark, window), _text_format(mark)
    _ = drag.drop()
    seen.append((_said(screen, "dropReplaces"), mark.isVisible(), False))
    _LOG.info("while dragged, after it left: %s", seen)
    assert seen == [
        ("", False, True),
        ("", False, False),
        ("Drop to replace <b>mill.txt", True, False),
        ("", False, False),
        ("", False, False),
    ]
    assert (inside, form) == (True, _PLAIN)


@pytest.mark.parametrize("name", ["photo.png", "a folder", "sheet.xlsx", "NEXT.TXT", "next.docx"])
def test_a_file_that_would_be_refused_is_promised_nothing(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path, name: str
) -> None:
    """Held over a document, a file the app cannot read is told so; let go, it is the known problem.

    Mutation caught: "Drop to replace" for a file that will replace nothing; a
    format refused for its capitals.
    """
    _, bridge, window = console
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    drag = _Drag(window, tmp_path / name)
    taken = drag.enter()
    _ = window.grabWindow()
    said = _said(screen, "dropReplaces")
    inside = _inside(_text_item(screen, "dropReplaces"), window)
    readable = name.lower().endswith((".txt", ".docx"))
    words = "Drop to replace mill.txt" if readable else "This is not a file the app can read"
    assert (taken, said, inside) == (True, words, True)
    if not readable:
        _ = drag.drop()
        issue = cast("dict[str, object]", bridge.property("issue"))
        assert (issue["kind"], issue["title"]) == ("file-unsupported", words)
        assert _property(bridge, "currentFileName") == "mill.txt"


def test_a_line_of_the_extract_is_numbered_at_its_first_row(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The number stands beside the row the line starts with, however many rows it takes.

    Mutation caught: the number in the middle of a wrapped paragraph.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "extract")
    hold_document(bridge, "mill.txt", "One row.\n\n" + _MILL_TEXT)
    _ = window.grabWindow()
    texts = [i for i in _items(window) if i.inherits("QQuickText") and i.isVisible()]
    numbers = [next(i for i in texts if _property(i, "text") == f"00{n}") for n in (1, 2, 3)]
    rows = [_placed(number.parentItem()) for number in numbers]
    middles = [
        _placed(number).center().y() - row.top() for number, row in zip(numbers, rows, strict=True)
    ]
    _LOG.info("lines %s, the numbers' middles below their tops: %s", rows, middles)
    assert rows[2].height() > 2 * rows[0].height()
    assert middles[0] == pytest.approx(rows[0].height() / 2, abs=1)
    assert middles == pytest.approx([middles[0]] * 3, abs=1)


@pytest.mark.parametrize("query", ["", "o"])
def test_the_extract_keeps_the_blanks_within_a_line(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], query: str
) -> None:
    """Leading and repeated blanks and tabs take their room, with a search on too.

    Mutation caught: a line's blanks folded into one; a Windows line end drawn as a row.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "extract")
    lines = ["one two", "  one two", "one     two", "one\ttwo", "", "one two\r"]
    hold_document(bridge, "mill.txt", "\n".join([*lines, "The end."]))
    _ = window.grabWindow()
    texts = [i for i in _items(window) if i.inherits("QQuickText") and i.isVisible()]
    numbers = [
        next(i for i in texts if _property(i, "text") == f"00{n + 1}") for n in range(len(lines))
    ]
    _ = _evaluate(numbers[0], f"screen.query = {json.dumps(query)}")
    _ = window.grabWindow()
    shown: list[tuple[float, float]] = []
    for number in numbers:
        (line,) = [i for i in number.parentItem().childItems() if i != number]
        shown.append((line.implicitWidth(), line.implicitHeight()))
    _LOG.info("search %r: %s", query, shown)
    widths, heights = [w for w, _ in shown], [h for _, h in shown]
    blank = (widths[1] - widths[0]) / 2
    assert blank > 1
    assert widths[2] - widths[0] == pytest.approx(4 * blank, abs=1)
    assert widths[3] > widths[0] + blank
    assert widths[4:] == pytest.approx([0, widths[0]], abs=0.1)
    assert heights == pytest.approx([heights[0]] * len(lines), abs=0.1)


@pytest.mark.parametrize(
    ("line", "query", "marked"),
    [
        ("Mill by mill, a MILL", "mill", ["Mill", "mill", "MILL"]),
        # Lower-cased, each of the two capitals is one letter longer.
        ("İİ mill", "mill", ["mill"]),
        ("a.b (c) <i> acb", "a.b (c) <I>", ["a.b (c) &lt;i&gt;"]),
        ("back\\slash [1]", "\\", ["\\"]),
        ("The river", "mill", []),
    ],
)
def test_a_search_marks_the_letters_it_found(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    line: str,
    query: str,
    marked: list[str],
) -> None:
    """In any case, as typed and not as a pattern, and as many as the field counts.

    Mutation caught: a place found in a lower-cased copy, which is not the place in the line.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "extract")
    hold_document(bridge, "mill.txt", line)
    (field,) = [i for i in _items(window) if i.inherits("QQuickTextInput") and i.isVisible()]
    assert field.setProperty("text", query)
    _ = window.grabWindow()
    texts = _shown_texts(window.contentItem())
    (drawn,) = [text for text in texts if "pre-wrap" in text]
    counted = {0: "NO MATCH", 1: "1 MATCH"}.get(len(marked), f"{len(marked)} MATCHES")
    _LOG.info("%r in %r: %s", query, line, drawn)
    assert re.findall(r"color:rgba[^>]*'>(.*?)</span>", drawn) == marked
    assert counted in texts


def test_the_extract_of_nothing_says_so_and_copies_nothing(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow], tmp_path: Path
) -> None:
    """With no document, and after a file that gave no text; with one, Copy All copies it.

    Mutation caught: the name of a file with no text over an empty line 001; a
    button that says it copied while the clipboard keeps what was there.
    """
    _, bridge, window = console
    _ = window.setProperty("activeScreen", "extract")
    blank = tmp_path / "blank.txt"
    _ = blank.write_text(" \n", encoding="utf-8")
    told: list[str] = []
    _ = bridge.toast.connect(told.append)
    clipboard = QGuiApplication.clipboard()
    clipboard.setText("before")
    copy_all = _button(window.contentItem(), "Copy All")

    def look() -> tuple[bool, bool, str]:
        _ = window.grabWindow()
        texts = _shown_texts(window.contentItem())
        QTest.mouseClick(
            window, Qt.MouseButton.LeftButton, pos=_placed(copy_all).center().toPoint()
        )
        return "No document loaded" in texts, "001" in texts, clipboard.text()

    seen = [look()]
    bridge.loadDocument(str(blank))
    wait_until(lambda: _property(bridge, "docState") == "failed", "read")
    seen.append(look())
    assert told == []
    hold_document(bridge, "mill.txt", "The mill closed.")
    seen.append(look())
    assert seen == [(True, False, "before")] * 2 + [(False, True, "The mill closed.")]
    assert told == ["Extracted text copied"]


@pytest.mark.parametrize(("width", "height"), _WINDOW_SIZES)
@pytest.mark.parametrize("screen", ["summary", "extract"])
def test_a_long_file_name_pushes_nothing_out(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
    screen: str,
    width: int,
    height: int,
) -> None:
    """A long name gives way in the middle, whole for a screen reader; a short one is whole.

    Mutation caught: the name drawn in full, which pushes the header's buttons
    out of the window.
    """
    _, bridge, window = console
    window.resize(width, height)
    _ = window.setProperty("activeScreen", screen)
    found: dict[str, tuple[list[object], list[object]]] = {}
    for name in ("notes.txt", _LONG_NAME):
        _fit_loaded(bridge)
        hold_document(bridge, name, _MILL_TEXT)
        wait_until(lambda: window.contentItem().width() == width, "laid out")
        _ = window.grabWindow()
        named = [
            item
            for item in _items(window)
            if item.inherits("QQuickText")
            and item.isVisible()
            and _property(item, "text").lower() == name
        ]
        assert len(named) == (2 if screen == "summary" else 1)
        assert all(_evaluate(item, "elide") == Qt.TextElideMode.ElideMiddle.value for item in named)
        assert name in [_evaluate(item, "Accessible.name") for item in named]
        texts = [i for i in _items(window) if i.inherits("QQuickText") and i.isVisible()]
        out = [_property(i, "text") for i in texts if not _inside(i, window)]
        # The lines of a list or a pane are cut off by it, not by the window.
        out = [text for text in out if "miller" not in text]
        found[name] = ([item.property("truncated") for item in named], [*out])
        assert fit_report(window).offenders == (), name
    _LOG.info("%s at %d: cut short, and out of the window: %s", screen, width, found)
    count = 2 if screen == "summary" else 1
    assert found["notes.txt"] == ([False] * count, [])
    assert found[_LONG_NAME] == ([True] * count, [])


def test_another_file_can_be_selected_over_a_document(
    console: tuple[QQmlApplicationEngine, ConsoleBridge, QQuickWindow],
) -> None:
    """The header of an open document has Select File, which opens the file dialog.

    Mutation caught: the button gone, so only Unload or a drop leads to another file.
    """
    _, bridge, window = console
    screen = _summary_screen(window)
    hold_document(bridge, "mill.txt", _MILL_TEXT)
    _ = window.grabWindow()
    (button,) = [i for i in _items_under(screen) if i.objectName() == "selectFileLoaded"]
    inner = screen.childItems()[0]
    before = _evaluate(inner, "openDialog.visible")
    QTest.mouseClick(window, Qt.MouseButton.LeftButton, pos=_placed(button).center().toPoint())
    opened = _evaluate(inner, "openDialog.visible")
    _ = _evaluate(inner, "openDialog.close()")
    assert (_property(button, "text"), before, opened) == ("Select File", False, True)
