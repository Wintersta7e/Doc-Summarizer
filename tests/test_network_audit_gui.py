# SPDX-License-Identifier: MIT
"""The offline promise in the GUI: only a download the user clicked may reach the network.

Each flow runs the production window around a bridge started as the app
starts it, with every connect and name lookup refused and recorded, and the
variables a download would read (endpoint, proxy, token) pointing at a host
outside this machine. Qt opens its sockets itself, where that refusal does not
reach, so what a rendered summary fetches is counted by a local server. The
CLI's flows are audited in their own file.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlComponent, qmlEngine
from PySide6.QtQuick import QQuickItem
from typing_extensions import override

from docsummarizer.model_manager import SummaryPoint
from docsummarizer.ui.app import LocalOnlyNetworkAccessManagerFactory
from tests.acquisition_fakes import refuse_connections
from tests.acquisition_support import ModelsRoot, make_bridge, model_entry, shown_texts
from tests.models_support import read_document
from tests.test_bridge_acquisition import _info, _settle
from tests.test_first_run import _first_run, _main_window, _spin
from tests.test_load_entry import _Factory
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from docsummarizer.model_manager import ModelConfig, StructuredSummary, SummaryProgress
    from docsummarizer.ui.bridge import ConsoleBridge

_LOG = logging.getLogger(__name__)

# What a download would read, each naming a host a lookup would have to resolve.
_DOWNLOAD_ENV = {
    "HF_ENDPOINT": "https://models.example.invalid",
    "HTTPS_PROXY": "http://proxy.example.invalid:3128",
    "HF_TOKEN": "test-token",
}


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _state(bridge: ConsoleBridge) -> str:
    return cast("str", bridge.property("modelState"))


def _idle(bridge: ConsoleBridge) -> bool:
    return bridge._acq is None and not bridge.property("busy")


def _no_file(_root: ModelsRoot, _entry: ModelConfig) -> None:
    """Nothing on disk: the first-run panel opens and waits for a click."""


def _verified(root: ModelsRoot, entry: ModelConfig) -> None:
    _ = root.write_verified(entry)


def _unchecked(root: ModelsRoot, entry: ModelConfig) -> None:
    _ = root.write_unchecked(entry)


def _summarized(bridge: ConsoleBridge) -> bool:
    return cast("object", bridge.property("summaryState")) == "done"


_STARTS: dict[str, Callable[[ModelsRoot, ModelConfig], None]] = {
    "verified": _verified,
    "unchecked": _unchecked,
    "missing": _no_file,
}


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("start", list(_STARTS))
def test_gui_no_click_flows_open_no_socket(
    start: str, models_root: ModelsRoot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Start-up, opening a document, summarizing and Verify make no connection attempt.

    Start-up runs with the model's file verified, unchecked (hashed on first
    load) and missing (the first-run panel shown, nothing clicked). Fails if
    ``checkModel`` starts a download for a missing model.
    """
    for name, value in _DOWNLOAD_ENV.items():
        monkeypatch.setenv(name, value)
    entry = model_entry("new-model")
    models_root.use_catalog(entry)
    _STARTS[start](models_root, entry)
    attempts = refuse_connections(monkeypatch)
    doc = tmp_path / "d.txt"
    _ = doc.write_text("Hello world. More text follows here.", encoding="utf-8")
    per_flow: dict[str, list[str]] = {}

    def flow(name: str, act: Callable[[], None], done: Callable[[], bool]) -> None:
        seen = len(attempts)
        act()
        _settle(bridge, lambda: _idle(bridge) and done())
        per_flow[name] = attempts[seen:]
        _LOG.info(
            "%s / %s: %d connection attempts %s", start, name, len(per_flow[name]), per_flow[name]
        )

    bridge = make_bridge(_Factory(), synchronous=False)
    with _main_window(bridge):
        flow(
            "start-up",
            lambda: None,
            lambda: _state(bridge) == "ready" or _first_run(bridge)["visible"] is True,
        )
        flow(
            "open a document",
            lambda: read_document(bridge, doc),
            lambda: bridge.property("hasDoc") is True,
        )
        if start != "missing":
            flow("summarize", bridge.summarize, lambda: _summarized(bridge))
            flow("verify", bridge.verifyModel, lambda: _info(bridge)["state"] == "verified")

    expected = ["start-up", "open a document"]
    if start != "missing":
        expected += ["summarize", "verify"]
    assert list(per_flow) == expected
    assert bridge.property("hasDoc") is True
    if start == "missing":
        assert (_info(bridge)["state"], _first_run(bridge)["visible"]) == ("missing", True)
    else:
        assert (_state(bridge), _info(bridge)["state"]) == ("ready", "verified")
        assert _summarized(bridge)
    assert {name: len(found) for name, found in per_flow.items()} == dict.fromkeys(expected, 0)
    assert attempts == []


# How long the engine's loader threads get to ask for an image once a screen is painted.
_LOADERS_MS = 500


class _Echo(_FakeSummarizer):
    """A model that repeats the document in its lead and in its one point."""

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        seed: int = 0,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        answer = super().summarize_structured(
            text,
            summary_type,
            should_cancel=should_cancel,
            language=language,
            seed=seed,
            on_progress=on_progress,
        )
        return dataclasses.replace(answer, lead=text, points=[SummaryPoint(text, None)])


@pytest.mark.usefixtures("qapp")
def test_rendered_summary_fetches_nothing(
    models_root: ModelsRoot,
    loopback: tuple[int, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A document's remote images, repeated by the model, are shown as text and never fetched.

    No text renderer asks for them, so an ``Image`` with a remote source in the
    same engine keeps the engine's guard under test.

    Mutation caught: an engine without its local-only network access. The
    ``Image`` then GETs its source from the loopback server.
    """
    port, hits = loopback
    host = f"http://127.0.0.1:{port}"
    _ = models_root.install_verified()
    attempts = refuse_connections(monkeypatch)
    doc = tmp_path / "d.txt"
    _ = doc.write_text(
        f'Before <img src="{host}/doc.png"> after.\nBefore ![x]({host}/md.png) after.\n',
        encoding="utf-8",
    )
    shown: dict[str, tuple[int, int]] = {}

    bridge = make_bridge(lambda _record, _plan, _n_ctx: _Echo(), synchronous=False)
    with _main_window(bridge) as window:
        engine = qmlEngine(window)
        assert engine is not None
        control = QQmlComponent(engine)
        control.setData(
            f'import QtQuick\nImage {{ source: "{host}/control.png" }}'.encode(), QUrl()
        )
        image = control.create()
        assert isinstance(image, QQuickItem), control.errorString()
        image.setParentItem(window.contentItem())
        _settle(bridge, lambda: _idle(bridge) and _state(bridge) == "ready")
        read_document(bridge, doc)
        _settle(bridge, lambda: _idle(bridge) and _summarized(bridge))
        for screen in ("summary", "extract"):
            _ = window.setProperty("activeScreen", screen)
            _ = window.grabWindow()
            _spin(_LOADERS_MS)
            texts = shown_texts(window)
            html, markdown = (
                sum(f"{host}/{name}" in text for text in texts) for name in ("doc.png", "md.png")
            )
            shown[screen] = (html, markdown)
        guard = engine.networkAccessManagerFactory()
        refused = guard.refused if isinstance(guard, LocalOnlyNetworkAccessManagerFactory) else None

    _LOG.info(
        "requests=%d connections=%d refused=%s shown=%s", len(hits), len(attempts), refused, shown
    )
    assert hits == [], f"rendering fetched {sorted(hits)}"
    assert attempts == []
    assert refused, "no request reached the guard: the test proves nothing"
    # The lead and the point on Summary, the document's own line on Extract.
    assert shown == {"summary": (2, 2), "extract": (1, 1)}
