# SPDX-License-Identifier: MIT
"""Model-folder fixtures for the bridge's acquisition tests.

Catalog entries here are synthetic: each is pinned to small model bytes the
tests write, so a file can be verified, unchecked, damaged or partial in
milliseconds. ``models_root`` points the bridge's catalog at them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import http.server
import logging
import tempfile
import threading
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import QCoreApplication, QEventLoop, QThreadPool, QTimer, QUrl
from PySide6.QtQuick import QQuickItem, QQuickView, QQuickWindow
from typing_extensions import override

from docsummarizer import acquisition, hardware
from docsummarizer.model_files import resolve_models_dir
from docsummarizer.model_manager import DEFAULT_MODEL, DEFAULT_MODEL_ID
from docsummarizer.ui import bridge as bridge_mod
from docsummarizer.ui.bridge import ConsoleBridge, SummarizerFactory
from tests.acquisition_fakes import entry_for, payload
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    from docsummarizer.model_manager import ModelConfig

_LOG = logging.getLogger(__name__)

# The bytes each pinned hash stands for, so a writer needs only the entry.
_PINNED: dict[str, bytes] = {}


@functools.cache
def model_bytes(seed: int = 0) -> bytes:
    """A valid model file whose template renders: a header, then ``seed``'s 64 bytes."""
    with tempfile.TemporaryDirectory() as folder:
        header = write_model_gguf(Path(folder) / "m.gguf", chat_template="shape:ok").read_bytes()
    data = header + payload(64, seed)
    _PINNED[hashlib.sha256(data).hexdigest()] = data
    return data


def model_entry(model_id: str, *, retired: bool = False, seed: int = 0) -> ModelConfig:
    """A catalog entry named ``model_id``, pinned to ``model_bytes(seed)``."""
    return entry_for(
        model_bytes(seed),
        id=model_id,
        repo_id=f"owner/{model_id}",
        filename=f"{model_id}.gguf",
        retired=retired,
    )


def default_twin() -> ModelConfig:
    """The default model's entry, pinned to ``model_bytes()``: its id and file name."""
    return entry_for(
        model_bytes(),
        id=DEFAULT_MODEL_ID,
        repo_id=DEFAULT_MODEL.repo_id,
        filename=DEFAULT_MODEL.filename,
    )


@dataclasses.dataclass(frozen=True)
class ModelsRoot:
    """The bridge's models folder and the catalog it lists against."""

    path: Path
    monkeypatch: pytest.MonkeyPatch

    def use_catalog(self, *entries: ModelConfig) -> None:
        """Make ``entries`` the bridge's catalog; the first live one is the default."""
        self.monkeypatch.setattr(bridge_mod, "CATALOG", entries)
        default = next(entry for entry in entries if not entry.retired)
        self.monkeypatch.setattr(bridge_mod, "DEFAULT_MODEL_ID", default.id)

    def file(self, entry: ModelConfig) -> Path:
        """Where ``entry``'s file goes in this folder."""
        return self.path / entry.filename

    def write_unchecked(self, entry: ModelConfig) -> Path:
        """The pinned bytes with no verification record."""
        path = self.file(entry)
        _ = path.write_bytes(_PINNED[entry.sha256])
        return path

    def write_verified(self, entry: ModelConfig) -> Path:
        """The pinned bytes, hashed: their verification record says verified."""
        path = self.write_unchecked(entry)
        assert acquisition.verify(entry, path, self.path) == "verified"
        return path

    def write_damaged(self, entry: ModelConfig, *, smaller: bool = True) -> Path:
        """17 bytes, or the pinned size with other bytes and a record that says so."""
        path = self.file(entry)
        data = _PINNED[entry.sha256]
        if smaller:
            _ = path.write_bytes(data[:17])
        else:
            _ = path.write_bytes(bytes(byte ^ 0xFF for byte in data))
            assert acquisition.verify(entry, path, self.path) == "damaged"
        return path

    def write_partial(self, entry: ModelConfig, size: int) -> Path:
        """The first ``size`` pinned bytes as the download's resumable part."""
        part = acquisition.partial_path(entry, self.path)
        part.parent.mkdir(parents=True, exist_ok=True)
        _ = part.write_bytes(_PINNED[entry.sha256][:size])
        return part

    def install_verified(self) -> Path:
        """The default model's file, verified: the twin of ``gguf_writer.install_model()``."""
        return self.write_verified(default_twin())


def install_verified() -> Path:
    """``ModelsRoot.install_verified`` without the fixture, for a record built by hand.

    A load through the bridge's gate passes it as ``default_twin()``'s file;
    a test that also lists the folder needs ``models_root`` for the catalog.
    """
    entry = default_twin()
    models = resolve_models_dir(None)
    path = models / entry.filename
    _ = path.write_bytes(_PINNED[entry.sha256])
    assert acquisition.verify(entry, path, models) == "verified"
    return path


@pytest.fixture
def models_root(monkeypatch: pytest.MonkeyPatch) -> ModelsRoot:
    """The app-data models folder, with the bridge's catalog = the default's twin."""
    root = ModelsRoot(resolve_models_dir(None), monkeypatch)
    root.use_catalog(default_twin())
    return root


@pytest.fixture
def loopback() -> Iterator[tuple[int, list[str]]]:
    """A loopback HTTP server that records the path of every GET it receives."""
    hits: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(404)
            self.end_headers()

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], hits
    server.shutdown()
    server.server_close()


# How long a held worker may take to end once a test let it go.
_POOL_WAIT_MS = 60_000


@pytest.fixture
def roomy_pool() -> Iterator[QThreadPool]:
    """The bridge's pool with room for two held listings and a third job, whatever the host has."""
    pool = QThreadPool.globalInstance()
    threads = pool.maxThreadCount()
    pool.setMaxThreadCount(max(threads, 3))
    yield pool
    assert pool.waitForDone(_POOL_WAIT_MS)
    pool.setMaxThreadCount(threads)
    QCoreApplication.processEvents()


def fake_report(
    ram_total: int, *, gpus: tuple[hardware.GpuDevice, ...] = (), lib_set: str = "cpu"
) -> hardware.HardwareReport:
    """A machine with ``ram_total`` bytes, half of them free, and ``gpus``."""
    return hardware.HardwareReport(
        cpu_logical=8,
        cpu_physical=4,
        cpu_performance=4,
        ram_total=ram_total,
        ram_available=ram_total // 2,
        lib_set=lib_set,
        lib_reason="test",
        gpus=gpus,
    )


def make_bridge(
    factory: SummarizerFactory,
    *,
    synchronous: bool = True,
    report: hardware.HardwareReport | None = None,
) -> ConsoleBridge:
    """A bridge started as the app starts it: the machine read, then the model checked."""
    machine = report or fake_report(16 * 2**30)
    bridge = ConsoleBridge(
        summarizer_factory=factory, synchronous=synchronous, hardware_probe=lambda: machine
    )
    bridge.start_up()
    return bridge


@pytest.fixture
def download_state_spy(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Record the download state every bridge publishes; each must be one of the nine.

    Yields the states in the order published, across every bridge the test builds.
    """
    seen: list[str] = []
    original: Callable[..., None] = ConsoleBridge.__init__

    def init(bridge: ConsoleBridge, *args: object, **kwargs: object) -> None:
        original(bridge, *args, **kwargs)
        # Weak: a connection that held the bridge would keep it alive for ever.
        ref = weakref.ref(bridge)

        def record() -> None:
            alive = ref()
            if alive is not None:
                info = cast("dict[str, object]", alive.property("downloadInfo"))
                seen.append(cast("str", info["state"]))

        _ = bridge.downloadChanged.connect(record)

    monkeypatch.setattr(ConsoleBridge, "__init__", init)
    yield seen
    _LOG.info("download states published: %s", sorted(set(seen)))
    assert set(seen) <= set(acquisition.DOWNLOAD_STATES), seen


_QML_DIR = Path(__file__).resolve().parents[1] / "src" / "docsummarizer" / "ui" / "qml"
# The smallest window every screen must fit or scroll in.
SMALL_WINDOW = (1000, 520)
# How long a freshly shown view runs before a test reads it.
_SETTLE_MS = 50


@contextlib.contextmanager
def screen_view(bridge: ConsoleBridge, qml: str) -> Generator[QQuickView, None, None]:
    """``qml``, one file of the app's QML module, alone around ``bridge`` in the smallest window.

    Yields:
        The shown view.
    """
    view = QQuickView()
    try:
        view.engine().addImportPath(str(_QML_DIR))
        view.setInitialProperties({"bridge": bridge})
        view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
        view.resize(*SMALL_WINDOW)
        view.setSource(QUrl.fromLocalFile(str(_QML_DIR / "App" / qml)))
        assert view.status() == QQuickView.Status.Ready, view.errors()
        view.show()
        loop = QEventLoop()
        QTimer.singleShot(_SETTLE_MS, loop.quit)
        _ = loop.exec()
        yield view
    finally:
        _ = view.close()
        shiboken6.delete(view)


def items_of(window: QQuickWindow, root: QQuickItem | None = None) -> Iterator[QQuickItem]:
    """Every item under ``root`` (default: the window's content), shown or not."""
    stack = [root or window.contentItem()]
    while stack:
        item = stack.pop()
        yield item
        stack.extend(item.childItems())


def shown_texts(window: QQuickWindow, root: QQuickItem | None = None) -> list[str]:
    """Every text on show under ``root``, labels and fields alike."""
    return [
        cast("str", item.property("text"))
        for item in items_of(window, root)
        if item.isVisible() and (item.inherits("QQuickText") or item.inherits("QQuickTextInput"))
    ]
