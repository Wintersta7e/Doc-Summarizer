# SPDX-License-Identifier: MIT
"""Qt/QML application entry point.

Boots a ``QQmlApplicationEngine``, hands it the ``ConsoleBridge`` as the root's
``bridge`` property and loads ``App/Main.qml``; a worker then picks the native
library set and reads the hardware, and only that report starts the model check.
Run with ``python -m docsummarizer.ui.app``
(a console entry point replaces ``run.py`` when the CustomTkinter GUI is retired).
``--smoke-test`` starts everything but the model, prints
``DocSummarizer <version> smoke ok`` and exits 0, or names what failed and exits 1.
It keeps its app data in a temp dir it deletes, never the user's. With
``--smoke-result <path>`` it also writes that line to the path: the proof a
windowed build gives, since it may have no stdout.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, cast, final

from PySide6.QtCore import (
    QEventLoop,
    QIODevice,
    QMargins,
    QMessageLogContext,
    QObject,
    QTimer,
    QtMsgType,
    QUrl,
    qInstallMessageHandler,
)
from PySide6.QtGui import QGuiApplication
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest
from PySide6.QtQml import QQmlApplicationEngine, QQmlNetworkAccessManagerFactory
from typing_extensions import override

from docsummarizer import __version__, native
from docsummarizer.logger import get_logger, log_error, log_info, log_startup
from docsummarizer.paths import redirected_app_data
from docsummarizer.settings import load_settings, save_settings, settings_path
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.fonts import register_fonts, use_bundled_font_dir
from docsummarizer.ui.workers import error_trace

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import TracebackType

    from PySide6.QtQuick import QQuickWindow

_QML_DIR = Path(__file__).parent / "qml"
_MAIN_QML = _QML_DIR / "App" / "Main.qml"
_LOCAL_SCHEMES = frozenset({"file", "qrc"})
# What the window opens at where the screen has room, and the least it can be.
_DESIGN_SIZE = (1240, 760)
_SMALLEST_SIZE = (1000, 520)
# A title bar's room, for a system that tells the frame only of a window on show.
_ASSUMED_FRAME = QMargins(0, 40, 0, 0)
SMOKE_TEST_FLAG = "--smoke-test"
SMOKE_RESULT_FLAG = "--smoke-result"
# The exit status for a command line the app cannot run.
USAGE_ERROR = 2
# How long the smoke run lets the window run before teardown: long enough for
# its first bindings, timers and animations to fire.
_SMOKE_SETTLE_MS = 250
_QT_PROBLEMS = (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg, QtMsgType.QtFatalMsg)


@final
class _LocalOnlyNetworkAccessManager(QNetworkAccessManager):
    """Swaps a non-local request for an empty URL, which fails before any socket opens."""

    def __init__(self, guard: LocalOnlyNetworkAccessManagerFactory, parent: QObject) -> None:
        super().__init__(parent)
        self._guard = guard

    @override
    def createRequest(
        self,
        op: QNetworkAccessManager.Operation,
        request: QNetworkRequest,
        /,
        outgoingData: QIODevice | None = None,
    ) -> QNetworkReply:
        if request.url().scheme() not in _LOCAL_SCHEMES:
            self._guard.count_refusal()
            request = QNetworkRequest(QUrl())
        return super().createRequest(op, request, outgoingData)


@final
class LocalOnlyNetworkAccessManagerFactory(QQmlNetworkAccessManagerFactory):
    """Gives the QML engine managers that refuse every URL but ``file:`` and ``qrc:``.

    Model text can carry ``<img src="http://…">`` or ``![x](http://…)``, and a
    QML ``Text`` fetches either one. Every network request the engine makes
    passes through a manager this factory created. A ``Text`` opens a local-file
    image itself and never through a manager, so the summary screen escapes
    Markdown image syntax instead.
    """

    def __init__(self) -> None:
        """Start with no refusals counted."""
        super().__init__()
        self._lock = threading.Lock()  # managers run on the engine's loader threads
        self._refused = 0

    @property
    def refused(self) -> int:
        """Requests refused so far, across every manager this factory made."""
        with self._lock:
            return self._refused

    def count_refusal(self) -> None:
        """Count one refused request."""
        with self._lock:
            self._refused += 1

    @override
    def create(self, parent: QObject) -> QNetworkAccessManager:
        """Return a local-only manager owned by ``parent``."""
        return _LocalOnlyNetworkAccessManager(self, parent)


@final
class _LocalOnlyEngine(QQmlApplicationEngine):
    """A QML engine whose network access is local-only.

    Qt does not own a network-access-manager factory and PySide keeps no
    reference to one; a factory collected before its engine crashes the
    process on the engine's next request. The engine holds its own.
    """

    def __init__(self) -> None:
        super().__init__()
        self._network_guard = LocalOnlyNetworkAccessManagerFactory()
        self.setNetworkAccessManagerFactory(self._network_guard)


def initial_window_size(available_width: int, available_height: int) -> tuple[int, int]:
    """The width and height the window opens at in a room of this size, its frame left out."""
    return (
        max(_SMALLEST_SIZE[0], min(_DESIGN_SIZE[0], available_width)),
        max(_SMALLEST_SIZE[1], min(_DESIGN_SIZE[1], available_height)),
    )


def _show_on_screen(app: QGuiApplication, window: QQuickWindow) -> None:
    """Show ``window`` in the middle of the primary screen, frame and footer inside it.

    The place is set with the size: only both together keep the whole window,
    title bar and footer, inside the room the task bar leaves.
    """
    window.create()  # from here on a window that was never shown knows its frame
    frame = window.frameMargins()
    room = app.primaryScreen().availableGeometry()
    room = room.marginsRemoved(_ASSUMED_FRAME if frame.isNull() else frame)
    width, height = initial_window_size(room.width(), room.height())
    left = room.x() + max(0, (room.width() - width) // 2)
    top = room.y() + max(0, (room.height() - height) // 2)
    window.setGeometry(left, top, width, height)
    window.show()


def create_engine(
    app: QGuiApplication, *, bridge: ConsoleBridge | None = None
) -> tuple[QQmlApplicationEngine, ConsoleBridge]:
    """Build the QML engine + bridge, load the root window and show it.

    Returns the engine and bridge (kept alive by the caller); ``bridge`` stands in
    for the one built here. Closing the window tells what runs to end, before
    the window hides; the app's own quit then waits for it. The engine refuses
    every non-local URL; ``engine.networkAccessManagerFactory()`` returns its
    ``LocalOnlyNetworkAccessManagerFactory``. Raises ``RuntimeError`` if the QML
    failed to instantiate.
    """
    engine = _LocalOnlyEngine()
    bridge = ConsoleBridge() if bridge is None else bridge
    _ = register_fonts()  # so QML resolves Cormorant/Chakra/Saira/Share Tech Mono
    engine.addImportPath(str(_QML_DIR))
    # Main.qml's `required property var bridge`: a typed hand-off qmllint can
    # follow, where a context property is an unqualified global.
    engine.setInitialProperties({"bridge": bridge})
    _ = app.aboutToQuit.connect(bridge.shutdown)
    engine.load(QUrl.fromLocalFile(str(_MAIN_QML)))
    if not engine.rootObjects():
        msg = f"Failed to load QML from {_MAIN_QML}"
        raise RuntimeError(msg)
    window = cast("QQuickWindow", engine.rootObjects()[0])  # an ApplicationWindow

    # A function, because a plain method as the receiver would give the bridge a
    # metaobject of its own, which dies with it and crashes whoever still reads it.
    # It takes nothing: PySide cannot convert the event, and would not call it.
    def closing() -> None:
        bridge.begin_quit()

    _ = window.closing.connect(closing)
    _show_on_screen(app, window)
    return engine, bridge


def _install_excepthook(bridge: ConsoleBridge) -> None:
    """Route uncaught exceptions to the log and, best-effort, to the banner.

    A windowed (no-console) build discards stderr, so without this an uncaught
    exception in a Qt slot vanishes silently. Logging its class and frames makes
    the next such failure diagnosable from the log file; the message stays out,
    since it can quote the document.
    """

    def hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_tb: TracebackType | None,
    ) -> None:
        log_error(f"Uncaught exception: {error_trace(exc_value)}")
        with contextlib.suppress(Exception):  # best-effort during a crash
            bridge.report_uncaught(exc_type.__name__)
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = hook


def launch(app: QGuiApplication) -> tuple[QQmlApplicationEngine, ConsoleBridge]:
    """Open the window, log uncaught errors, then read the hardware on a worker.

    The model check waits for the hardware report, so the first load sees it.

    Returns:
        The engine and its bridge; the caller keeps both alive.
    """
    engine, bridge = create_engine(app)
    _install_excepthook(bridge)
    bridge.start_up()
    return engine, bridge


class SmokeTestError(RuntimeError):
    """A part of the application the smoke run checks did not start."""


def _spin(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


def _import_model_runtime() -> bool:
    """Load ``llama_cpp`` through the library-set selector, without loading a model.

    Returns:
        Whether the runtime is installed. A runtime that is installed but fails
        to load (a missing shared library) raises.

    Raises:
        NativeLoadError: The runtime is installed and no library set loads.
    """
    try:
        _ = native.select_native()
    except native.NativeLoadError as exc:
        missing = exc.__cause__
        if isinstance(missing, ModuleNotFoundError) and missing.name == "llama_cpp":
            return False
        raise
    return True


def _smoke_steps(app: QGuiApplication) -> None:
    """Start every part of the application but the model; raise on the first that fails.

    The settings file is read and written back with the values read; the
    caller has pointed the app data at a temp dir, so this is never the user's.
    """
    if not register_fonts():
        msg = "no bundled fonts registered"
        raise SmokeTestError(msg)
    # Main.qml instantiates every screen, so a screen that fails to load fails here.
    engine, bridge = create_engine(app)
    try:
        settings = load_settings()
        saved = save_settings(settings)
        if not saved or not settings_path().is_file() or load_settings() != settings:
            msg = f"settings did not round-trip through {settings_path()}"
            raise SmokeTestError(msg)
        runtime = _import_model_runtime()
        log_info(f"Smoke test: model runtime {'imported' if runtime else 'not installed'}")
        _spin(_SMOKE_SETTLE_MS)
    finally:
        # The window's bindings read the bridge: delete the engine first, also
        # when a step failed and its traceback still holds this frame.
        del engine
        _spin(0)
        bridge.shutdown()


def smoke_test(app: QGuiApplication, result: Path | None = None) -> int:
    """Run the smoke steps; a failed step or any Qt warning on the way is a failure.

    Args:
        app: The running application.
        result: Where the passing line is also written, if anywhere.

    Returns:
        0 after printing ``DocSummarizer <version> smoke ok`` (to ``result`` as
        well, when given); 1 after writing what failed to stderr.
    """
    problems: list[str] = []

    def collect(mode: QtMsgType, context: QMessageLogContext, message: str) -> None:
        if mode in _QT_PROBLEMS:
            problems.append(f"{context.category}: {message}")

    previous = qInstallMessageHandler(collect)
    try:
        _smoke_steps(app)
    except Exception:  # every failure is the result: report it, exit 1
        logger = get_logger()
        logger.exception("Smoke test failed")
        traceback.print_exc()
        return 1
    finally:
        _ = qInstallMessageHandler(previous)
    if problems:
        log_error(f"Smoke test: {len(problems)} Qt warnings")
        _ = sys.stderr.write("".join(f"{problem}\n" for problem in problems))
        return 1
    log_info("Smoke test passed")
    line = f"DocSummarizer {__version__} smoke ok\n"
    if result is not None:
        _ = result.write_text(line, encoding="utf-8")
    # The stubs promise a stream; a windowed Windows build has none.
    if cast("object", sys.stdout) is not None:
        _ = sys.stdout.write(line)
    return 0


def _application(args: list[str]) -> QGuiApplication:
    """The process's Qt application: the one already running, or a new one."""
    existing = QGuiApplication.instance()
    if isinstance(existing, QGuiApplication):
        return existing
    app = QGuiApplication(args)
    app.setApplicationName("DocSummarizer")
    app.setOrganizationName("DocSummarizer")
    return app


def _smoke_main(args: list[str]) -> int:
    """Run the smoke test with its app data in a fresh temp dir, deleted afterwards.

    The user's settings, logs and models are never read or written: a settings
    read that fell back to defaults would otherwise be saved over their file.

    Args:
        args: The command line without ``--smoke-test``; a ``--smoke-result``
            in it is taken out with its path.

    Returns:
        The smoke test's exit status, or ``USAGE_ERROR`` when
        ``--smoke-result`` has no path.
    """
    result: Path | None = None
    if SMOKE_RESULT_FLAG in args:
        at = args.index(SMOKE_RESULT_FLAG)
        if at + 1 == len(args):
            _ = sys.stderr.write(f"{SMOKE_RESULT_FLAG} needs a path\n")
            return USAGE_ERROR
        result = Path(args[at + 1])
        args = args[:at] + args[at + 2 :]
    with (
        tempfile.TemporaryDirectory(prefix="DocSummarizer-smoke-") as tmp,
        redirected_app_data(Path(tmp)),
    ):
        try:
            log_startup()
            use_bundled_font_dir()
            return smoke_test(_application(args), result)
        finally:
            # Close the run's log file so the directory can be deleted (Windows
            # refuses to delete an open file). The handler left in its place
            # keeps a later log call from opening a file in the user's app data.
            logger = get_logger()
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()
            logger.addHandler(logging.NullHandler())


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the DocSummarizer console UI, or with ``--smoke-test`` check that it starts.

    Args:
        argv: The command line, program name first; ``sys.argv`` when omitted.

    Returns:
        The process exit status.
    """
    args = list(sys.argv if argv is None else argv)
    if SMOKE_TEST_FLAG in args:
        return _smoke_main([arg for arg in args if arg != SMOKE_TEST_FLAG])
    log_startup()
    log_info(f"version={__version__}")
    app = _application(args)
    # Keep the engine referenced for the app's lifetime (GC would tear down the
    # window).
    _engine, _bridge = launch(app)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
