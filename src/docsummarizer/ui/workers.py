# SPDX-License-Identifier: MIT
"""Background workers for the Qt UI.

Long operations (model load, summarize, batch) run on a ``QThreadPool`` so the
UI thread stays responsive; a model download, import or hash runs on a daemon
thread instead, so quitting never waits for it. A worker never touches QML
directly — it reports back via signals, which Qt delivers on the receiver's
(UI) thread.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, final

from PySide6.QtCore import QObject, QRunnable, Signal
from typing_extensions import override

from docsummarizer.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Callable


@final
class WorkerSignals(QObject):
    """Result channel for a :class:`Worker` (a QObject so signals are bound).

    ``post`` carries progress the work reports while it runs; it arrives in
    order, ahead of ``done`` or ``failed``.
    """

    done = Signal(object)
    failed = Signal(str)
    post = Signal(object)


def _call_and_report(signals: WorkerSignals, fn: Callable[[], object]) -> None:
    """Call ``fn`` and emit its result or its error message; the thread never crashes."""
    try:
        result = fn()
    except Exception as exc:  # the worker thread's edge: report, never crash the thread
        logger = get_logger()
        logger.exception("Worker failed")

        signals.failed.emit(str(exc))

    else:
        signals.done.emit(result)


@final
class Worker(QRunnable):
    """Run ``fn()`` off the UI thread, reporting via signals.

    Emits ``signals.done(result)`` on success or ``signals.failed(message)`` on
    any exception — the pool thread never crashes on a backend error.
    """

    def __init__(self, fn: Callable[[], object]) -> None:
        """Wrap ``fn``; nothing runs until the pool calls :meth:`run`."""
        super().__init__()
        self._fn = fn
        self.signals = WorkerSignals()

    @override
    def run(self) -> None:
        """Call ``fn`` and emit its result or its error message."""
        _call_and_report(self.signals, self._fn)


@final
class DaemonWorker:
    """Run ``fn(post)`` on a daemon thread, reporting via signals as :class:`Worker` does.

    ``post`` emits ``signals.post`` and may be called from any thread. Qt waits
    for its pool's threads at exit; nothing waits for this one, so a transfer
    stuck on a silent server cannot hold the app open.
    """

    def __init__(self, fn: Callable[[Callable[[object], None]], object]) -> None:
        """Wrap ``fn``; nothing runs until :meth:`start`."""
        self._fn = fn
        self.signals = WorkerSignals()
        self.thread = threading.Thread(target=self._run, name="acquisition", daemon=True)

    def start(self) -> None:
        """Start ``fn`` on its own daemon thread."""
        self.thread.start()

    def _run(self) -> None:
        _call_and_report(self.signals, lambda: self._fn(self.signals.post.emit))
