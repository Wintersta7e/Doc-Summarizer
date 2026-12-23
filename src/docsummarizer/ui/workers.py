# SPDX-License-Identifier: MIT
"""Background workers for the Qt UI.

Long operations (model load, summarize, batch) run on a ``QThreadPool`` so the
UI thread stays responsive; a document's read and a model download, import or
hash run on a daemon thread instead, so quitting never waits for them. A worker never touches QML
directly — it reports back via signals, which Qt delivers on the receiver's
(UI) thread.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, final

from PySide6.QtCore import QObject, QRunnable, Signal
from typing_extensions import override

from docsummarizer.logger import log_error

if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtCore import SignalInstance

_T = TypeVar("_T")


@final
class WorkerSignals(QObject):
    """Result channel for a :class:`Worker` (a QObject so signals are bound).

    ``post`` carries progress the work reports while it runs; it arrives in
    order, ahead of ``done`` or ``failed``. ``failed`` carries the exception's
    class name, then its message, which can quote the document: show it, never
    log it.
    """

    done = Signal(object)
    failed = Signal(str, str)
    post = Signal(object)


@dataclass(frozen=True)
class WorkError:
    """An exception some work raised: its class's name, and its message."""

    error_class: str
    message: str


def error_trace(error: BaseException) -> str:
    """``error``'s class and frames for the log, then those of each error behind it.

    The messages are left out: any of them can quote the document.
    """
    links: list[BaseException] = []
    link: BaseException | None = error
    while link is not None and link not in links:
        links.append(link)
        link = link.__cause__ if link.__suppress_context__ else link.__context__
    return "Raised after ".join(
        f"{type(link).__name__}\n{''.join(traceback.format_tb(link.__traceback__))}"
        for link in links
    )


def attempt(fn: Callable[[], _T]) -> _T | WorkError:
    """Call ``fn``; an exception comes back as a ``WorkError``.

    The log gets its ``error_trace``, never the message.
    """
    try:
        return fn()
    except Exception as exc:  # the work's edge: report, never crash the thread
        log_error(f"Worker failed: {error_trace(exc)}")
        return WorkError(type(exc).__name__, str(exc))


def _tell(signal: SignalInstance, *values: object) -> None:
    """Emit ``signal``, or do nothing once the app deleted it: nobody is left to tell.

    Work the quit does not wait for can end that late, while the process winds down.
    """
    with contextlib.suppress(RuntimeError):  # all an emit raises: its source is deleted
        signal.emit(*values)


def _call_and_report(signals: WorkerSignals, fn: Callable[[], object]) -> None:
    """Call ``fn`` and emit its result or its error; the thread never crashes."""
    outcome = attempt(fn)
    if isinstance(outcome, WorkError):
        _tell(signals.failed, outcome.error_class, outcome.message)
    else:
        _tell(signals.done, outcome)


@final
class Worker(QRunnable):
    """Run ``fn()`` off the UI thread, reporting via signals: in a pool, or as a thread's target.

    Emits ``signals.done(result)`` on success or ``signals.failed(error_class,
    message)`` on any exception — the thread never crashes on a backend error.
    ``finished`` is set after that, whatever happened. ``waits_on_quit`` marks work
    the app may not quit under: it uses the model or its file, or writes the user's.
    ``own_thread`` marks work that may never end, such as a read from a share that
    went away: it takes no pool thread, and the process ends without it.
    """

    def __init__(
        self, fn: Callable[[], object], *, waits_on_quit: bool = False, own_thread: bool = False
    ) -> None:
        """Wrap ``fn``; nothing runs until something calls :meth:`run`."""
        super().__init__()
        self.fn = fn
        self.waits_on_quit = waits_on_quit
        self.own_thread = own_thread
        self.finished = threading.Event()
        self.signals = WorkerSignals()

    def post(self, value: object) -> None:
        """Emit ``signals.post``; for ``fn`` to call while it runs."""
        _tell(self.signals.post, value)

    @override
    def run(self) -> None:
        """Call ``fn`` and emit its result or its error."""
        try:
            _call_and_report(self.signals, self.fn)
        finally:
            self.finished.set()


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
        post = functools.partial(_tell, self.signals.post)
        _call_and_report(self.signals, lambda: self._fn(post))
