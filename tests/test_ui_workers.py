# SPDX-License-Identifier: MIT
"""Tests for the thread-pool worker: it reports its result or its error by signal."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, NoReturn

import pytest
import shiboken6
from PySide6.QtCore import QObject

from docsummarizer.ui.workers import Worker, WorkError, WorkerSignals, attempt

if TYPE_CHECKING:
    from collections.abc import Callable

# Stands for document text an exception's message quotes.
_QUOTED = "SENTINEL sentence"


def _failures(worker: Worker) -> list[tuple[str, str]]:
    """Each failure ``worker`` reports from now on: the error's class and its message."""
    failures: list[tuple[str, str]] = []

    def record(error_class: str, message: str) -> None:
        failures.append((error_class, message))

    _ = worker.signals.failed.connect(record)
    return failures


def test_run_emits_the_result() -> None:
    worker = Worker(lambda: 42)
    results: list[object] = []
    failures = _failures(worker)
    _ = worker.signals.done.connect(results.append)

    worker.run()

    assert results == [42]
    assert failures == []


def test_run_emits_the_error_instead_of_raising(caplog: pytest.LogCaptureFixture) -> None:
    """The class and the message are reported; the log gets the class and where it broke.

    Mutation caught: a log line with the message, which can quote the document.
    """

    def broken() -> NoReturn:
        msg = "no such file"
        raise OSError(msg)

    worker = Worker(broken)
    results: list[object] = []
    failures = _failures(worker)
    _ = worker.signals.done.connect(results.append)
    caplog.set_level(logging.DEBUG)

    worker.run()

    assert results == []
    assert failures == [("OSError", "no such file")]
    logged = "\n".join(logging.Formatter().format(record) for record in caplog.records)
    assert "Worker failed: OSError" in logged
    assert "in broken" in logged
    assert "no such file" not in logged


@pytest.mark.parametrize("cause", ["named", "implied", "hidden"])
def test_the_log_follows_the_chain_behind_an_error(
    cause: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The error's cause is logged as the error is, class and frames; ``from None`` hides it.

    Mutation caught: a log that stops at the last error, so the one that
    started it is lost.
    """

    def first() -> NoReturn:
        raise OSError(_QUOTED)

    def second() -> NoReturn:
        raise ValueError(_QUOTED)

    def broken() -> NoReturn:
        try:
            first()
        except OSError as error:
            if cause == "named":
                raise ValueError(_QUOTED) from error
            if cause == "hidden":
                raise ValueError(_QUOTED) from None
            second()

    outcome = attempt(broken)

    logged = "\n".join(logging.Formatter().format(record) for record in caplog.records)
    assert outcome == WorkError("ValueError", _QUOTED)
    assert "Worker failed: ValueError" in logged
    assert [text in logged for text in ("OSError", "in first")] == [cause != "hidden"] * 2
    assert _QUOTED not in logged


def test_the_log_of_a_circular_chain_ends(caplog: pytest.LogCaptureFixture) -> None:
    """Two errors that name each other are logged once each."""

    def broken() -> NoReturn:
        first, second = OSError(_QUOTED), ValueError(_QUOTED)
        second.__cause__ = first
        first.__cause__ = second
        raise second

    _ = attempt(broken)

    assert [caplog.text.count(name) for name in ("ValueError\n", "OSError\n")] == [1, 1]


@pytest.mark.parametrize("ends", ["result", "error"])
def test_a_worker_has_finished_once_its_result_is_on_its_way(ends: str) -> None:
    """Who waits for the end finds the result already sent, after an error too.

    Mutation caught: the end told before the result, or only when nothing broke.
    """

    def work() -> None:
        if ends == "error":
            raise OSError

    worker = Worker(work)
    finished: list[bool] = []

    def note(*_values: object) -> None:
        finished.append(worker.finished.is_set())

    _ = worker.signals.done.connect(note)
    _ = worker.signals.failed.connect(note)

    worker.run()

    assert (finished, worker.finished.is_set()) == ([False], True)


@pytest.mark.parametrize("sends", ["result", "error", "post"])
def test_a_worker_that_outlives_its_receiver_ends_without_a_word(
    sends: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The app is gone when the work ends: nobody is left to tell, so nothing breaks.

    Mutation caught: an emit that raises "Signal source has been deleted".
    """
    ended: list[str] = []

    def work() -> None:
        if sends == "post":
            worker.post("progress")
        ended.append(sends)
        if sends == "error":
            raise OSError

    worker = Worker(work)
    shiboken6.delete(worker.signals)

    worker.run()

    assert (ended, worker.finished.is_set()) == ([sends], True)
    assert [record.message.split(":")[0] for record in caplog.records] == (
        ["Worker failed"] if sends == "error" else []
    )


_CALLS = 1000
# Other threads and caches move the counts by a few; a lost reference per call, by _CALLS.
_NOISE = _CALLS // 10


def _lost(constant: object, call: Callable[[], object]) -> int:
    """How many references to ``constant`` are gone after ``_CALLS`` times ``call``."""
    spare = [constant] * _CALLS * 2  # so that a loss fails the test, not the interpreter
    before = sys.getrefcount(constant)
    for _ in range(_CALLS):
        _ = call()
    lost = before - sys.getrefcount(constant)
    del spare
    return lost


def test_qt_calls_give_back_no_reference_they_never_took() -> None:
    """An emit costs no reference to True, a call that returns nothing none to None.

    Python counts both before 3.12 and aborts when either runs out, which
    PySide6 6.12.0 brought about there. From 3.12 on they are immortal and
    their counts stand still.
    """
    signals = WorkerSignals()
    plain = QObject()

    lost = {
        "True": _lost(constant=True, call=lambda: signals.done.emit(1)),
        "None": _lost(constant=None, call=lambda: plain.setObjectName("x")),
    }

    assert {name: count for name, count in lost.items() if count > _NOISE} == {}
