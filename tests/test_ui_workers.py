# SPDX-License-Identifier: MIT
"""Tests for the thread-pool worker: it reports its result or its error by signal."""

from __future__ import annotations

import logging
from typing import NoReturn

import pytest

from docsummarizer.ui.workers import Worker, WorkError, attempt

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
