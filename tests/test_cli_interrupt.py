# SPDX-License-Identifier: MIT
"""Tests for Ctrl-C in the CLI from the model step on.

The first Ctrl-C stops a running summary or download through the cancel flag
it polls, and interrupts anything else; a second one ends the process at
once. Every test runs with a recording SIGINT handler of its own installed:
a CLI that installs none leaves the signal to that handler instead of
interrupting pytest, and each test checks the recorder is current again
after ``main`` returns.
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing.context
import os
import signal
import subprocess
import sys
import threading
import time
from typing import TYPE_CHECKING, NoReturn, cast

import pytest

from docsummarizer import acquisition, cli, hardware, io_helpers, model_files
from docsummarizer.model_manager import SummarizationCancelledError
from docsummarizer.paths import app_data_dir
from tests import render_fakes
from tests.acquisition_fakes import refuse_connections
from tests.cli_support import (
    FakeFactory,
    fake_native,
    fake_report,
    present_verified,
    run_cli,
    start_driver,
    synthetic_catalog,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from types import FrameType
    from typing import IO

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelConfig
    from tests.cli_support import CliResult

_LOG = logging.getLogger(__name__)
_DOC = "doc.txt"
# A fake waits at most this many polls for the cancel flag; the CLI's handler
# sets it before the first.
_POLLS = 30
_POLL_SECONDS = 0.1
_MARKERS = "gpu-inflight-*.json"


class _Recorder:
    """A SIGINT handler that only records each signal."""

    def __init__(self) -> None:
        self.hits: int = 0

    def __call__(self, _signum: int, _frame: FrameType | None) -> None:
        self.hits += 1


@pytest.fixture(autouse=True)
def recorder() -> Iterator[_Recorder]:
    """Install a recording SIGINT handler; after the test, check it is the current one."""
    recording = _Recorder()
    previous = signal.signal(signal.SIGINT, recording)
    try:
        yield recording
        assert signal.getsignal(signal.SIGINT) is recording, "the CLI's handler was left in place"
    finally:
        _ = signal.signal(signal.SIGINT, previous)


def _ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The synthetic model present and verified, a document at ``tmp_path / _DOC``.

    The working folder stays where it is: the render check's child process
    starts there. Returns the connection attempts, every one refused.
    """
    attempts = refuse_connections(monkeypatch)
    entry, data = synthetic_catalog(monkeypatch, tmp_path)
    _ = present_verified(entry, data)
    _ = (tmp_path / _DOC).write_text("some text", encoding="utf-8")
    return attempts


def _absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModelConfig, list[str]]:
    """The synthetic model not downloaded, a document, the folder entered.

    Returns the entry and the connection attempts, every one refused.
    """
    monkeypatch.setenv("HF_ENDPOINT", "http://127.0.0.1:9")
    attempts = refuse_connections(monkeypatch)
    entry, _data = synthetic_catalog(monkeypatch, tmp_path)
    _ = (tmp_path / _DOC).write_text("some text", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return entry, attempts


def _wait_for(flag: Callable[[], bool]) -> bool:
    """Poll `flag` the way a model or a download does; whether it turned true."""
    for _ in range(_POLLS):
        if flag():
            return True
        time.sleep(_POLL_SECONDS)
    return False


@pytest.mark.parametrize("ending", ["raises", "returns", "breaks"])
def test_first_ctrl_c_stops_the_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: _Recorder, ending: str
) -> None:
    """The first Ctrl-C in a summary sets the flag the model polls; nothing is written.

    `returns` is a model that finishes its summary after the flag was set: the
    finished summary is not published either. `breaks` is one that fails
    instead: the user stopped the run, so it does not end as a failed one.
    Catches a first hit that raises KeyboardInterrupt (the model never sees
    the flag), a summary request started without the flag, a summary published
    after the stop, and a failure reported after it.
    """
    attempts = _ready(tmp_path, monkeypatch)
    target = tmp_path / "summary.txt"
    seen: list[bool] = []

    def interrupted(_plan: ComputePlan, options: dict[str, object]) -> None:
        should_cancel = cast("Callable[[], bool] | None", options["should_cancel"])
        signal.raise_signal(signal.SIGINT)
        seen.append(should_cancel is not None and _wait_for(should_cancel))
        if seen[-1] and ending == "raises":
            raise SummarizationCancelledError
        if ending == "breaks":
            msg = "model step failed"
            raise RuntimeError(msg)

    factory = FakeFactory(during_request=interrupted)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = factory.install(mp)
        result = run_cli([str(tmp_path / _DOC), "-o", str(target)])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert seen == [True]
    assert recorder.hits == 0
    assert "Traceback" not in result.stderr
    assert factory.closed == 1
    assert not target.exists()
    assert list(tmp_path.glob("*.partial")) == []
    assert "  stopped" in result.stderr.splitlines()
    assert "Stopped after 0/1 (0 written)" in result.stderr
    assert "Done:" not in result.stderr
    assert attempts == []


def _ctrl_c_in_a_native_callback() -> None:
    """Ctrl-C inside a callback a C function makes, where a raised exception cannot get out."""
    callback = ctypes.CFUNCTYPE(None)(lambda: signal.raise_signal(signal.SIGINT))
    callback()


@pytest.mark.parametrize("when", ["load", "cpu-rebuild"])
def test_first_ctrl_c_in_a_native_load_stops_the_run_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: _Recorder, when: str
) -> None:
    """A Ctrl-C while the model loads stops the run once the load returns: no summary starts.

    The load is one native call whose Python runs only in callbacks (llama's
    log), and the handler runs inside one. `cpu-rebuild` is the build onto
    the processor after the graphics card failed a request. Catches a first
    hit that raises there: the callback swallows the KeyboardInterrupt and
    the run goes on to summarize.
    """
    attempts = _ready(tmp_path, monkeypatch)
    target = tmp_path / "summary.txt"
    markers = app_data_dir("config")
    held: list[bool] = []
    unraisable: list[object] = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)

    def build(plan: ComputePlan) -> None:
        if (plan.device is None) == (when == "cpu-rebuild"):
            held.append(any(markers.glob(_MARKERS)))
            _ctrl_c_in_a_native_callback()

    factory = FakeFactory(during_build=build, decode_code=-3 if when == "cpu-rebuild" else None)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=True), chat_format=render_fakes)
        _ = factory.install(mp)
        result = run_cli([str(tmp_path / _DOC), "-o", str(target)])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert held == [when == "load"]
    assert unraisable == []
    assert recorder.hits == 0
    assert len(factory.requests) == (when == "cpu-rebuild")
    assert factory.closed == len(factory.calls)
    assert "Stopped after 0/1 (0 written)" in result.stderr
    assert "Traceback" not in result.stderr
    assert not target.exists()
    assert sorted(markers.glob(_MARKERS)) == []
    assert attempts == []


@pytest.mark.parametrize("argv", [[_DOC], ["--list-models"]], ids=["run", "list-models"])
def test_ctrl_c_as_a_check_process_starts_leaves_none_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    """Ctrl-C right as a chat-template check process starts: every one has ended by the exit.

    Catches a KeyboardInterrupt raised out of the start, before the check can
    end its process: the orphan outlives the run and prints a traceback when
    it finds its parent gone.
    """
    attempts = _ready(tmp_path, monkeypatch)
    started: list[multiprocessing.context.SpawnProcess] = []
    start = multiprocessing.context.SpawnProcess.start

    def start_then_ctrl_c(process: multiprocessing.context.SpawnProcess) -> None:
        start(process)
        started.append(process)
        if len(started) == 1:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", start_then_ctrl_c)
    factory = FakeFactory()
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = factory.install(mp)
        argv = [str(tmp_path / arg) if arg == _DOC else arg for arg in argv]
        result = run_cli(argv)
    running = [process for process in started if process.is_alive()]
    for process in running:
        process.terminate()
        process.join()

    _LOG.info("stderr=%r stdout=%r", result.stderr, result.stdout)
    assert started, "no check process started"
    assert running == []
    assert [process.exitcode for process in started] == [0] * len(started)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert result.stdout == ""
    assert factory.calls == []
    assert "Traceback" not in result.stderr
    assert attempts == []


@pytest.mark.skipif(sys.platform == "win32", reason="a child's Ctrl-C needs a console there")
@pytest.mark.parametrize(
    ("mode", "gap"),
    [("gpu-summary", 0.2), ("gpu-load", 0.05)],
    ids=["in-a-callback", "no-python-running"],
)
def test_second_ctrl_c_exits_at_once(tmp_path: Path, mode: str, gap: float) -> None:
    """A second Ctrl-C ends the process within a second and leaves no GPU in-flight marker.

    The child holds the GPU guard through a native call: in a summary whose
    Python runs only in callbacks and ignores the flag, as llama's can; or in
    a model load that runs no Python at all, where both signals reach the
    Python handler as one call once it returns. Catches a second hit that
    raises KeyboardInterrupt (ctypes swallows it in the callback, and the run
    ends about ten seconds later), one that skips the marker removal (the
    next launch would suspend the GPU), and presses counted by the Python
    handler alone (the load's two count as one).
    """
    config = app_data_dir("config")
    with start_driver(mode, tmp_path) as child:
        stderr = cast("IO[str]", child.stderr)
        lines: list[str] = []
        while (line := stderr.readline()) and line.strip() != "READY":
            lines.append(line)
        held = sorted(config.glob(_MARKERS))
        child.send_signal(signal.SIGINT)
        time.sleep(gap)
        child.send_signal(signal.SIGINT)
        sent = time.monotonic()
        try:
            code = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            code = None
        elapsed = time.monotonic() - sent
        rest = stderr.read()

    _LOG.info("before=%r after=%r elapsed=%.3f", lines, rest, elapsed)
    assert line.strip() == "READY", lines
    assert held, "the native call did not hold the GPU guard"
    assert code == cli.EXIT_INTERRUPTED, rest
    assert elapsed < 1.0
    assert sorted(config.glob(_MARKERS)) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows ends a console by its events")
@pytest.mark.parametrize("mode", ["gpu-summary", "gpu-load"])
@pytest.mark.parametrize("name", ["SIGHUP", "SIGTERM"])
def test_an_ended_terminal_leaves_no_gpu_marker(tmp_path: Path, name: str, mode: str) -> None:
    """Closing the terminal, or a plain kill, ends the run at once and keeps the graphics card.

    Catches the signal's default action: the marker of the running request
    stays, and the next launch turns the card off for this version of the app.
    So does a handler that waits for a model load, which runs no Python.
    """
    ending = signal.Signals[name]
    config = app_data_dir("config")
    with start_driver(mode, tmp_path) as child:
        stderr = cast("IO[str]", child.stderr)
        while (line := stderr.readline()) and line.strip() != "READY":
            pass
        held = sorted(config.glob(_MARKERS))
        child.send_signal(ending)
        sent = time.monotonic()
        try:
            code = child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            code = None
        elapsed = time.monotonic() - sent

    _LOG.info("code=%s elapsed=%.3f", code, elapsed)
    assert held, "the native call did not hold the GPU guard"
    assert sorted(config.glob(_MARKERS)) == []
    assert code == 128 + ending  # what a shell reports for a process the signal ended
    assert elapsed < 1.0


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGHUP")
def test_an_ignored_hangup_stays_ignored() -> None:
    """Catches a run started under ``nohup`` that ends with its terminal after all."""
    hangup = signal.Signals["SIGHUP"]
    before = signal.signal(hangup, signal.SIG_IGN)
    try:
        with cli._Stop().installed():
            during = signal.getsignal(hangup)
        after = signal.getsignal(hangup)
    finally:
        _ = signal.signal(hangup, before)

    assert during is signal.SIG_IGN
    assert after is signal.SIG_IGN


def test_a_closing_console_removes_the_gpu_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close, log-off and shutdown end the run themselves; Ctrl-Break is left to Windows.

    Catches a console event that leaves the marker behind, and one counted as
    a press of Ctrl-C.
    """
    presses: list[None] = []
    cleared: list[None] = []
    exits: list[int] = []
    monkeypatch.setattr(hardware, "clear_inflight_marker", lambda: cleared.append(None))
    monkeypatch.setattr(os, "_exit", exits.append)
    seen: dict[str, tuple[int, int, int]] = {}
    for name, event in {"ctrl-c": 0, "break": 1, "close": 2, "log-off": 5, "shutdown": 6}.items():
        presses.clear()
        cleared.clear()
        exits.clear()
        handled = cli._on_console_event(event, lambda: presses.append(None))
        assert handled == 0, name
        seen[name] = (len(presses), len(cleared), len(exits))

    ended = (0, 1, 1)
    assert seen == {
        "ctrl-c": (1, 0, 0),
        "break": (0, 1, 0),
        "close": ended,
        "log-off": ended,
        "shutdown": ended,
    }


@pytest.mark.windows
@pytest.mark.parametrize("fmt", ["txt", "docx"])
def test_ctrl_c_while_a_summary_is_written_counts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: _Recorder, fmt: str
) -> None:
    """A Ctrl-C during the write lets it finish, counts it, and starts no other input.

    Catches a stop line that denies a file the run did write, and, on Windows,
    an interrupted Word file whose cleanup turned the stop into a failed input.
    """
    attempts = _ready(tmp_path, monkeypatch)
    source = tmp_path / "in"
    source.mkdir()
    for name in ("a.txt", "b.txt"):
        _ = (source / name).write_text("some text", encoding="utf-8")
    real = io_helpers.publish

    def publish_then_ctrl_c(tmp: Path, target: Path, *, replace: bool) -> bool:
        done = real(tmp, target, replace=replace)
        signal.raise_signal(signal.SIGINT)
        return done

    monkeypatch.setattr(io_helpers, "publish", publish_then_ctrl_c)
    out = tmp_path / "out"
    factory = FakeFactory()
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = factory.install(mp)
        result = run_cli([str(source), "-o", str(out), "--format", fmt])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert [path.name for path in out.iterdir()] == [f"a.txt.detailed.{fmt}"]
    assert "Stopped after 1/2 (1 written)" in result.stderr
    assert len(factory.requests) == 1
    assert recorder.hits == 0
    assert attempts == []


@pytest.mark.parametrize("flags", [[], ["--gpu"]], ids=["automatic", "gpu"])
def test_ctrl_c_as_the_card_fails_is_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    """A card that fails after Ctrl-C ends the run as stopped, and loads nothing again.

    Catches the whole model loaded onto the processor only to stop there, and
    a `--gpu` run that reports a failure instead of the stop.
    """
    _ = _ready(tmp_path, monkeypatch)

    def ctrl_c(_plan: ComputePlan, _options: dict[str, object]) -> None:
        signal.raise_signal(signal.SIGINT)

    factory = FakeFactory(during_request=ctrl_c, decode_code=-3)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=True), chat_format=render_fakes)
        _ = factory.install(mp)
        result = run_cli([str(tmp_path / _DOC), *flags])

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert len(factory.calls) == 1
    assert "Stopped after 0/1 (0 written)" in result.stderr
    assert "FAILED" not in result.stderr


def test_the_stop_line_starts_on_its_own_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Catches the stop line glued to the redrawn `step 3/3` when printing is interrupted."""
    _ = _ready(tmp_path, monkeypatch)

    def interrupted(*_args: object, **_kwargs: object) -> NoReturn:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "render_summary", interrupted)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = FakeFactory(progress_steps=3).install(mp)
        result = run_cli([str(tmp_path / _DOC)], tty=True)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED
    assert "step 3/3\nStopped after 0/1" in result.stderr


class _ExitedError(Exception):
    """Stands in for the process ending."""


def test_exit_at_once_ends_the_check_processes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The second Ctrl-C's exit ends a live check process before the process goes.

    Catches an exit that leaves one behind: it finds its parent gone and
    prints a traceback over the console after the run has ended.
    """
    exits: list[int] = []

    def record_exit(code: int) -> NoReturn:
        exits.append(code)
        raise _ExitedError

    context = multiprocessing.get_context("spawn")
    process = context.Process(target=time.sleep, args=(60,), daemon=True)
    process.start()
    monkeypatch.setattr(os, "_exit", record_exit)
    try:
        with pytest.raises(_ExitedError):
            cli._exit_interrupted()
        process.join(5)
        alive = process.is_alive()
    finally:
        process.kill()
        process.join()

    assert exits == [cli.EXIT_INTERRUPTED]
    assert not alive


@pytest.mark.skipif(sys.platform == "win32", reason="Windows counts presses through the console")
def test_each_ctrl_c_is_counted_off_the_main_thread(recorder: _Recorder) -> None:
    """Each SIGINT reaches the counter as it arrives; the block then gives back the wakeup fd.

    Catches a press counted only when the main thread runs Python again, and
    a block that leaves its wakeup fd or its reading thread behind.
    """
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)
    presses: list[str] = []
    previous = signal.set_wakeup_fd(write_end)
    try:
        with cli._watch_presses(lambda: presses.append(threading.current_thread().name)):
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
            counted = _wait_for(lambda: len(presses) == 2)
        restored = signal.set_wakeup_fd(previous)
    finally:
        os.close(read_end)
        os.close(write_end)
    readers = [thread for thread in threading.enumerate() if thread.name in presses]

    assert counted, presses
    assert recorder.hits == 2
    assert threading.main_thread().name not in presses
    assert restored == write_end
    assert readers == []


def test_console_ctrl_c_reaches_the_counter() -> None:
    """A console Ctrl-C reaches the counter and is passed on; Ctrl-Break is only passed on.

    Catches a console handler that swallows the event (Python's own handler
    would never see it) or counts the wrong one.
    """
    if sys.platform != "win32":
        pytest.skip("the console handler is Windows'")
    presses: list[None] = []
    handler = cli._console_handler(lambda: presses.append(None))

    assert handler(cli._CTRL_BREAK_EVENT) == 0
    assert presses == []
    assert handler(cli._CTRL_C_EVENT) == 0
    assert presses == [None]


@pytest.mark.parametrize("argv", [[_DOC], ["--download-only"]], ids=["run", "download-only"])
def test_ctrl_c_during_transfer_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    """The first Ctrl-C in a download sets the flag it polls; the part stays to resume.

    Catches a download started without the flag, and a first hit that raises
    KeyboardInterrupt in it (the transfer never sees the flag).
    """
    entry, attempts = _absent(tmp_path, monkeypatch)
    models = model_files.resolve_models_dir(None)
    part = acquisition.partial_path(entry, models)
    part.parent.mkdir(parents=True, exist_ok=True)
    _ = part.write_bytes(b"\x01" * 1000)
    seen: list[bool] = []

    def download(
        entry: ModelConfig,
        models_dir: Path,
        *,
        on_progress: Callable[[acquisition.TransferProgress], None],
        should_cancel: Callable[[], bool],
    ) -> Path:
        on_progress(acquisition.TransferProgress(1000, entry.size_bytes, 0.0, None, 1, None))
        signal.raise_signal(signal.SIGINT)
        seen.append(_wait_for(should_cancel))
        if seen[-1]:
            raise acquisition.AcquisitionCancelledError
        return models_dir / entry.filename

    monkeypatch.setattr(acquisition, "download", download)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        factory = FakeFactory().install(mp)
        result = run_cli(argv, stdin_lines=["y\n"], tty=True)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert seen == [True]
    assert part.read_bytes() == b"\x01" * 1000
    assert "Traceback" not in result.stderr
    assert "1,000 of" in result.stderr
    assert "run the same command to resume" in result.stderr
    assert factory.calls == []
    assert attempts == []


def test_ctrl_c_at_consent_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl-C at the download question exits 130: nothing downloads, nothing connects.

    Catches a prompt read with Ctrl-C ignored (the answer after it would
    download) and a traceback on the way out.
    """
    _entry, attempts = _absent(tmp_path, monkeypatch)
    transfers: list[object] = []

    def download(*args: object, **_kwargs: object) -> Path:
        transfers.append(args)
        network: acquisition.ErrorKind = "network"
        raise acquisition.AcquisitionError(network)

    def ctrl_c_then_yes() -> str:
        signal.raise_signal(signal.SIGINT)
        return "y\n"

    monkeypatch.setattr(acquisition, "download", download)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = FakeFactory().install(mp)
        result = run_cli([_DOC], stdin_lines=[ctrl_c_then_yes], tty=True)

    _LOG.info("stderr=%r", result.stderr)
    assert result.code == cli.EXIT_INTERRUPTED, result.stderr
    assert transfers == []
    assert attempts == []
    assert "Traceback" not in result.stderr
    assert "Stopped after 0/1 (0 written)" in result.stderr


def _interrupted_read() -> str:
    """A read of the prompt's answer that Ctrl-C interrupts."""
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("answer", "code", "said"),
    [
        (_interrupted_read, cli.EXIT_INTERRUPTED, "Stopped after 0/1 (0 written)"),
        (None, cli.EXIT_UNAVAILABLE, "Error: nothing was downloaded"),
    ],
    ids=["ctrl-c", "end-of-input"],
)
def test_prompt_left_without_an_answer_ends_its_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[], str] | None,
    code: int,
    said: str,
) -> None:
    """Ctrl-C or end of input at the download question prints its line on a line of its own.

    The question ends without a line break and neither echoes one. Catches the
    stop or refusal line glued to the end of the question.
    """
    _ = _absent(tmp_path, monkeypatch)
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = FakeFactory().install(mp)
        result = run_cli([_DOC], stdin_lines=[] if answer is None else [answer], tty=True)

    lines = result.stderr.splitlines()
    _LOG.info("stderr=%r", result.stderr)
    (question,) = [line for line in lines if "[y/N]" in line]
    assert result.code == code, result.stderr
    assert question.endswith("[y/N] ")
    assert lines[lines.index(question) + 1].startswith(said)
    assert "Traceback" not in result.stderr


def test_main_on_a_worker_thread_installs_no_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorder: _Recorder
) -> None:
    """`main` off the main thread runs to its end and leaves the SIGINT handler alone.

    Catches a handler installed off the main thread, which Python refuses
    with ValueError.
    """
    _ = _ready(tmp_path, monkeypatch)
    results: list[CliResult] = []
    with pytest.MonkeyPatch.context() as mp:
        _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
        _ = FakeFactory().install(mp)
        doc = str(tmp_path / _DOC)
        worker = threading.Thread(target=lambda: results.append(run_cli([doc])), name="cli")
        worker.start()
        worker.join(timeout=60)

    assert [result.code for result in results] == [cli.EXIT_OK], results
    assert signal.getsignal(signal.SIGINT) is recorder
