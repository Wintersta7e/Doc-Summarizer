# SPDX-License-Identifier: MIT
"""DocSummarizer's command line interface, for users who prefer a terminal to the GUI.

stdout carries summaries and nothing else; every status, progress and error
line goes to stderr, so a summary can be piped or redirected on its own.
"""

import argparse
import contextlib
import ctypes
import errno
import io
import multiprocessing
import os
import re
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import FrameType
from typing import Literal, NoReturn, Protocol, TextIO, TypeVar, cast

from docsummarizer import __version__, acquisition, hardware, model_files, model_manager, native
from docsummarizer.document_parser import SUPPORTED_EXTENSION_SET, find_documents
from docsummarizer.gguf import IncompatibleModelError, inspect_gguf
from docsummarizer.hardware import ComputePlan, GuardState, HardwareReport, PlanReason
from docsummarizer.io_helpers import (
    EXPORT_FORMATS,
    SKIPPED_EXISTS,
    FolderRunRefusedError,
    ItemOutcome,
    PlannedOutput,
    export_endings,
    folder_inputs,
    format_for_path,
    output_lost,
    plan_folder_run,
    prepare_output_dir,
    publish_planned,
    render_summary,
    same_file,
    step_label,
    summarize_item,
    summary_filename,
)
from docsummarizer.logger import get_logger, log_warning
from docsummarizer.model_manager import (
    LANGUAGE_AUTO,
    OUTPUT_LANGUAGES,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPES,
    ModelConfig,
    ModelRecord,
    StructuredSummary,
    Summarizer,
    SummaryProgress,
    build_model_record,
    local_n_ctx,
    normalize_language,
    resolve_n_ctx,
)
from docsummarizer.non_thinking import ChatFormatModule, check_render, refusal_message
from docsummarizer.settings import (
    GPU_MODE_AUTO,
    GPU_MODE_OFF,
    Settings,
    load_settings,
    settings_path,
)

# The process exit codes: every input summarized; an input or the model failed,
# or what was printed did not all reach its reader; a usage error, refused
# before any model or network step; no model to run; stopped by Ctrl-C.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3
EXIT_INTERRUPTED = 130

# Every C0 control (tab and line breaks included), DEL, every C1 control and the
# bidirectional overrides and isolates: a file name or a model header holding one
# could rewrite the terminal, reorder a line, or forge a column or a row.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _terminal_safe(text: str) -> str:
    """`text` with each character that could steer a terminal shown as its escape."""
    return _UNSAFE.sub(lambda match: match[0].encode("unicode_escape").decode("ascii"), text)


def _discard(stream: TextIO) -> None:
    """Send `stream`, whose last write failed, to the null device from here on.

    The text that failed is still in its buffer: Python would write it again
    as it exits, fail again, and exit 120.
    """
    with contextlib.suppress(OSError):  # a stream without a descriptor has nothing to redirect
        descriptor = stream.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            _ = os.dup2(null, descriptor)
        finally:
            os.close(null)


def _say(text: str) -> None:
    """Write `text` to stderr at once; a stderr that is gone costs the text, never the run."""
    try:
        print(text, end="", file=sys.stderr, flush=True)
    except OSError:
        _discard(sys.stderr)


def _status(line: str = "") -> None:
    """Print one line that is not a summary to stderr, every control shown as an escape."""
    _say(_terminal_safe(line) + "\n")


class _OutputLostError(Exception):
    """stdout took no more text, so nothing after it can be printed; its message says why."""

    def __init__(self, error: OSError) -> None:
        super().__init__(f"could not write to standard output: {error.strerror or error}")
        # A pipe whose reader left is EPIPE; Windows can say EINVAL instead.
        self.reader_left: bool = isinstance(error, BrokenPipeError) or (
            sys.platform == "win32" and error.errno == errno.EINVAL
        )


def _print_out(text: str) -> None:
    """Write `text` to stdout and out of this process, or raise `_OutputLostError`."""
    try:
        print(text, end="", flush=True)
    except OSError as error:
        _discard(sys.stdout)
        raise _OutputLostError(error) from error


class _StopError(Exception):
    """Ends the run early with an exit code; its line is already on stderr."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code: int = code


def _stop(code: int, message: str, *, label: str = "Error") -> NoReturn:
    _status(f"{label}: {message}")
    raise _StopError(code)


def _open_closed_streams() -> bool:
    """Give each standard stream that was never open the null device; whether stdout was one.

    Python shows such a stream as None: it has no `isatty`, and `print` to it
    goes to stdout instead.
    """
    closed = [
        name for name in ("stdin", "stdout", "stderr") if cast("object", getattr(sys, name)) is None
    ]
    for name in closed:
        null = io.FileIO(os.devnull, "r" if name == "stdin" else "w")
        buffer = io.BufferedReader(null) if name == "stdin" else io.BufferedWriter(null)
        setattr(sys, name, io.TextIOWrapper(buffer, encoding="utf-8"))
    return "stdout" in closed


def _utf8_streams() -> None:
    """Write both streams as UTF-8, so a non-Latin name can always be printed.

    A Windows console or pipe defaults to a legacy code page, which cannot
    encode most of the world's scripts.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


Outcome = Literal["written", "skipped", "failed", "stopped"]
_T = TypeVar("_T")

# The console events a Windows console control handler is called with.
_CTRL_C_EVENT = 0
_CTRL_BREAK_EVENT = 1
_ENDING_EVENTS = (2, 5, 6)  # the console closes, the user logs off, the system shuts down

# The signals a closed terminal and a plain `kill` send; Windows sends the events above.
_ENDING_SIGNALS: tuple[signal.Signals, ...] = (
    () if sys.platform == "win32" else (signal.SIGHUP, signal.SIGTERM)
)


def _exit_interrupted(code: int = EXIT_INTERRUPTED) -> NoReturn:
    """End the process at once: only the GPU marker and live check processes go first."""
    hardware.clear_inflight_marker()  # else the next launch would suspend the GPU
    for child in multiprocessing.active_children():
        child.kill()  # an orphan prints a traceback once it finds its parent gone
    os._exit(code)


def _exit_ended(signum: int, _frame: FrameType | None = None) -> NoReturn:
    """End the process for `signum`, with the code a shell gives a process it ended."""
    _exit_interrupted(128 + signum)


def _read_presses(read_end: int, on_press: Callable[[], None]) -> None:
    """Act on each signal byte the wakeup pipe carries, until it is closed.

    A SIGINT calls `on_press`. An ending signal that `_exit_ended` handles
    ends the process here, as the main thread may be in a native call.
    """
    while chunk := os.read(read_end, 64):
        for signum in chunk:
            if signum == signal.SIGINT:
                on_press()
            elif signum in _ENDING_SIGNALS and signal.getsignal(signum) is _exit_ended:
                _exit_ended(signum)


def _on_console_event(event: int, on_press: Callable[[], None]) -> int:
    """Act on a Windows console event; 0, so that Windows and Python still get it.

    Ctrl-C calls `on_press`. The others end the process, by Windows' own hand
    after Ctrl-Break: the GPU marker goes first, or the next launch would
    turn the graphics card off.
    """
    if event == _CTRL_C_EVENT:
        on_press()
    elif event == _CTRL_BREAK_EVENT:
        hardware.clear_inflight_marker()
    elif event in _ENDING_EVENTS:
        _exit_interrupted()
    return 0


if sys.platform == "win32":

    def _console_handler(on_press: Callable[[], None]) -> Callable[[int], int]:
        """A console control handler that gives each event to `_on_console_event`."""

        def handle(event: int) -> int:
            return _on_console_event(event, on_press)

        return ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)(handle)


@contextmanager
def _watch_presses(on_press: Callable[[], None]) -> Generator[None, None, None]:
    """Call `on_press` off the main thread for each Ctrl-C while the block runs.

    Python runs its signal handler only when the main thread runs Python, so
    presses during a native call reach it late, and as one call. Each press
    is seen here as it arrives: on Windows the system calls a console control
    handler on a thread of its own; elsewhere Python's C-level handler writes
    a byte per signal to the wakeup fd, read by a daemon thread. The previous
    wakeup fd comes back after the block. Main thread only.
    """
    if sys.platform == "win32":
        handler = _console_handler(on_press)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        _ = cast("int", kernel32.SetConsoleCtrlHandler(handler, 1))
        try:
            yield
        finally:
            _ = cast("int", kernel32.SetConsoleCtrlHandler(handler, 0))
        return
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)  # the C-level handler must never block
    previous = signal.set_wakeup_fd(write_end, warn_on_full_buffer=False)
    reader = threading.Thread(
        target=_read_presses, args=(read_end, on_press), name="ctrl-c-presses", daemon=True
    )
    reader.start()
    try:
        yield
    finally:
        _ = signal.set_wakeup_fd(previous)
        os.close(write_end)  # the reader sees the end of the pipe and returns
        reader.join()
        os.close(read_end)


class _Stop:
    """Ctrl-C from the model step on: the first stops what can stop, a second ends the process.

    While a summary request or a download runs, the first Ctrl-C sets `cancel`,
    which that operation polls, so it ends at once and cleanly. While a block
    run through `uninterrupted` runs, it sets `cancel` too, and the run stops
    once the block returns. Anywhere else it raises KeyboardInterrupt. A
    second Ctrl-C exits at once, from a thread that counts each press as it
    arrives: even while the main thread is inside a native call that runs no
    Python, where the handler would see the two presses late and as one.
    A closed terminal and a plain `kill` exit at once too.
    """

    def __init__(self) -> None:
        self.cancel: threading.Event = threading.Event()
        self.cancellable: bool = False
        self.hits: int = 0
        self.presses: int = 0
        self._presses_lock: threading.Lock = threading.Lock()

    def on_sigint(self, _signum: int, _frame: FrameType | None) -> None:
        """Stop what can stop, else interrupt; on the second hit, exit with no cleanup."""
        self.hits += 1
        if self.hits > 1:
            _exit_interrupted()
        if not self.cancellable:
            raise KeyboardInterrupt
        self.cancel.set()

    def on_press(self) -> None:
        """Count one Ctrl-C as it arrives, off the main thread; the second exits at once."""
        with self._presses_lock:
            self.presses += 1
            again = self.presses > 1
        if again:
            _exit_interrupted()

    @contextmanager
    def cancellable_section(self) -> Generator[None, None, None]:
        """Let the first Ctrl-C only set `cancel` while the block runs."""
        self.cancellable = True
        try:
            yield
        finally:
            self.cancellable = False

    def uninterrupted(
        self, call: Callable[[], _T], *, discard: Callable[[_T], None] | None = None
    ) -> _T:
        """`call()`; a Ctrl-C during it stops the run once it returns, `discard` given its result.

        A native call runs Python only in its callbacks, which swallow a raised
        KeyboardInterrupt, and a check process interrupted as it starts is
        never ended; so in here the first Ctrl-C only sets `cancel`.
        """
        with self.cancellable_section():
            result = call()
        if self.cancel.is_set():
            if discard is not None:
                discard(result)
            raise KeyboardInterrupt
        return result

    @contextmanager
    def installed(self) -> Generator[None, None, None]:
        """Handle Ctrl-C and the ending signals for the block; the old handlers come back after it.

        An ending signal is handled only where it would end the process: under
        `nohup` a hangup is ignored, and stays so.

        Off the main thread nothing is installed: Python runs signal handlers
        only on the main thread, and refuses to install one from any other.
        """
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        previous = signal.signal(signal.SIGINT, self.on_sigint)
        ending = [name for name in _ENDING_SIGNALS if signal.getsignal(name) is signal.SIG_DFL]
        try:
            with _watch_presses(self.on_press):
                for signum in ending:
                    _ = signal.signal(signum, _exit_ended)
                yield
        finally:
            for signum in ending:
                _ = signal.signal(signum, signal.SIG_DFL)
            _ = signal.signal(signal.SIGINT, previous)


@dataclass(frozen=True)
class _Interruptible:
    """A model whose summary requests the first Ctrl-C stops instead of interrupting."""

    summarizer: Summarizer
    stop: _Stop

    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        language: str,
        on_progress: Callable[[SummaryProgress], None] | None = None,
        should_cancel: Callable[[], bool] | None,
    ) -> StructuredSummary:
        """The model's summary of `text`, the first Ctrl-C setting the flag it polls."""
        with self.stop.cancellable_section():
            return self.summarizer.summarize_structured(
                text,
                summary_type,
                should_cancel=should_cancel,
                language=language,
                on_progress=on_progress,
            )


@dataclass(frozen=True)
class RunOptions:
    """What every input of one run is summarized as and called, and whether outputs are replaced."""

    summary_type: str = SUMMARY_TYPE_DETAILED
    language: str = LANGUAGE_AUTO
    replace: bool = True
    fmt: str = "txt"
    folder: Path | None = None  # the input folder; None for one file

    def shown_name(self, source: Path) -> str:
        """`source` by its path in the input folder: two subfolders can hold one name."""
        return source.name if self.folder is None else source.relative_to(self.folder).as_posix()


# One planned input: the source, its output (None = console), and whether its
# output already exists and is left alone.
PlannedInput = tuple[Path, PlannedOutput | None, bool]


def _publisher(
    source: Path,
    output: PlannedOutput | None,
    options: RunOptions,
    *,
    separate: bool,
) -> Callable[[StructuredSummary], bool]:
    """Write a result to `output`, or print it, in the run's format."""

    def publish(result: StructuredSummary) -> bool:
        if output is None:
            name = _terminal_safe(options.shown_name(source))
            rendering = render_summary(result, source_name=name, fmt=options.fmt)
            _print_out(("\n" if separate else "") + rendering)
            return True
        return publish_planned(output, result, fmt=options.fmt, replace=options.replace)

    return publish


class _StepLine:
    """A request's `step k/m` on stderr: redrawn in place on a console, else one line each."""

    def __init__(self) -> None:
        self._console: bool = sys.stderr.isatty()
        self._shown: str = ""

    def __call__(self, progress: SummaryProgress) -> None:
        """Show the step `progress` is on, once, for a request planned at more than one."""
        label = step_label(progress)
        if not label or label == self._shown:
            return
        self._shown = label
        if self._console:
            _say(f"\r  step {label}")
        else:
            _status(f"  step {label}")

    def end(self) -> None:
        """End a redrawn line, so the next line starts on its own; a retry starts afresh."""
        if self._console and self._shown:
            _status()
        self._shown = ""


# Up to this many seconds a time prints in seconds, from it in minutes.
_SECONDS_SHOWN = 120


def _duration(seconds: float) -> str:
    """`seconds` as the run prints it: whole seconds under two minutes, else whole minutes."""
    if seconds < _SECONDS_SHOWN:
        return f"{int(seconds)} s"
    return f"{round(seconds / 60)} min"


class _DeviceLostError(Exception):
    """The graphics card failed mid-run under `--gpu`: no later input may start."""


@dataclass
class _Model:
    """The built model and its plan; under the automatic mode, a way onto the processor."""

    summarizer: Summarizer
    plan: ComputePlan
    automatic: bool
    on_cpu: Callable[[], hardware.Loaded[Summarizer]]

    def lost_device(self, exc: BaseException) -> bool:
        """Whether `exc` says the graphics card this model runs on failed for good."""
        return self.plan.device is not None and hardware.is_gpu_fatal_decode(exc)

    def move_to_cpu(self) -> None:
        """Close this model and build it again on the processor."""
        self.summarizer.close()
        loaded = self.on_cpu()
        self.summarizer, self.plan = loaded.summarizer, loaded.plan


@dataclass
class _Processing:
    """One run over its planned inputs, and its tally."""

    model: _Model
    options: RunOptions
    stop: _Stop
    counts: Counter[Outcome]
    printed: int = 0  # renderings on stdout so far; a blank line goes between two
    lost: str = ""  # why the output folder takes no other summary

    def run(self, plan: list[PlannedInput]) -> None:
        """Process each planned input in order; a stop, or a card lost under `--gpu`, ends it.

        So does an output folder or a stdout that takes no more: no later
        summary could be kept. `_OutputLostError` gets out when its reader left.
        """
        for number, (source, output, exists) in enumerate(plan, start=1):
            _status(f"[{number}/{len(plan)}] {self.options.shown_name(source)}")
            refusal = "" if output is None else _unwritable(output)
            if refusal:
                _failed(f"{number}/{len(plan)}", refusal, "output")
                self.counts["failed"] += 1
            elif exists:
                _status(f"  skipped: {SKIPPED_EXISTS}")
                self.counts["skipped"] += 1
            else:
                try:
                    outcome = self._summarize(f"{number}/{len(plan)}", source, output)
                except _DeviceLostError:
                    self.counts["failed"] += 1
                    return
                except _OutputLostError as lost:
                    if lost.reader_left:
                        raise
                    _failed(f"{number}/{len(plan)}", str(lost), lost)
                    self.counts["failed"] += 1
                    return
                if outcome != "written":  # `_summarize` counted that one as it was written
                    self.counts[outcome] += 1
                if outcome == "stopped" or self.lost:
                    return
                if self.stop.cancel.is_set():  # Ctrl-C came while the output was written
                    raise KeyboardInterrupt
            _status()

    def _counted_publisher(
        self, source: Path, output: PlannedOutput | None
    ) -> Callable[[StructuredSummary], bool]:
        """`_publisher`'s writer, counting a summary as soon as it is out.

        A first Ctrl-C lets a file being written finish, so the stop line never
        denies one. A print may block for as long as its reader likes: that one
        it interrupts. A folder run's failed write looks whether the next one
        could work.
        """
        write = _publisher(source, output, self.options, separate=self.printed > 0)

        def publish(result: StructuredSummary) -> bool:
            held = contextlib.nullcontext() if output is None else self.stop.cancellable_section()
            with held:
                try:
                    written = write(result)
                except OSError as error:
                    if output is not None and self.options.folder is not None:
                        overwrite = self.options.replace
                        self.lost = output_lost(output.folder, error, overwrite=overwrite) or ""
                    raise
                self.counts["written"] += written
            return written

        return publish

    def _summarize(self, position: str, source: Path, output: PlannedOutput | None) -> Outcome:
        """Summarize one input into `output`, or to stdout without one; report it on stderr.

        A graphics card lost mid-request moves the model onto the processor and
        retries the input once, unless `--gpu` asked for the card.
        """
        started = time.monotonic()
        steps = _StepLine()
        publish = self._counted_publisher(source, output)

        def attempt() -> ItemOutcome:
            return summarize_item(
                _Interruptible(self.model.summarizer, self.stop),
                source,
                summary_type=self.options.summary_type,
                language=self.options.language,
                publish=publish,
                should_cancel=self.stop.cancel.is_set,
                on_progress=steps,
                fatal=lambda exc: isinstance(exc, _OutputLostError) or self.model.lost_device(exc),
            )

        try:
            outcome = attempt()
        except RuntimeError as lost:  # only a lost graphics card gets out of summarize_item
            steps.end()
            if self.stop.cancel.is_set():  # the user had stopped the run before the card failed
                _status("  stopped")
                return "stopped"
            if not self.model.automatic:
                _failed(position, "the graphics card failed; --gpu runs on nothing else", lost)
                raise _DeviceLostError from lost
            self.stop.uninterrupted(self.model.move_to_cpu)
            outcome = attempt()
        finally:
            steps.end()  # whatever comes next, the stop line too, starts on its own line
        if outcome.status == "written":
            self.printed += output is None
            arrow = "" if output is None else f" → {output.target}"
            _status(f"  done in {_duration(time.monotonic() - started)}{arrow}")
            for note in outcome.notes:
                _status(f"  Note: {note}")
            return "written"
        if outcome.status == "skipped":
            _status(f"  skipped ({outcome.reason})")
            return "skipped"
        if outcome.status == "stopped":
            _status("  stopped")
            return "stopped"
        reason = outcome.reason or outcome.error_class or outcome.status
        if outcome.result is not None and output is not None:  # the summary ran; the write failed
            reason = self.lost or f"could not write {output.target}: {reason}"
        # One word for every input without text, whether or not an exception was behind it.
        _failed(
            position,
            reason,
            "extraction" if outcome.failure is not None else outcome.error_class,
        )
        return "failed"


def _failed(position: str, reason: str, error: BaseException | str) -> None:
    """Report a failed input: its reason on stderr, only the error's class in the log."""
    _status(f"  FAILED: {reason}")
    error_class = error if isinstance(error, str) else type(error).__name__
    log_warning(f"cli file {position} failed ({error_class})")


class CliArgs(argparse.Namespace):
    """The parsed command line, one typed attribute per flag; defaults match the parser's."""

    input: str | None = None
    list_models: bool = False
    download_only: bool = False
    type: str | None = None
    output: str | None = None
    format: str | None = None
    overwrite: bool = False
    recursive: bool = False
    language: str | None = None
    gpu: bool | None = None
    threads: int | None = None
    model: str | None = None


def _positive_int(value: str) -> int:
    """An argparse type: a whole number of at least 1."""
    try:
        number = int(value)
    except ValueError:
        msg = f"not a whole number: {value!r}"
        raise argparse.ArgumentTypeError(msg) from None
    if number < 1:
        msg = f"must be 1 or more, not {number}"
        raise argparse.ArgumentTypeError(msg)
    return number


def _build_parser() -> argparse.ArgumentParser:
    """Build the argument parser (split out so it can be unit-tested)."""
    parser = argparse.ArgumentParser(
        description="DocSummarizer - Offline Document Summarization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s document.pdf                               Detailed summary to stdout
  %(prog)s document.pdf -t structured                 Pick brief, detailed or structured
  %(prog)s document.pdf -o summary.txt                Write a file (.txt, .md or .docx by extension)
  %(prog)s document.pdf --format md | less            Markdown to stdout, ready to pipe
  %(prog)s ./papers/ -o ./summaries/                  Batch a folder, skipping existing summaries
  %(prog)s ./papers/ -o ./summaries/ -r --overwrite   Include subfolders, replace existing summaries
  %(prog)s document.pdf -l Chinese                    Write the summary in a given language
  %(prog)s document.pdf --gpu                         Require the GPU; fail rather than use the CPU
  %(prog)s document.pdf --no-gpu --threads 8          CPU only, 8 threads, for this run
  %(prog)s document.pdf -m ./my-model.gguf            Summarize with another GGUF model file
  %(prog)s --list-models                              List the models; * marks the saved one
  %(prog)s --download-only                            Fetch, verify or repair the model, then exit
        """,
    )

    # Exactly one thing to do: summarize an input, list the models, or download one.
    action = parser.add_mutually_exclusive_group(required=True)
    _ = action.add_argument(
        "input",
        nargs="?",
        help="Input file or directory to process",
    )
    _ = action.add_argument(
        "--list-models",
        action="store_true",
        help="List the models this machine has or can download, then exit",
    )
    _ = action.add_argument(
        "--download-only",
        action="store_true",
        help="Download, verify or repair the model, then exit; no document is processed",
    )
    _ = parser.add_argument(
        "-t",
        "--type",
        choices=list(SUMMARY_TYPES),
        default=None,
        help=f"Summary type (default: {SUMMARY_TYPE_DETAILED})",
    )
    _ = parser.add_argument(
        "-o",
        "--output",
        help="Output file or directory (default: print to console). A file's extension "
        "(.txt, .md, .docx) picks its format; a name without one is written as text.",
    )
    _ = parser.add_argument(
        "--format",
        choices=list(EXPORT_FORMATS),
        default=None,
        help="Format of the written summaries (default: the output file's extension, else txt)",
    )
    _ = parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace summaries that already exist in the output folder "
        "(folder runs; by default they are skipped)",
    )
    _ = parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Also summarize the documents in a folder input's subfolders",
    )
    # Free-form rather than `choices=`: the model handles far more languages
    # than the list the GUI offers, so any name is passed straight through.
    _ = parser.add_argument(
        "-l",
        "--language",
        default=None,
        metavar="LANG",
        help=f"Language to write the summary in, e.g. {', '.join(OUTPUT_LANGUAGES[1:5])}. "
        f"'{LANGUAGE_AUTO}' matches the document. Overrides the saved setting.",
    )
    _ = parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="--gpu requires a usable GPU and fails rather than running on the CPU; "
        "--no-gpu runs on the CPU. Overrides the saved setting for this run.",
    )
    _ = parser.add_argument(
        "--threads",
        type=_positive_int,
        default=None,
        metavar="N",
        help="CPU threads for inference, 1 or more (overrides the saved setting).",
    )
    _ = parser.add_argument(
        "-m",
        "--model",
        default=None,
        metavar="ID|PATH",
        help="The model for this run: a catalog id or a .gguf file (default: the saved model)",
    )
    _ = parser.add_argument("--version", action="version", version=f"DocSummarizer {__version__}")
    return parser


# The flags that shape a summary run, by attribute: those whose default is
# None, then the switches whose default is False.
_RUN_VALUES = (
    ("type", "-t"),
    ("output", "-o"),
    ("language", "-l"),
    ("format", "--format"),
    ("gpu", "--gpu/--no-gpu"),
    ("threads", "--threads"),
)
_RUN_SWITCHES = (("overwrite", "--overwrite"), ("recursive", "-r"))


def _is_model_path(value: str) -> bool:
    """`-m` names a file, not a catalog id: it has a path separator or a .gguf suffix."""
    separators = [sep for sep in ("/", os.sep, os.altsep) if sep]
    return any(sep in value for sep in separators) or value.lower().endswith(".gguf")


def _check_combinations(parser: argparse.ArgumentParser, args: CliArgs) -> None:
    """Refuse the flags `--list-models` and `--download-only` cannot take (exit 2)."""
    if not (args.list_models or args.download_only):
        return
    action = "--list-models" if args.list_models else "--download-only"
    given = [flag for name, flag in _RUN_VALUES if getattr(args, name) is not None]
    given += [flag for name, flag in _RUN_SWITCHES if getattr(args, name)]
    if given:
        parser.error(f"{', '.join(given)} cannot be used with {action}")
    if args.model is not None and (args.list_models or _is_model_path(args.model)):
        parser.error(f"-m {_terminal_safe(args.model)} cannot be used with {action}")


def _resolve_language(args: CliArgs, settings: Settings) -> str:
    """Resolve the output language — the ``--language`` flag beats the setting."""
    return normalize_language(settings.output_language if args.language is None else args.language)


def _refuse(message: str) -> NoReturn:
    _stop(EXIT_USAGE, message)


def _denied(error: OSError, path: Path | str) -> str:
    """The file or folder `error` names, `path` when it names none, and what went wrong."""
    named = cast("str | None", error.filename)
    return f"{named or path}: {error.strerror or error}"


# The longest file name a folder takes: bytes on Linux, UTF-16 units elsewhere.
_NAME_MAX = 255


def _name_too_long(target: Path) -> bool:
    """No folder takes `target`'s name, so a summary written to it would be lost."""
    if sys.platform == "linux":
        return len(os.fsencode(target.name)) > _NAME_MAX
    return len(target.name.encode("utf-16-le", "surrogatepass")) // 2 > _NAME_MAX


def _unwritable(output: PlannedOutput) -> str:
    """Why no summary can be written to `output`, known before one is made; or `""`."""
    if output.refusal or not _name_too_long(output.target):
        return output.refusal
    return f"could not write {output.target}: the file name is too long"


def _names_a_directory(value: str) -> bool:
    """`-o` names a directory: an existing one, or a path ending in a separator."""
    return (
        Path(value).is_dir()
        or value.endswith(os.sep)
        or (os.altsep is not None and value.endswith(os.altsep))
    )


def _find_inputs(input_path: Path, *, recursive: bool) -> list[Path]:
    """The documents to summarize; exits 2 when the path is missing or holds none.

    A folder gives the same ones as in a run into an output folder; a file is
    taken whatever it holds.
    """
    if not input_path.exists():
        _refuse(f"Path does not exist: {input_path}")
    if input_path.is_dir():
        try:
            return folder_inputs(input_path, recursive=recursive)
        except FolderRunRefusedError as refused:
            _refuse(refused.reason)
    found = find_documents(input_path)
    if not found:
        supported = ", ".join(sorted(SUPPORTED_EXTENSION_SET))
        _refuse(f"No supported documents found in: {input_path} ({supported})")
    return found


def _output_format(args: CliArgs, *, folder_input: bool) -> str:
    """`--format`, else the `-o` file's extension, else txt; exits 2 when they cannot agree."""
    named: str | None = None
    if args.output is not None and not folder_input and not _names_a_directory(args.output):
        out = Path(args.output)
        named = format_for_path(out)
        if out.suffix and named is None:
            _refuse(f"{args.output}: a summary is written as {export_endings()}")
    if args.format is None:
        return named or "txt"
    if named is not None and named != args.format:
        _refuse(f"--format {args.format} contradicts the .{named} of {args.output}")
    if args.format == "docx" and args.output is None:
        _refuse("--format docx needs -o: a .docx file cannot be printed")
    return args.format


def _single_file_target(input_path: Path, output: str, summary_type: str, fmt: str) -> Path:
    """A named file's output under `-o`; exits 2 when it cannot be that file.

    Its name is too long, or it would replace the input.
    """
    out = Path(output)
    if _names_a_directory(output):
        out /= summary_filename(input_path, summary_type, fmt)
    if _name_too_long(out):
        _refuse(f"can't write {out}: the file name is too long; name a shorter one with -o")
    if same_file(out, input_path):
        _refuse("the output would replace the input file; choose another output")
    return out


def _plan_folder_run(
    args: CliArgs, input_dir: Path, output: str, summary_type: str, fmt: str
) -> list[PlannedInput]:
    """A folder run's plan; exits 2 on an output that is not a usable folder."""
    out = Path(output)
    if not out.exists() and not _names_a_directory(output) and format_for_path(out) is not None:
        _refuse(f"a folder input needs an output folder; did you mean -o {out.stem}/?")
    try:
        planned = plan_folder_run(
            input_dir, out, summary_type=summary_type, fmt=fmt, recursive=args.recursive
        )
    except FolderRunRefusedError as refused:
        if refused.kind == "same_folder":  # its reason names a default only the app has
            _refuse(
                "the output folder is the input folder; use another one, "
                f"such as -o {input_dir / 'summaries'}"
            )
        _refuse(refused.reason)
    return [(p.source, p, p.exists and not args.overwrite) for p in planned]


def _stop_without_work(plan: list[PlannedInput]) -> None:
    """End a folder run that has no summary left to write, before any model step.

    Exits 0 when they all exist, and 1 when one of them cannot be written.
    """
    refused: list[tuple[str, str]] = []
    existing = 0
    for _source, output, skip in plan:
        refusal = "" if output is None else _unwritable(output)
        if output is not None and refusal:
            refused.append((output.name, refusal))
        elif skip:
            existing += 1
        else:
            return
    for name, refusal in refused:
        _status(name)
        _status(f"  FAILED: {refusal}")
    said = [f"{existing} summaries already exist (use --overwrite)"] if existing else []
    if refused:
        said.append(f"{len(refused)} cannot be written")
    _status(f"Nothing to do: {', '.join(said)}")
    raise _StopError(EXIT_FAILED if refused else EXIT_OK)


def _check_model_choice(value: str | None) -> None:
    """`-m` names a catalog id, or a model file whose header the app can load; else exit 2.

    Only the header is read: nothing is hashed, rendered or downloaded here.
    """
    if value is None:
        return
    if not _is_model_path(value):
        if all(entry.id != value for entry in model_manager.CATALOG):
            _refuse(f"unknown model id {value!r}; --list-models shows the models")
        return
    path = Path(value).absolute()
    if not path.is_file():
        _refuse(f"no model file at {path}")
    try:
        _ = inspect_gguf(path)
    except IncompatibleModelError as refused:
        _refuse(refusal_message(refused.reason, path.name))
    except OSError as e:
        _refuse(f"could not read {path}: {e.strerror or e}")


@dataclass(frozen=True)
class _CheckedRun:
    """A command line every check passed: what to summarize, and how to write it."""

    plan: list[PlannedInput]
    folder: Path | None
    fmt: str
    replace: bool


def _check_run(args: CliArgs, input_path: Path, summary_type: str) -> _CheckedRun:
    """Check the input, the output, the format and `-m` before any model step.

    Exits 2 on a refusal, and 0 or 1 when a folder run has nothing left to write.
    Raises `OSError` for a path the user may not open.
    """
    if not args.input:  # an unset variable in a script; Path("") is the current folder
        _refuse("the input is empty; name a file or a folder")
    if args.output is not None and not args.output:
        _refuse("-o is empty; name a file or a folder")
    folder_run = input_path.is_dir() and args.output is not None
    # A folder run's plan reads the folder itself, leaving the output folder out.
    sources = [] if folder_run else _find_inputs(input_path, recursive=args.recursive)
    fmt = _output_format(args, folder_input=input_path.is_dir())
    replace = args.overwrite if folder_run else True
    output_dir: Path | None = None
    if args.output is None:
        plan: list[PlannedInput] = [(source, None, False) for source in sources]
    elif folder_run:
        plan = _plan_folder_run(args, input_path, args.output, summary_type, fmt)
        output_dir = Path(args.output)
    else:
        target = _single_file_target(input_path, args.output, summary_type, fmt)
        output_dir = target.parent
        named = PlannedOutput(input_path, input_path.name, target, exists=False, folder=output_dir)
        plan = [(input_path, named, False)]
    _check_model_choice(args.model)
    if folder_run:
        _stop_without_work(plan)
    if output_dir is not None:
        unusable = prepare_output_dir(output_dir, overwrite=replace)
        if unusable is not None:
            _refuse(unusable)
    return _CheckedRun(plan, input_path if input_path.is_dir() else None, fmt, replace)


# Why a load under the automatic graphics mode runs on the CPU, by plan reason.
# None names the graphics hardware or claims an offload: a build that cannot
# offload must never read as an accelerated one.
_REASON_LINES: dict[str, str] = {
    hardware.REASON_GUARD_SUSPENDED: "CPU plan: acceleration is paused after an unexpected "
    "exit; turn it back on from the app's Config screen",
    hardware.REASON_FALLBACK_LOAD: "CPU plan: the accelerated load failed, so this run "
    "uses the processor",
    hardware.REASON_FALLBACK_INFERENCE: "CPU plan: accelerated summarizing failed earlier, "
    "so this run uses the processor",
    hardware.REASON_GPU_RUNTIME_UNAVAILABLE: "CPU plan: this build's accelerated runtime "
    "is not available",
    hardware.REASON_NO_DISCRETE_GPU: "CPU plan: no dedicated video adapter was found",
    hardware.REASON_MODEL_UNRATED: "CPU plan: this model file does not give the sizes "
    "an accelerated plan needs",
    hardware.REASON_GPU_TOO_SMALL: "CPU plan: the video adapter's free memory cannot hold "
    "one layer of this model",
}


_LOAD_FAILED = "Error loading model"

# Why the inference engine did not load, by failure reason; the log keeps the code.
# A staged root's version mismatch is absent: the CLI never names a staged root.
_ENGINE_LINES: dict[str, str] = {
    native.ERROR_CPU_LACKS_SSE42: "this processor lacks the SSE4.2 instructions it needs",
    native.ERROR_VULKAN_IMPORT_FAILED: "its accelerated version failed to start; "
    "run the command again to use the processor-only version",
    native.ERROR_AUDIT_FOREIGN_MODULE: "another copy of its libraries was already loaded "
    "into this process",
    native.ERROR_IMPORT_FAILED: "it is not installed or is damaged; reinstall the application",
}
ENGINE_FAILED_LINE = "the log file in the application's logs folder says why"


def _read_machine() -> HardwareReport:
    """Load the inference engine, then read the machine through it; exits 1 when none loads."""
    try:
        chosen = native.select_native()
    except native.NativeLoadError as failed:
        why = _ENGINE_LINES.get(failed.reason, ENGINE_FAILED_LINE)
        _stop(EXIT_FAILED, f"the inference engine could not be loaded: {why}")
    return hardware.detect_hardware(
        gpu_device_count=chosen.gpu_device_count,
        lib_dir=chosen.lib_dir,
        lib_reason=chosen.reason,
        lib_set=chosen.set,
    )


def _model_file(value: str) -> ModelRecord:
    """The record of the file `-m` names, its template checked; exits 2 when it is refused."""
    path = Path(value).absolute()
    record = build_model_record(path, None)
    chat_format = _chat_format()
    if record.facts is None or chat_format is None:
        return record
    try:
        verdict = check_render(record.facts, chat_format=chat_format)
    except IncompatibleModelError as refused:
        _refuse(refusal_message(refused.reason, path.name))
    return replace(record, render=verdict)


# Why a download stopped, by the failure's (kind, reason): one line naming the
# cause. Fields: host, url, size (bytes), sha256, folder.
_TRANSFER_LINES: dict[tuple[str, str], str] = {
    ("network", ""): "the connection to {host} kept dropping, so the download stopped; "
    "run the same command again to resume it",
    ("http", ""): "{host} refused the download; run the same command again later",
    ("size", ""): "the downloaded file was not the published size, so it was discarded",
    ("hash", ""): "the downloaded file did not match its published checksum, so it was discarded",
    ("offline", ""): "offline mode (HF_HUB_OFFLINE) forbids downloading",
    ("disk", ""): "there is not enough free disk space in {folder} for the download",
    ("folder", ""): "the models folder {folder} cannot be written",
    ("locked", ""): "another download of this model is running; let it finish first",
    ("in_use", ""): "another program holds the model file open, so it was not replaced; "
    "close it, then run the same command again",
    ("source", ""): "the model file could not be read",
    ("incompatible", ""): "the downloaded file is not a model this app can run",
    ("exists", ""): "a file of that name is already in {folder}",
    ("busy", ""): "another model operation is running in {folder}; let it finish first",
    ("tls", "clock"): "the secure connection failed because this computer's date or time "
    "looks wrong; correct it, then run the same command again",
    ("tls", "unverified"): "the connection to {host} could not be verified, so nothing was "
    "downloaded; to add the model by hand, download {url} ({size} bytes, sha256 {sha256}) "
    "and pass it with -m <path> or place it in {folder}",
    ("unreachable", ""): "{host} could not be reached; check the network, or add the model "
    "by hand: download {url} ({size} bytes, sha256 {sha256}) and pass it with -m <path>",
}


def _transfer_line(failed: acquisition.AcquisitionError, entry: ModelConfig, folder: Path) -> str:
    """The line naming why `entry`'s download into `folder` stopped."""
    text = _TRANSFER_LINES.get((failed.kind, failed.reason)) or _TRANSFER_LINES[failed.kind, ""]
    return text.format(
        folder=folder,
        host=acquisition.download_host(),
        sha256=entry.sha256,
        size=f"{entry.size_bytes:,}",
        url=acquisition.download_url(entry),
    )


# Off a console, a download prints one progress line per this many percent.
_PROGRESS_STEP = 10


class _ProgressLine:
    """A download's progress on stderr: redrawn in place on a console, else every 10 %.

    A wait before another attempt counts down on a console, else is said once.
    """

    def __init__(self) -> None:
        self._console: bool = sys.stderr.isatty()
        self._shown: int = -1
        self._width: int = 0  # of the longest line drawn: a shorter one must cover its end
        self._waiting_for: int | None = None  # the attempt the last report waited for

    def __call__(self, progress: acquisition.TransferProgress) -> None:
        """Show `progress`; off a console, only a new wait or the next whole step."""
        waited_for = self._waiting_for
        percent = 100 * progress.bytes_done // max(progress.bytes_total, 1)
        if progress.retry_in_seconds is None:
            self._waiting_for = None
            text = (
                f"Downloading: {percent}% "
                f"({progress.bytes_done:,} of {progress.bytes_total:,} bytes)"
            )
        else:
            self._waiting_for = progress.attempt
            text = f"Download interrupted; trying again in {progress.retry_in_seconds:.0f} s"
        if self._console:
            self._width = max(self._width, len(text))
            _say(f"\r{text.ljust(self._width)}")
        elif self._waiting_for is not None:
            if self._waiting_for != waited_for:
                _status(text)
        elif percent // _PROGRESS_STEP > self._shown:
            self._shown = percent // _PROGRESS_STEP
            _status(text)

    def end(self) -> None:
        """End a redrawn line, so the next line starts on its own."""
        if self._console:
            _status()


def _fetch(
    entry: ModelConfig, folder: Path, status: acquisition.FileStatus, *, code: int, stop: _Stop
) -> None:
    """Download `entry`'s file into `folder`, resuming a part and replacing a damaged file.

    Exits `code` with the cause when the download fails, and 130 when Ctrl-C
    paused it: the part stays, so the same command resumes it.
    """
    progress = _ProgressLine()
    try:
        if status == "damaged":
            _ = acquisition.adopt_interrupted(entry, folder, folder / entry.filename)
        with stop.cancellable_section():
            placed = acquisition.download(
                entry, folder, on_progress=progress, should_cancel=stop.cancel.is_set
            )
        if placed == acquisition.partial_path(entry, folder):
            _ = acquisition.swap_in(entry, folder)
    except acquisition.AcquisitionCancelledError:
        progress.end()
        part = acquisition.partial_path(entry, folder)
        done = part.stat().st_size if part.is_file() else 0  # what a resume starts from
        _stop(
            EXIT_INTERRUPTED,
            f"download paused at {done / 10**9:.1f} of {entry.size_bytes / 10**9:.1f} GB "
            f"({done:,} of {entry.size_bytes:,} bytes); run the same command to resume",
            label="Stopped",
        )
    except acquisition.AcquisitionError as failed:
        progress.end()
        _stop(code, _transfer_line(failed, entry, folder))
    progress.end()


@contextmanager
def _reading(path: Path, code: int) -> Generator[None, None, None]:
    """Exit `code`, saying which file or folder and why, when the one read here is denied."""
    try:
        yield
    except OSError as denied:
        _stop(code, f"could not read {_denied(denied, path)}")


def _check_models_folder(settings: Settings, folder: Path, code: int) -> None:
    """Exit `code` when the saved models folder is gone: no download could go there."""
    if settings.models_dir is not None and not folder.is_dir():
        _stop(
            code,
            f"the saved models folder {folder} is not there; connect its drive, or change "
            f"models_dir in {settings_path()}",
        )


def _ask_to_download(
    entry: ModelConfig, folder: Path, status: acquisition.FileStatus, hint: str
) -> None:
    """Ask on the console before `entry` is downloaded; exit 3 when it cannot or may not be."""
    state = (
        "is damaged and must be downloaded again" if status == "damaged" else "is not downloaded"
    )
    if acquisition.is_offline():
        _stop(
            EXIT_UNAVAILABLE,
            f"{entry.name} {state}, and offline mode (HF_HUB_OFFLINE) forbids downloading it",
        )
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        _stop(EXIT_UNAVAILABLE, f"{entry.name} {state}; `{hint}` fetches it into {folder}")
    part = acquisition.partial_path(entry, folder)
    done = part.stat().st_size if part.is_file() else 0
    need = entry.size_bytes - (done if done <= entry.size_bytes else 0)
    prompt = (
        f"{entry.name} {state}. Download {need / 10**9:.1f} GB ({need:,} bytes) "
        f"from {acquisition.download_host()}? This is a one-time download. [y/N] "
    )
    _say(_terminal_safe(prompt))
    try:
        answer = sys.stdin.readline()
    except KeyboardInterrupt:
        _status()  # Ctrl-C echoes no line break: the stop line needs a line of its own
        raise
    if not answer.endswith("\n"):
        _status()  # nor does the end of input
    if answer.strip().casefold() not in {"y", "yes"}:
        _stop(EXIT_UNAVAILABLE, "nothing was downloaded")


def _run_target(model_id: str | None, active: str | None, folder: Path) -> ModelRecord:
    """The listed row a run loads, present or not: `model_id`'s, the saved one's, the default's.

    Exits 3 when the saved model is neither listed nor a catalog entry: no
    other model is ever put in its place.
    """
    records = model_files.list_models(folder, model_manager.CATALOG, chat_format=_chat_format())
    if model_id is None:
        resolution = model_files.resolve_active_model(active, records)
        if isinstance(resolution, model_files.Resolved):
            return resolution.record
        if isinstance(resolution, model_files.Unset):
            model_id = model_manager.DEFAULT_MODEL_ID
        elif resolution.config is None:
            _stop(
                EXIT_UNAVAILABLE,
                f"the saved model {resolution.key} is not available; --list-models shows "
                "the models, and -m chooses one",
            )
        else:
            model_id = resolution.config.id
    record = next((row for row in records if row.key == model_id), None)
    if record is None:  # a retired entry is listed only while its file is here
        _stop(EXIT_UNAVAILABLE, f"{model_id} is no longer offered and its file is not in {folder}")
    return record


def _choose_model(args: CliArgs, settings: Settings, stop: _Stop) -> ModelRecord:
    """The model this run loads, on disk: `-m`'s, else the saved one, else the default.

    A catalog file this installation has not checked yet is hashed once first.
    One that is missing or damaged is downloaded only after a yes on the
    console; else the run exits 3, as it does when the saved models folder is
    gone or something in it cannot be read.
    """
    if args.model is not None and _is_model_path(args.model):
        return stop.uninterrupted(partial(_model_file, args.model))
    folder = model_files.resolve_models_dir(settings.models_dir)
    with _reading(folder, EXIT_UNAVAILABLE):
        _check_models_folder(settings, folder, EXIT_UNAVAILABLE)
        record = stop.uninterrupted(partial(_run_target, args.model, settings.active_model, folder))
    with _reading(record.path, EXIT_UNAVAILABLE):
        status = acquisition.load_gate(
            record.config,
            record.path,
            folder,
            on_verifying=lambda: _status(
                f"Checking {record.name} once: this installation has not checked the file yet"
            ),
        )
    if status in acquisition.LOADABLE_STATUSES:
        return record
    entry = record.config
    if entry is None or status == "unchecked":
        _stop(EXIT_UNAVAILABLE, f"{record.path} changed while it was read; run the command again")
    fetchable = acquisition.downloadable_entry(entry.id, model_manager.CATALOG)
    if fetchable is None:
        _stop(EXIT_UNAVAILABLE, f"{entry.name} is no longer offered, and its file is {status}")
    hint = "docsummarizer-cli --download-only" + (f" -m {args.model}" if args.model else "")
    _ask_to_download(fetchable, folder, status, hint)
    _fetch(fetchable, folder, status, code=EXIT_UNAVAILABLE, stop=stop)
    with _reading(folder, EXIT_UNAVAILABLE):
        return stop.uninterrupted(partial(_run_target, entry.id, None, folder))


def _download_target(model_id: str | None, active: str | None, folder: Path) -> ModelConfig:
    """The catalog entry --download-only works on: `-m`'s, the saved one's or the default.

    Exits 2 when that is a local file or an id the catalog does not hold.
    """
    if model_id is None:
        records = model_files.list_models(folder, model_manager.CATALOG, chat_format=None)
        resolution = model_files.resolve_active_model(active, records)
        if isinstance(resolution, model_files.Unset):
            model_id = model_manager.DEFAULT_MODEL_ID
        else:
            resolved = isinstance(resolution, model_files.Resolved)
            config = resolution.record.config if resolved else resolution.config
            if config is None:
                key = resolution.record.key if resolved else resolution.key
                _refuse(
                    f"the saved model {key} is not a catalog model, so there is nothing "
                    "to download; -m chooses one"
                )
            model_id = config.id
    entry = next((entry for entry in model_manager.CATALOG if entry.id == model_id), None)
    if entry is None:
        _refuse(f"unknown model id {model_id!r}; --list-models shows the models")
    return entry


def _download_only(args: CliArgs, stop: _Stop) -> int:
    """Fetch, check or repair one catalog model's file; 0 only when it ends verified."""
    settings = load_settings()
    folder = model_files.resolve_models_dir(settings.models_dir)
    with _reading(folder, EXIT_FAILED):
        entry = _download_target(args.model, settings.active_model, folder)
        _check_models_folder(settings, folder, EXIT_FAILED)
    path = folder / entry.filename
    with _reading(path, EXIT_FAILED):
        status = acquisition.file_status(folder, entry, path)
        if status in {"verified", "unchecked"}:
            _status(f"Checking {entry.name}")
            status = acquisition.verify(entry, path, folder)
    if status in {"missing", "partial", "damaged"}:
        fetchable = acquisition.downloadable_entry(entry.id, model_manager.CATALOG)
        if fetchable is None:
            _refuse(f"{entry.name} is no longer offered for download")
        _fetch(fetchable, folder, status, code=EXIT_FAILED, stop=stop)
        with _reading(path, EXIT_FAILED):
            status = acquisition.file_status(folder, entry, path)
    if status != "verified":
        _stop(EXIT_FAILED, f"{path} changed while it was checked; run the command again")
    _status(f"{entry.name} is ready in {folder}")
    return EXIT_OK


def _plan_line(plan: ComputePlan) -> str:
    """The plan a load was built with: the card and its layers, or the CPU and its threads."""
    if plan.device is None:
        return f"Model plan: CPU, {plan.n_threads} threads"
    card = plan.device.description or plan.device.name
    line = f"Model plan: {card}, {plan.layers_on_gpu}/{plan.layers_total} layers"
    return line + ("; the rest on the CPU" if plan.layers_on_gpu < plan.layers_total else "")


def _say_plan(plan: ComputePlan, *, automatic: bool) -> None:
    """Print why an automatic plan runs on the CPU, then the plan."""
    if automatic and plan.device is None:
        _status(_REASON_LINES[plan.reason])
    _status(_plan_line(plan))


def _say_ram(plan: ComputePlan, machine: HardwareReport) -> None:
    """Warn, never refuse, when the plan may need more memory than the machine has free."""
    if hardware.ram_is_low(plan, machine):
        _status(
            f"Warning: the model may need {plan.ram_need:,} bytes of memory and "
            f"{machine.ram_available:,} bytes are free; the run goes on, maybe slowly"
        )


def _gpu_refusal(reason: PlanReason) -> str:
    """Why `--gpu` cannot run, in words: never the plan's reason code."""
    if reason == hardware.REASON_GUARD_SUSPENDED:
        return (
            "the graphics card is off after an unexpected exit; it is turned back on "
            "from the app's Config screen"
        )
    return "--gpu cannot run: " + _REASON_LINES[reason].removeprefix("CPU plan: ")


def _no_facts(record: ModelRecord) -> str:
    """Why nothing is known of `record`'s file: refused, there but denied, or not there."""
    if record.refusal is not None:
        return refusal_message(record.refusal, record.path.name)
    return f"{record.path} could not be read" if record.present else "model file missing"


def _load_summarizer(
    args: CliArgs,
    settings: Settings,
    report: HardwareReport,
    guard: GuardState,
    record: ModelRecord,
) -> _Model:
    """Plan the load on this machine, say which plan it is, and build the model.

    Exits 1 when the file cannot be loaded, `--gpu` has no GPU plan, or the build fails.
    """
    facts = record.facts
    if facts is None:
        _stop(EXIT_FAILED, _no_facts(record), label=_LOAD_FAILED)
    ceiling = hardware.max_ctx(facts, report.ram_total)
    own_ctx = record.config.n_ctx if record.config is not None else local_n_ctx(facts.trained_ctx)
    n_ctx = resolve_n_ctx(own_ctx, ceiling)
    if args.gpu is None:
        request = settings.gpu_mode
    else:
        request = hardware.REQUEST_REQUIRE if args.gpu else GPU_MODE_OFF
    threads = settings.n_threads if args.threads is None else args.threads
    automatic = request == GPU_MODE_AUTO

    def planned(machine: HardwareReport, fallback: PlanReason | None) -> ComputePlan:
        return hardware.plan_compute(
            machine,
            facts,
            guard_suspended=guard.suspended,
            n_ctx=n_ctx,
            request=request,
            session_fallback=fallback,
            threads=threads,
        )

    def build(plan: ComputePlan, *, allow_fallback: bool) -> hardware.Loaded[Summarizer]:
        try:
            return hardware.build_summarizer(
                model_manager.summarizer_factory,
                record,
                allow_fallback=allow_fallback,
                ceiling=ceiling,
                n_ctx=n_ctx,
                on_preparing=lambda: _status(
                    "Preparing the graphics card; the first time can take up to about a minute"
                ),
                plan=plan,
                plan_cpu=lambda: planned(hardware.refresh(report), hardware.REASON_FALLBACK_LOAD),
            )
        except IncompatibleModelError as refused:
            _stop(
                EXIT_FAILED, refusal_message(refused.reason, record.path.name), label=_LOAD_FAILED
            )
        except Exception as e:  # the native loader's errors have no common base
            logger = get_logger()
            logger.exception("Loading the model failed")
            _stop(EXIT_FAILED, str(e), label=_LOAD_FAILED)

    def on_cpu() -> hardware.Loaded[Summarizer]:
        machine = hardware.refresh(report)
        cpu = planned(machine, hardware.REASON_FALLBACK_INFERENCE)
        _say_plan(cpu, automatic=True)
        _say_ram(cpu, machine)
        return build(cpu, allow_fallback=False)

    fresh = hardware.refresh(report)
    try:
        plan = planned(fresh, None)
    except hardware.GpuUnavailableError as unavailable:
        _stop(EXIT_FAILED, _gpu_refusal(unavailable.reason))
    _say_ram(plan, fresh)
    _say_plan(plan, automatic=automatic)
    loaded = build(plan, allow_fallback=automatic)
    if loaded.fallback_reason is not None:
        _say_plan(loaded.plan, automatic=True)
        _say_ram(loaded.plan, hardware.refresh(report))
    return _Model(loaded.summarizer, loaded.plan, automatic, on_cpu)


class _Runtime(Protocol):
    """What the listing reads of the loaded runtime: its chat-template library."""

    @property
    def llama_chat_format(self) -> ChatFormatModule:
        """The library a model's chat template is rendered with."""
        ...


def _chat_format() -> ChatFormatModule | None:
    """The runtime's chat-template library; None without a runtime, so nothing is judged."""
    try:
        runtime = native.load_llama_cpp()
    except native.NativeLoadError:
        return None
    return cast("_Runtime", cast("object", runtime)).llama_chat_format


def _verdict(record: ModelRecord) -> str:
    """Whether the runtime can serve the file: a refusal code, compatible or not-checked."""
    if record.refusal is not None:
        return record.refusal
    return "not-checked" if record.render is None else "compatible"


def _list_models(stop: _Stop) -> int:
    """Print one tab-separated line per model the app lists, the saved one marked `*`.

    Reads the settings and file headers only: it writes no setting, hashes no
    file, loads no model and opens no connection.
    """
    settings = load_settings()
    models_dir = model_files.resolve_models_dir(settings.models_dir)
    with _reading(models_dir, EXIT_FAILED):
        records = stop.uninterrupted(
            lambda: model_files.list_models(
                models_dir, model_manager.CATALOG, chat_format=_chat_format()
            )
        )
    resolution = model_files.resolve_active_model(settings.active_model, records)
    active = resolution.record.key if isinstance(resolution, model_files.Resolved) else None
    lines: list[str] = []
    for record in records:
        with _reading(record.path, EXIT_FAILED):
            status = acquisition.file_status(models_dir, record.config, record.path)
        named = (record.key, record.name, str(record.size_bytes), record.license or "")
        fields = tuple(_terminal_safe(field) for field in named)
        mark = "*" if record.key == active else ""
        lines.append("\t".join((*fields, status, _verdict(record), mark)) + "\n")
    _print_out("".join(lines))
    return EXIT_OK


def _run(args: CliArgs) -> int:
    """Carry out a parsed command line; returns the exit code."""
    stop = _Stop()
    if args.list_models:
        with stop.installed():
            return _list_models(stop)

    if args.input is None:  # --download-only: the model is all it asks for
        with stop.installed():
            return _download_only(args, stop)

    summary_type = args.type or SUMMARY_TYPE_DETAILED
    try:
        checked = _check_run(args, Path(args.input), summary_type)
    except OSError as denied:
        _refuse(f"can't open {_denied(denied, args.input)}")

    counts: Counter[Outcome] = Counter()
    with stop.installed():  # from the model step on, Ctrl-C is the run's Stop
        try:
            return _summarize_all(args, checked, stop, counts)
        except KeyboardInterrupt:
            return _stopped(counts, len(checked.plan))
        except _OutputLostError:  # the reader of stdout left: nobody is there for the rest
            _ = _stopped(counts, len(checked.plan))
            return EXIT_FAILED


def _stopped(counts: Counter[Outcome], total: int) -> int:
    """Say how far a stopped run got; returns its exit code."""
    done = counts["written"] + counts["skipped"] + counts["failed"]
    _status(f"Stopped after {done}/{total} ({counts['written']} written)")
    return EXIT_INTERRUPTED


def _summarize_all(
    args: CliArgs, checked: _CheckedRun, stop: _Stop, counts: Counter[Outcome]
) -> int:
    """Load the model, then summarize every planned input; returns the exit code."""
    settings = load_settings()
    language = _resolve_language(args, settings)
    report = stop.uninterrupted(_read_machine)
    guard = hardware.gpu_guard_check(__version__)
    record = _choose_model(args, settings, stop)
    model = stop.uninterrupted(
        partial(_load_summarizer, args, settings, report, guard, record),
        discard=lambda built: built.summarizer.close(),
    )

    _status(f"Model loaded. Processing {len(checked.plan)} file(s)...")
    _status(
        "Summary language: " + ("matching each document" if language == LANGUAGE_AUTO else language)
    )
    _status()

    summary_type = args.type or SUMMARY_TYPE_DETAILED
    options = RunOptions(summary_type, language, checked.replace, checked.fmt, checked.folder)
    processing = _Processing(model, options, stop, counts)
    started = time.monotonic()
    try:
        processing.run(checked.plan)
    finally:
        model.summarizer.close()

    if counts["stopped"]:
        return _stopped(counts, len(checked.plan))
    not_run = len(checked.plan) - counts.total()
    left_out = f" · {not_run} not run" if not_run else ""
    _status(
        f"Done: {counts['written']} written · {counts['skipped']} skipped · "
        f"{counts['failed']} failed{left_out} of {len(checked.plan)} in "
        f"{_duration(time.monotonic() - started)}"
    )
    return EXIT_FAILED if counts["failed"] else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Run the command line on `argv` (default: the process's); returns the exit code.

    A usage error exits 2 through argparse, before any model or network step.
    """
    stdout_closed = _open_closed_streams()
    _utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(argv, namespace=CliArgs())
    _check_combinations(parser, args)
    try:
        if stdout_closed and args.input is not None and args.output is None:
            _refuse(
                "standard output is closed, so nothing can be printed; "
                "name a file or folder with -o"
            )
        return _run(args)
    except _StopError as stop:
        return stop.code
    except _OutputLostError as lost:
        if not lost.reader_left:
            _status(f"Error: {lost}")
        return EXIT_FAILED
    except KeyboardInterrupt:
        _status("Stopped.")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
