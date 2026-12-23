# SPDX-License-Identifier: MIT
"""Helpers for the CLI tests: run ``cli.main`` in-process and count what it reached.

``run_cli`` hands ``main`` strict cp1252 streams, the code page of a Windows
console, so a CLI that does not switch them to UTF-8 raises on the first
character that code page cannot encode. Run as a module, this file is the
child ``start_driver`` starts: ``cli.main`` on fakes, for tests that signal a
whole process.
"""

from __future__ import annotations

import ctypes
import io
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, cast

import pytest
from typing_extensions import override

from docsummarizer import acquisition, cli, hardware, model_files, model_manager, native
from docsummarizer.model_manager import StructuredSummary, SummaryProgress
from docsummarizer.settings import settings_path
from tests import render_fakes
from tests.acquisition_fakes import entry_for, payload
from tests.gguf_writer import write_model_gguf

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from docsummarizer.hardware import ComputePlan, HardwareReport
    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from docsummarizer.native import LibReason, LibSet
    from docsummarizer.non_thinking import ChatFormatModule


@dataclass(frozen=True)
class CliResult:
    """What one ``main`` call returned and wrote, each stream decoded with LF line endings."""

    code: int | str | None
    stdout: str
    stderr: str


class _TtyStream(io.TextIOWrapper):
    """A console stream: a text stream whose ``isatty()`` is true."""

    @override
    def isatty(self) -> bool:
        return True


class _Stdin:
    """Standard input holding the lines a user would type, a console or not.

    A line may be a function, called when the line is read: it can do what a
    user does at the prompt, such as press Ctrl-C.
    """

    def __init__(self, lines: Sequence[str | Callable[[], str]], *, tty: bool) -> None:
        self._lines: list[str | Callable[[], str]] = list(lines)
        self._tty: bool = tty

    def isatty(self) -> bool:
        return self._tty

    def readline(self) -> str:
        line = self._lines.pop(0) if self._lines else ""
        return line if isinstance(line, str) else line()


def _stream(raw: io.BytesIO, *, tty: bool) -> io.TextIOWrapper:
    kind = _TtyStream if tty else io.TextIOWrapper
    return kind(raw, encoding="cp1252", errors="strict")


def run_cli(
    argv: Sequence[str],
    *,
    stdin_lines: Sequence[str | Callable[[], str]] | None = None,
    tty: bool = False,
) -> CliResult:
    """Run ``cli.main(argv)`` on fresh streams; the code is its value or argparse's exit.

    With ``tty`` stderr and stdin are a console, and ``NO_COLOR`` keeps
    argparse's error output free of colour codes.
    """
    out_raw, err_raw = io.BytesIO(), io.BytesIO()
    out, err = _stream(out_raw, tty=False), _stream(err_raw, tty=tty)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("sys.stdout", out)
        mp.setattr("sys.stderr", err)
        mp.setattr("sys.stdin", _Stdin(stdin_lines or (), tty=tty))
        if tty:
            mp.setenv("NO_COLOR", "1")
        try:
            code: int | str | None = cli.main(list(argv))
        except SystemExit as exc:
            code = exc.code
        out.flush()
        err.flush()
    return CliResult(code, _text(out_raw), _text(err_raw))


def _text(raw: io.BytesIO) -> str:
    """`raw` decoded, each line ending as LF whatever the platform wrote.

    Windows writes CR LF; only that pair is folded, so a lone carriage return
    that redraws a line still reaches the test.
    """
    return raw.getvalue().decode("utf-8").replace("\r\n", "\n")


@dataclass
class Counters:
    """How often a run reached the native library, a model transfer or a model build.

    Each one counts, then raises ``AssertionError("reached")``.
    """

    natives: int = 0
    transfers: int = 0
    constructions: int = 0

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> Counters:
        """Patch the three entry points to count and refuse; return the counters."""
        counters = cls()

        def reached(field: str) -> Callable[..., NoReturn]:
            def call(*_args: object, **_kwargs: object) -> NoReturn:
                setattr(counters, field, getattr(counters, field) + 1)
                msg = "reached"
                raise AssertionError(msg)

            return call

        monkeypatch.setattr(native, "select_native", reached("natives"))
        monkeypatch.setattr(acquisition, "download", reached("transfers"))
        monkeypatch.setattr(model_manager, "summarizer_factory", reached("constructions"))
        return counters


def settings_bytes() -> bytes | None:
    """The saved settings file's bytes, or None when there is none."""
    path = settings_path()
    return path.read_bytes() if path.exists() else None


def synthetic_catalog(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **changes: object
) -> tuple[ModelConfig, bytes]:
    """Make the catalog one test entry, also the default; return it and its file's bytes.

    The bytes are a model header whose chat template renders cleanly with
    ``tests.render_fakes``; the entry is pinned to them, with ``changes`` applied.
    """
    source = write_model_gguf(tmp_path / "synthetic-model.gguf", chat_template="shape:ok")
    data = source.read_bytes()
    source.unlink()
    entry = entry_for(
        data,
        id="tiny-test-model",
        name="Tiny test model",
        repo_id="example/tiny",
        filename="tiny-test-model.gguf",
        **changes,
    )
    monkeypatch.setattr(model_manager, "CATALOG", (entry,))
    monkeypatch.setattr(model_manager, "DEFAULT_MODEL_ID", entry.id)
    return entry, data


def present_verified(entry: ModelConfig, data: bytes) -> Path:
    """Put the entry's file in the default models folder and record its verified hash."""
    models_dir = model_files.resolve_models_dir(None)
    path = models_dir / entry.filename
    _ = path.write_bytes(data)
    status = acquisition.verify(entry, path, models_dir)
    assert status == "verified", status
    return path


# A card with room for every layer of a test model.
_CARD_VRAM = 8 * 2**30


def fake_report(
    *,
    gpu: bool,
    vram_free: int = _CARD_VRAM,
    lib_set: str | None = None,
    lib_reason: str = "source",
) -> HardwareReport:
    """A machine of 8 logical CPUs and 16 GiB of RAM, with one discrete card when ``gpu``.

    The library set is Vulkan with a card and the CPU set without one, unless
    ``lib_set`` says otherwise.
    """
    card = hardware.GpuDevice(
        index=0,
        name="Vulkan0",
        description="Example Card 1234",
        kind=hardware.KIND_DISCRETE,
        vram_total=_CARD_VRAM,
        vram_free=vram_free,
        device_id=None,
    )
    return hardware.HardwareReport(
        cpu_logical=8,
        cpu_physical=4,
        cpu_performance=4,
        ram_total=16 * 2**30,
        ram_available=8 * 2**30,
        lib_set=lib_set or (native.SET_VULKAN if gpu else native.SET_CPU),
        lib_reason=lib_reason,
        gpus=(card,) if gpu else (),
    )


def fake_native(
    monkeypatch: pytest.MonkeyPatch,
    report: HardwareReport,
    *,
    chat_format: ChatFormatModule | None = None,
) -> list[str]:
    """Make the library selection and the machine ``report``; return the calls, in order.

    The selection hands ``detect_hardware`` its set, reason and card count; a
    refresh changes nothing, so no host figure reaches a plan. The runtime's
    chat-template library is ``chat_format``.
    """
    calls: list[str] = []
    selection = native.NativeSelection(
        set=cast("LibSet", report.lib_set),
        reason=cast("LibReason", report.lib_reason),
        lib_dir=Path("lib"),
        version="0.0.0",
        modules=(),
        gpu_device_count=len(report.gpus),
        env_set=(),
        gpu_offload=bool(report.gpus),
    )

    def select_native() -> native.NativeSelection:
        calls.append("select_native")
        return selection

    def detect_hardware(**read: object) -> HardwareReport:
        calls.append("detect_hardware")
        assert read["lib_set"] == selection.set, read
        assert read["lib_reason"] == selection.reason, read
        assert read["gpu_device_count"] == selection.gpu_device_count, read
        return report

    monkeypatch.setattr(native, "select_native", select_native)
    monkeypatch.setattr(hardware, "detect_hardware", detect_hardware)
    monkeypatch.setattr(hardware, "refresh", _unchanged)
    monkeypatch.setattr(cli, "_chat_format", lambda: chat_format)
    return calls


def _unchanged(machine: HardwareReport) -> HardwareReport:
    """A refresh that reads nothing from the host."""
    return machine


class FakeEngine:
    """A built model: every document gets a fixed summary, shaped by its factory's settings."""

    def __init__(self, factory: FakeFactory, plan: ComputePlan) -> None:
        """Count closes and calls on ``factory``; ``plan`` is the one it was built with."""
        self._factory: FakeFactory = factory
        self._plan: ComputePlan = plan

    def warm_up(self) -> None:
        """Nothing to warm."""

    def summarize_structured(
        self, text: str, summary_type: str, /, **options: object
    ) -> StructuredSummary:
        """The fixed summary of ``text``, after the factory's progress events and failures."""
        factory = self._factory
        factory.requests.append(options)
        on_progress = cast("Callable[[SummaryProgress], None] | None", options["on_progress"])
        for step in range(factory.progress_steps):
            if on_progress is not None:
                on_progress(SummaryProgress("reading", step, factory.progress_steps))
        if factory.during_request is not None:
            factory.during_request(self._plan, options)
        if factory.decode_code is not None and self._plan.device is not None:
            msg = f"llama_decode returned {factory.decode_code}"
            raise RuntimeError(msg)
        failure = factory.raise_on_call.get(len(factory.requests))
        if failure is not None:
            raise failure
        lead = f"summary of {text}"
        result = StructuredSummary(
            summary_type, lead, [], None, lead, 1, 0, cut_short=False, degraded_reason=None
        )
        return replace(result, **factory.result_fields)

    def close(self) -> None:
        """Count the close."""
        self._factory.closed += 1


@dataclass
class FakeFactory:
    """Stands in for ``model_manager.summarizer_factory``; records each build and request.

    Attributes:
        calls: ``(record.key, plan, n_ctx)`` per build, in order.
        closed: The built models closed so far.
        fail_on_gpu: Whether a build on a GPU plan raises.
        order: A shared call log the build appends ``"factory"`` to.
        requests: Each summary request's keyword options, over every built model.
        progress_steps: The progress events a request sends: steps 0 to n-1 of n.
        result_fields: Fields a request's summary is given, over the fixed one's.
        raise_on_call: The exception the n-th request (from 1, over every model) raises.
        decode_code: The code every request on a GPU plan fails with, as llama's
            decode error; None for none.
        during_request: Called with the model's plan and the request's keyword
            options while each request runs; it may raise, as the model would.
        during_build: Called with the plan while each build runs, as the
            native load would run its callbacks.
    """

    calls: list[tuple[str, ComputePlan, int]] = field(default_factory=list)
    closed: int = 0
    fail_on_gpu: bool = False
    order: list[str] = field(default_factory=list)
    requests: list[dict[str, object]] = field(default_factory=list)
    progress_steps: int = 0
    result_fields: dict[str, object] = field(default_factory=dict)
    raise_on_call: dict[int, Exception] = field(default_factory=dict)
    decode_code: int | None = None
    during_request: Callable[[ComputePlan, dict[str, object]], None] | None = None
    during_build: Callable[[ComputePlan], None] | None = None

    def __call__(self, record: ModelRecord, plan: ComputePlan, n_ctx: int) -> FakeEngine:
        """Build, or raise on a GPU plan when told to."""
        self.calls.append((record.key, plan, n_ctx))
        self.order.append("factory")
        if self.fail_on_gpu and plan.device is not None:
            msg = "device lost"
            raise RuntimeError(msg)
        if self.during_build is not None:
            self.during_build(plan)
        return FakeEngine(self, plan)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeFactory:
        """Make this the factory every build calls; return it."""
        monkeypatch.setattr(model_manager, "summarizer_factory", self)
        return self


# The model file a child downloads: eight of the hub's 64 KiB units.
_TRANSFER_BYTES = 8 * 64 * 1024


def transfer_model() -> tuple[ModelConfig, bytes]:
    """The catalog entry a child's ``--download-only`` fetches, and its file's bytes."""
    data = payload(_TRANSFER_BYTES)
    entry = entry_for(
        data,
        id="tiny-test-model",
        name="Tiny test model",
        repo_id="example/tiny",
        filename="tiny-test-model.gguf",
    )
    return entry, data


# The child's long native call: a C sort calling a short Python comparison
# hundreds of times; each one sleeps until about ten seconds have gone by.
# The comparison never looks at the cancel flag, so only a process exit can
# end the call early.
_SORTED_ITEMS = 400
_COMPARE_SECONDS = 0.05
_CALL_SECONDS = 10.0


def _native_call_ignoring_stop(plan: ComputePlan, _options: dict[str, object]) -> None:
    """Hold the GPU guard through a long native call that runs Python only in callbacks.

    ``READY`` goes to stderr from the first callback, so a signal sent after
    it lands inside the native call.
    """
    compare_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    deadline = time.monotonic() + _CALL_SECONDS
    calls: list[None] = []

    def compare(_left: int | None, _right: int | None) -> int:
        if not calls:
            _ = sys.stderr.write("READY\n")
            _ = sys.stderr.flush()
        calls.append(None)
        if time.monotonic() < deadline:
            time.sleep(_COMPARE_SECONDS)
        return 0

    native_qsort = ctypes.CDLL(None).qsort
    native_qsort.restype = None
    qsort = cast("Callable[[object, int, int, object], None]", native_qsort)
    items = (ctypes.c_int * _SORTED_ITEMS)()
    with hardware.gpu_call_guard(plan):
        qsort(items, _SORTED_ITEMS, ctypes.sizeof(ctypes.c_int), compare_type(compare))


def _native_load_running_no_python(_plan: ComputePlan) -> None:
    """Hold the GPU guard through a native call that runs no Python until it returns.

    A model load can spend seconds like this. The signals are blocked on this thread
    first: on POSIX a signal would end the sleep early and let Python run,
    which a Windows console's Ctrl-C never does; the signal lands on another
    thread instead, as a console's always does. ``READY`` goes to stderr
    right before the call.
    """
    _ = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGHUP, signal.SIGTERM})
    _ = sys.stderr.write("READY\n")
    _ = sys.stderr.flush()
    native_sleep = ctypes.CDLL(None).sleep
    native_sleep.argtypes = (ctypes.c_uint,)
    sleep = cast("Callable[[int], int]", native_sleep)
    _ = sleep(int(_CALL_SECONDS))


def _default_end_signals() -> None:
    """Give the signals that end a process their default action.

    A child inherits an ignored SIGHUP from a test run started under ``nohup``.
    """
    if sys.platform != "win32":
        for ending in (signal.SIGHUP, signal.SIGTERM):
            _ = signal.signal(ending, signal.SIG_DFL)


def _drive(mode: str, workdir: Path) -> int:
    """Run ``cli.main`` the way ``mode`` names, on fakes; return its exit code.

    ``download``: ``--download-only`` of ``transfer_model()`` from the hub
    ``HF_ENDPOINT`` names. ``gpu-summary``: a GPU run on one document whose
    summary request is ``_native_call_ignoring_stop``. ``gpu-load``: the same
    run, its model build ``_native_load_running_no_python``. ``folder``: a
    processor run printing the summary of each document in ``workdir / "in"``;
    ``folder-held``: the same run, its second request
    ``_native_call_ignoring_stop``. Both leave the number of requests in
    ``workdir / "requests"``. ``list``: ``--list-models``.
    """
    _default_end_signals()
    mp = pytest.MonkeyPatch()
    if mode == "download":
        entry, _data = transfer_model()
        mp.setattr(model_manager, "CATALOG", (entry,))
        mp.setattr(model_manager, "DEFAULT_MODEL_ID", entry.id)
        return cli.main(["--download-only"])
    entry, data = synthetic_catalog(mp, workdir)
    _ = present_verified(entry, data)
    if mode in {"folder", "folder-held", "list"}:
        return _drive_folder(mp, mode, workdir)
    _ = fake_native(mp, fake_report(gpu=True), chat_format=render_fakes)
    if mode == "gpu-load":
        factory = FakeFactory(during_build=_native_load_running_no_python)
    else:
        factory = FakeFactory(during_request=_native_call_ignoring_stop)
    _ = factory.install(mp)
    document = workdir / "doc.txt"
    _ = document.write_text("some text", encoding="utf-8")
    return cli.main([str(document)])


def _drive_folder(mp: pytest.MonkeyPatch, mode: str, workdir: Path) -> int:
    """The processor modes of ``_drive``: a folder printed to stdout, or the model list."""
    _ = fake_native(mp, fake_report(gpu=False), chat_format=render_fakes)
    if mode == "list":
        return cli.main(["--list-models"])
    factory = FakeFactory()

    def request(plan: ComputePlan, options: dict[str, object]) -> None:
        _ = (workdir / "requests").write_text(str(len(factory.requests)), encoding="utf-8")
        if mode == "folder-held" and len(factory.requests) > 1:
            _native_call_ignoring_stop(plan, options)

    factory.during_request = request
    _ = factory.install(mp)
    return cli.main([str(workdir / "in")])


def start_driver(
    mode: str,
    workdir: Path,
    *,
    env: Mapping[str, str] | None = None,
    stdout: int = subprocess.DEVNULL,
) -> subprocess.Popen[str]:
    """Start a child interpreter running ``_drive(mode, workdir)``; its stderr is piped.

    Its stdout is the null device unless ``stdout`` is a file descriptor.

    The child imports this checkout's sources, so a mutated copy runs its own
    tree; it inherits the test's app-data folders. It starts in the checkout's
    root, where the project's configuration is, never in ``workdir``.
    """
    root = Path(__file__).resolve().parents[1]
    child_env = {
        **os.environ,
        **(env or {}),
        "PYTHONPATH": os.pathsep.join((str(root / "src"), str(root))),
    }
    return subprocess.Popen(
        [sys.executable, "-m", "tests.cli_support", mode, str(workdir)],
        cwd=root,
        env=child_env,
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(_drive(sys.argv[1], Path(sys.argv[2])))
