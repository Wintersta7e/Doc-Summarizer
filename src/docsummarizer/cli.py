# SPDX-License-Identifier: MIT
"""DocSummarizer's command line interface, for users who prefer a terminal to the GUI.

stdout carries summaries and nothing else; every status, progress and error
line goes to stderr, so a summary can be piped or redirected on its own.
"""

import argparse
import io
import os
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, NoReturn, Protocol, cast

from docsummarizer import __version__, acquisition, hardware, model_files, model_manager, native
from docsummarizer.document_parser import (
    SUPPORTED_EXTENSION_SET,
    find_documents,
    get_document_info,
)
from docsummarizer.gguf import IncompatibleModelError, inspect_gguf
from docsummarizer.hardware import ComputePlan, GuardState, HardwareReport, PlanReason
from docsummarizer.io_helpers import (
    EXPORT_FORMATS,
    SKIPPED_EXISTS,
    FolderRunRefusedError,
    export_summary,
    format_for_path,
    plan_folder_run,
    prepare_output_dir,
    render_summary,
    same_file,
    step_label,
    summarize_item,
    summary_filename,
)
from docsummarizer.logger import get_logger
from docsummarizer.model_manager import (
    DEFAULT_MODEL,
    LANGUAGE_AUTO,
    OUTPUT_LANGUAGES,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPES,
    ModelRecord,
    StructuredSummary,
    Summarizer,
    SummaryProgress,
    build_model_record,
    download_model,
    is_model_downloaded,
    local_n_ctx,
    normalize_language,
    resolve_n_ctx,
)
from docsummarizer.non_thinking import ChatFormatModule, check_render, refusal_message
from docsummarizer.settings import GPU_MODE_AUTO, GPU_MODE_OFF, Settings, load_settings

# The process exit codes: every input summarized; an input or the model failed;
# a usage error, refused before any model or network step; no model to run;
# stopped by Ctrl-C.
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_UNAVAILABLE = 3
EXIT_INTERRUPTED = 130

# A progress percentage at or past this has finished.
_COMPLETE_PERCENT = 100


# Every C0 control (tab and line breaks included), DEL, every C1 control and the
# bidirectional overrides and isolates: a file name or a model header holding one
# could rewrite the terminal, reorder a line, or forge a column or a row.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def _terminal_safe(text: str) -> str:
    """`text` with each character that could steer a terminal shown as its escape."""
    return _UNSAFE.sub(lambda match: match[0].encode("unicode_escape").decode("ascii"), text)


def _status(line: str = "") -> None:
    """Print one line that is not a summary to stderr, every control shown as an escape."""
    print(_terminal_safe(line), file=sys.stderr)


class _StopError(Exception):
    """Ends the run early with an exit code; its line is already on stderr."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code: int = code


def _stop(code: int, message: str, *, label: str = "Error") -> NoReturn:
    _status(f"{label}: {message}")
    raise _StopError(code)


def _utf8_streams() -> None:
    """Write both streams as UTF-8, so a non-Latin name can always be printed.

    A Windows console or pipe defaults to a legacy code page, which cannot
    encode most of the world's scripts.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")


def print_progress(percent: float, message: str) -> None:
    """Print download progress to stderr."""
    bar_length = 40
    filled = int(bar_length * percent / _COMPLETE_PERCENT)
    bar = "=" * filled + "-" * (bar_length - filled)
    print(f"\r[{bar}] {percent:.1f}% - {message}", end="", flush=True, file=sys.stderr)
    if percent >= _COMPLETE_PERCENT:
        _status()


def ensure_model() -> bool:
    """Ensure the model is downloaded."""
    if is_model_downloaded():
        return True

    _status(
        f"Model not found. Downloading {DEFAULT_MODEL.name} ({DEFAULT_MODEL.size_gb:.1f} GB)..."
    )
    _status("This is a one-time download.")
    _status()

    _path, error = download_model(progress_callback=print_progress)

    if error:
        _status()
        _status(f"Error: {error}")
        return False

    _status("Model downloaded successfully!")
    _status()
    return True


Outcome = Literal["written", "skipped", "failed"]


@dataclass(frozen=True)
class RunOptions:
    """What every input of one run is summarized as, and whether outputs are replaced."""

    summary_type: str = SUMMARY_TYPE_DETAILED
    language: str = LANGUAGE_AUTO
    replace: bool = True
    fmt: str = "txt"


# One planned input: the source, its output (None = console), and whether its
# output already exists and is left alone.
PlannedInput = tuple[Path, Path | None, bool]


def _publisher(
    source: Path, target: Path | None, options: RunOptions, *, separate: bool
) -> Callable[[StructuredSummary], bool]:
    """Write a result to `target` in the format its extension names, or print it."""

    def publish(result: StructuredSummary) -> bool:
        if target is None:
            name = _terminal_safe(source.name)
            rendering = render_summary(result, source_name=name, fmt="txt")
            print(("\n" if separate else "") + rendering, end="")
            return True
        return export_summary(
            target, result, source_name=source.name, fmt=options.fmt, replace=options.replace
        )

    return publish


def _step_printer() -> Callable[[SummaryProgress], None]:
    """Print `step k/m` once per step of a request planned at more than one."""
    shown: list[str] = []

    def on_progress(progress: SummaryProgress) -> None:
        label = step_label(progress)
        if label and label not in shown[-1:]:
            shown.append(label)
            _status(f"  step {label}")

    return on_progress


def _summarize_input(
    source: Path,
    target: Path | None,
    summarizer: Summarizer,
    options: RunOptions,
    *,
    separate: bool,
) -> Outcome:
    """Summarize one input into `target`, or to stdout without one; report it on stderr."""
    info = get_document_info(str(source))
    _status(f"Processing: {info['name']} ({info['size_mb']} MB)")
    outcome = summarize_item(
        summarizer,
        source,
        summary_type=options.summary_type,
        language=options.language,
        publish=_publisher(source, target, options, separate=separate),
        on_progress=_step_printer(),
    )
    if outcome.status == "written":
        if target is not None:
            _status(f"  Saved to: {target}")
        if outcome.notes:
            _status(f"  Note: {'; '.join(outcome.notes)}")
        return "written"
    if outcome.status == "skipped":
        _status(f"{source.name}: skipped ({outcome.reason})")
        return "skipped"
    if outcome.result is not None and target is not None:  # the summary ran; the write failed
        _status(f"  Error: could not write {target}: {outcome.reason}")
    else:
        _status(f"  Error: {outcome.reason}")
    return "failed"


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
  %(prog)s document.pdf                     Summarize a single file
  %(prog)s document.pdf -t structured       Use structured summary format
  %(prog)s ./documents/ -o ./summaries/     Batch process a folder
  %(prog)s report.docx -o summary.txt       Save to specific file
  %(prog)s document.pdf --gpu               Require the GPU for this run
  %(prog)s document.pdf -l English          Force the summary's language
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
        "--download-only", action="store_true", help="Only download the model, do not process files"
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


def _names_a_directory(value: str) -> bool:
    """`-o` names a directory: an existing one, or a path ending in a separator."""
    return (
        Path(value).is_dir()
        or value.endswith(os.sep)
        or (os.altsep is not None and value.endswith(os.altsep))
    )


def _find_inputs(input_path: Path, *, recursive: bool) -> list[Path]:
    """The documents to summarize; exits 2 when the path is missing or holds none."""
    if not input_path.exists():
        _refuse(f"Path does not exist: {input_path}")
    found = find_documents(input_path, recursive=recursive)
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
            _refuse(
                f"{args.output}: a summary is written as "
                + ", ".join(f".{fmt}" for fmt in EXPORT_FORMATS)
            )
    if args.format is None:
        return named or "txt"
    if named is not None and named != args.format:
        _refuse(f"--format {args.format} contradicts the .{named} of {args.output}")
    if args.format == "docx" and args.output is None:
        _refuse("--format docx needs -o: a .docx file cannot be printed")
    return args.format


def _single_file_target(input_path: Path, output: str, summary_type: str, fmt: str) -> Path:
    """A named file's output under `-o`; exits 2 when it would replace the input."""
    out = Path(output)
    if _names_a_directory(output):
        out /= summary_filename(input_path, summary_type, fmt)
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
        _refuse(refused.reason)
    return [(p.source, p.target, p.exists and not args.overwrite) for p in planned]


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
    fmt: str
    replace: bool


def _check_run(args: CliArgs, input_path: Path, summary_type: str) -> _CheckedRun:
    """Check the input, the output, the format and `-m` before any model step.

    Exits 2 on a refusal, and 0 when a folder run has nothing left to write.
    """
    sources = _find_inputs(input_path, recursive=args.recursive)
    folder_run = input_path.is_dir() and args.output is not None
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
        plan, output_dir = [(input_path, target, False)], target.parent
    _check_model_choice(args.model)
    if folder_run and all(skip for _source, _target, skip in plan):
        _status(f"Nothing to do: {len(plan)} summaries already exist (use --overwrite)")
        raise _StopError(EXIT_OK)
    if output_dir is not None:
        unusable = prepare_output_dir(output_dir, overwrite=replace)
        if unusable is not None:
            _refuse(unusable)
    return _CheckedRun(plan, fmt, replace)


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


def _read_machine() -> HardwareReport:
    """Load the inference engine, then read the machine through it; exits 1 when none loads."""
    try:
        chosen = native.select_native()
    except native.NativeLoadError as failed:
        _stop(EXIT_FAILED, f"the inference engine could not be loaded ({failed.reason})")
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


def _listed_model(key: str | None, active: str | None, models_dir: Path) -> ModelRecord | None:
    """The listed row keyed `key`, else the saved model's row; None when neither has one."""
    records = model_files.list_models(models_dir, model_manager.CATALOG, chat_format=_chat_format())
    if key is not None:
        return next((record for record in records if record.key == key), None)
    resolution = model_files.resolve_active_model(active, records)
    return resolution.record if isinstance(resolution, model_files.Resolved) else None


def _choose_model(args: CliArgs, settings: Settings) -> ModelRecord:
    """The model this run loads: `-m`'s, else the saved one; fetched when it is absent."""
    if args.model is not None and _is_model_path(args.model):
        return _model_file(args.model)
    models_dir = model_files.resolve_models_dir(settings.models_dir)
    record = _listed_model(args.model, settings.active_model, models_dir)
    if record is None or not record.present:
        if not ensure_model():
            raise _StopError(EXIT_FAILED)
        key = args.model or model_manager.DEFAULT_MODEL_ID
        record = _listed_model(key, None, models_dir)
    if record is None:
        _stop(EXIT_FAILED, "no model to load")
    return record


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


def _load_summarizer(
    args: CliArgs,
    settings: Settings,
    report: HardwareReport,
    guard: GuardState,
    record: ModelRecord,
) -> Summarizer:
    """Plan the load on this machine, say which plan it is, and build the model.

    Exits 1 when the file cannot be loaded, `--gpu` has no GPU plan, or the build fails.
    """
    facts = record.facts
    if facts is None:
        why = record.refusal
        shown = "model file missing" if why is None else refusal_message(why, record.path.name)
        _stop(EXIT_FAILED, shown, label=_LOAD_FAILED)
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

    fresh = hardware.refresh(report)
    try:
        plan = planned(fresh, None)
    except hardware.GpuUnavailableError as unavailable:
        _stop(EXIT_FAILED, _gpu_refusal(unavailable.reason))
    _say_ram(plan, fresh)
    _say_plan(plan, automatic=automatic)
    try:
        loaded = hardware.build_summarizer(
            model_manager.summarizer_factory,
            record,
            allow_fallback=automatic,
            ceiling=ceiling,
            n_ctx=n_ctx,
            on_preparing=lambda: _status(
                "Preparing the graphics card; the first time can take up to about a minute"
            ),
            plan=plan,
            plan_cpu=lambda: planned(hardware.refresh(report), hardware.REASON_FALLBACK_LOAD),
        )
    except IncompatibleModelError as refused:
        _stop(EXIT_FAILED, refusal_message(refused.reason, record.path.name), label=_LOAD_FAILED)
    except Exception as e:  # the native loader's errors have no common base
        logger = get_logger()
        logger.exception("Loading the model failed")
        _stop(EXIT_FAILED, str(e), label=_LOAD_FAILED)
    if loaded.fallback_reason is not None:
        _say_plan(loaded.plan, automatic=True)
        _say_ram(loaded.plan, hardware.refresh(report))
    return loaded.summarizer


def _run_plan(
    plan: list[PlannedInput], summarizer: Summarizer, options: RunOptions
) -> Counter[Outcome]:
    counts: Counter[Outcome] = Counter()
    printed = 0  # renderings on stdout so far; a blank line goes between two
    for filepath, target, exists in plan:
        if exists:
            _status(f"{filepath.name}: skipped: {SKIPPED_EXISTS}")
            counts["skipped"] += 1
        else:
            outcome = _summarize_input(filepath, target, summarizer, options, separate=printed > 0)
            printed += target is None and outcome == "written"
            counts[outcome] += 1
        _status()
    return counts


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


def _list_models() -> int:
    """Print one tab-separated line per model the app lists, the saved one marked `*`.

    Reads the settings and file headers only: it writes no setting, hashes no
    file, loads no model and opens no connection.
    """
    settings = load_settings()
    models_dir = model_files.resolve_models_dir(settings.models_dir)
    records = model_files.list_models(models_dir, model_manager.CATALOG, chat_format=_chat_format())
    resolution = model_files.resolve_active_model(settings.active_model, records)
    active = resolution.record.key if isinstance(resolution, model_files.Resolved) else None
    for record in records:
        status = acquisition.file_status(models_dir, record.config, record.path)
        named = (record.key, record.name, str(record.size_bytes), record.license or "")
        fields = tuple(_terminal_safe(field) for field in named)
        mark = "*" if record.key == active else ""
        print("\t".join((*fields, status, _verdict(record), mark)))
    return EXIT_OK


def _run(args: CliArgs) -> int:
    """Carry out a parsed command line; returns the exit code."""
    if args.list_models:
        return _list_models()

    if args.input is None:  # --download-only: the model is all it asks for
        if not ensure_model():
            return EXIT_FAILED
        _status("Model is ready.")
        return EXIT_OK

    summary_type = args.type or SUMMARY_TYPE_DETAILED
    checked = _check_run(args, Path(args.input), summary_type)

    settings = load_settings()
    language = _resolve_language(args, settings)
    report = _read_machine()
    guard = hardware.gpu_guard_check(__version__)
    record = _choose_model(args, settings)
    summarizer = _load_summarizer(args, settings, report, guard, record)

    _status(f"Model loaded. Processing {len(checked.plan)} file(s)...")
    _status(
        "Summary language: " + ("matching each document" if language == LANGUAGE_AUTO else language)
    )
    _status()

    options = RunOptions(summary_type, language, checked.replace, checked.fmt)
    try:
        counts = _run_plan(checked.plan, summarizer, options)
    finally:
        summarizer.close()

    _status(
        f"Done. {counts['written']} written, {counts['skipped']} skipped, "
        f"{counts['failed']} failed."
    )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Run the command line on `argv` (default: the process's); returns the exit code.

    A usage error exits 2 through argparse, before any model or network step.
    """
    _utf8_streams()
    parser = _build_parser()
    args = parser.parse_args(argv, namespace=CliArgs())
    _check_combinations(parser, args)
    try:
        return _run(args)
    except _StopError as stop:
        return stop.code
    except KeyboardInterrupt:
        _status("Stopped.")
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    raise SystemExit(main())
