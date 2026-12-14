# SPDX-License-Identifier: MIT
"""DocSummarizer's command line interface, for users who prefer a terminal to the GUI.

stdout carries summaries and nothing else; every status, progress and error
line goes to stderr, so a summary can be piped or redirected on its own.
"""

import argparse
import os
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

from docsummarizer import __version__
from docsummarizer.document_parser import find_documents, get_document_info
from docsummarizer.hardware import plan_from_request
from docsummarizer.io_helpers import (
    SKIPPED_EXISTS,
    FolderRunRefusedError,
    export_summary,
    format_for_path,
    plan_folder_run,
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
    StructuredSummary,
    Summarizer,
    SummaryProgress,
    build_model_record,
    download_model,
    get_model_path,
    gpu_offload_supported,
    is_model_downloaded,
    normalize_language,
    summarizer_factory,
)
from docsummarizer.settings import Settings, load_settings

# A progress percentage at or past this has finished.
_COMPLETE_PERCENT = 100


def _status(line: str = "") -> None:
    """Print a line that is not a summary: to stderr."""
    print(line, file=sys.stderr)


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
    _status("This is a one-time download.\n")

    _path, error = download_model(progress_callback=print_progress)

    if error:
        _status(f"\nError: {error}")
        return False

    _status("Model downloaded successfully!\n")
    return True


Outcome = Literal["written", "skipped", "failed"]


@dataclass(frozen=True)
class RunOptions:
    """What every input of one run is summarized as, and whether outputs are replaced."""

    summary_type: str = SUMMARY_TYPE_DETAILED
    language: str = LANGUAGE_AUTO
    replace: bool = True


# One planned input: the source, its output (None = console), and whether its
# output already exists and is left alone.
PlannedInput = tuple[Path, Path | None, bool]


def _publisher(
    source: Path, target: Path | None, options: RunOptions, *, separate: bool
) -> Callable[[StructuredSummary], bool]:
    """Write a result to `target` in the format its extension names, or print it."""

    def publish(result: StructuredSummary) -> bool:
        if target is None:
            rendering = render_summary(result, source_name=source.name, fmt="txt")
            print(("\n" if separate else "") + rendering, end="")
            return True
        fmt = format_for_path(target) or "txt"
        return export_summary(
            target, result, source_name=source.name, fmt=fmt, replace=options.replace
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
    type: str = SUMMARY_TYPE_DETAILED
    output: str | None = None
    language: str | None = None
    gpu: bool | None = None
    threads: int | None = None
    overwrite: bool = False
    download_only: bool = False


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
  %(prog)s document.pdf --gpu               Offload to the GPU for this run
  %(prog)s document.pdf -l English          Force the summary's language
        """,
    )

    _ = parser.add_argument(
        "input",
        nargs="?",
        help="Input file or directory to process",
    )
    _ = parser.add_argument(
        "-t",
        "--type",
        choices=list(SUMMARY_TYPES),
        default=SUMMARY_TYPE_DETAILED,
        help=f"Summary type (default: {SUMMARY_TYPE_DETAILED})",
    )
    _ = parser.add_argument(
        "-o",
        "--output",
        help="Output file or directory (default: print to console). A file's extension "
        "(.txt, .md, .docx) picks its format; any other is written as text.",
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
        help="Offload the model to the GPU (--no-gpu forces CPU). "
        "Overrides the saved setting for this run.",
    )
    _ = parser.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help="CPU threads for inference (overrides the saved setting).",
    )
    _ = parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace summaries that already exist in the output folder "
        "(folder runs; by default they are skipped)",
    )
    _ = parser.add_argument(
        "--download-only", action="store_true", help="Only download the model, do not process files"
    )
    _ = parser.add_argument("--version", action="version", version=f"DocSummarizer {__version__}")
    return parser


def _resolve_runtime(args: CliArgs, settings: Settings) -> tuple[int | None, str]:
    """Resolve ``(n_threads, graphics request)`` — CLI flags override saved settings.

    ``--gpu`` requires offload, ``--no-gpu`` turns it off, neither defers to
    the saved graphics mode.
    """
    n_threads = settings.n_threads if args.threads is None else args.threads
    if args.gpu is None:
        return n_threads, settings.gpu_mode
    return n_threads, ("require" if args.gpu else "off")


def _resolve_language(args: CliArgs, settings: Settings) -> str:
    """Resolve the output language — the ``--language`` flag beats the setting."""
    return normalize_language(settings.output_language if args.language is None else args.language)


def _refuse(message: str) -> NoReturn:
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(2)


def _names_a_directory(value: str) -> bool:
    """`-o` names a directory: an existing one, or a path ending in a separator."""
    return (
        Path(value).is_dir()
        or value.endswith(os.sep)
        or (os.altsep is not None and value.endswith(os.altsep))
    )


def _make_output_dir(out: Path) -> None:
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        _refuse(f"could not create the output folder: {e.strerror or e}")


def _single_file_target(input_path: Path, output: str, summary_type: str) -> Path:
    """A named file's output under `-o`; exits 2 when it would replace the input."""
    out = Path(output)
    to_dir = _names_a_directory(output)
    target = out / summary_filename(input_path, summary_type, "txt") if to_dir else out
    if same_file(target, input_path):
        _refuse("the output would replace the input file; choose another output")
    if to_dir:
        _make_output_dir(out)
    return target


def _plan_folder_run(args: CliArgs, input_dir: Path, output: str) -> list[PlannedInput]:
    """A folder run's plan; exits 1 with no document to read, 2 on an unsafe `-o`."""
    out = Path(output)
    try:
        planned = plan_folder_run(
            input_dir,
            out,
            summary_type=args.type,
            fmt="txt",
            recursive=False,
        )
    except FolderRunRefusedError as refused:
        if refused.kind == "no_documents":
            print(f"Error: {refused.reason}", file=sys.stderr)
            sys.exit(1)
        _refuse(refused.reason)
    _make_output_dir(out)
    return [(p.source, p.target, p.exists and not args.overwrite) for p in planned]


def _plan_run(args: CliArgs, input_path: Path) -> tuple[list[PlannedInput], bool]:
    """Resolve every output before the model loads; returns the plan and `replace`.

    A folder run leaves an existing output alone unless `--overwrite`; a named
    single input always writes its output, and a console run writes no file.
    """
    if input_path.is_dir() and args.output is not None:
        return _plan_folder_run(args, input_path, args.output), args.overwrite
    files = find_documents(input_path)
    if not files:
        _status(f"Error: No supported documents found in: {args.input}")
        sys.exit(1)
    if args.output is None:
        return [(f, None, False) for f in files], True
    return [(input_path, _single_file_target(input_path, args.output, args.type), False)], True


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


def main() -> None:
    """Run the command line interface; exits non-zero on a usage or setup error."""
    parser = _build_parser()
    args = parser.parse_args(namespace=CliArgs())

    if not ensure_model():
        sys.exit(1)

    if args.download_only:
        _status("Model is ready.")
        sys.exit(0)

    if args.input is None:
        parser.error("the following arguments are required: input")

    input_path = Path(args.input)
    if not input_path.exists():
        _status(f"Error: Path does not exist: {args.input}")
        sys.exit(1)

    plan, replace = _plan_run(args, input_path)

    settings = load_settings()
    n_threads, request = _resolve_runtime(args, settings)
    compute = plan_from_request(request, n_threads, offload_supported=gpu_offload_supported())
    language = _resolve_language(args, settings)

    _status(f"Loading model ({'GPU' if compute.n_gpu_layers else 'CPU'})...")
    record = build_model_record(get_model_path(), DEFAULT_MODEL)
    if record.facts is None:
        _status(f"Error loading model: {record.refusal or 'model file missing'}")
        sys.exit(1)
    try:
        summarizer = summarizer_factory(record, compute, DEFAULT_MODEL.n_ctx)
    except Exception as e:  # the native loader's errors have no common base
        logger = get_logger()
        logger.exception("Loading the model failed")
        _status(f"Error loading model: {e}")
        sys.exit(1)

    _status(f"Model loaded. Processing {len(plan)} file(s)...")
    _status(
        "Summary language: "
        + ("matching each document" if language == LANGUAGE_AUTO else language)
        + "\n"
    )

    try:
        counts = _run_plan(plan, summarizer, RunOptions(args.type, language, replace))
    finally:
        summarizer.close()

    _status(
        f"Done. {counts['written']} written, {counts['skipped']} skipped, "
        f"{counts['failed']} failed."
    )


if __name__ == "__main__":
    main()
