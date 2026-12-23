# SPDX-License-Identifier: MIT
"""The evaluation runner: runs cases against a local corpus and records what it measured.

Module-level imports are the standard library only. ``bootstrap()`` decides
which checkout ``docsummarizer`` resolves from and where its app data goes, so
``cases``, ``metrics`` and every ``docsummarizer`` module are imported inside
the functions that use them, after it has run.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from functools import cache
from itertools import pairwise
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import (
    IO,
    TYPE_CHECKING,
    Literal,
    NoReturn,
    NotRequired,
    Protocol,
    TypedDict,
    TypeVar,
    cast,
    overload,
)
from unittest.mock import patch

from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from fractions import Fraction
    from types import ModuleType

    from docsummarizer.gguf import GgufFacts
    from docsummarizer.hardware import ComputePlan, HardwareReport, Loaded, PlanReason
    from docsummarizer.model_manager import (
        CancelledRun,
        ChatCompletionResponseChoice,
        ChatCompletionResponseMessage,
        ChatModel,
        CompletionUsage,
        CreateChatCompletionResponse,
        CreateChatCompletionStreamResponse,
        ModelRecord,
        RunStats,
        StructuredSummary,
        Summarizer,
        SummaryPoint,
        _Completion,
        _Request,
    )
    from docsummarizer.native import NativeSelection
    from docsummarizer.non_thinking import ChatFormatModule, ChatPrompt, Formatter
    from eval.cases import Case
    from eval.judge import Claim, Evidence
    from eval.metrics import (
        CaseScore,
        LanguageCalibration,
        M11Run,
        Recall,
        StopMeasurement,
        Target,
    )
    from eval.verdict import CatalogRow, ModelEvidence, ResourceRecord, Verdict

    # Whether a model process had the CPU too; ``unknown`` when the host could not be read.
    MachineState = Literal["clear", "contended", "unknown"]

    # A step builder the budget check drives on its shell, with one request.
    _BudgetStep = Callable[[Summarizer, _Request], object]

    class MappedFile(Protocol):
        """One of a process's mapped files, as ``psutil`` reports it."""

        @property
        def path(self) -> str:
            """The mapped file's path."""
            ...

    class CpuTimes(Protocol):
        """A process's CPU time, as ``psutil`` reports it."""

        @property
        def user(self) -> float:
            """Seconds in user mode."""
            ...

        @property
        def system(self) -> float:
            """Seconds in kernel mode."""
            ...

    class ProcessLike(Protocol):
        """The part of ``psutil.Process`` a contention snapshot reads."""

        @property
        def pid(self) -> int:
            """The process id."""
            ...

        def exe(self) -> str:
            """The executable's path, or an empty string."""
            ...

        def memory_maps(self) -> Sequence[MappedFile]:
            """The files the process maps."""
            ...

        def cpu_times(self) -> CpuTimes:
            """The CPU time the process has used."""
            ...

    class PeakMemory(Protocol):
        """Windows' ``psutil`` memory info, which carries the peak working set."""

        @property
        def peak_wset(self) -> int:
            """The peak working set in bytes."""
            ...


# --------------------------------------------------------------------------- #
# The results file's records: one JSON object per line
# --------------------------------------------------------------------------- #


class SpanRecord(TypedDict):
    """A cited point's source span."""

    start: int
    end: int
    quote: str
    score: float


class PointLine(TypedDict):
    """One summary point and its citation, if any."""

    text: str
    citation: SpanRecord | None


class ResultRecord(TypedDict):
    """A returned structured summary, without its run stats.

    The part counts and the degrade reason are absent from files written before
    the summary carried them.
    """

    summary_type: str
    lead: str | None
    points: list[PointLine]
    sections: dict[str, list[PointLine]] | None
    text: str
    parts_total: NotRequired[int]
    parts_failed: NotRequired[int]
    cut_short: NotRequired[bool]
    degraded_reason: NotRequired[str | None]
    language: str | None


class M1Score(TypedDict):
    """M1: calls whose content is empty or holds think tags."""

    violations: int
    calls: int
    failed_calls: list[int]


class OffTargetRecord(TypedDict):
    """One M2 unit in the wrong language; ``call`` is ``None`` for the result."""

    call: int | None
    unit: str
    got: str


class M2Score(TypedDict):
    """M2: units in a language other than the target's."""

    violations: int
    passed: bool
    scored: int
    unparsed_calls: int
    off_target: list[OffTargetRecord]


class M3aScore(TypedDict):
    """M3a: a conversational opener or sign-off around the returned text."""

    violations: int
    opener: str | None
    closer: str | None


class M3bScore(TypedDict):
    """M3b: a task-echo title on the returned text's first line; counted, never gating."""

    violations: int
    title: str | None


class M4Score(TypedDict):
    """M4: calls the token limit cut short."""

    violations: int
    calls: int
    truncated_calls: list[int]


class M5Score(TypedDict):
    """M5: JSON calls parsed by the app's parser, carrying their schema's fields, stopped."""

    calls: int
    ok: int
    parse_fail: int
    schema_fail: int  # parsed, but short of the schema's fields
    length_stops: int
    failed_calls: list[int]


class M6Score(TypedDict):
    """M6: whether a json-path run fell back to prose, and its failed parts."""

    degraded: bool
    parts_failed: int
    parts_total: int


class M7Score(TypedDict):
    """M7: how tightly the returned points' citations hold their quotes."""

    points: int
    cited: int
    tight: int
    whole_document: int
    quotes: int
    verbatim: int
    hit_rate: float


class M8Score(TypedDict):
    """M8: the thirds and deciles of the document a multi-part json run's citations reach."""

    violations: int
    thirds: int
    deciles: list[int]
    cited: int


class M10Score(TypedDict):
    """M10: the returned length against the count the request asked for.

    ``count`` is the scored units of a Brief, the points of a Detailed, and the
    points over all sections of a Structured summary. ``violations`` is 1 for
    more than asked (Detailed over its count, a Structured section over its
    cap); a Brief is never scored for it. ``on_target`` is a Brief inside its
    sentence range or a Detailed at exactly its count, ``None`` for Structured.
    """

    summary_type: str
    count: int
    target: list[int]
    violations: int
    on_target: bool | None


class M12aScore(TypedDict):
    """M12a: whether a re-run returned the first run's text."""

    identical: bool
    first_diff: int | None
    violations: int
    first: str


class M12bScore(TypedDict):
    """M12b: a later seed's text against the run right before it, the one it replaced."""

    seed_pair: list[int]
    repetition: int  # of the earlier run
    ratio: float
    head_identical: bool
    first_diff: int | None
    verdict: Literal["accept", "reject"]
    violations: int


class CaseMetrics(TypedDict):
    """Every score of one case run, and the cell it counts toward."""

    cell: list[str]
    M1: M1Score
    M2: M2Score
    M3a: M3aScore | None
    M3b: M3bScore | None
    M4: M4Score
    M5: M5Score | None
    M6: M6Score | None
    M7: M7Score | None
    M8: M8Score | None
    M10: M10Score | None
    M11: dict[str, object] | None  # metrics.M11Run's fields
    M12a: M12aScore | None
    M12b: M12bScore | None


class M12cScore(TypedDict):
    """M12c: whether a Stop was prompt and clean, and each condition it broke.

    ``machine`` never changes the verdict: it says whether a late Stop can be
    the app's own, or another model's process may have slowed it.
    """

    passed: bool
    reasons: list[str]
    violations: int
    bound_s: float
    machine: MachineState


class StopFields(TypedDict):
    """A ``metrics.StopMeasurement``, as a record stores it."""

    leg: Literal["prompt", "generation"]
    fired: bool
    cancelled: bool
    has_cancelled_result: bool
    latency_s: float | None
    tokens_at_flag: int
    calls_after_flag: int
    after_degraded: bool | None
    after_parts_failed: int | None


class StopRecord(TypedDict):
    """One Stop leg: what was measured, the runs around it and its verdict.

    ``calls`` counts every completion of the leg's runs. A ``*_stats`` field is
    that run's ``run_stats``, ``None`` when it ended without any.
    """

    summary_type: str
    document_tokens: int
    prompt_polls: int | None  # cancel polls of a full run's first call, before its first chunk
    fire_on_poll: int | None
    polls_at_flag: int | None
    flag_at_s: float | None  # from the stopped request's start
    measurement: StopFields
    calls: int
    counting_stats: dict[str, object] | None
    stopped_stats: dict[str, object] | None
    after_stats: dict[str, object] | None
    after_points: int | None
    after_located: int | None
    errors: list[str]
    load_average: list[list[float] | None]  # before and after the leg
    contention: dict[str, object]
    contended: bool
    m12c: M12cScore


class StopLine(StopRecord):
    """A ``stop`` line: a tier's Stop leg, and the sha256 of the input it wrote itself."""

    kind: str
    case: str
    seed: int
    sha256: str


class CallLine(TypedDict):
    """A ``call`` line: one completion, and the case run it belongs to."""

    kind: str
    run: int
    case: str
    seed: int
    repetition: int
    seq: int
    messages: list[dict[str, str]]
    kwargs: dict[str, object]
    stream: bool
    content: str
    finish_reason: str | None
    usage: CompletionUsage | None
    perf: dict[str, float] | None
    error: str | None
    step: NotRequired[str | None]


class CaseRunLine(TypedDict):
    """A ``case_run`` line: one case run's outcome and scores; ``calls`` is its call count."""

    kind: str
    run: int
    case: str
    seed: int
    repetition: int
    n_ctx: int
    parts: int
    document_chars: int
    document_tokens: int | None
    result: ResultRecord | None
    run_stats: dict[str, object] | None
    calls: int
    tokenized: dict[str, int]
    contention: dict[str, object]
    contended: bool
    load_seconds: float | None
    peak_rss_bytes: int | None
    vram_used: int | None
    pipeline: dict[str, str] | None
    error: str | None
    metrics: CaseMetrics


class RescoredLine(CaseRunLine):
    """A rescored ``case_run`` line, with the coverage-only arm's M7 beside its scores."""

    m7_coverage_only: M7Score | None


def _object_dict(value: object) -> dict[str, object] | None:
    """``value`` as a JSON object, or ``None`` when it is not one."""
    if not isinstance(value, dict):
        return None
    return cast("dict[str, object]", value)


def _point_line(point: SummaryPoint) -> PointLine:
    span = point.citation
    citation: SpanRecord | None = None
    if span is not None:
        citation = {"start": span.start, "end": span.end, "quote": span.quote, "score": span.score}
    return {"text": point.text, "citation": citation}


def _result_record(result: StructuredSummary) -> ResultRecord:
    """The result as its line records it: every field but ``run_stats``."""
    sections = result.sections
    return {
        "summary_type": result.summary_type,
        "lead": result.lead,
        "points": [_point_line(point) for point in result.points],
        "sections": None
        if sections is None
        else {name: [_point_line(point) for point in points] for name, points in sections.items()},
        "text": result.text,
        "parts_total": result.parts_total,
        "parts_failed": result.parts_failed,
        "cut_short": result.cut_short,
        "degraded_reason": result.degraded_reason,
        "language": result.language,
    }


def _record(value: RunStats | Contention) -> dict[str, object]:
    """A dataclass's fields as a JSON object, recursively."""
    record: dict[str, object] = asdict(value)
    return record


_T = TypeVar("_T")

_REPO = Path(__file__).resolve().parents[2]
_PACKAGE = "docsummarizer"


def bootstrap(app_data: Path) -> None:
    """Point app data at ``app_data`` and import ``docsummarizer`` from this checkout."""
    os.environ["XDG_DATA_HOME"] = str(app_data)
    os.environ["LOCALAPPDATA"] = str(app_data)
    for entry in (str(_REPO / "scripts"), str(_REPO / "src")):
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
    import docsummarizer

    location = Path(str(docsummarizer.__file__)).resolve()
    if not location.is_relative_to(_REPO / "src"):
        msg = f"docsummarizer resolves from {location.parent}, not {_REPO / 'src'}"
        raise SystemExit(msg)


# --------------------------------------------------------------------------- #
# The tree a run measured
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GitState:
    """The checkout's commit and whether it had uncommitted changes."""

    commit: str | None
    dirty: bool | None
    error: str | None  # why commit / dirty are unknown


def git_state(repo: Path) -> GitState:
    """Read HEAD and the working tree's state; a missing or failing git is recorded."""
    git = shutil.which("git")
    if git is None:
        return GitState(None, None, "git not found")
    head = subprocess.run(
        [git, "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False
    )
    if head.returncode != 0:
        return GitState(None, None, head.stderr.strip() or f"git exited {head.returncode}")
    status = subprocess.run(
        [git, "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False
    )
    if status.returncode != 0:
        return GitState(head.stdout.strip(), None, status.stderr.strip())
    return GitState(head.stdout.strip(), bool(status.stdout.strip()), None)


# The modules whose change requires a measured run, and the ones that never do.
GATED_ROOTS = ("model_manager.py", "provenance.py", "native.py", "hardware.py")
NOT_GATED = ("logger.py", "paths.py")


@dataclass(frozen=True)
class Gated:
    """The gated files (package-relative POSIX paths) and the roots not present."""

    files: tuple[str, ...]
    missing_roots: tuple[str, ...]


def _module_file(package_dir: Path, parts: tuple[str, ...]) -> str | None:
    if not parts:
        candidates = ["__init__.py"]
    else:
        base = "/".join(parts)
        candidates = [f"{base}.py", f"{base}/__init__.py"]
    return next((c for c in candidates if (package_dir / c).is_file()), None)


def _import_targets(node: ast.AST, here: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Package-relative module paths an import node may load, most of them not files."""
    if isinstance(node, ast.Import):
        return [
            tuple(alias.name.split(".")[1:])
            for alias in node.names
            if alias.name.split(".")[0] == _PACKAGE
        ]
    if not isinstance(node, ast.ImportFrom):
        return []
    module = tuple(node.module.split(".")) if node.module else ()
    if node.level:
        if node.level - 1 > len(here):
            return []
        base = here[: len(here) - node.level + 1] + module
    elif module and module[0] == _PACKAGE:
        base = module[1:]
    else:
        return []
    return [base, *((*base, alias.name) for alias in node.names)]


# Remembered by the text itself: a mutation run's copy of the package holds every
# mutant of every function, megabytes that take seconds to parse, and the
# runner's tests ask for the same unchanged files over and over.
@cache
def _targets_in(source: str, rel: str) -> frozenset[tuple[str, ...]]:
    """Package-relative module paths the file ``rel``, holding ``source``, may import."""
    here = PurePosixPath(rel).parent.parts
    nodes = ast.walk(ast.parse(source, filename=rel))
    return frozenset(parts for node in nodes for parts in _import_targets(node, here))


def _imported_files(package_dir: Path, rel: str) -> set[str]:
    targets = _targets_in((package_dir / rel).read_text(encoding="utf-8"), rel)
    found = (_module_file(package_dir, parts) for parts in targets)
    return {target for target in found if target is not None}


def derive_gated(package_dir: Path) -> Gated:
    """The roots plus every package module they import, transitively, less ``NOT_GATED``.

    Imports inside function bodies count. A root that exists but cannot be read
    or parsed raises: unreadable is not absent.
    """
    present = [root for root in GATED_ROOTS if (package_dir / root).is_file()]
    missing = tuple(root for root in GATED_ROOTS if root not in present)
    seen = set(present)
    pending = list(present)
    while pending:
        for target in _imported_files(package_dir, pending.pop()):
            if target not in seen:
                seen.add(target)
                pending.append(target)
    return Gated(tuple(sorted(seen - set(NOT_GATED))), missing)


def gated_hash(package_dir: Path, files: Iterable[str]) -> str:
    """sha256 over each file's relative path and bytes, in sorted order."""
    digest = hashlib.sha256()
    for rel in sorted(files):
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update((package_dir / rel).read_bytes() + b"\0")
    return digest.hexdigest()


def machine_id() -> str:
    """The host name and CPU model, which a comparison requires to match."""
    cpu = platform.processor()
    if not cpu:
        try:
            lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        except OSError:
            lines = []
        cpu = next(
            (line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")),
            "",
        )
    return f"{platform.node()}/{cpu}"


# --------------------------------------------------------------------------- #
# The corpus manifest
# --------------------------------------------------------------------------- #


class ManifestError(Exception):
    """The corpus manifest or a document it names cannot be used."""


@dataclass(frozen=True)
class ManifestDocument:
    """One corpus document as the manifest records it."""

    id: str
    path: Path
    label: str
    script: str | None
    sha256: str


_SCRIPTS = ("Simplified", "Traditional")
_SPLIT_MIN_PARTS = 2  # a split case must reach at least two parts
_REQUIRED = ("id", "file", "label", "sha256")


def _manifest_document(entry: object, corpus: Path) -> ManifestDocument:
    from eval import cases

    record = _object_dict(entry) or {}
    doc_id, file, label, sha256 = (record.get(key) for key in _REQUIRED)
    if not (
        isinstance(doc_id, str)
        and isinstance(file, str)
        and isinstance(label, str)
        and isinstance(sha256, str)
    ):
        msg = f"manifest unreadable: an entry lacks one of {_REQUIRED}"
        raise ManifestError(msg)
    shape = cases.DOCUMENTS.get(doc_id)
    if shape is None:
        msg = f"manifest unknown: {doc_id} (ad-hoc documents go through --doc)"
        raise ManifestError(msg)
    if label != shape.label:
        msg = f"manifest label: {doc_id} ({label!r}, not {shape.label!r})"
        raise ManifestError(msg)
    script = record.get("script")
    if shape.label == "zh" and (
        script not in _SCRIPTS or (shape.script is not None and script != shape.script)
    ):
        msg = f"manifest script: {doc_id} ({script!r})"
        raise ManifestError(msg)
    path = (corpus / file).resolve()
    if not path.is_relative_to(corpus.resolve()):
        msg = f"manifest file outside the corpus: {doc_id}"
        raise ManifestError(msg)
    return ManifestDocument(
        doc_id, path, label, script if isinstance(script, str) else None, sha256
    )


def load_manifest(eval_dir: Path) -> dict[str, ManifestDocument]:
    """Read ``<eval-dir>/corpus/manifest.json`` and check it against the case matrix."""
    corpus = eval_dir / "corpus"
    manifest = corpus / "manifest.json"
    try:
        data = _object_dict(cast("object", json.loads(manifest.read_text(encoding="utf-8"))))
    except FileNotFoundError:
        msg = f"manifest absent: {manifest}"
        raise ManifestError(msg) from None
    except (OSError, ValueError) as exc:
        msg = f"manifest unreadable: {manifest}: {exc}"
        raise ManifestError(msg) from exc
    entries = data.get("documents") if data is not None else None
    if not isinstance(entries, list):
        msg = f"manifest unreadable: {manifest}: no documents list"
        raise ManifestError(msg)
    documents: dict[str, ManifestDocument] = {}
    for entry in cast("list[object]", entries):
        doc = _manifest_document(entry, corpus)
        if doc.id in documents:
            msg = f"manifest duplicate: {doc.id}"
            raise ManifestError(msg)
        documents[doc.id] = doc
    return documents


def verify_documents(docs: Iterable[ManifestDocument]) -> None:
    """Check that each document exists and matches its recorded sha256."""
    problems: list[str] = []
    for doc in docs:
        try:
            digest = hashlib.sha256(doc.path.read_bytes()).hexdigest()
        except FileNotFoundError:
            problems.append(f"absent: {doc.id}")
            continue
        except OSError as exc:
            problems.append(f"unreadable: {doc.id} ({exc})")
            continue
        if digest != doc.sha256:
            problems.append(f"sha256: {doc.id}")
    if problems:
        raise ManifestError("corpus " + "; ".join(problems))


def corpus_hash(docs: Iterable[ManifestDocument]) -> str:
    """sha256 over the sorted ``id:sha256`` lines of the documents a run uses."""
    lines = sorted(f"{doc.id}:{doc.sha256}\n" for doc in docs)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Contention: another model process using the CPU during a case run
# --------------------------------------------------------------------------- #

# CPU seconds a matching process must use over a case run to mark it contended.
CONTENTION_CPU_SECONDS: float = 1.0
_MODEL_MARKERS = ("llama", "ggml")


@dataclass(frozen=True)
class ContentionSnapshot:
    """Matching processes at one instant: pid -> (name, user + system CPU seconds)."""

    local: dict[int, tuple[str, float]]
    local_unknown: int  # processes that denied access
    host: dict[int, tuple[str, float]] | None  # the Windows side of a WSL run
    host_state: Literal["ok", "unknown", "n/a"]


@dataclass(frozen=True)
class SideCount:
    """One side's count over a case run; ``count`` is ``None`` when it is unknown."""

    count: int | None
    unknown: int
    busy: tuple[str, ...]
    idle: tuple[str, ...]


@dataclass(frozen=True)
class Contention:
    """Both sides' counts over a case run; ``host`` is ``None`` off WSL."""

    local: SideCount
    host: SideCount | None

    @property
    def contended(self) -> bool:
        """Whether either side counted a contending process."""
        if (self.local.count or 0) > 0:
            return True
        return self.host is not None and (self.host.count or 0) > 0

    @property
    def machine(self) -> MachineState:
        """``contended``, else ``unknown`` when the host side was not counted, else ``clear``."""
        if self.contended:
            return "contended"
        return "unknown" if self.host is not None and self.host.count is None else "clear"


def _basename(path: str) -> str:
    return PureWindowsPath(path).name.lower()  # splits on both separators


def under_wsl() -> bool:
    """Whether this process runs under WSL, with a Windows host beside it."""
    return "microsoft" in platform.uname().release.lower()


def read_host_processes() -> str | None:
    """The Windows host's process table as CSV; ``None`` when the query fails.

    Process id, name and CPU seconds of every Windows process. ``tasklist /v``
    carries the same CPU column but takes about a minute on a busy host.
    """
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        return None
    try:
        done = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Get-Process | Select-Object Id,ProcessName,CPU | ConvertTo-Csv -NoTypeInformation",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def parse_host_processes(text: str) -> dict[int, tuple[str, float]]:
    """Matching host processes: pid (column 0), name (1) and CPU seconds (2).

    The header and a process whose CPU cell is empty (protected, unreadable)
    are skipped, so neither counts as busy or idle.
    """
    found: dict[int, tuple[str, float]] = {}
    for row in csv.reader(io.StringIO(text)):
        try:
            pid, image, cpu = int(row[0]), row[1], float(row[2])
        except (IndexError, ValueError):
            continue
        if any(marker in image.lower() for marker in _MODEL_MARKERS):
            found[pid] = (image, cpu)
    return found


def take_snapshot(
    processes: Iterable[ProcessLike],
    own_pid: int,
    host_processes: Callable[[], str | None] | None,
) -> ContentionSnapshot:
    """Record every matching process's CPU time, and the host's when ``host_processes`` is given.

    A process matches when its executable's basename contains ``llama``, or a
    basename among its mapped files contains ``llama`` or ``ggml``.
    """
    import psutil

    local: dict[int, tuple[str, float]] = {}
    unknown = 0
    for proc in processes:
        if proc.pid == own_pid:
            continue
        try:
            exe = _basename(proc.exe() or "")
            matched = "llama" in exe or any(
                marker in _basename(mapped.path)
                for mapped in proc.memory_maps()
                for marker in _MODEL_MARKERS
            )
            if matched:
                times = proc.cpu_times()
                local[proc.pid] = (exe or f"pid {proc.pid}", times.user + times.system)
        except psutil.AccessDenied:
            unknown += 1
        except psutil.NoSuchProcess:
            continue
    if host_processes is None:
        return ContentionSnapshot(local, unknown, None, "n/a")
    text = host_processes()
    if text is None:
        return ContentionSnapshot(local, unknown, None, "unknown")
    return ContentionSnapshot(local, unknown, parse_host_processes(text), "ok")


def snapshot_now() -> ContentionSnapshot:
    """A snapshot of this machine, and of the Windows host under WSL."""
    import psutil

    host = read_host_processes if under_wsl() else None
    return take_snapshot(psutil.process_iter(), os.getpid(), host)


def _side(
    start: dict[int, tuple[str, float]], end: dict[int, tuple[str, float]], unknown: int
) -> SideCount:
    busy: list[str] = []
    idle: list[str] = []
    for pid, (name, cpu) in sorted(end.items()):
        before = start[pid][1] if pid in start else 0.0
        (busy if cpu - before > CONTENTION_CPU_SECONDS else idle).append(name)
    return SideCount(len(busy), unknown, tuple(busy), tuple(idle))


def count_contention(start: ContentionSnapshot, end: ContentionSnapshot) -> Contention:
    """Count, per side, the matching processes that used the CPU between two snapshots."""
    local = _side(start.local, end.local, max(start.local_unknown, end.local_unknown))
    if "n/a" in (start.host_state, end.host_state):
        return Contention(local, None)
    if start.host is None or end.host is None:
        return Contention(local, SideCount(None, 0, (), ()))
    return Contention(local, _side(start.host, end.host, 0))


# --------------------------------------------------------------------------- #
# Capture and the case loop
# --------------------------------------------------------------------------- #

_PERF_FIELDS = ("n_p_eval", "n_eval", "t_p_eval_ms", "t_eval_ms")


@dataclass
class CallRecord:
    """One completion as the model returned it, before any clean-up."""

    seq: int
    messages: list[dict[str, str]]
    kwargs: dict[str, object]
    stream: bool
    content: str
    finish_reason: str | None
    usage: CompletionUsage | None
    perf: dict[str, float] | None  # the call's counter deltas; None without counters
    error: str | None
    step: str | None = None  # the pipeline step that asked; None in files written before it


def _jsonable(value: object) -> object:
    """``value`` when it serializes to JSON, else its type name."""
    try:
        _ = json.dumps(value)  # a probe: only whether it serializes matters
    except (TypeError, ValueError):
        return type(value).__name__
    return value


class _ChatModel(ABC):
    """A stand-in for the model's overloaded ``create_chat_completion``.

    The overloads the pipeline's protocol needs are declared once here; each
    stand-in answers the call in ``_complete``.
    """

    @overload
    def create_chat_completion(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        stream: Literal[False] = False,
        **kwargs: object,
    ) -> CreateChatCompletionResponse: ...

    @overload
    def create_chat_completion(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        stream: Literal[True],
        **kwargs: object,
    ) -> Iterator[CreateChatCompletionStreamResponse]: ...

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], stream: bool = False, **kwargs: object
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        """Answer the completion through ``_complete``."""
        return self._complete(messages, stream=stream, kwargs=kwargs)

    @abstractmethod
    def _complete(
        self, messages: Sequence[Mapping[str, str]], *, stream: bool, kwargs: dict[str, object]
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        """Answer one completion: ``create_chat_completion``'s arguments, keywords as a dict."""


class StopProbe:
    """A cancel check that sets its own flag, on a counted poll of a request's first call.

    Handed to the entry point as ``should_cancel``. The capture reports each call
    and each streamed chunk to it, so it knows whether a sampled token had
    arrived when the flag was set; a timer cannot. Once set, the flag stays set.
    """

    def __init__(
        self,
        *,
        fire_on_prompt_poll: int | None,
        fire_after_tokens: int | None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Fire on that poll of the first call, or on the first poll after that many chunks."""
        self._fire_on_prompt_poll: int | None = fire_on_prompt_poll
        self._fire_after_tokens: int | None = fire_after_tokens
        self._clock: Callable[[], float] = clock
        self._calls: int = 0
        self._polls: int = 0
        self._chunks: int = 0
        self.prompt_polls: int = 0
        self.polls_at_flag: int | None = None
        self.tokens_at_flag: int = 0
        self.calls_after_flag: int = 0
        self.fired_at: float | None = None

    def __call__(self) -> bool:
        """Count the poll and say whether the request must stop."""
        if self.fired_at is not None:
            return True
        # The pipeline's own check before a call is no poll of that call.
        if self._calls != 1:
            return False
        self._polls += 1
        if self._chunks == 0:
            self.prompt_polls += 1
        on_poll, after = self._fire_on_prompt_poll, self._fire_after_tokens
        if not (
            (on_poll is not None and self._polls >= on_poll)
            or (after is not None and self._chunks >= after)
        ):
            return False
        self.polls_at_flag = self._polls
        self.tokens_at_flag = self._chunks
        self.fired_at = self._clock()
        return True

    def call_started(self) -> None:
        """The pipeline asked the model for another completion."""
        self._calls += 1
        if self.fired_at is not None:
            self.calls_after_flag += 1

    def chunk_received(self) -> None:
        """The model streamed one chunk; only the first call's are counted."""
        if self._calls == 1:
            self._chunks += 1


class CapturingLlama(_ChatModel):
    """Wraps the model and records every completion and every tokenize length.

    Every other attribute is the wrapped model's, so the pipeline sees the
    same context pointer and counters.
    """

    def __init__(self, real: ChatModel, snapshot: Callable[[], object]) -> None:
        """Wrap ``real``; ``snapshot`` reads its perf counters, or ``None`` without them."""
        self._real: ChatModel = real
        self._snapshot: Callable[[], object] = snapshot
        self.calls: list[CallRecord] = []
        self.tokenized: dict[str, int] = {}
        # Each step the pipeline entered, in order; the last one is asking now.
        self.steps: list[str] = []
        # Run after each completion ends, on the thread that decoded it.
        self.after_call: Callable[[], None] | None = None
        # Told of every call and streamed chunk while a Stop is measured.
        self.probe: StopProbe | None = None

    def _ended(self, record: CallRecord, before: object) -> None:
        record.perf = self._perf_since(before)
        if self.after_call is not None:
            self.after_call()

    def __getattr__(self, name: str) -> object:
        """Any attribute not wrapped here is the wrapped model's."""
        return cast("object", getattr(self._real, name))

    def _perf_since(self, before: object) -> dict[str, float] | None:
        after = self._snapshot() if before is not None else None
        if before is None or after is None:
            return None
        return {name: getattr(after, name) - getattr(before, name) for name in _PERF_FIELDS}

    @override
    def _complete(
        self, messages: Sequence[Mapping[str, str]], *, stream: bool, kwargs: dict[str, object]
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        """Forward the completion to the model and record the request and its answer."""
        before = self._snapshot()
        record = CallRecord(
            seq=len(self.calls),
            messages=[dict(message) for message in messages],
            kwargs={key: _jsonable(value) for key, value in kwargs.items()},
            stream=stream,
            content="",
            finish_reason=None,
            usage=None,
            perf=None,
            error=None,
            step=self.steps[-1] if self.steps else None,
        )
        self.calls.append(record)
        if self.probe is not None:
            self.probe.call_started()
        if stream:
            chunks = self._real.create_chat_completion(messages=messages, stream=True, **kwargs)
            return self._stream(record, before, chunks)
        try:
            response = self._real.create_chat_completion(messages=messages, stream=False, **kwargs)
            choice = response["choices"][0]
            record.content = str(choice["message"].get("content") or "")
            record.finish_reason = choice.get("finish_reason")
            record.usage = response.get("usage")
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._ended(record, before)
        return response

    def _stream(
        self,
        record: CallRecord,
        before: object,
        chunks: Iterable[CreateChatCompletionStreamResponse],
    ) -> Iterator[CreateChatCompletionStreamResponse]:
        try:
            for chunk in chunks:
                choice = chunk["choices"][0]
                delta = (choice.get("delta") or {}).get("content")
                if delta:
                    record.content += delta
                record.finish_reason = choice.get("finish_reason") or record.finish_reason
                if self.probe is not None:
                    self.probe.chunk_received()
                yield chunk
        except Exception as exc:
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            # An aborted stream is recorded too: this runs when the consumer stops.
            self._ended(record, before)

    def tokenize(self, text: bytes, *, add_bos: bool = True) -> list[int]:
        """Tokenize through the model and record the token count by text hash."""
        result: list[int] = self._real.tokenize(text, add_bos=add_bos)
        self.tokenized[hashlib.sha256(text).hexdigest()] = len(result)
        return result

    def reset(self) -> None:
        """Clear the model's context state."""
        self._real.reset()


def capture_calls(summarizer: Summarizer) -> CapturingLlama:
    """Wrap the summarizer's model in a ``CapturingLlama``, once."""
    llm = summarizer.llm
    if isinstance(llm, CapturingLlama):
        return llm
    if llm is None:
        msg = "the summarizer is closed"
        raise RuntimeError(msg)
    capture = CapturingLlama(llm, summarizer.perf_snapshot)
    summarizer.llm = capture
    return capture


def _no_language(_text: str) -> str | None:
    return None


@contextmanager
def detection(detect: str | None) -> Generator[None, None, None]:
    """Around one entry-point call: with ``"none"`` the detector names no language.

    ``auto`` then takes the fallback directive on documents the detector would
    otherwise name.
    """
    if detect != "none":
        yield
        return
    from docsummarizer import language

    with patch.object(language, "detect_language", _no_language):
        yield


@dataclass
class _NativeRun:
    """The library set this run selected; ``None`` until its first llama use."""

    selection: NativeSelection | None = None


_NATIVE_RUN = _NativeRun()


def _llama(args: EvalArgs) -> ModuleType:
    """``llama_cpp`` from the set the app's own selector picks, selecting on the first call.

    ``--native-root`` makes it pick among staged sets, the way a bundle picks
    among its own; without it the installed package loads as it is.
    """
    from docsummarizer import native

    if _NATIVE_RUN.selection is None:
        _NATIVE_RUN.selection = native.select_native(set_root=args.native_root)
    return native.load_llama_cpp()


def _native_header() -> dict[str, object] | None:
    """The selection's facts for the results header; ``None`` when nothing selected."""
    selection = _NATIVE_RUN.selection
    if selection is None:
        return None
    return {
        "set": selection.set,
        "reason": selection.reason,
        "version": selection.version,
        "lib_dir": str(selection.lib_dir),
        "gpu_device_count": selection.gpu_device_count,
        "gpu_offload": selection.gpu_offload,
    }


@dataclass(frozen=True)
class ModelBuild:
    """The model file a run loads, and the developer's overrides of the app's load.

    ``None`` leaves a value to the app: the context its load job sizes, the
    thread count and the GPU layers its compute plan picks. A ``judge`` is no
    model under test: asked onto the card, it goes there whole or not at all,
    whether or not the app rates its architecture.
    """

    model: Path
    sha256: str
    n_ctx: int | None
    threads: int | None
    n_gpu_layers: int | None
    judge: bool = False


@dataclass(frozen=True)
class RunnerModel:
    """A model built by the app's load sequence, and the wall time that took.

    Attributes:
        loaded: The summarizer and the plan it was built with, a fallback's included.
        load_seconds: Wall time around the app's builder.
        overrides: The options that replaced the app's choice for this build.
        report: The hardware report the plan was made from; ``None`` where no
            card can be read again.
    """

    loaded: Loaded[Summarizer]
    load_seconds: float
    overrides: tuple[str, ...]
    report: HardwareReport | None = None


def app_context(record: ModelRecord, facts: GgufFacts, ram_total: int) -> tuple[int, int | None]:
    """The context the app's load job gives ``record``, and the memory ceiling it applied."""
    from docsummarizer import hardware
    from docsummarizer.model_manager import local_n_ctx, resolve_n_ctx

    own = local_n_ctx(facts.trained_ctx) if record.config is None else record.config.n_ctx
    ceiling = hardware.max_ctx(facts, ram_total)
    return resolve_n_ctx(own, ceiling), ceiling


@dataclass(frozen=True)
class _Planner:
    """``plan_compute`` for one load, as the app's load job calls it."""

    report: HardwareReport
    facts: GgufFacts
    n_ctx: int
    guard_suspended: bool

    def plan(self, request: str, session_fallback: PlanReason | None = None) -> ComputePlan:
        from docsummarizer import hardware

        return hardware.plan_compute(
            self.report,
            self.facts,
            n_ctx=self.n_ctx,
            request=request,
            threads=None,
            guard_suspended=self.guard_suspended,
            session_fallback=session_fallback,
        )


def _overridden_plan(planner: _Planner, build: ModelBuild) -> ComputePlan:
    """The app's plan, with ``--n-gpu-layers`` and ``--threads`` applied over it.

    Layers on a GPU need the plan's device: on a CPU plan they are refused,
    never built as a CPU load that claims offloaded layers. A judge's layers
    must all be asked for and all fit the card's free memory.
    """
    from docsummarizer import hardware

    layers = build.n_gpu_layers
    request = hardware.REQUEST_OFF if layers == 0 else hardware.REQUEST_AUTO
    plan = planner.plan(request)
    if layers is not None and layers != 0:
        if plan.device is None:
            whose = f"judge {build.model.name}" if build.judge else "this machine"
            msg = f"--n-gpu-layers {layers}: the app plans {whose} on the CPU ({plan.reason})"
            raise _RefusedError(msg)
        on_gpu = plan.layers_total if layers < 0 else min(layers, plan.layers_total)
        placed = min(on_gpu, plan.layers_on_gpu)
        if build.judge and placed < plan.layers_total:
            msg = (
                f"--n-gpu-layers {layers}: {placed} of the {plan.layers_total} layers of judge "
                f"{build.model.name} would run on the card, {plan.device.vram_free} bytes free; "
                "a judge runs wholly on the card (-1) or wholly on the CPU (0)"
            )
            raise _RefusedError(msg)
        plan = replace(plan, n_gpu_layers=layers, layers_on_gpu=on_gpu)
    if build.threads is not None:
        plan = replace(plan, n_threads=build.threads, n_threads_batch=build.threads)
    return plan


def _print_build(model: RunnerModel, ceiling: int | None, *, layers_set: bool) -> None:
    plan = model.loaded.plan
    device = "CPU" if plan.device is None else plan.device.description or plan.device.name
    whose = " (the auto plan's)" if layers_set else ""
    print(
        f"model built on {device}: layers {plan.layers_on_gpu}/{plan.layers_total}, "
        f"threads {plan.n_threads}, n_ctx {model.loaded.summarizer.n_ctx}, "
        f"ceiling {'none' if ceiling is None else ceiling}, "
        f"ram_need {plan.ram_need}{whose}, reason {plan.reason}, "
        f"fallback {model.loaded.fallback_reason or 'none'}, "
        f"overrides {','.join(model.overrides) or 'none'}, load {model.load_seconds:.2f} s"
    )


def _rated_record(record: ModelRecord) -> ModelRecord:
    """``record`` with an unrated architecture's memory counted as a dense model's.

    Every layer then counts as full attention, the most a cache can take. The
    header is read past the reader's memo, which would keep the rating for
    every later read of the file, the app's included.
    """
    from docsummarizer import gguf, model_manager

    facts = record.facts
    if facts is None or facts.attention_layers is not None:
        return record
    dense = gguf.DENSE_ARCHITECTURES | {facts.architecture}
    unmemoized = gguf._inspect.__wrapped__
    with patch.multiple(gguf, DENSE_ARCHITECTURES=dense, _inspect=unmemoized):
        return model_manager.build_model_record(record.path, record.config)


@dataclass(frozen=True)
class _PlannedLoad:
    """One load, decided and not yet made."""

    record: ModelRecord
    planner: _Planner
    plan: ComputePlan
    ceiling: int | None
    overrides: tuple[str, ...]


def _plan_load(build: ModelBuild, *, n_ctx: int | None = None) -> _PlannedLoad:
    """The app's record, context and plan for ``build``, its overrides applied; loads nothing."""
    from docsummarizer import __version__, hardware
    from docsummarizer.model_manager import CATALOG, build_model_record

    selection = _NATIVE_RUN.selection
    if selection is None:
        msg = "no library set selected before the model load"
        raise RuntimeError(msg)
    report = hardware.refresh(
        hardware.detect_hardware(
            lib_set=selection.set,
            lib_reason=selection.reason,
            lib_dir=selection.lib_dir,
            gpu_device_count=selection.gpu_device_count,
        )
    )
    entry = next((config for config in CATALOG if config.sha256 == build.sha256), None)
    record = build_model_record(build.model, entry)
    if build.judge and build.n_gpu_layers not in {None, 0}:
        record = _rated_record(record)
    facts = record.facts
    if facts is None:
        msg = f"model refused: {record.refusal or 'model file missing'}"
        raise _RefusedError(msg)
    computed, ceiling = app_context(record, facts, report.ram_total)
    asked = n_ctx if n_ctx is not None else build.n_ctx
    context = computed if asked is None else asked
    set_by_flag = {
        "threads": build.threads is not None,
        "n_gpu_layers": build.n_gpu_layers is not None,
        "n_ctx": asked is not None,
    }
    overrides = tuple(name for name, is_set in set_by_flag.items() if is_set)
    planner = _Planner(report, facts, context, hardware.gpu_guard_check(__version__).suspended)
    return _PlannedLoad(record, planner, _overridden_plan(planner, build), ceiling, overrides)


def build_summarizer(build: ModelBuild, *, n_ctx: int | None = None) -> RunnerModel:
    """Load the model the way the app's load job does: the runner's one load site.

    The record, its context, the compute plan and the load sequence (crash
    guard, warm-up, CPU fallback) are the app's, so a run measures the load
    users get. ``n_ctx``, else ``build.n_ctx``, replaces the computed context;
    the build's plan overrides turn the fallback off, so a failing override is
    an error, never a quiet CPU run.
    """
    from docsummarizer import hardware
    from docsummarizer.model_manager import summarizer_factory

    load = _plan_load(build, n_ctx=n_ctx)
    planner = load.planner
    start = time.perf_counter()
    loaded = hardware.build_summarizer(
        summarizer_factory,
        load.record,
        n_ctx=planner.n_ctx,
        plan=load.plan,
        allow_fallback=build.threads is None and build.n_gpu_layers is None,
        on_preparing=lambda: print("warming up the model on the GPU"),
        plan_cpu=lambda: planner.plan(hardware.REQUEST_AUTO, hardware.REASON_FALLBACK_LOAD),
        ceiling=load.ceiling,
    )
    model = RunnerModel(loaded, time.perf_counter() - start, load.overrides, planner.report)
    _print_build(model, load.ceiling, layers_set=build.n_gpu_layers not in {None, 0})
    return model


def build_entry(model: RunnerModel, *, split: bool) -> dict[str, object]:
    """One model build of a run, as the results header records it."""
    loaded = model.loaded
    return {
        "split": split,
        "n_ctx": loaded.summarizer.n_ctx,
        "plan": asdict(loaded.plan),
        "overrides": list(model.overrides),
        "fallback_reason": loaded.fallback_reason,
        "load_seconds": round(model.load_seconds, 3),
    }


def backend_name(plan: ComputePlan) -> str:
    """``cpu``, or ``gpu:`` and the card a plan placed layers on."""
    if plan.device is None:
        return "cpu"
    return f"gpu:{plan.device.description or plan.device.name}"


@dataclass(frozen=True)
class RunSpec:
    """One case run to make."""

    case: Case
    seed: int
    repetition: int = 0
    # --detect's value: "none" patches the detector around this run's entry-point call.
    detect: str | None = None


@dataclass
class CaseRun:
    """One case run's outcome, its calls and its scores."""

    case: str
    seed: int
    repetition: int
    n_ctx: int
    parts: int
    # The text as passed, which citation offsets index, and the tokens the
    # pipeline counted in it stripped; ``None`` when it never counted them.
    document_chars: int
    document_tokens: int | None
    result: ResultRecord | None
    run_stats: dict[str, object] | None
    calls: list[CallRecord]
    tokenized: dict[str, int]
    contention: dict[str, object]
    contended: bool
    load_seconds: float | None
    peak_rss_bytes: int | None
    vram_used: int | None
    # The pipeline's one ``pipeline type=`` line, its fields as logged.
    pipeline: dict[str, str] | None
    error: str | None
    metrics: CaseMetrics


def _json_units(content: str) -> list[str] | None:
    """The lead, point and conclusion texts the app's parser reads from one JSON call.

    A consolidation writes its conclusions as plain strings, beside no point.
    """
    from docsummarizer.model_manager import parse_structured_json
    from eval import metrics

    parsed = parse_structured_json(content)
    if parsed is None:
        return None
    listed = parsed.get("conclusions")
    written = cast("list[object]", listed) if isinstance(listed, list) else []
    texts = [
        str(parsed.get("lead") or ""),
        *(text for text, _ in _json_points(parsed)),
        *(text for text in written if isinstance(text, str)),
    ]
    return [unit for text in texts for unit in metrics.split_units(text)]


def _json_points(parsed: Mapping[str, object]) -> list[tuple[str, str]]:
    """Every ``(text, quote)`` pair of a parsed call: Detailed points and each section."""
    from docsummarizer.model_manager import read_raw_points

    pairs = read_raw_points(parsed.get("points"))
    sections = _object_dict(parsed.get("sections"))
    if sections is not None:
        for value in sections.values():
            pairs.extend(read_raw_points(value))
    return pairs


def _model_quotes(calls: Sequence[CallRecord]) -> dict[str, str]:
    """Each point text's quote as the model wrote it, over every parsed JSON call."""
    from docsummarizer.model_manager import parse_structured_json

    quotes: dict[str, str] = {}
    for call in calls:
        parsed = parse_structured_json(call.content) if "response_format" in call.kwargs else None
        if parsed is not None:
            quotes.update(_json_points(parsed))
    return quotes


def _m5(calls: Sequence[CallRecord]) -> M5Score:
    """M5 over the calls sent with ``response_format`` type ``json_object``."""
    from eval import metrics

    judged = [
        (call, metrics.m5_call(call.content, call.finish_reason, _object_dict(form.get("schema"))))
        for call in calls
        if (form := _object_dict(call.kwargs.get("response_format"))) is not None
        and form.get("type") == "json_object"
    ]
    return {
        "calls": len(judged),
        "ok": sum(1 for _, one in judged if one.success),
        "parse_fail": sum(1 for _, one in judged if not one.parsed),
        "schema_fail": sum(1 for _, one in judged if one.parsed and not one.schema_ok),
        "length_stops": sum(1 for call, _ in judged if call.finish_reason == "length"),
        "failed_calls": [call.seq for call, one in judged if not one.success],
    }


def _m6(result: StructuredSummary | None) -> M6Score | None:
    from eval import metrics

    scored = metrics.m6(_result_record(result)) if result is not None else None
    if scored is None:
        return None
    return {
        "degraded": scored.degraded,
        "parts_failed": scored.parts_failed,
        "parts_total": scored.parts_total,
    }


def _result_points(result: StructuredSummary) -> list[SummaryPoint]:
    points = list(result.points)
    for section in (result.sections or {}).values():
        points.extend(section)
    return points


def _m8(result: StructuredSummary | None, document_chars: int) -> M8Score | None:
    """M8 over a multi-part json run's result; the caller decides that it is one."""
    from eval import metrics

    if result is None:
        return None
    starts = [p.citation.start for p in _result_points(result) if p.citation is not None]
    scored = metrics.m8(starts, document_chars)
    return {
        "violations": int(scored.violation),
        "thirds": scored.thirds,
        "deciles": list(scored.deciles),
        "cited": len(starts),
    }


def _m10(
    result: StructuredSummary | None, result_units: Sequence[str], document_tokens: int | None
) -> M10Score | None:
    """M10 over the result; a Detailed run without its document's token count is not scored."""
    from docsummarizer import model_manager
    from eval import metrics

    if result is None:
        return None
    kind = result.summary_type
    if kind == model_manager.SUMMARY_TYPE_BRIEF:
        scored = [unit for unit in result_units if metrics.is_scored(unit)]
        low, high = model_manager.BRIEF_SENTENCES
        on_target = metrics.m10_brief(scored)
        return {
            "summary_type": kind,
            "count": len(scored),
            "target": [low, high],
            "violations": 0,
            "on_target": on_target,
        }
    if kind == model_manager.SUMMARY_TYPE_STRUCTURED:
        counts = {name: len(points) for name, points in (result.sections or {}).items()}
        caps = [model_manager.SECTION_POINT_MAX, model_manager.CONCLUSIONS_MAX]
        over = metrics.m10_structured(counts)
        return {
            "summary_type": kind,
            "count": sum(counts.values()),
            "target": caps,
            "violations": int(over),
            "on_target": None,
        }
    if document_tokens is None:
        return None
    detailed = metrics.m10_detailed(len(result.points), document_tokens)
    return {
        "summary_type": kind,
        "count": detailed.points,
        "target": [detailed.target],
        "violations": int(detailed.over),
        "on_target": detailed.at_target,
    }


@dataclass(frozen=True)
class ScoringInput:
    """What a case run was asked: the case, its document text, its target and its part count.

    ``document_tokens`` is the count the pipeline read for the stripped text;
    ``None`` leaves a Detailed run's length unscored.
    """

    case: Case
    text: str
    target: Target
    parts: int
    document_tokens: int | None = None


def score_case_run(
    asked: ScoringInput, result: StructuredSummary | None, calls: Sequence[CallRecord]
) -> CaseMetrics:
    """Score one case run: every call's raw content and the returned result.

    The one scoring path a run and a rescore share. The rendered ``text`` of a
    result is never scored.
    """
    from docsummarizer.model_manager import SUMMARY_TYPE_BRIEF
    from eval import metrics

    case, text, target, parts = asked.case, asked.text, asked.target, asked.parts
    is_json = ["response_format" in call.kwargs for call in calls]
    call_units = [
        _json_units(call.content) if json_call else metrics.split_units(call.content)
        for call, json_call in zip(calls, is_json, strict=True)
    ]
    result_units: list[str] = []
    m7: M7Score | None = None
    m3a: M3aScore | None = None
    m3b: M3bScore | None = None
    if result is not None:
        points = _result_points(result)
        texts = [result.lead or "", *(point.text for point in points)]
        result_units = [unit for t in texts for unit in metrics.split_units(t)]
        if target.code in metrics.M3A_OPENERS:  # a language without lists is not scored
            hit = metrics.m3a(result_units, target.code)
            m3a = {"violations": int(hit.hit), "opener": hit.opener, "closer": hit.closer}
            first = next((ln.strip() for t in texts for ln in t.splitlines() if ln.strip()), "")
            titled = metrics.m3b(first, target.code)
            m3b = {"violations": int(titled), "title": first if titled else None}
        if case.summary_type != SUMMARY_TYPE_BRIEF:
            scored = metrics.m7(metrics.point_records(points, _model_quotes(calls)), text)
            m7 = {
                "points": scored.points,
                "cited": scored.cited,
                "tight": scored.tight,
                "whole_document": scored.whole_document,
                "quotes": scored.quotes,
                "verbatim": scored.verbatim,
                "hit_rate": scored.hit_rate,
            }
    m1 = [metrics.m1(call.content).passed for call in calls]
    m4 = [metrics.m4(call.finish_reason) for call in calls]
    m2 = metrics.m2(call_units, result_units, target)
    script = f"-{target.script}" if target.script else ""
    path = "prose" if case.summary_type == SUMMARY_TYPE_BRIEF else "json"
    return {
        "cell": [target.code + script, path, "single" if parts == 1 else "multi"],
        "M1": {
            "violations": m1.count(False),
            "calls": len(calls),
            "failed_calls": [call.seq for call, ok in zip(calls, m1, strict=True) if not ok],
        },
        "M2": {
            "violations": len(m2.off_target),
            "passed": m2.passed,
            "scored": m2.scored,
            "unparsed_calls": m2.unparsed_calls,
            "off_target": [
                {"call": off.call, "unit": off.unit, "got": off.got} for off in m2.off_target
            ],
        },
        "M3a": m3a,
        "M3b": m3b,
        "M4": {
            "violations": sum(m4),
            "calls": len(calls),
            "truncated_calls": [call.seq for call, cut in zip(calls, m4, strict=True) if cut],
        },
        "M5": _m5(calls) if path == "json" else None,
        "M6": _m6(result),
        "M7": m7,
        "M8": _m8(result, len(text)) if path == "json" and parts > 1 else None,
        "M10": _m10(result, result_units, asked.document_tokens),
        "M11": None,
        "M12a": None,
        "M12b": None,
    }


def _first_run_of(rerun: Case, seed: int, done: Sequence[CaseRun]) -> CaseRun | None:
    first_id = replace(rerun, m12a=False).id
    return next(
        (r for r in done if r.case == first_id and r.seed == seed and r.repetition == 0), None
    )


def _m12a(first: CaseRun | None, rerun: CaseRun) -> M12aScore | None:
    from eval import metrics

    if first is None or first.result is None or rerun.result is None:
        return None
    outcome = metrics.m12a(first.result["text"], rerun.result["text"])
    return {
        "identical": outcome.identical,
        "first_diff": outcome.first_diff,
        "violations": 0 if outcome.identical else 1,
        "first": first.case,
    }


def _m12b(case_run: CaseRun, done: Sequence[CaseRun]) -> M12bScore | None:
    """M12b against the last of ``done``, the summary on screen when a Regenerate starts.

    ``None`` unless that run is the same case at the previous seed and both
    returned a summary.
    """
    from eval import metrics

    if not done or done[-1].case != case_run.case:
        return None
    shown = done[-1]
    pairs = metrics.m12b_case_pairs(
        [
            (r.seed, None if r.result is None else metrics.comparable_text(r.result))
            for r in (shown, case_run)
        ]
    )
    if not pairs or (pair := pairs[0][2]) is None:
        return None
    return {
        "seed_pair": [shown.seed, case_run.seed],
        "repetition": shown.repetition,
        "ratio": pair.ratio,
        "head_identical": pair.head_identical,
        "first_diff": pair.first_diff,
        "verdict": "accept" if pair.materially_different else "reject",
        "violations": 0 if pair.materially_different else 1,
    }


def _counting_parts(
    summarizer: Summarizer, observed: list[tuple[int, int]]
) -> Callable[[str, str, int, int], list[tuple[str, int]]]:
    """The request's part cutter, recording the parts it cut and the tokens it was given.

    The tokens are the pipeline's own count of the stripped document, the one
    its Detailed point count reads.
    """
    original = summarizer._cut

    def counting(text: str, summary_type: str, tokens: int, n: int) -> list[tuple[str, int]]:
        parts = original(text, summary_type, tokens, n)
        observed.append((len(parts), tokens))
        return parts

    return counting


@contextmanager
def stepping(
    summarizer: Summarizer, steps: list[str], returned: list[str | None] | None = None
) -> Generator[None, None, None]:
    """Append each step ``summarizer`` asks the model for to ``steps``, then restore.

    Every completion goes through the pipeline's one ``_complete``, so the step
    it was entered with is the step of the call it makes. ``returned``, when
    given, gets the finish reason each completion handed back to the pipeline.
    """
    original = cast("Callable[..., _Completion]", summarizer._complete)

    def complete(req: object, step: str, *args: object, **kwargs: object) -> _Completion:
        steps.append(step)
        completion = original(req, step, *args, **kwargs)
        if returned is not None:
            returned.append(completion.finish_reason)
        return completion

    # An instance attribute shadows the method; the del below drops it.
    vars(summarizer)["_complete"] = complete
    try:
        yield
    finally:
        del vars(summarizer)["_complete"]


_PIPELINE_PREFIX = "pipeline "


class PipelineLines(logging.Handler):
    """Collects the pipeline's per-request summary lines while attached."""

    def __init__(self) -> None:
        """An empty collector at INFO, the level the line is logged at."""
        super().__init__(logging.INFO)
        self.lines: list[str] = []

    @override
    def emit(self, record: logging.LogRecord) -> None:
        """Keep the record when it is a ``pipeline type=`` line."""
        message = record.getMessage()
        if message.startswith(_PIPELINE_PREFIX + "type="):
            self.lines.append(message)


@contextmanager
def pipeline_lines() -> Generator[PipelineLines, None, None]:
    """The app logger's ``pipeline type=`` lines while the block runs."""
    from docsummarizer.logger import get_logger

    # Set up first: a logger that already has a handler is never set up again.
    logger = get_logger()
    handler = PipelineLines()
    logger.addHandler(handler)
    try:
        yield handler
    finally:
        logger.removeHandler(handler)


def pipeline_block(lines: Sequence[str]) -> tuple[dict[str, str] | None, str | None]:
    """The one line's ``key=value`` fields as logged, or the error naming a missing or extra one."""
    if len(lines) != 1:
        return None, f"pipeline record: {len(lines)} lines, expected 1"
    fields = lines[0].removeprefix(_PIPELINE_PREFIX).split()
    return dict(field.split("=", 1) for field in fields), None


def _with_error(error: str | None, more: str | None) -> str | None:
    return error if more is None else more if error is None else f"{error}; {more}"


def _run_one(
    summarizer: Summarizer, capture: CapturingLlama, spec: RunSpec, text: str
) -> tuple[
    StructuredSummary | None, str | None, tuple[int, int | None], Contention, dict[str, str] | None
]:
    """One case run: its result or error, ``(parts, tokens)``, contention and pipeline record."""
    capture.calls = []
    capture.tokenized = {}
    capture.steps = []
    observed: list[tuple[int, int]] = []
    # An instance attribute shadows the method for this run; the del below drops it.
    vars(summarizer)["_cut"] = _counting_parts(summarizer, observed)
    result: StructuredSummary | None = None
    error: str | None = None
    start = snapshot_now()
    with pipeline_lines() as logged, stepping(summarizer, capture.steps):
        try:
            with detection(spec.detect):
                result = summarizer.summarize_structured(
                    text,
                    spec.case.summary_type,
                    should_cancel=lambda: False,
                    language=spec.case.language,
                    seed=spec.seed,
                )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"  # recorded in the results file, never logged
        finally:
            end = snapshot_now()
            del vars(summarizer)["_cut"]
    pipeline, missing = pipeline_block(logged.lines)
    parts = getattr(result, "parts_total", None) or (observed[0][0] if observed else 0)
    tokens = observed[0][1] if observed else None
    contention = count_contention(start, end)
    return result, _with_error(error, missing), (parts, tokens), contention, pipeline


def _vram_free(report: HardwareReport, index: int) -> int:
    from docsummarizer import hardware

    return next(gpu.vram_free for gpu in hardware.refresh(report).gpus if gpu.index == index)


@dataclass
class _VramProbe:
    """Free memory on the plan's card, read between completions, never from a second thread.

    llama.cpp reserves its cache and buffers when the context is made, so reads
    after the load and after each completion see the steady state. ``used`` is
    the card's free memory before the load minus the lowest read since the
    case run started, the after-load read included.
    """

    report: HardwareReport
    index: int
    before: int
    after_load: int
    low: int

    @classmethod
    def after(cls, model: RunnerModel) -> _VramProbe | None:
        """A probe read once now, after ``model``'s load; ``None`` on a CPU plan."""
        device = model.loaded.plan.device
        if device is None or model.report is None:
            return None
        free = _vram_free(model.report, device.index)
        return cls(model.report, device.index, device.vram_free, free, free)

    def sample(self) -> None:
        self.low = min(self.low, _vram_free(self.report, self.index))

    @property
    def used(self) -> int:
        return self.before - self.low


def _m11(case_run: CaseRun) -> dict[str, object] | None:
    from eval import metrics

    measured = metrics.m11(vars(case_run))
    return None if measured is None else asdict(measured)


def run_cases(
    source: Summarizer | RunnerModel,
    runs: Sequence[RunSpec],
    texts: Mapping[str, str],
    targets: Mapping[str, Target],
    on_run: Callable[[CaseRun | StopLine], None] | None = None,
) -> list[CaseRun]:
    """Run each spec in order at its own seed, capturing every call.

    ``texts`` is keyed by document id and ``targets`` by case id. A case flagged
    ``m12a`` is compared with repetition 0 of the same case without the flag, and
    a later seed with the run right before it.
    ``on_run`` sees each case run as soon as it is scored, and each Stop case's
    line, which is no case run: it is not returned and no re-run compares with
    it. A runner build as ``source`` also gives each case run its load time and,
    on a GPU plan, the card memory it used; a bare summarizer leaves both ``None``.
    """
    model = source if isinstance(source, RunnerModel) else None
    summarizer = source.loaded.summarizer if isinstance(source, RunnerModel) else source
    capture = capture_calls(summarizer)
    probe = _VramProbe.after(model) if model is not None else None
    capture.after_call = probe.sample if probe is not None else None
    # Built before the first run, so an input too short to stop in costs no case run.
    stop_text = _stop_input(summarizer) if any(spec.case.stop for spec in runs) else ""
    done: list[CaseRun] = []
    for spec in runs:
        if spec.case.stop:
            stopped = _stop_line(summarizer, spec, stop_text)
            if on_run is not None:
                on_run(stopped)
            continue
        case, text = spec.case, texts[spec.case.doc]
        if probe is not None:
            probe.low = probe.after_load
        result, error, (parts, tokens), contention, pipeline = _run_one(
            summarizer, capture, spec, text
        )
        if probe is not None:
            probe.sample()
        stats = result.run_stats if result is not None else None
        asked = ScoringInput(case, text, targets[case.id], parts, tokens)
        case_run = CaseRun(
            case=case.id,
            seed=spec.seed,
            repetition=spec.repetition,
            n_ctx=summarizer.n_ctx,
            parts=parts,
            document_chars=len(text),
            document_tokens=tokens,
            result=_result_record(result) if result is not None else None,
            run_stats=_record(stats) if stats is not None else None,
            calls=capture.calls,
            tokenized=capture.tokenized,
            contention={**_record(contention), "contended": contention.contended},
            contended=contention.contended,
            load_seconds=model.load_seconds if model is not None else None,
            peak_rss_bytes=_peak_rss_bytes(),
            vram_used=probe.used if probe is not None else None,
            pipeline=pipeline,
            error=error,
            metrics=score_case_run(asked, result, capture.calls),
        )
        # From the stored figures, as a rescore reads them: a replay's own stats are not the run's.
        case_run.metrics["M11"] = _m11(case_run)
        if case.m12a:
            case_run.metrics["M12a"] = _m12a(_first_run_of(case, spec.seed, done), case_run)
        case_run.metrics["M12b"] = _m12b(case_run, done)
        done.append(case_run)
        if on_run is not None:
            on_run(case_run)
    return done


# --------------------------------------------------------------------------- #
# Stop: one request cancelled from inside its own cancel check
# --------------------------------------------------------------------------- #

STOP_DOC_MIN_TOKENS: int = 3000  # long enough that reading it takes a visible while
STOP_GENERATION_TOKENS: int = 8
# Far past the sections any tokenizer needs; a counter that never gets there still ends.
_STOP_MAX_SECTIONS = 400

_STOP_PEOPLE = ("harbour master", "clerk", "carpenter", "gardener", "surveyor")
_STOP_PLACES = (
    "boat shed",
    "seed store",
    "weighing hall",
    "signal tower",
    "rope loft",
    "glasshouse",
    "ferry office",
)
_STOP_TASKS = (
    "repaired the long gangway",
    "counted the lamps twice",
    "painted the inner doors",
    "sorted the spare keys",
    "measured the water level",
    "replaced a cracked window",
    "swept the loading floor",
    "tested both winches",
    "copied the old tide tables",
    "oiled the crane",
    "labelled every shelf",
)
_STOP_WEATHER = (
    "a cold fog had settled on the river",
    "the rain had stopped",
    "the wind had turned to the north",
    "the ice had begun to break",
    "the sun had dried the planks",
    "a storm warning had come in",
    "the tide had dropped lower than expected",
    "snow had covered the track",
)
_STOP_REASONS = (
    "the council asked for a second count",
    "two deliveries were sent to the wrong pier",
    "the new timetable starts in spring",
    "the school wanted to see the machines",
    "a buyer had complained about damp grain",
    "the bridge would close for repairs",
    "the old ledger had lost some pages",
    "nobody could find the brass bell",
    "the insurance papers were due",
)


def _stop_section(number: int) -> str:
    """One paragraph of the Stop input; its number makes every sentence its own."""

    def pick(words: Sequence[str], step: int) -> str:
        return words[number * step % len(words)]

    return (
        f"On day {number} the {pick(_STOP_PEOPLE, 1)} at the {pick(_STOP_PLACES, 1)} "
        f"{pick(_STOP_TASKS, 1)} before the first boat arrived. "
        f"The logbook for day {number} lists {number * 3 + 4} crates of apples, "
        f"{number % 13 + 2} coils of rope and {number * 5 + 11} sacks of grain. "
        f"By noon {pick(_STOP_WEATHER, 3)}, so the crew of day {number} carried the work "
        f"over to the {pick(_STOP_PLACES, 3)}. "
        f"A note beside entry {number} explains that {pick(_STOP_REASONS, 2)}."
    )


def build_stop_document(
    count_tokens: Callable[[str], int], *, min_tokens: int = STOP_DOC_MIN_TOKENS
) -> str:
    """The Stop input: the same English text on every call, at least ``min_tokens`` long.

    A counter that stays below ``min_tokens`` gets the longest text there is;
    the caller refuses it.
    """
    text = ""
    for number in range(1, _STOP_MAX_SECTIONS + 1):
        text = f"{text}\n\n{_stop_section(number)}".strip()
        if count_tokens(text) >= min_tokens:
            break
    return text


def _stop_input(summarizer: Summarizer) -> str:
    """The Stop input by the model's own tokenizer; refused when it comes out too short."""
    capture = capture_calls(summarizer)

    def count(text: str) -> int:
        return len(capture.tokenize(text.encode("utf-8"), add_bos=False))

    text = build_stop_document(count)
    if (tokens := count(text)) < STOP_DOC_MIN_TOKENS:
        msg = f"the Stop input is {tokens} tokens, needs {STOP_DOC_MIN_TOKENS}"
        raise _RefusedError(msg)
    return text


@dataclass(frozen=True)
class _StopAnswer:
    """How one request of a Stop leg ended."""

    result: StructuredSummary | None
    cancelled: bool
    partial: CancelledRun | None  # the stopped run's record, when the cancel carried one
    error: str | None
    started: float
    ended: float

    @property
    def stats(self) -> dict[str, object] | None:
        """The request's ``run_stats``, however it ended."""
        ended = self.result or self.partial
        stats = ended.run_stats if ended is not None else None
        return _record(stats) if stats is not None else None


def _ask_with_probe(
    summarizer: Summarizer,
    text: str,
    summary_type: str,
    probe: StopProbe,
    clock: Callable[[], float],
) -> _StopAnswer:
    """The app's own Summarize request, with ``probe`` as its cancel check.

    The runner's reading after each completion is left out: it runs before the
    entry point returns, so its time would count as the app's.
    """
    from docsummarizer.model_manager import LANGUAGE_AUTO, SummarizationCancelledError

    capture = capture_calls(summarizer)
    result: StructuredSummary | None = None
    partial: CancelledRun | None = None
    cancelled = False
    error: str | None = None
    after_call = capture.after_call
    capture.probe, capture.after_call = probe, None
    started = clock()
    try:
        result = summarizer.summarize_structured(
            text, summary_type, should_cancel=probe, language=LANGUAGE_AUTO, seed=0
        )
    except SummarizationCancelledError as exc:
        cancelled, partial = True, exc.result
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        ended = clock()
        capture.probe, capture.after_call = None, after_call
    return _StopAnswer(result, cancelled, partial, error, started, ended)


def _load_average() -> list[float] | None:
    return list(os.getloadavg()) if hasattr(os, "getloadavg") else None


def _m12c(measured: StopMeasurement, machine: MachineState) -> M12cScore:
    from eval import metrics

    passed, reasons = metrics.m12c_verdict(measured)
    return {
        "passed": passed,
        "reasons": list(reasons),
        "violations": len(reasons),
        "bound_s": metrics.STOP_MODEL_SIDE_BOUND_S,
        "machine": machine,
    }


def run_stop_leg(
    summarizer: Summarizer,
    text: str,
    *,
    leg: Literal["prompt", "generation"],
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[StopMeasurement, StopRecord]:
    """Stop one request while it reads the prompt or while it writes, then run it again.

    The prompt leg first counts the cancel polls of a full run, then sets the
    flag halfway through them. Prompt processing that never polls leaves the
    flag to the first streamed chunk, and the leg fails.
    """
    from docsummarizer import model_manager
    from eval import metrics

    in_prompt = leg == "prompt"
    summary_type = (
        model_manager.SUMMARY_TYPE_DETAILED if in_prompt else model_manager.SUMMARY_TYPE_BRIEF
    )

    def ask(on_poll: int | None = None, after: int | None = None) -> tuple[StopProbe, _StopAnswer]:
        probe = StopProbe(fire_on_prompt_poll=on_poll, fire_after_tokens=after, clock=clock)
        return probe, _ask_with_probe(summarizer, text, summary_type, probe, clock)

    capture = capture_calls(summarizer)
    capture.calls, capture.tokenized, capture.steps = [], {}, []
    tokens = len(capture.tokenize(text.encode("utf-8"), add_bos=False))
    load_before, before = _load_average(), snapshot_now()
    counting: _StopAnswer | None = None
    prompt_polls: int | None = None
    fire_on_poll: int | None = None
    if in_prompt:
        counter, counting = ask()
        prompt_polls = counter.prompt_polls
        fire_on_poll = max(1, (prompt_polls + 1) // 2)
        probe, stopped = ask(on_poll=fire_on_poll)
    else:
        probe, stopped = ask(after=STOP_GENERATION_TOKENS)
    _, after = ask()
    contention = count_contention(before, snapshot_now())

    flagged, again = probe.fired_at, after.result
    measured = metrics.StopMeasurement(
        leg=leg,
        fired=flagged is not None,
        cancelled=stopped.cancelled,
        has_cancelled_result=stopped.partial is not None,
        latency_s=None if flagged is None else stopped.ended - flagged,
        tokens_at_flag=probe.tokens_at_flag,
        calls_after_flag=probe.calls_after_flag,
        after_degraded=None if again is None else again.degraded,
        after_parts_failed=None if again is None else again.parts_failed,
    )
    points = None if again is None else _result_points(again)
    asked = (counting, stopped, after)
    record: StopRecord = {
        "summary_type": summary_type,
        "document_tokens": tokens,
        "prompt_polls": prompt_polls,
        "fire_on_poll": fire_on_poll,
        "polls_at_flag": probe.polls_at_flag,
        "flag_at_s": None if flagged is None else flagged - stopped.started,
        "measurement": cast("StopFields", cast("object", asdict(measured))),
        "calls": len(capture.calls),
        "counting_stats": None if counting is None else counting.stats,
        "stopped_stats": stopped.stats,
        "after_stats": after.stats,
        "after_points": None if points is None else len(points),
        "after_located": None if points is None else sum(p.citation is not None for p in points),
        "errors": [run.error for run in asked if run is not None and run.error is not None],
        "load_average": [load_before, _load_average()],
        "contention": _record(contention),
        "contended": contention.contended,
        "m12c": _m12c(measured, contention.machine),
    }
    return measured, record


def _stop_line(summarizer: Summarizer, spec: RunSpec, text: str) -> StopLine:
    """A tier's Stop case: the prompt leg, as its results line."""
    with detection(spec.detect):
        _, record = run_stop_leg(summarizer, text, leg="prompt")
    return {
        "kind": "stop",
        "case": spec.case.id,
        "seed": spec.seed,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        **record,
    }


def _rescore_stop(line: StopLine) -> StopLine:
    """``line`` with its verdict taken again from what was measured."""
    from eval import metrics

    measured = metrics.StopMeasurement(**line["measurement"])
    return {**line, "m12c": _m12c(measured, line["m12c"]["machine"])}


def _print_stop(name: str, record: StopRecord) -> None:
    """One line of a leg's figures and verdict, then each error its requests ended with."""
    measured, score = record["measurement"], record["m12c"]
    latency, degraded = measured["latency_s"], measured["after_degraded"]
    reading = (record["counting_stats"] or {}).get("prompt_seconds")
    print(
        f"{name}: leg={measured['leg']} input_tokens={record['document_tokens']} "
        f"prompt_seconds={_figure(reading if isinstance(reading, int | float) else None, 's')} "
        f"prompt_polls={record['prompt_polls']} polls_at_flag={record['polls_at_flag']} "
        f"tokens_at_flag={measured['tokens_at_flag']} "
        f"latency_s={'n/a' if latency is None else f'{latency:.3f}'} bound_s={score['bound_s']} "
        f"calls_after_flag={measured['calls_after_flag']} follow-up "
        f"degraded={'n/a' if degraded is None else 'yes' if degraded else 'no'} "
        f"parts_failed={measured['after_parts_failed']} "
        f"verdict={'PASS' if score['passed'] else 'FAIL'} machine={score['machine']} "
        f"reasons={','.join(score['reasons']) or '-'}"
    )
    for error in record["errors"]:
        print(f"{name}: error: {error}")


# --------------------------------------------------------------------------- #
# The tier CLI and the results file
# --------------------------------------------------------------------------- #

# Each runnable tier's seeds without --seeds: every seed past 0 is one Regenerate.
TIER_SEEDS: dict[str, tuple[int, ...]] = {"smoke": (0, 1), "lang": (0,), "full": (0, 1, 2)}
RUNNABLE_TIERS = tuple(TIER_SEEDS)
REPEAT_SCOPE = "seed-0 auto runs"
HEADER_FIELDS: tuple[str, ...] = (
    "kind",
    "metric_version",
    "commit",
    "dirty",
    "git_error",
    "gated_hash",
    "gated_files",
    "gated_missing_roots",
    "corpus_hash",
    "documents",
    "model_sha256",
    "model_size",
    "llama_cpp_version",
    "lib_dir",
    "backend",
    "native",
    "n_gpu_layers",
    "threads",
    "n_ctx",
    "split_n_ctx",
    "builds",
    "seeds",
    "repeat",
    "repeat_scope",
    "tier",
    "detect",
    "cases",
    "not_split",
    "machine_id",
    "utc_start",
    "utc_end",
    "load_average",
    "contention",
    "peak_rss_bytes",
)


class _RefusedError(Exception):
    """A selection or input the runner will not measure; main prints it and exits 2."""


def _seed_list(text: str) -> tuple[int, ...]:
    try:
        seeds = tuple(int(part) for part in text.split(","))
    except ValueError:
        msg = f"not a comma-separated list of seeds: {text!r}"
        raise argparse.ArgumentTypeError(msg) from None
    return seeds


def _at_least_one(text: str) -> int:
    value = int(text)
    if value < 1:
        msg = f"must be at least 1, got {value}"
        raise argparse.ArgumentTypeError(msg)
    return value


class EvalArgs(argparse.Namespace):
    """The parsed command line, one typed attribute per option; defaults match the parser's."""

    tier: str | None = None
    rescore: Path | None = None
    compare: list[Path] | None = None
    checks: str | None = None
    self_test: list[str] | None = None
    contention: float | None = None
    judge: Path | None = None
    calibrate: Path | None = None
    verdict: Path | None = None
    eval_dir: Path | None = None
    model: Path | None = None
    threads: int | None = None
    n_gpu_layers: int | None = None
    n_ctx: int | None = None
    seeds: tuple[int, ...] | None = None
    repeat: int = 1
    detect: str | None = None
    native_root: Path | None = None

    def __init__(self) -> None:
        """Give each repeatable option its own empty list."""
        super().__init__()
        self.case: list[str] = []
        self.doc: list[Path] = []
        self.label: list[str] = []
        self.script: list[str] = []
        self.judge_model: list[Path] = []


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line: one mode, plus the options a tier run reads."""
    parser = argparse.ArgumentParser(
        prog="run.py", description="Run evaluation cases against a local corpus."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    _ = mode.add_argument("--tier", choices=RUNNABLE_TIERS, help="run a tier's cases")
    _ = mode.add_argument(
        "--rescore", type=Path, metavar="R", help="replay results file R and score it again"
    )
    _ = mode.add_argument(
        "--compare", type=Path, nargs=2, metavar=("B", "C"), help="candidate C against baseline B"
    )
    _ = mode.add_argument(
        "--checks",
        metavar="LIST",
        help=(
            "comma-separated checks to run: runstats, budgets, inspect, model, schema,"
            " cut_short, stop; re-run"
            " inspect and schema"
            " on each model file when an architecture is added and after every"
            " llama-cpp-python version change"
        ),
    )
    _ = mode.add_argument(
        "--self-test",
        nargs="+",
        metavar=("KIND", "ARG"),
        help="language <labelled set> | detector",
    )
    _ = mode.add_argument(
        "--contention",
        type=float,
        nargs="?",
        const=CONTENTION_WINDOW_S,
        metavar="SECONDS",
        help="count busy model processes over a window (default 10 s)",
    )
    _ = mode.add_argument(
        "--judge",
        type=Path,
        metavar="R",
        help="judge the claims of results file R with each --judge-model",
    )
    _ = mode.add_argument(
        "--calibrate",
        type=Path,
        metavar="L",
        help="calibrate two --judge-model files on labelled claims: <lang>.jsonl or a dir of them",
    )
    _ = mode.add_argument(
        "--verdict",
        type=Path,
        metavar="MANIFEST",
        help="apply the default-model rules to the finished runs MANIFEST names",
    )
    _ = parser.add_argument("--eval-dir", type=Path, help="holds corpus/, results/ and appdata/")
    _ = parser.add_argument(
        "--judge-model",
        action="append",
        type=Path,
        default=[],
        metavar="GGUF",
        help="a judge model listed in <eval-dir>/judges/judges.json; once, or twice",
    )
    _ = parser.add_argument("--model", type=Path, help="the GGUF model file")
    _ = parser.add_argument("--threads", type=int, help="CPU threads (default: the app's plan)")
    _ = parser.add_argument(
        "--n-gpu-layers",
        type=int,
        help="layers to offload, -1 all, 0 none; a judge takes no other (default: the app's plan)",
    )
    _ = parser.add_argument("--n-ctx", type=int, help="context window (default: the app's)")
    _ = parser.add_argument(
        "--seeds",
        type=_seed_list,
        help="comma-separated (default: 0,1 for smoke, 0,1,2 for full, 0 for lang)",
    )
    _ = parser.add_argument(
        "--repeat", type=_at_least_one, default=1, help="repeat each seed-0 auto run N times"
    )
    _ = parser.add_argument("--case", action="append", default=[], help="a case id or document id")
    _ = parser.add_argument("--doc", action="append", type=Path, default=[], help="ad-hoc document")
    _ = parser.add_argument("--label", action="append", default=[], help="each --doc's language")
    _ = parser.add_argument("--script", action="append", default=[], help="each zh --doc's script")
    _ = parser.add_argument(
        "--detect",
        choices=["none"],
        help="none: the detector names no language, so auto takes the fallback directive",
    )
    _ = parser.add_argument(
        "--native-root",
        type=Path,
        default=None,
        metavar="DIR",
        help="staged library root from scripts/stage_native.py",
    )
    return parser


def expand_runs(cases: Sequence[Case], seeds: Sequence[int], repeat: int) -> list[RunSpec]:
    """The case runs to make, in order; only seed-0 ``auto`` runs repeat.

    Per case in tier order: at seed 0 an ``auto`` case runs ``repeat`` times
    back to back and any other case once; at each later seed only an ``auto``
    case runs, once. A Stop case runs once, at seed 0, after them. The ``m12a``
    re-runs go last, at seed 0.
    """
    runs: list[RunSpec] = []
    stops: list[RunSpec] = []
    reruns: list[RunSpec] = []
    for case in cases:
        if case.stop or case.m12a:
            (stops if case.stop else reruns).append(RunSpec(case, 0))
            continue
        auto = case.language == "auto"
        for seed in seeds:
            if seed == 0:
                runs.extend(RunSpec(case, 0, rep) for rep in range(repeat if auto else 1))
            elif auto:
                runs.append(RunSpec(case, seed))
    return runs + stops + reruns


def results_path(eval_dir: Path, tier: str, short_sha: str, now: datetime) -> Path:
    """``<eval-dir>/results/<UTC>-<tier>-<sha>.jsonl``."""
    return eval_dir / "results" / f"{now:%Y%m%dT%H%M%SZ}-{tier}-{short_sha}.jsonl"


def write_line(fh: IO[str], record: Mapping[str, object]) -> None:
    """One JSON record per line."""
    _ = fh.write(json.dumps(record, ensure_ascii=False) + "\n")


@dataclass(frozen=True)
class Results:
    """A results file: header, call, case-run and Stop lines, and a judged file's M9 lines."""

    header: dict[str, object]
    calls: list[CallLine]
    case_runs: list[CaseRunLine]
    m9: list[dict[str, object]] = field(default_factory=list)
    stops: list[StopLine] = field(default_factory=list)


def _kind(record: object) -> object:
    fields = _object_dict(record)
    return fields.get("kind") if fields is not None else None


def read_results(path: Path) -> Results:
    """Read a results file; the header must be its first line.

    A ``call``, ``case_run`` or ``stop`` line is taken to hold the fields this runner writes.
    A line that is not a JSON object is refused, naming its 1-based line number:
    skipping it would change the figures the file reports.
    """
    lines: list[object] = []
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text:
            continue
        record = _object_dict(cast("object", json.loads(text)))
        if record is None:
            msg = f"{path}: line {number} is not a JSON object"
            raise ValueError(msg)
        lines.append(record)
    kinds = [_kind(line) for line in lines]
    if not lines or kinds[0] != "header":
        msg = f"{path}: the first line is not a header"
        raise ValueError(msg)
    pairs = list(zip(lines, kinds, strict=True))
    calls = [cast("CallLine", line) for line, kind in pairs if kind == "call"]
    case_runs = [cast("CaseRunLine", line) for line, kind in pairs if kind == "case_run"]
    m9 = [cast("dict[str, object]", line) for line, kind in pairs if kind == "m9"]
    stops = [cast("StopLine", line) for line, kind in pairs if kind == "stop"]
    return Results(cast("dict[str, object]", lines[0]), calls, case_runs, m9, stops)


def _stored_file(eval_dir: Path | None, given: Path) -> Path:
    """``given``, or ``<eval-dir>/results/<given>`` for a bare name that is not here."""
    if not given.exists() and eval_dir is not None and given.name == str(given):
        return eval_dir / "results" / given
    return given


def _share(num: int, den: int) -> str:
    return f"{num}/{den}"


def _length_cells(metrics: Sequence[CaseMetrics]) -> tuple[str, str, str]:
    """M8 runs reaching every third, M10 runs within their count, M10 runs on target."""
    from docsummarizer.model_manager import SUMMARY_TYPE_BRIEF

    m8s = [score for m in metrics if (score := m.get("M8")) is not None]
    m10s = [score for m in metrics if (score := m.get("M10")) is not None]
    hard = [score for score in m10s if score["summary_type"] != SUMMARY_TYPE_BRIEF]
    fits = [score["on_target"] for score in m10s if score["on_target"] is not None]
    return (
        _share(sum(1 for score in m8s if not score["violations"]), len(m8s)),
        _share(sum(1 for score in hard if not score["violations"]), len(hard)),
        _share(sum(fits), len(fits)),
    )


def _table_row(name: str, runs: Sequence[CaseRunLine]) -> str:
    metrics = [run["metrics"] for run in runs]
    m8, m10, m10t = _length_cells(metrics)
    calls = sum(m["M1"]["calls"] for m in metrics)
    m1 = _share(calls - sum(m["M1"]["violations"] for m in metrics), calls)
    m2 = _share(sum(1 for m in metrics if m["M2"]["passed"]), len(metrics))
    m3as = [score for m in metrics if (score := m.get("M3a")) is not None]
    m3a = _share(sum(score["violations"] for score in m3as), len(m3as))
    m3bs = [score for m in metrics if (score := m.get("M3b")) is not None]
    m3b = _share(sum(score["violations"] for score in m3bs), len(m3bs))
    m4 = _share(calls - sum(m["M4"]["violations"] for m in metrics), calls)
    m5s = [score for m in metrics if (score := m.get("M5")) is not None]
    m5 = _share(sum(score["ok"] for score in m5s), sum(score["calls"] for score in m5s))
    m6s = [score for m in metrics if (score := m.get("M6")) is not None]
    m6 = _share(sum(1 for score in m6s if not score["degraded"]), len(m6s))
    m7s = [score for m in metrics if (score := m["M7"]) is not None]
    m7 = _share(sum(m["tight"] for m in m7s), sum(m["points"] for m in m7s))
    m12as = [rerun for m in metrics if (rerun := m.get("M12a")) is not None]
    m12a = _share(sum(1 for m in m12as if m["identical"]), len(m12as))
    return (
        f"{name:<28} {len(runs):>5} {m1:>9} {m2:>9} {m3a:>9} {m3b:>9} {m4:>9} {m5:>9} "
        f"{m6:>9} {m7:>9} {m8:>9} {m10:>9} {m10t:>9} {m12a:>7}"
    )


def _print_length_counts(first: Sequence[CaseRunLine]) -> None:
    """Each scored case run's M8 thirds and deciles, and its M10 count beside its tokens."""
    for run in first:
        m8 = run["metrics"].get("M8")
        if m8 is not None:
            deciles = ",".join(str(decile) for decile in m8["deciles"]) or "none"
            print(
                f"M8 {run['case']}: thirds={m8['thirds']}/3 deciles={deciles} cited={m8['cited']}"
            )
        m10 = run["metrics"].get("M10")
        if m10 is not None:
            target = "-".join(str(bound) for bound in m10["target"])
            verdict = "over" if m10["violations"] else "within"
            if m10["on_target"] is not None:
                verdict += ", on target" if m10["on_target"] else ", off target"
            generated = (run.get("run_stats") or {}).get("generated_tokens")
            print(
                f"M10 {run['case']}: {m10['summary_type']} {m10['count']} vs {target} "
                f"({verdict}) generated_tokens={generated}"
            )


def _print_json_counts(cells: Mapping[str, Sequence[CaseRunLine]]) -> None:
    """Each cell's M5 failure counts and M6 degraded runs and parts; nothing for a prose cell."""
    for name in sorted(cells):
        runs = cells[name]
        m5s = [score for run in runs if (score := run["metrics"].get("M5")) is not None]
        m6s = [score for run in runs if (score := run["metrics"].get("M6")) is not None]
        if m5s:
            print(
                f"M5 {name}: calls={sum(s['calls'] for s in m5s)} "
                f"parse-fail={sum(s['parse_fail'] for s in m5s)} "
                f"schema-fail={sum(s['schema_fail'] for s in m5s)} "
                f"length-stops={sum(s['length_stops'] for s in m5s)}"
            )
        if m6s:
            print(
                f"M6 {name}: degraded={sum(1 for s in m6s if s['degraded'])}/{len(m6s)} "
                f"parts_failed={sum(s['parts_failed'] for s in m6s)}/"
                f"{sum(s['parts_total'] for s in m6s)}"
            )


def _figure(value: float | None, unit: str) -> str:
    return "n/a" if value is None else f"{value:.2f} {unit}"


def _m11_text(m11: M11Run) -> str:
    def size(value: int | None) -> str:
        return "n/a" if value is None else f"{value} B"

    return (
        f"wall {m11.wall_seconds:.2f} s, calls {m11.calls}, parts {m11.parts}, "
        f"prompt {m11.prompt_evaluated} tok / {_figure(m11.prompt_seconds, 's')} = "
        f"{_figure(m11.prompt_rate, 'tok/s')}, generation {m11.generated_tokens} tok / "
        f"{_figure(m11.generation_seconds, 's')} = {_figure(m11.generation_rate, 'tok/s')}, "
        f"load {_figure(m11.load_seconds, 's')}, peak_rss {size(m11.peak_rss_bytes)}, "
        f"vram {size(m11.vram_used)}"
    )


def _print_m11(case_runs: Sequence[CaseRunLine]) -> None:
    """Every case run's M11, repetitions included: cold runs first, then warm ones.

    Read from each line's stored figures, as ``--compare`` reads them. Each line
    carries its contention as recorded; only the ``contended`` flag ever
    decides whether ``--compare`` times a run.
    """
    from eval import metrics

    for phase, cold in (("cold", True), ("warm", False)):
        for run in case_runs:
            m11 = metrics.m11(run)
            if m11 is None or m11.cold != cold:
                continue
            print(
                f"M11 {phase} {run['case']} seed {run['seed']} rep {run.get('repetition', 0)}: "
                f"{_m11_text(m11)}; contended={run['contended']} "
                f"contention={json.dumps(run['contention'], sort_keys=True)}"
            )


def _print_m12b(case_runs: Sequence[CaseRunLine]) -> None:
    """One line per scored Regenerate pair, naming the repetition it was compared with."""
    for run in case_runs:
        m12b = run["metrics"].get("M12b")
        if m12b is None:
            continue
        before, seed = m12b["seed_pair"]
        print(
            f"M12b {run['case']}: {_case_of(run['case']).summary_type} seeds {before}->{seed} "
            f"(seed {before} rep {m12b['repetition']}) ratio={m12b['ratio']:.3f} "
            f"head_identical={'yes' if m12b['head_identical'] else 'no'} {m12b['verdict']}"
        )


def _print_stops(stops: Sequence[StopLine]) -> None:
    for line in stops:
        _print_stop(f"M12c {line['case']}", line)


def print_table(case_runs: Sequence[CaseRunLine]) -> None:
    """One row per cell and an aggregate row, read from repetition 0; then the counts.

    M3a and M3b read hits / case runs scored; M6 reads json-path runs not
    degraded; M10t reads Brief runs inside their sentence range and Detailed runs
    at their count; the other columns read passes. The Regenerate pairs follow the
    table, then each json cell's M5 failure counts and M6 degraded runs, then each
    case run's M8 and M10, then M11 over every repetition.
    """
    first = [run for run in case_runs if run.get("repetition", 0) == 0]
    cells: dict[str, list[CaseRunLine]] = {}
    for run in first:
        cells.setdefault("/".join(run["metrics"]["cell"]), []).append(run)
    print(
        f"{'cell':<28} {'runs':>5} {'M1':>9} {'M2':>9} {'M3a':>9} {'M3b':>9} {'M4':>9} "
        f"{'M5':>9} {'M6':>9} {'M7':>9} {'M8':>9} {'M10':>9} {'M10t':>9} {'M12a':>7}"
    )
    for name in sorted(cells):
        print(_table_row(name, cells[name]))
    print(_table_row("aggregate", first))
    _print_m12b(case_runs)
    _print_json_counts(cells)
    _print_length_counts(first)
    for run in first:
        metrics = run["metrics"]
        for off in metrics["M2"]["off_target"]:
            where = "result" if off["call"] is None else f"call {off['call']}"
            print(f"M2 off-target: {run['case']} {where} [{off['got']}]: {off['unit']}")
        m3a = metrics.get("M3a")
        if m3a is not None and m3a["opener"] is not None:
            print(f"M3a opener: {run['case']}: {m3a['opener']}")
        if m3a is not None and m3a["closer"] is not None:
            print(f"M3a closer: {run['case']}: {m3a['closer']}")
        m3b = metrics.get("M3b")
        if m3b is not None and m3b["title"] is not None:
            print(f"M3b title: {run['case']}: {m3b['title']}")
        m12a = metrics.get("M12a")
        if m12a is not None and not m12a["identical"]:
            print(f"M12a first difference: {run['case']} at char {m12a['first_diff']}")
    _print_m11(case_runs)
    calls = sum(run["calls"] for run in case_runs)
    scored = sum(run["metrics"]["M2"]["scored"] for run in case_runs)
    unique = len({run["case"] for run in case_runs})
    print(f"cases={unique} case_runs={len(case_runs)} calls={calls} scored_units={scored}")


def _stat(run: CaseRunLine, name: str) -> object:
    stats = run["run_stats"]
    return None if stats is None else stats.get(name)


def _print_truncation(case_runs: Sequence[CaseRunLine], calls: Sequence[CallLine]) -> None:
    """Calls and cut calls in all, then per (step, summary type).

    The total cut count is each request's own ``truncated_calls``; a row counts
    its calls that ended ``length``. A consolidation row with no call prints
    ``not exercised``, so a run that never reached it reads as no measurement.
    """
    from docsummarizer.model_manager import SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED

    truncated = sum(n for run in case_runs if isinstance(n := _stat(run, "truncated_calls"), int))
    print(f"truncation: calls={sum(run['calls'] for run in case_runs)} truncated={truncated}")
    rows = {
        (step, kind): [0, 0]
        for step in ("CG", "CT")
        for kind in (SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED)
    }
    for call in calls:
        key = (call.get("step") or "?", _case_of(call["case"]).summary_type)
        row = rows.setdefault(key, [0, 0])
        row[0] += 1
        row[1] += call["finish_reason"] == "length"
    for (step, kind), (n, cut) in sorted(rows.items()):
        counted = f"calls={n} truncated={cut}" if n else "not exercised"
        print(f"truncation {step} {kind}: {counted}")


def _point_texts(content: str) -> set[str]:
    from docsummarizer.model_manager import parse_structured_json

    parsed = parse_structured_json(content)
    return set() if parsed is None else {text for text, _ in _json_points(parsed)}


def _print_parts(case_runs: Sequence[CaseRunLine], calls: Sequence[CallLine]) -> None:
    """Each multi-part case run's parts, pool, cited share and the part of each chosen point.

    A point's part is the position, among its run's map calls in order, of the
    call whose parsed points hold its text exactly; ``?`` when none does. The
    pool is the pipeline's own logged count, never recounted here.
    """
    maps: dict[int, list[set[str]]] = {}
    for call in calls:
        if call.get("step") == "JM":
            maps.setdefault(call["run"], []).append(_point_texts(call["content"]))
    for run in case_runs:
        if run["parts"] < _SPLIT_MIN_PARTS:
            continue
        result = run["result"]
        points = [] if result is None else _line_points(result)
        found = maps.get(run["run"], [])
        indices = [
            next((str(i) for i, texts in enumerate(found) if point["text"] in texts), "?")
            for point in points
        ]
        pipeline = run.get("pipeline") or {}
        k = run["parts"] if result is None else result.get("parts_total", run["parts"])
        failed = "?" if result is None else result.get("parts_failed", "?")
        degraded = (
            pipeline.get("degraded", "?")
            if result is None
            else result.get("degraded_reason") or "none"
        )
        cited = sum(1 for point in points if point["citation"] is not None)
        wall = _stat(run, "wall_seconds")
        print(
            f"parts {run['case']} seed {run['seed']} rep {run.get('repetition', 0)}: k={k} "
            f"parts_failed={failed} pool={pipeline.get('pool', '?')} "
            f"cited={cited}/{len(points)} part_indices={', '.join(indices) or '-'} "
            f"degraded={degraded} "
            f"wall={_figure(wall if isinstance(wall, int | float) else None, 's')}"
        )


def print_pipeline(case_runs: Sequence[CaseRunLine], calls: Sequence[CallLine]) -> None:
    """The run's cut calls per step, then each multi-part case run's pipeline record."""
    _print_truncation(case_runs, calls)
    _print_parts(case_runs, calls)


def _select_cases(args: EvalArgs, tier_name: str) -> list[Case]:
    from eval import cases

    tier = cases.TIERS[tier_name]
    selected = list(tier) if not args.doc else []
    if args.case:
        chosen: set[str] = set()
        for selector in args.case:
            matched = {case.id for case in tier if selector in (case.id, case.doc)}
            if not matched:
                msg = f"--case {selector}: no case in tier {tier_name} matches"
                raise _RefusedError(msg)
            chosen |= matched
        selected = [case for case in tier if case.id in chosen]
    for doc in _adhoc_documents(args):
        types = cases.TIER_TYPES[tier_name]
        selected += [cases.Case(doc.id, t, "auto") for t in types]
        if tier_name == "lang":
            selected += [cases.Case(doc.id, t, "auto", split=True) for t in types]
    return selected


def _adhoc_documents(args: EvalArgs) -> list[ManifestDocument]:
    if len(args.label) != len(args.doc) or len(args.script) not in (0, len(args.doc)):
        msg = "each --doc needs a --label (and, if any is given, a --script)"
        raise _RefusedError(msg)
    scripts = args.script or [None] * len(args.doc)
    documents: list[ManifestDocument] = []
    for path, label, script in zip(args.doc, args.label, scripts, strict=True):
        try:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            msg = f"--doc {path}: {exc}"
            raise _RefusedError(msg) from exc
        documents.append(ManifestDocument(sha[:12], path.resolve(), label, script, sha))
    return documents


def _documents_for(
    args: EvalArgs, eval_dir: Path, runs: Sequence[RunSpec]
) -> list[ManifestDocument]:
    adhoc = {doc.id: doc for doc in _adhoc_documents(args)}
    needed = list(dict.fromkeys(spec.case.doc for spec in runs))
    corpus = [doc_id for doc_id in needed if doc_id not in adhoc]
    manifest = load_manifest(eval_dir) if corpus else {}
    lacking = [doc_id for doc_id in corpus if doc_id not in manifest]
    if lacking:
        msg = f"manifest lacks: {', '.join(lacking)}"
        raise _RefusedError(msg)
    documents = [manifest[doc_id] for doc_id in corpus]
    verify_documents(documents)
    return [*documents, *(adhoc[doc_id] for doc_id in needed if doc_id in adhoc)]


def _targets(
    runs: Sequence[RunSpec], documents: Mapping[str, ManifestDocument]
) -> dict[str, Target]:
    from eval import metrics

    targets: dict[str, Target] = {}
    for spec in runs:
        doc = documents[spec.case.doc]
        try:
            targets[spec.case.id] = metrics.target_for(spec.case.language, doc.label, doc.script)
        except ValueError as exc:
            msg = f"{spec.case.id}: {exc}"
            raise _RefusedError(msg) from exc
    return targets


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _llama_cpp_install() -> tuple[str | None, str | None]:
    """The installed llama-cpp-python version and its library dir, without importing it."""
    try:
        version: str | None = importlib.metadata.version("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError:
        version = None
    lib_dir = os.environ.get("LLAMA_CPP_LIB_PATH")
    if not lib_dir:
        spec = importlib.util.find_spec("llama_cpp")
        lib_dir = str(Path(spec.origin).parent) if spec is not None and spec.origin else None
    return version, lib_dir


def _peak_rss_bytes() -> int | None:
    if sys.platform == "win32":
        import psutil

        # The stubs describe this platform's memory info; Windows' carries peak_wset.
        memory = cast("PeakMemory", cast("object", psutil.Process().memory_info()))
        return memory.peak_wset
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _print_failed_runs(case_runs: Sequence[CaseRunLine], arm: str = "") -> int:
    """Name every case run without a usable summary, repetitions included; how many there are."""
    from eval import metrics

    failed = [(run, why) for run in case_runs if (why := metrics.m0(run)) is not None]
    for run, why in failed:
        where = f"{run['case']} seed {run['seed']} rep {run.get('repetition', 0)}"
        print(f"failed run: {arm}{where}: {why}")
    return len(failed)


def _call_lines(index: int, case_run: CaseRun) -> list[CallLine]:
    return [
        {
            "kind": "call",
            "run": index,
            "case": case_run.case,
            "seed": case_run.seed,
            "repetition": case_run.repetition,
            "seq": call.seq,
            "messages": call.messages,
            "kwargs": call.kwargs,
            "stream": call.stream,
            "content": call.content,
            "finish_reason": call.finish_reason,
            "usage": call.usage,
            "perf": call.perf,
            "error": call.error,
            "step": call.step,
        }
        for call in case_run.calls
    ]


def _case_run_line(index: int, case_run: CaseRun) -> CaseRunLine:
    return {
        "kind": "case_run",
        "run": index,
        "case": case_run.case,
        "seed": case_run.seed,
        "repetition": case_run.repetition,
        "n_ctx": case_run.n_ctx,
        "parts": case_run.parts,
        "document_chars": case_run.document_chars,
        "document_tokens": case_run.document_tokens,
        "result": case_run.result,
        "run_stats": case_run.run_stats,
        "calls": len(case_run.calls),
        "tokenized": case_run.tokenized,
        "contention": case_run.contention,
        "contended": case_run.contended,
        "load_seconds": case_run.load_seconds,
        "peak_rss_bytes": case_run.peak_rss_bytes,
        "vram_used": case_run.vram_used,
        "pipeline": case_run.pipeline,
        "error": case_run.error,
        "metrics": case_run.metrics,
    }


def _run_passes(
    build: ModelBuild,
    runs: Sequence[RunSpec],
    texts: Mapping[str, str],
    targets: Mapping[str, Target],
    sink: IO[str],
) -> tuple[list[CaseRunLine], list[StopLine], list[tuple[RunnerModel, bool]]]:
    """Run the main pass, then the split pass on its own model build; stream each run's lines.

    Each pass keeps the runs' order, so the full tier's split cases, listed
    between its other cases, still share one build and its re-runs stay last
    on the build their first runs used. Returns the case-run lines, the Stop
    lines and each pass's model with whether it was the split pass. A Stop has no
    call lines: its own line counts them.
    """
    from eval import cases

    grouped = [
        (split, [spec for spec in runs if spec.case.split == split]) for split in (False, True)
    ]
    passes = [(split, specs) for split, specs in grouped if specs]
    lines: list[CaseRunLine] = []
    stops: list[StopLine] = []
    builds: list[tuple[RunnerModel, bool]] = []

    def stream(ended: CaseRun | StopLine) -> None:
        if isinstance(ended, CaseRun):
            line = _case_run_line(len(lines), ended)
            for call in _call_lines(len(lines), ended):
                write_line(sink, call)
            write_line(sink, line)
            lines.append(line)
        else:
            write_line(sink, ended)
            stops.append(ended)
        sink.flush()

    for split, specs in passes:
        model = build_summarizer(build, n_ctx=cases.SPLIT_N_CTX if split else None)
        builds.append((model, split))
        summarizer = model.loaded.summarizer
        try:
            # Each case run reaches the results file through ``stream`` as it ends.
            _ = run_cases(model, specs, texts, targets, on_run=stream)
        finally:
            summarizer.close()
    return lines, stops, builds


def _tier_exit(
    seeds: Sequence[int], lines: Sequence[CaseRunLine], stops: Sequence[StopLine]
) -> int:
    """2 when the tier measured nothing: no call, or no pair where the seeds ask for one.

    1 when a case run gave no summary, or a request around a Stop ended in an
    error. A Stop is no Regenerate, so a run of the Stop case alone asks for no pair.
    """
    failed = _print_failed_runs(lines) + sum(bool(stop["errors"]) for stop in stops)
    if sum(line["calls"] for line in (*lines, *stops)) == 0:
        return 2
    if lines and any(seed == before + 1 for before, seed in pairwise(seeds)):
        scored = sum(line["metrics"]["M12b"] is not None for line in lines)
        print(f"m12b pairs={scored}")
        if not scored:
            return 2
    return 1 if failed else 0


def _run_tier(args: EvalArgs) -> int:
    from eval import cases, metrics

    if args.tier is None:
        msg = "no mode chosen"
        raise _RefusedError(msg)
    if args.eval_dir is None or args.model is None:
        msg = "a tier run needs --eval-dir and --model"
        raise _RefusedError(msg)
    if not args.model.is_file():
        msg = f"model not found: {args.model}"
        raise _RefusedError(msg)
    seeds = args.seeds or TIER_SEEDS[args.tier]
    expanded = expand_runs(_select_cases(args, args.tier), seeds, args.repeat)
    runs = [replace(spec, detect=args.detect) for spec in expanded]
    if not runs:
        msg = f"tier {args.tier}: zero case runs planned"
        raise _RefusedError(msg)
    summaries = [spec for spec in runs if not spec.case.stop]  # a Stop writes its own input
    documents = {doc.id: doc for doc in _documents_for(args, args.eval_dir, summaries)}
    targets = _targets(summaries, documents)
    texts = {doc_id: doc.path.read_text(encoding="utf-8") for doc_id, doc in documents.items()}
    for spec in runs:
        print(f"planned: {spec.case.id} seed {spec.seed} rep {spec.repetition}")
    print(f"planned case_runs={len(summaries)} stops={len(runs) - len(summaries)}")
    model_sha = _file_sha256(args.model)
    git = git_state(_REPO)
    package = _REPO / "src" / _PACKAGE
    gated = derive_gated(package)
    start = datetime.now(UTC)
    final = results_path(args.eval_dir, args.tier, (git.commit or "unknown")[:12], start)
    final.parent.mkdir(parents=True, exist_ok=True)
    partial = final.with_name(final.name + ".partial")
    _ = _llama(args)
    with partial.open("w", encoding="utf-8") as sink:
        lines, stops, builds = _run_passes(
            ModelBuild(args.model, model_sha, args.n_ctx, args.threads, args.n_gpu_layers),
            runs,
            texts,
            targets,
            sink,
        )
    not_split = [
        line["case"]
        for line in lines
        if "@split" in line["case"] and line["parts"] < _SPLIT_MIN_PARTS
    ]

    for case_id in not_split:
        print(f"not split: {case_id}")
    version, lib_dir = _llama_cpp_install()
    first = builds[0][0].loaded.plan
    main_ctx = [model.loaded.summarizer.n_ctx for model, split in builds if not split]
    header: dict[str, object] = {
        "kind": "header",
        "metric_version": metrics.METRIC_VERSION,
        "commit": git.commit,
        "dirty": git.dirty,
        "git_error": git.error,
        "gated_hash": gated_hash(package, gated.files),
        "gated_files": list(gated.files),
        "gated_missing_roots": list(gated.missing_roots),
        "corpus_hash": corpus_hash(documents.values()),
        "documents": {
            doc.id: {
                "sha256": doc.sha256,
                **({"path": str(doc.path)} if doc.id not in cases.DOCUMENTS else {}),
            }
            for doc in documents.values()
        },
        "model_sha256": model_sha,
        "model_size": args.model.stat().st_size,
        "llama_cpp_version": version,
        "lib_dir": lib_dir,
        "backend": "+".join(dict.fromkeys(backend_name(m.loaded.plan) for m, _ in builds)),
        "native": _native_header(),
        "n_gpu_layers": first.n_gpu_layers,
        "threads": first.n_threads,
        "n_ctx": main_ctx[0] if main_ctx else None,
        "builds": [build_entry(model, split=split) for model, split in builds],
        "split_n_ctx": cases.SPLIT_N_CTX if any(s.case.split for s in runs) else None,
        "seeds": list(seeds),
        "repeat": args.repeat,
        "repeat_scope": REPEAT_SCOPE,
        "tier": args.tier,
        "detect": args.detect or "on",
        "cases": list(dict.fromkeys(spec.case.id for spec in runs)),
        "not_split": not_split,
        "machine_id": machine_id(),
        "utc_start": start.isoformat(),
        "utc_end": datetime.now(UTC).isoformat(),
        "load_average": _load_average(),
        "contention": [
            {"run": line["run"], "case": line["case"], **line["contention"]} for line in lines
        ],
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    with final.open("x", encoding="utf-8") as out:
        write_line(out, header)
        _ = out.write(partial.read_text(encoding="utf-8"))
    partial.unlink()
    print(f"results: {final}")
    print_table(lines)
    _print_stops(stops)
    print_pipeline(lines, read_results(final).calls)
    return _tier_exit(seeds, lines, stops)


# --------------------------------------------------------------------------- #
# Rescore: the stored completions replayed through this tree, with no model
# --------------------------------------------------------------------------- #

# Coverage-only locates a quote by the coverage pre-filter alone; production
# also applies the strict citation check. The drop between them is its cost.
RESCORE_ARMS = ("coverage_only", "production")


class ReplayMismatchError(Exception):
    """This tree asked the model something the stored run did not."""

    def __init__(self, seq: int, field: str) -> None:
        """Name the call (``seq``) and the request field that differed."""
        super().__init__(f"seq {seq} field {field}")
        self.seq: int = seq
        self.field: str = field


def _normalized(value: object) -> object:
    return cast("object", json.loads(json.dumps(value)))


class ReplayLlama(_ChatModel):
    """Answers each completion with the stored one, once the request matches it.

    It has no ``ctx``, so the pipeline reads no counters and installs no abort
    callback. The first mismatch is kept: the pipeline may swallow the raise and
    fall back, and the replay must still report the first difference.
    """

    def __init__(self, calls: Sequence[CallLine], tokenized: Mapping[str, int]) -> None:
        """Replay ``calls`` in order; ``tokenized`` maps a text hash to its token count."""
        self._calls: list[CallLine] = list(calls)
        self._tokenized: dict[str, int] = dict(tokenized)
        self.consumed: int = 0
        self.mismatch: ReplayMismatchError | None = None

    def _refuse(self, field: str) -> ReplayMismatchError:
        if self.mismatch is None:
            self.mismatch = ReplayMismatchError(self.consumed, field)
        return self.mismatch

    @override
    def _complete(
        self, messages: Sequence[Mapping[str, str]], *, stream: bool, kwargs: dict[str, object]
    ) -> CreateChatCompletionResponse | Iterator[CreateChatCompletionStreamResponse]:
        """Return the stored answer when the request matches the stored one, else refuse.

        A replay runs without a cancel check, so the pipeline never streams to it.
        """
        if stream:
            msg = "stream"
            raise self._refuse(msg)
        if self.mismatch is not None:
            raise self.mismatch
        if self.consumed >= len(self._calls):
            msg = "call count"
            raise self._refuse(msg)
        stored = self._calls[self.consumed]
        if _normalized([dict(message) for message in messages]) != stored["messages"]:
            msg = "messages"
            raise self._refuse(msg)
        asked = {key: _normalized(_jsonable(value)) for key, value in kwargs.items()}
        for key in sorted(set(asked) | set(stored["kwargs"])):
            if asked.get(key) != stored["kwargs"].get(key):
                raise self._refuse(key)
        self.consumed += 1
        if stored["error"]:
            raise RuntimeError(stored["error"])  # the stored call failed: fail the same way
        message: ChatCompletionResponseMessage = {
            "role": "assistant",
            "content": stored["content"],
        }
        choice: ChatCompletionResponseChoice = {
            "message": message,
            "finish_reason": stored["finish_reason"],
        }
        return {"choices": [choice], "usage": stored["usage"]}

    def tokenize(self, text: bytes, *, add_bos: bool = True) -> list[int]:
        """Placeholder tokens, as many as the stored run counted for this text."""
        del add_bos  # the stored count already reflects it
        # Message equality still guards an unknown text: any chunking difference
        # changes the next request.
        return [0] * self._tokenized.get(hashlib.sha256(text).hexdigest(), len(text) // 3)

    def reset(self) -> None:
        """Clear the context state: a replay keeps none, so a seed-0 reset changes nothing."""


def replay_summarizer(llm: ReplayLlama, n_ctx: int) -> Summarizer:
    """A summarizer around ``llm`` with no model loaded: the replay's construction site."""
    from docsummarizer.hardware import plan_from_layers
    from docsummarizer.model_manager import Summarizer

    summarizer = object.__new__(Summarizer)
    summarizer.llm = llm
    summarizer.n_ctx = n_ctx
    # A CPU plan: a replay touches no device, so it writes no crash marker; it
    # runs no thread either, so it reads no thread count off the host.
    summarizer.plan = plan_from_layers(0, 0, request="off", reason="user_off")
    return summarizer


@contextmanager
def accept_every_match() -> Generator[None, None, None]:
    """Accept every candidate sentence the coverage pre-filter keeps, then restore."""
    from docsummarizer import provenance

    original = provenance.is_verified_match

    def accept(quote: str, span_text: str) -> bool:
        del quote, span_text  # every candidate is accepted
        return True

    provenance.is_verified_match = accept

    try:
        yield
    finally:
        provenance.is_verified_match = original


def _line_points(result: ResultRecord) -> list[PointLine]:
    """A result line's points: the Detailed points, then each section's."""
    sections = result["sections"] or {}
    return [*result["points"], *(p for s in sections.values() for p in s)]


def _cited_points(result: ResultRecord) -> list[tuple[int, PointLine, SpanRecord]]:
    """``(index, point, span)`` for each cited point: the Detailed points, then each section."""
    return [
        (i, point, span)
        for i, point in enumerate(_line_points(result))
        if (span := point["citation"]) is not None
    ]


def audit_citations(result: ResultRecord, quotes: Mapping[str, str], document: str) -> list[str]:
    """Each cited point whose span fails to hold the model's quote or the document's text.

    A span fails when it does not verifiably hold the quote, or is not the
    document's own text at its offsets.
    """
    from docsummarizer import provenance

    failures: list[str] = []
    for index, point, span in _cited_points(result):
        if not provenance.is_verified_match(quotes.get(point["text"], ""), span["quote"]):
            failures.append(f"point {index}: the span does not hold the quote")
        elif document[span["start"] : span["end"]] != span["quote"]:
            failures.append(f"point {index}: the span is not the document's text")
    return failures


def _case_of(case_id: str) -> Case:
    """The case a results line names: ``<doc>/<type>/<language>[@split][#m12a]``."""
    from eval import cases

    m12a = case_id.endswith("#m12a")
    body = case_id.removesuffix("#m12a")
    split = body.endswith("@split")
    doc, summary_type, language = body.removesuffix("@split").split("/", 2)
    return cases.Case(doc, summary_type, language, split=split, m12a=m12a)


def _call_record(line: CallLine) -> CallRecord:
    return CallRecord(
        seq=line["seq"],
        messages=line["messages"],
        kwargs=line["kwargs"],
        stream=line["stream"],
        content=line["content"],
        finish_reason=line["finish_reason"],
        usage=line["usage"],
        perf=line["perf"],
        error=line["error"],
        step=line.get("step"),
    )


@dataclass(frozen=True)
class _Replayed:
    """One arm's replay: its result or error, its pipeline record and each call's step."""

    result: StructuredSummary | None
    error: str | None
    pipeline: dict[str, str] | None
    steps: list[str]


def _replay(
    case: Case, text: str, n_ctx: int, line: CaseRunLine, calls: Sequence[CallLine]
) -> _Replayed:
    """One arm's replay of a case run, through the same step and record capture as a run.

    Raises ``ReplayMismatchError`` when this tree asks anything the stored run did
    not, or fewer calls than it made.
    """
    llm = ReplayLlama(calls, line["tokenized"])
    summarizer = replay_summarizer(llm, n_ctx)
    result: StructuredSummary | None = None
    error: str | None = None
    steps: list[str] = []
    with pipeline_lines() as logged, stepping(summarizer, steps):
        try:
            result = summarizer.summarize_structured(
                text, case.summary_type, language=case.language, seed=line["seed"]
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    if llm.mismatch is not None:
        raise llm.mismatch
    if llm.consumed != len(calls):
        raise ReplayMismatchError(llm.consumed, "call count")
    pipeline, missing = pipeline_block(logged.lines)
    return _Replayed(result, _with_error(error, missing), pipeline, steps)


def _rescore_documents(eval_dir: Path, header: Mapping[str, object]) -> dict[str, ManifestDocument]:
    manifest = load_manifest(eval_dir)
    recorded = _object_dict(header.get("documents"))
    if recorded is None:
        msg = "the run's header records no documents"
        raise _RefusedError(msg)
    documents: dict[str, ManifestDocument] = {}
    for doc_id, entry in recorded.items():
        doc = manifest.get(doc_id)
        if doc is None:
            msg = f"{doc_id}: not in the manifest (ad-hoc runs are not rescored)"
            raise _RefusedError(msg)
        if doc.sha256 != (_object_dict(entry) or {}).get("sha256"):
            msg = f"{doc_id}: the manifest's sha256 differs from the run's"
            raise _RefusedError(msg)
        documents[doc_id] = doc
    verify_documents(documents.values())
    return documents


_M7_SUMS: tuple[
    Literal["points", "cited", "tight", "whole_document", "quotes", "verbatim"], ...
] = (
    "points",
    "cited",
    "tight",
    "whole_document",
    "quotes",
    "verbatim",
)


def _arm_sums(m7s: Sequence[M7Score | None]) -> dict[str, int]:
    return {key: sum(m7[key] for m7 in m7s if m7 is not None) for key in _M7_SUMS}


def print_arms(case_runs: Sequence[RescoredLine]) -> None:
    """M7 per cell and aggregate in both arms, and the cited share the strict check costs."""
    scored = [
        run
        for run in case_runs
        if run.get("repetition", 0) == 0 and run["metrics"]["M7"] is not None
    ]
    if not scored:
        return
    cells: dict[str, list[RescoredLine]] = {}
    for run in scored:
        cells.setdefault("/".join(run["metrics"]["cell"]), []).append(run)
    for scope, runs in [*sorted(cells.items()), ("aggregate", scored)]:
        production = _arm_sums([run["metrics"]["M7"] for run in runs])
        covered = [run["m7_coverage_only"] for run in runs]
        coverage = None if None in covered else _arm_sums(covered)
        for arm, sums in zip(RESCORE_ARMS, (coverage, production), strict=True):
            if sums is None:
                print(f"M7 {scope} {arm} n/a")
                continue
            n = sums["points"]
            print(
                f"M7 {scope} {arm} cited={sums['cited']}/{n} tight={sums['tight']}/{n} "
                f"whole_document={sums['whole_document']}/{n} "
                f"verbatim={sums['verbatim']}/{sums['quotes']}"
            )
        drop = "n/a" if coverage is None else f"{coverage['cited'] - production['cited']}"
        print(f"M7 {scope} drop cited={drop}/{production['points']}")


def _rescore_one(
    line: CaseRunLine,
    stored: Sequence[CallLine],
    doc: ManifestDocument,
    text: str,
    done: Sequence[CaseRun],
) -> tuple[CaseRun, M7Score | None]:
    """Replay one case run in both arms: the production case run and the coverage-only M7.

    A production-arm mismatch raises ``ReplayMismatchError``; a coverage-only one is
    printed and leaves that arm's M7 ``None``.
    """
    from eval import metrics

    case = _case_of(line["case"])
    try:
        target = metrics.target_for(case.language, doc.label, doc.script)
    except ValueError as exc:
        msg = f"{case.id}: {exc}"
        raise _RefusedError(msg) from exc
    records = [_call_record(call) for call in stored]
    # Read from the line, never recounted: a file written before it holds none.
    tokens = line.get("document_tokens")
    asked = ScoringInput(case, text, target, line["parts"], tokens)
    replayed = _replay(case, text, line["n_ctx"], line, stored)
    result = replayed.result
    # This tree's steps, as a run of it records them: a file written before steps holds none.
    for record, step in zip(records, replayed.steps, strict=True):
        record.step = step
    coverage_m7: M7Score | None = None
    try:
        with accept_every_match():
            covered = _replay(case, text, line["n_ctx"], line, stored).result
    except ReplayMismatchError as exc:
        print(f"coverage-only arm: replay mismatch: {exc} ({case.id})")
    else:
        coverage_m7 = score_case_run(asked, covered, records)["M7"]
    case_run = CaseRun(
        case=case.id,
        seed=line["seed"],
        repetition=line["repetition"],
        n_ctx=line["n_ctx"],
        parts=line["parts"],
        document_chars=len(text),
        document_tokens=tokens,
        result=_result_record(result) if result is not None else None,
        run_stats=line["run_stats"],
        calls=records,
        tokenized=line["tokenized"],
        contention=line["contention"],
        contended=line["contended"],
        # A file written before these were recorded holds none.
        load_seconds=line.get("load_seconds"),
        peak_rss_bytes=line.get("peak_rss_bytes"),
        vram_used=line.get("vram_used"),
        pipeline=replayed.pipeline,
        error=replayed.error,
        metrics=score_case_run(asked, result, records),
    )
    case_run.metrics["M11"] = _m11(case_run)
    if case.m12a:
        case_run.metrics["M12a"] = _m12a(_first_run_of(case, case_run.seed, done), case_run)
    case_run.metrics["M12b"] = _m12b(case_run, done)
    return case_run, coverage_m7


def _scored_by(git: GitState) -> dict[str, object]:
    """The tree (``git``) that scored or judged a stored run."""
    package = _REPO / "src" / _PACKAGE
    return {
        "commit": git.commit,
        "dirty": git.dirty,
        "gated_hash": gated_hash(package, derive_gated(package).files),
    }


def _rescore_header(source: Path, header: Mapping[str, object], git: GitState) -> dict[str, object]:
    """The generating run's header, plus the tree (``git``) that scored it again.

    A judged file's verdicts are not replayed, so the new file does not claim them.
    A file written before ``--detect`` ran with detection on, and is replayed so.
    """
    from eval import metrics

    return {
        "detect": "on",
        **{name: value for name, value in header.items() if name != "judged"},
        "metric_version": metrics.METRIC_VERSION,
        "scored_by": _scored_by(git),
        "rescored_from": str(source),
        "arms": list(RESCORE_ARMS),
    }


def _write_rescored(
    path: Path,
    header: Mapping[str, object],
    lines: Sequence[RescoredLine],
    calls_of: Mapping[int, Sequence[CallLine]],
    stops: Sequence[StopLine],
) -> None:
    """The header, each case run's replayed calls (with this tree's steps) and line, the Stops."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        write_line(out, header)
        for line in lines:
            for call in calls_of[line["run"]]:
                write_line(out, call)
            write_line(out, line)
        for stop in stops:
            write_line(out, stop)


def rescore(eval_dir: Path, source: Path) -> int:
    """Replay ``source``'s completions through this tree in both arms and score them again.

    The production arm's scores become each line's ``metrics``; the
    coverage-only arm's M7 is kept beside them as ``m7_coverage_only``. A Stop's
    verdict is taken again from its stored measurement. 1 when a citation fails its
    audit or a case run gives no summary, 2 when the runs cannot be replayed.
    """
    try:
        results = read_results(source)
    except (OSError, ValueError) as exc:
        msg = f"--rescore {source}: {exc}"
        raise _RefusedError(msg) from exc
    if not results.case_runs and not results.stops:
        msg = f"--rescore {source}: zero case runs"
        raise _RefusedError(msg)
    documents = _rescore_documents(eval_dir, results.header)
    texts = {doc_id: doc.path.read_text(encoding="utf-8") for doc_id, doc in documents.items()}
    calls_of: dict[int, list[CallLine]] = {}
    for call in results.calls:
        calls_of.setdefault(call["run"], []).append(call)
    recorded = results.header.get("detect")  # absent from files written before --detect
    detect = recorded if isinstance(recorded, str) else None

    done: list[CaseRun] = []
    lines: list[RescoredLine] = []
    replayed_of: dict[int, list[CallLine]] = {}
    citations = 0
    failures: list[str] = []
    for line in results.case_runs:
        doc_id = _case_of(line["case"]).doc
        stored, text = calls_of.get(line["run"], []), texts[doc_id]
        try:
            # _Replayed as it ran: a --detect none run's prompts carry the fallback
            # directive. Scoring never calls the detector, so it is unaffected.
            with detection(detect):
                case_run, coverage_m7 = _rescore_one(line, stored, documents[doc_id], text, done)
        except ReplayMismatchError as exc:
            print(f"replay mismatch: {exc} ({line['case']})")
            return 2
        done.append(case_run)
        if case_run.result is not None:
            citations += len(_cited_points(case_run.result))
            audit = audit_citations(case_run.result, _model_quotes(case_run.calls), text)
            failures += [f"{case_run.case} {failure}" for failure in audit]
        lines.append({**_case_run_line(line["run"], case_run), "m7_coverage_only": coverage_m7})
        replayed_of[line["run"]] = _call_lines(line["run"], case_run)

    git = git_state(_REPO)
    header = _rescore_header(source, results.header, git)
    commit = git.commit or "unknown"
    plain = results_path(eval_dir, str(header["tier"]), commit[:12], datetime.now(UTC))
    final = plain.with_name(f"{plain.stem}-rescore.jsonl")
    stops = [_rescore_stop(line) for line in results.stops]
    _write_rescored(final, header, lines, replayed_of, stops)
    print(f"results: {final}")
    print_table(lines)
    _print_stops(stops)
    print_pipeline(lines, [call for calls in replayed_of.values() for call in calls])
    print_arms(lines)
    print(f"replayed case_runs={len(lines)} calls={len(results.calls)}")
    for failure in failures:
        print(f"audit: {failure}")
    print(f"audit: {citations} citations, {len(failures)} failed")
    return 1 if _print_failed_runs(lines) or failures else 0


# --------------------------------------------------------------------------- #
# Compare: a candidate against a baseline, only when both measured the same thing
# --------------------------------------------------------------------------- #

COMPARE_FIELDS = (
    "machine_id",
    "backend",
    "metric_version",
    "corpus_hash",
    "seeds",
    "cases",
    "detect",
)
# Each metric that reads a raw field older results files lack: (line kind, field).
METRIC_FIELDS: dict[str, tuple[str, str]] = {
    "M5": ("call", "kwargs"),
    "M8": ("case_run", "document_chars"),
    "M10": ("case_run", "document_tokens"),
    "M10target": ("case_run", "document_tokens"),
}


def _refuse_old_scores(name: str, results: Results) -> None:
    """Refuse a file scored by another version of the metrics than this runner reads."""
    from eval import metrics

    version = results.header.get("metric_version")
    if version != metrics.METRIC_VERSION:
        msg = (
            f"{name}: scored at metric version {version}, this runner reads "
            f"{metrics.METRIC_VERSION}: run --rescore on it, or run it again"
        )
        raise _RefusedError(msg)


def _unscored(base: Results, candidate: Results) -> set[str]:
    """The metrics neither arm can score; refused when only one arm lacks the field."""
    unscored: set[str] = set()
    for metric, (kind, name) in METRIC_FIELDS.items():
        lacking = [
            arm
            for arm, results in (("B", base), ("C", candidate))
            if any(
                name not in line
                for line in (results.calls if kind == "call" else results.case_runs)
            )
        ]
        if len(lacking) == 1:
            msg = (
                f"{metric} needs the {kind} lines' {name}, which arm {lacking[0]} lacks: "
                "re-run that arm with this runner"
            )
            raise _RefusedError(msg)
        if lacking:
            print(f"{metric} not scored: neither arm's {kind} lines carry {name}")
            unscored.add(metric)
    return unscored


def _m9_by_run(
    m9_lines: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int], dict[str, tuple[int, int]]]:
    """A judged file's M9 lines: (case, seed) -> judge sha256 -> (supported, judged)."""
    by_run: dict[tuple[str, int], dict[str, tuple[int, int]]] = {}
    for line in m9_lines:
        where = (str(line["case"]), cast("int", line["seed"]))
        score = (cast("int", line["supported"]), cast("int", line["judged"]))
        by_run.setdefault(where, {})[str(line["judge"])] = score
    return by_run


def _case_scores(
    case_runs: Sequence[CaseRunLine], m9_lines: Sequence[Mapping[str, object]] = ()
) -> list[CaseScore]:
    """A verdict's view of each repetition-0 case run; repetitions exist for timing only.

    Only repetition-0 runs are judged, so M9 (from a judged file's ``m9`` lines)
    joins exactly those. M0 counts the failed ones among all repetitions: a
    summary that comes back two times in three is no summary.
    """
    from docsummarizer.model_manager import SUMMARY_TYPE_BRIEF
    from eval import metrics

    m9 = _m9_by_run(m9_lines)
    failed = Counter(
        (line["case"], line["seed"]) for line in case_runs if metrics.m0(line) is not None
    )
    scores: list[CaseScore] = []
    for line in case_runs:
        if line.get("repetition", 0) != 0:
            continue
        scored = line["metrics"]
        # Every hard metric by name; a name missing here is a KeyError, never a skip.
        by_name = {
            "M0": {"violations": failed[line["case"], line["seed"]]},
            "M1": scored.get("M1"),
            "M2": scored.get("M2"),
            "M3a": scored.get("M3a"),
            "M4": scored.get("M4"),
            "M8": scored.get("M8"),
            "M10": m10
            if (m10 := scored.get("M10")) and m10["summary_type"] != SUMMARY_TYPE_BRIEF
            else None,
            "M12a": scored.get("M12a"),
            "M12b": scored.get("M12b"),
            "M12c": None,  # a Stop line's, never a case run's
        }
        hard = {
            name: int(score["violations"])
            for name in metrics.HARD_METRICS
            if (score := by_name[name]) is not None
        }
        proportion: dict[str, tuple[int, int]] = {}
        if (m5 := scored.get("M5")) is not None:
            proportion["M5"] = (int(m5["ok"]), int(m5["calls"]))
        if (m6 := scored.get("M6")) is not None:
            proportion["M6"] = (1 - int(m6["degraded"]), 1)  # not degraded: higher is better
        if (m7 := scored.get("M7")) is not None:
            proportion["M7"] = (int(m7["tight"]), int(m7["points"]))
        if (m10 := scored.get("M10")) is not None and m10["on_target"] is not None:
            name = "M10range" if m10["summary_type"] == SUMMARY_TYPE_BRIEF else "M10target"
            proportion[name] = (int(m10["on_target"]), 1)
        m3b = scored.get("M3b")
        report = {"M3b": (1 - int(m3b["violations"]), 1)} if m3b is not None else {}
        cell = scored["cell"]
        scores.append(
            metrics.CaseScore(
                line["case"],
                line["seed"],
                (cell[0], cell[1], cell[2]),
                hard,
                proportion,
                report,
                m9.get((line["case"], line["seed"]), {}),
            )
        )
    return scores


def _stop_scores(stops: Sequence[StopLine]) -> list[CaseScore]:
    """A verdict's view of each Stop, in a cell of its own."""
    from eval import metrics

    return [
        metrics.CaseScore(
            line["case"],
            line["seed"],
            ("en", "stop", line["measurement"]["leg"]),
            {"M12c": line["m12c"]["violations"]},
            {},
        )
        for line in stops
    ]


def _share_text(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _median_text(values: Iterable[float | None], unit: str) -> str:
    known = [value for value in values if value is not None]
    return _figure(statistics.median(known) if known else None, unit)


def _speed(base: Results, candidate: Results) -> bool:
    """M11's speed rule per (case, ``n_ctx``) over uncontended cold runs; whether one regressed.

    Prompt and generation rates are printed apart, never merged, and decide
    nothing. CPU arms run on different thread counts decide nothing at all.
    """
    from eval import metrics

    threads = (base.header.get("threads"), candidate.header.get("threads"))
    if base.header["backend"] == "cpu" and threads[0] != threads[1]:
        print(f"M11 threads differ: B {threads[0]}, C {threads[1]}; speed decides nothing")
        return False
    b_runs, c_runs = metrics.cold_runs(base.case_runs), metrics.cold_runs(candidate.case_runs)
    regressed = False
    for key in sorted(b_runs.keys() | c_runs.keys()):
        b, c = b_runs.get(key, []), c_runs.get(key, [])
        outcome = metrics.speed_regression([r.wall_seconds for r in b], [r.wall_seconds for r in c])
        status = "insufficient" if outcome is None else "regression" if outcome else "ok"
        regressed = regressed or outcome is True
        print(
            f"M11 {key[0]} n_ctx {key[1]}: cold wall B "
            f"{_median_text((r.wall_seconds for r in b), 's')} n={len(b)}, C "
            f"{_median_text((r.wall_seconds for r in c), 's')} n={len(c)}; prompt B "
            f"{_median_text((r.prompt_rate for r in b), 'tok/s')}, C "
            f"{_median_text((r.prompt_rate for r in c), 'tok/s')}; generation B "
            f"{_median_text((r.generation_rate for r in b), 'tok/s')}, C "
            f"{_median_text((r.generation_rate for r in c), 'tok/s')}  {status}"
        )
    return regressed


def _judge_shas(listed: object) -> frozenset[str]:
    """The case-folded sha256s of a ``judges`` list."""
    entries = cast("list[object]", listed) if isinstance(listed, list) else []
    return frozenset(
        str((_object_dict(entry) or {}).get("sha256", "")).casefold() for entry in entries
    )


def _judged_block(results: Results) -> tuple[frozenset[str], object, object] | None:
    """A judged file's judge sha256s, prompt hash and answer grammar; ``None`` if never judged.

    The grammar is ``None`` in a file whose judges spelled their verdicts themselves.
    """
    judged = _object_dict(results.header.get("judged"))
    if judged is None:
        return None
    return _judge_shas(judged.get("judges")), judged.get("prompt_hash"), judged.get("grammar")


def _read_calibration(eval_dir: Path) -> dict[str, object] | None:
    """``<eval-dir>/calibration/calibration.json``; ``None`` when absent."""
    path = eval_dir / _CALIBRATION_DIR / _CALIBRATION_FILE
    if not path.exists():
        return None
    try:
        record = _object_dict(cast("object", json.loads(path.read_text(encoding="utf-8"))))
    except (OSError, ValueError) as exc:
        msg = f"{path}: {exc}"
        raise _RefusedError(msg) from exc
    if record is None:
        msg = f"{path}: not a JSON object"
        raise _RefusedError(msg)
    return record


def _calibrated_by(
    record: Mapping[str, object], block: tuple[frozenset[str], object, object]
) -> bool:
    """Whether a file's judges, prompt and answer grammar are the ones the calibration measured."""
    judges = _judge_shas(record.get("judges"))
    return bool(judges) and block == (
        judges,
        record.get("judge_prompt_hash"),
        record.get("grammar"),
    )


def _calibrated_languages(record: Mapping[str, object]) -> dict[str, str]:
    """Each language the calibration marks gating, mapped to its primary judge's sha256."""
    languages = _object_dict(record.get("languages")) or {}
    return {
        language: str(entry["primary"]).casefold()
        for language, value in languages.items()
        if (entry := _object_dict(value)) is not None and entry.get("gating") is True
    }


def _languages(gating: Mapping[str, str]) -> str:
    return ", ".join(sorted(gating)) or "no language"


def _m9_gating(eval_dir: Path | None, base: Results, candidate: Results) -> dict[str, str]:
    """Each target language where M9 gates, mapped to its primary judge's sha256.

    M9 gates a language only when ``calibration.json`` marks it gating and the
    calibration's judges, prompt hash and grammar equal both arms' ``judged`` blocks;
    anywhere else M9 is printed and decides nothing.
    """
    blocks = [_judged_block(arm) for arm in (base, candidate)]
    if blocks[0] is None and blocks[1] is None:
        return {}
    if blocks[0] is None or blocks[1] is None:
        arm = "B" if blocks[0] is None else "C"
        msg = f"M9 needs both arms judged; arm {arm} is not: run --judge on it"
        raise _RefusedError(msg)
    record = _read_calibration(eval_dir) if eval_dir is not None else None
    if record is None:
        print("M9 advisory: no calibration.json")
        return {}
    if not (_calibrated_by(record, blocks[0]) and _calibrated_by(record, blocks[1])):
        print("M9 advisory: the arms' judges, prompt or grammar differ from calibration.json's")
        return {}
    gating = _calibrated_languages(record)
    print(f"M9 gates in: {_languages(gating)}")
    return gating


def compare(eval_dir: Path | None, b: Path, c: Path) -> int:
    """Compare candidate ``c`` with baseline ``b``: 2 when not comparable, 1 on a regression.

    A regression is a quality verdict's or M11's speed rule's. A candidate run
    without a summary is one too, whatever the baseline did there.

    A bare file name that does not exist as given is read from ``<eval-dir>/results/``.
    """
    from eval import metrics

    arms: list[Results] = []
    for given in (b, c):
        path = _stored_file(eval_dir, given)  # the file actually read
        try:
            arms.append(read_results(path))
        except (OSError, ValueError) as exc:
            msg = f"--compare {path}: {exc}"
            raise _RefusedError(msg) from exc
    base, candidate = arms
    lacking = [
        f"{arm} {name}"
        for arm, results in (("B", base), ("C", candidate))
        for name in COMPARE_FIELDS
        if name not in results.header
    ]
    if lacking:
        msg = f"header lacks: {', '.join(lacking)}"
        raise _RefusedError(msg)
    differ = [name for name in COMPARE_FIELDS if base.header[name] != candidate.header[name]]
    if differ:
        msg = f"the arms differ in {', '.join(differ)}"
        raise _RefusedError(msg)
    for arm, results in (("B", base), ("C", candidate)):
        _refuse_old_scores(f"arm {arm}", results)
    unscored = _unscored(base, candidate)
    b_scores, c_scores = (
        [
            replace(
                score,
                hard={k: v for k, v in score.hard.items() if k not in unscored},
                proportion={k: v for k, v in score.proportion.items() if k not in unscored},
            )
            for score in (
                *_case_scores(results.case_runs, results.m9),
                *_stop_scores(results.stops),
            )
        ]
        for results in (base, candidate)
    )
    if not b_scores or not c_scores:
        msg = "zero case runs"
        raise _RefusedError(msg)

    full = metrics.verdict(b_scores, c_scores, m9_gating=_m9_gating(eval_dir, base, candidate))
    outcome = replace(full, rows=[row for row in full.rows if row.metric not in unscored])
    counted = [
        len(scores) - len(arm.stops) for scores, arm in ((b_scores, base), (c_scores, candidate))
    ]
    print(f"verdict: B {counted[0]} case runs, C {counted[1]} case runs (repetition 0)")
    print(f"{'scope':<34} {'metric':<9} {'B':>6} {'n':>5} {'C':>6} {'n':>5} {'delta':>6}  status")
    for row in outcome.rows:
        print(
            f"{row.scope:<34} {row.metric:<9} {_share_text(row.p_b):>6} {row.n_b:>5} "
            f"{_share_text(row.p_c):>6} {row.n_c:>5} {_share_text(row.delta):>6}  {row.status}"
        )
    for flip in outcome.regressions:
        print(f"regression: {flip.case} seed {flip.seed} {flip.metric}")
    for flip in outcome.improvements:
        print(f"improvement: {flip.case} {flip.metric} (every seed)")
    print("A hard flip blocks a merge unless a recorded reader marks it spurious.")
    slower = _speed(base, candidate)
    _ = _print_failed_runs(base.case_runs, "B ")
    failed = _print_failed_runs(candidate.case_runs, "C ")
    return 1 if outcome.regressed or slower or failed else 0


# --------------------------------------------------------------------------- #
# Verdict: the default-model rules, applied to the finished runs a manifest names
# --------------------------------------------------------------------------- #

# What the maintainer weighs before a small-machine model replaces the default there.
_APPROVAL_METRICS = ("M7", "M8", "M9")


@dataclass(frozen=True)
class _NamedFile:
    """One results file as the manifest names it: whose run it is, and which."""

    label: str
    run: str  # a run's key, or a leg's name
    name: str


@dataclass(frozen=True)
class _Decision:
    """A verdict with everything it was read from."""

    manifest: dict[str, object]
    p1_sha: str
    files: list[_NamedFile]
    results: dict[str, Results]
    counts: dict[str, int]
    gating: dict[str, str]
    evidence: list[ModelEvidence]
    resources: dict[str, ResourceRecord]
    outcome: Verdict

    @property
    def incumbent(self) -> str:
        """The incumbent's label."""
        return next(model.label for model in self.evidence if model.role == "incumbent")

    def stops(self, label: str) -> list[StopLine]:
        """The Stops of a model's full run."""
        return [
            stop
            for file in self.files
            if (file.label, file.run) == (label, "gpu_full")
            for stop in self.results[file.name].stops
        ]


def _json_object(path: Path) -> dict[str, object]:
    record = _object_dict(cast("object", json.loads(path.read_text(encoding="utf-8"))))
    if record is None:
        msg = "not a JSON object"
        raise ValueError(msg)
    return record


def _load_named(name: str, path: Path, read: Callable[[Path], _T]) -> _T | None:
    """``read(path)``, or ``None`` once it is printed that ``name`` is missing or unreadable."""
    if not path.exists():
        print(f"missing: {name}")
        return None
    try:
        return read(path)
    except (OSError, ValueError) as exc:
        print(f"unreadable: {name}: {exc}")
        return None


def _named_files(manifest: Mapping[str, object]) -> list[_NamedFile]:
    """Every results file the manifest names; a malformed entry is refused where it is used."""
    listed = manifest.get("models")
    files: list[tuple[object, str, object]] = []
    for value in cast("list[object]", listed) if isinstance(listed, list) else []:
        entry = _object_dict(value) or {}
        runs = _object_dict(entry.get("runs")) or {}
        legs = _object_dict(runs.get("legs")) or {}
        files += [(entry.get("label"), run, name) for run, name in runs.items() if run != "legs"]
        files += [
            (entry.get("label"), leg, (_object_dict(record) or {}).get("results"))
            for leg, record in legs.items()
        ]
    return [
        _NamedFile(str(label), run, name) for label, run, name in files if isinstance(name, str)
    ]


def _refuse_unscored(results: Mapping[str, Results]) -> None:
    """Refuse a file scored by other metrics, or without a raw field some metric reads.

    The rules would miss that metric.
    """
    for name, stored in results.items():
        _refuse_old_scores(name, stored)
        for metric, (kind, wanted) in METRIC_FIELDS.items():
            lines = stored.calls if kind == "call" else stored.case_runs
            if any(wanted not in line for line in lines):
                msg = f"{name}: {metric} needs the {kind} lines' {wanted}; run it with this runner"
                raise _RefusedError(msg)


def _verdict_terms(manifest: Mapping[str, object]) -> tuple[str, bool, list[str]]:
    """The manifest's ``p1_sha``, ``ships_v`` and ``required_legs``."""
    p1_sha, ships_v, listed = (manifest.get(k) for k in ("p1_sha", "ships_v", "required_legs"))
    legs = cast("list[object]", listed) if isinstance(listed, list) else [None]
    required = [leg for leg in legs if isinstance(leg, str)]
    if not isinstance(p1_sha, str) or not isinstance(ships_v, bool) or len(required) < len(legs):
        msg = "the manifest needs p1_sha (text), ships_v (true or false), required_legs (names)"
        raise _RefusedError(msg)
    return p1_sha, ships_v, required


def _verdict_gating(
    eval_dir: Path, files: Sequence[_NamedFile], results: Mapping[str, Results]
) -> dict[str, str]:
    """Each language where M9 gates in every compared file, and its primary judge.

    Each file is read on its own: a pair agrees that nothing gates as soon as one
    of its files was judged by others. Files that differ are refused, because one
    odd file would otherwise take faithfulness out of the decision.
    """
    record = _read_calibration(eval_dir)
    gates: dict[str, dict[str, str] | None] = {}  # None: never judged
    for file in files:
        if file.run not in ("gpu_full", "gpu_full_base"):
            continue
        block = _judged_block(results[file.name])
        if block is None:
            gates[file.name] = None
        elif record is None or not _calibrated_by(record, block):
            gates[file.name] = {}
        else:
            gates[file.name] = _calibrated_languages(record)
    first = next(iter(gates.values()), None)
    if any(found != first for found in gates.values()):
        listed = "; ".join(
            f"{name}: " + ("not judged" if found is None else f"gates {_languages(found)}")
            for name, found in gates.items()
        )
        msg = f"M9 must gate alike in every compared file: {listed}; run --judge on the odd one"
        raise _RefusedError(msg)
    print(f"M9 gates in: {_languages(first or {})}")
    return first or {}


def _catalog_fields(rows: Sequence[CatalogRow]) -> list[dict[str, object]]:
    """Each decided entry's fields, beside this tree's catalog entry of the same id."""
    from docsummarizer.model_manager import CATALOG

    tree = {entry.id: cast("dict[str, object]", asdict(entry)) for entry in CATALOG}
    fields: list[dict[str, object]] = []
    for row in rows:
        entry = tree.get(row.id)
        for name, value in cast("dict[str, object]", asdict(row)).items():
            here = None if entry is None else entry[name]
            state = "absent" if entry is None else "=" if here == value else "!="
            fields.append(
                {"id": row.id, "field": name, "value": value, "tree": here, "state": state}
            )
    return fields


def _verdict_record(decision: _Decision) -> dict[str, object]:
    """The verdict as its results file keeps it."""
    return {
        "kind": "verdict",
        **_scored_by(git_state(_REPO)),
        "p1_sha": decision.p1_sha,
        "manifest": decision.manifest,
        "counts": decision.counts,
        "runs": {
            name: {
                "commit": stored.header.get("commit"),
                "gated_hash": stored.header.get("gated_hash"),
                "stops": [stop["m12c"] for stop in stored.stops],
            }
            for name, stored in decision.results.items()
        },
        "m9_gating": decision.gating,
        "evidence": [cast("object", asdict(model)) for model in decision.evidence],
        "resources": {
            label: cast("object", asdict(record)) for label, record in decision.resources.items()
        },
        "verdict": cast("object", asdict(decision.outcome)),
        "catalog": _catalog_fields(decision.outcome.catalog),
    }


def _print_against(decision: _Decision, base: str) -> None:
    """Every other model's rows against ``base``, both arms as passed/measured."""
    for model in decision.evidence:
        if model.label == base:
            continue
        print(f"table: {model.label} against {base}")
        print(f"  {'cell':<36} {'metric':<10} {base:>14} {model.label:>14}  outcome")
        for row in model.compare[base]:
            print(
                f"  {row.cell:<36} {row.metric:<10} {_ratio(row.base):>14} "
                f"{_ratio(row.cand):>14}  {row.outcome}"
            )
        shares = [_ratio(_stops_passed(decision.stops(label))) for label in (base, model.label)]
        print(f"  {'en/stop/prompt':<36} {'M12c':<10} {shares[0]:>14} {shares[1]:>14}  advisory")


def _ratio(counts: tuple[int, int]) -> str:
    return f"{counts[0]}/{counts[1]}"


def _stops_passed(stops: Sequence[StopLine]) -> tuple[int, int]:
    return sum(1 for stop in stops if stop["m12c"]["passed"]), len(stops)


def _print_sources(decision: _Decision) -> None:
    """What the figures rest on: runs of another commit, a reader's clearances, every Stop."""
    for name, stored in decision.results.items():
        commit = stored.header.get("commit")
        if commit != decision.p1_sha:
            print(f"commit {name}: {commit}, not p1_sha {decision.p1_sha}")
    listed = cast("list[dict[str, object]]", decision.manifest.get("spurious", []))
    for entry in listed:
        print("spurious: " + " ".join(f"{key}={value}" for key, value in entry.items()))
    for file in decision.files:
        for stop in decision.results[file.name].stops:
            _print_stop(f"M12c {file.label} {file.run}", stop)


def _print_small_machine(decision: _Decision) -> None:
    """The small-machine candidate beside the default, and its gap to the incumbent."""
    from eval import verdict

    small = next((model for model in decision.evidence if model.role == "t-l"), None)
    if small is None:
        print("T-L: no candidate")
        return
    outcome = decision.outcome
    chosen = "needs the maintainer's approval" if outcome.tl_needs_approval else "not chosen"
    print(f"T-L {small.label} beside {outcome.default}: {chosen}")
    for row in small.compare[outcome.default]:
        if row.metric.partition(" ")[0] in verdict.PRIMARY_METRICS:
            print(f"  {row.cell} {row.metric}: {_ratio(row.cand)} beside {_ratio(row.base)}")
    for row in small.compare[decision.incumbent]:
        if row.cell == verdict.AGGREGATE and row.metric in _APPROVAL_METRICS:
            (num_b, n_b), (num_c, n_c) = row.base, row.cand
            gap = f"{100 * (num_c / n_c - num_b / n_b):+.1f} points" if n_b and n_c else "n/a"
            print(f"  gap to {decision.incumbent} {row.metric}: {gap} ({row.outcome})")


def _print_resources(decision: _Decision) -> None:
    """Each model's times and memory, then what supports its context window."""
    from eval import verdict

    for label, record in decision.resources.items():
        for name, value in cast("dict[str, object]", asdict(record)).items():
            if name in ("label", "n_ctx_evidence"):
                continue
            by_key = _object_dict(value)
            for key, figure in ({"": value} if by_key is None else by_key).items():
                shown = f"{figure:.2f}" if isinstance(figure, float) else figure
                print(f"resources {label} {name}{key and f' {key}'}: {shown}")
    for label, record in decision.resources.items():
        found = record.n_ctx_evidence
        if found.rss_after_load_mib is None:
            print(f"n_ctx {label}: none above {verdict.N_CTX_BASE} proposed")
            continue
        print(
            f"n_ctx {label}: {found.n_ctx}; RSS after load {found.rss_after_load_mib} MiB "
            f"(ceiling {verdict.N_CTX_RSS_CEILING_MIB}); full at {found.n_ctx} vs "
            f"{verdict.N_CTX_BASE}: {found.base_regressions} regressions"
        )


def _print_verdict(decision: _Decision) -> None:
    """The tables, the checks, the figures behind them, the catalog values and the decision."""
    outcome = decision.outcome
    _print_sources(decision)
    for name, stored in decision.results.items():
        _ = _print_failed_runs(stored.case_runs, f"{name} ")
    for base in dict.fromkeys((decision.incumbent, outcome.default)):
        _print_against(decision, base)
    for label, checks in outcome.checks.items():
        for check in checks:
            state = "pass" if check.passed else "FAIL"
            print(f"check {label} {check.gate}: {state}  {check.detail}")
    _print_small_machine(decision)
    _print_resources(decision)
    for entry in _catalog_fields(outcome.catalog):
        differs = f" {entry['tree']}" if entry["state"] == "!=" else ""
        print(f"catalog {entry['id']} {entry['field']}: {entry['value']} {entry['state']}{differs}")
    print(f"decision: {outcome.decision}")
    if not decision.gating:
        print("M9 advisory: faithfulness did not gate this decision")


def decide_default(eval_dir: Path | None, path: Path) -> int:
    """Apply the default-model rules to the runs the manifest at ``path`` names.

    Prints every comparison, check and figure, the catalog values the decision
    implies and the decision, and keeps them all in
    ``<eval-dir>/results/<UTC>-verdict-<sha>.json``. 0 once decided, whoever
    wins; 2, with nothing written, when a file is missing or unreadable, cannot
    carry its figure, or was judged unlike the files it is compared with.
    """
    from eval import verdict

    if eval_dir is None:
        msg = "--verdict needs --eval-dir"
        raise _RefusedError(msg)
    manifest = _load_named(str(path), path, _json_object)
    if manifest is None:
        return 2
    files = _named_files(manifest)
    names = list(dict.fromkeys(file.name for file in files))
    loaded = {n: _load_named(n, _stored_file(eval_dir, Path(n)), read_results) for n in names}
    results = {name: stored for name, stored in loaded.items() if stored is not None}
    if len(results) < len(names):
        return 2
    _refuse_unscored(results)
    runs = {
        name: verdict.RunEvidence(
            stored.header,
            stored.calls,
            stored.case_runs,
            _case_scores(stored.case_runs, stored.m9),
            stored.stops,
        )
        for name, stored in results.items()
    }
    counts = {
        "models": len({file.label for file in files}),
        "cells": len({score.cell for run in runs.values() for score in run.scores}),
        "case_runs": sum(len(stored.case_runs) for stored in results.values()),
    }
    print("verdict: " + " ".join(f"{name}={count}" for name, count in counts.items()))
    if not all(counts.values()):
        print("verdict: nothing to decide on")
        return 2
    p1_sha, ships_v, required_legs = _verdict_terms(manifest)
    gating = _verdict_gating(eval_dir, files, results)
    try:
        evidence, resources = verdict.evidence_from_runs(
            manifest, runs, m9_gating=gating, compare_fields=COMPARE_FIELDS
        )
        outcome = verdict.decide(evidence, required_legs=required_legs, ships_v=ships_v)
    except ValueError as exc:
        msg = f"--verdict {path}: {exc}"
        raise _RefusedError(msg) from exc
    decision = _Decision(
        manifest, p1_sha, files, results, counts, gating, evidence, resources, outcome
    )
    record = _verdict_record(decision)
    sha = str(record["commit"] or "unknown")[:12]
    final = results_path(eval_dir, "verdict", sha, datetime.now(UTC)).with_suffix(".json")
    final.parent.mkdir(parents=True, exist_ok=True)
    with final.open("x", encoding="utf-8") as out:
        _ = out.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(f"results: {final}")
    _print_verdict(decision)
    return 0


# --------------------------------------------------------------------------- #
# Checks, the language self-test and the standalone contention count
# --------------------------------------------------------------------------- #

# The fixed input of every check: project-written, about invented places.
CHECK_TEXT = (
    "Every morning at six the small ferry leaves the wooden pier on the north bank of the "
    "river. Its captain has worked the crossing for twenty years, and she checks the ropes, "
    "the engine and the life jackets before anyone is allowed to board. The first passengers "
    "are usually the bakers from the village, who carry baskets of bread to the market on "
    "the far side. Behind them come farmers with crates of eggs and early vegetables, and "
    "a few office workers who prefer the quiet water to the crowded bridge further "
    "downstream.\n\n"
    "At half past seven the ferry fills with children. The village has no secondary school "
    "of its own, so more than forty students cross the river twice a day. The school pays "
    "for their tickets, and the captain keeps a list of every child who should be on board. "
    "When the river floods in spring, the crossing is cancelled, and the students study at "
    "home with lessons sent by their teachers. Last year the river closed the crossing for "
    "eleven days, the longest stop anyone could remember.\n\n"
    "The school itself sits on a low hill above the market square. Its garden was planted "
    "five years ago by a group of parents who wanted the children to learn where food comes "
    "from. Each class looks after one bed. The youngest children grow beans and radishes, "
    "which come up quickly, while the older ones manage potatoes, onions and a long row of "
    "tall yellow sunflowers along the fence. In autumn the harvest is sold at a stall in the "
    "market, and the money buys seeds and tools for the next season.\n\n"
    "The bakery that supplies the school kitchen opens at five. Its owner bakes rye loaves, "
    "white rolls and, on Fridays, a sweet bread with raisins that the students queue for at "
    "lunch. She buys her flour from a mill two villages away and sends her delivery van "
    "across on the ferry, because the bridge adds half an hour to the journey. When the "
    "crossing is closed she bakes less, since the market on the far side cannot be reached "
    "in time.\n\n"
    "The village council has discussed building a second, larger ferry. Supporters say it "
    "would carry the delivery vans and a school bus at once. Others worry about the cost and "
    "about the old pier, which would need to be rebuilt. A decision is expected next year, "
    "after the council has counted how many people use the crossing in each season."
)


def _perf_sums(calls: Sequence[CallRecord]) -> dict[str, float]:
    return {name: sum((call.perf or {}).get(name, 0) for call in calls) for name in _PERF_FIELDS}


_SECONDS_TOLERANCE = 1e-6  # run_stats seconds against the counters' milliseconds


def _counter_failures(stats: RunStats, sums: Mapping[str, float]) -> list[str]:
    """The run_stats fields that disagree with the summed counter deltas."""
    failed = [
        key
        for key, got, want in (
            ("prompt_evaluated", stats.prompt_evaluated, sums["n_p_eval"]),
            ("generated_tokens", stats.generated_tokens, sums["n_eval"]),
        )
        if got != want
    ]
    for key, got, want_ms in (
        ("prompt_seconds", stats.prompt_seconds, sums["t_p_eval_ms"]),
        ("generation_seconds", stats.generation_seconds, sums["t_eval_ms"]),
    ):
        if got is None or abs(got - want_ms / 1000) > _SECONDS_TOLERANCE:
            failed.append(key)
    return failed


def _usage_failures(last: CallRecord, n_tokens: object) -> list[str]:
    """The last call's usage against the context's token count, within one token."""
    usage = last.usage or {}
    n_eval = (last.perf or {}).get("n_eval", 0)
    if not isinstance(n_tokens, int) or "prompt_tokens" not in usage:
        return ["usage"]
    failed: list[str] = []
    prompt_tokens = usage["prompt_tokens"]
    if abs((n_tokens - n_eval) - prompt_tokens) > 1:
        failed.append(
            f"prompt_tokens (usage {prompt_tokens}, n_tokens - n_eval {n_tokens - n_eval:g})"
        )
    if abs(n_eval - usage.get("completion_tokens", -10)) > 1:
        failed.append(
            f"completion_tokens (usage {usage.get('completion_tokens')}, n_eval {n_eval:g})"
        )
    return failed


def _runstats_leg(
    name: str, summarizer: Summarizer, capture: CapturingLlama, *, reset: bool, stream: bool
) -> list[str] | None:
    """Run one leg and print its figures; the failed fields, or ``None`` when no call was made."""
    capture.calls = []
    if reset:
        capture.reset()
    cancel = (lambda: False) if stream else None
    # Seed 0 resets the cache too; a seed n >= 1 keeps it, so a repeat hits the prefix.
    result = summarizer.summarize_structured(
        CHECK_TEXT, "brief", should_cancel=cancel, seed=0 if reset else 1
    )
    if not capture.calls:
        return None
    stats, sums, last = result.run_stats, _perf_sums(capture.calls), capture.calls[-1]
    n_tokens = getattr(capture, "n_tokens", None)
    print(
        f"leg {name}: calls={len(capture.calls)} deltas "
        + " ".join(f"{key}={sums[key]:g}" for key in _PERF_FIELDS)
        + " | run_stats "
        + (
            "none"
            if stats is None
            else " ".join(
                f"{key}={getattr(stats, key)}"
                for key in (
                    "prompt_tokens",
                    "prompt_evaluated",
                    "generated_tokens",
                    "prompt_seconds",
                    "generation_seconds",
                )
            )
        )
        + f" | usage={last.usage} n_tokens={n_tokens}"
    )
    if stats is None:
        return ["run_stats"]
    failed = _counter_failures(stats, sums)
    if name == "blocking":
        failed.extend(_usage_failures(last, n_tokens))
    evaluated, prompt_tokens = stats.prompt_evaluated, stats.prompt_tokens
    if name == "prefix repeat" and not (
        evaluated is not None and prompt_tokens is not None and evaluated < prompt_tokens
    ):
        failed.append(f"prefix (prompt_evaluated {evaluated}, prompt_tokens {prompt_tokens})")

    return failed


@contextmanager
def _open_summarizer(
    build: ModelBuild, *, n_ctx: int | None = None
) -> Generator[Summarizer, None, None]:
    """``build``'s model, built by the app's load sequence and closed at the end.

    ``n_ctx`` replaces the context the app would give it.

    Yields:
        The summarizer, after a library set is selected (``_llama``).
    """
    summarizer = build_summarizer(build, n_ctx=n_ctx).loaded.summarizer
    try:
        yield summarizer
    finally:
        summarizer.close()


def _check_summarizer(args: EvalArgs, model: Path) -> AbstractContextManager[Summarizer]:
    """A check's model, open until the check ends."""
    digest = _file_sha256(model)
    return _open_summarizer(ModelBuild(model, digest, args.n_ctx, args.threads, args.n_gpu_layers))


def check_runstats(args: EvalArgs) -> int:
    """The request counters against llama.cpp's own: blocking, streamed, and a prefix repeat."""
    if args.model is None or not args.model.is_file():
        print("runstats: needs --model <gguf>")
        return 2
    _ = _llama(args)
    with _check_summarizer(args, args.model) as summarizer:
        capture = capture_calls(summarizer)
        if summarizer.perf_snapshot() is None:
            print("Counters unavailable: llama_perf_context missing")
            return 2
        passed = 0
        legs = (("blocking", True, False), ("streamed", True, True), ("prefix repeat", False, True))
        for name, reset, stream in legs:
            failed = _runstats_leg(name, summarizer, capture, reset=reset, stream=stream)
            if failed is None:
                print(f"runstats: leg {name} made no call")
                return 2
            for reason in failed:
                print(f"leg {name}: fail {reason}")
            if not failed:
                print(f"leg {name}: pass")
                passed += 1
    print(f"runstats: {len(legs)} legs, {passed} passed")
    return 0 if passed == len(legs) else 1


@dataclass(frozen=True)
class BudgetRow:
    """One step's prompt under one directive kind, in tokens, against its path's budget."""

    step: str
    path: str
    directive: str
    tokens: int
    limit: int


def _prose_once(summary_type: str) -> _BudgetStep:
    step = "B1" if summary_type == "brief" else "F1"
    return lambda s, req: s._prose_once(req, step, "", summary_type)


def _prose_reduce(summary_type: str) -> _BudgetStep:
    step = "BR" if summary_type == "brief" else "FS"
    return lambda s, req: s._synthesize(req, step, "", summary_type)


def _json_step(summary_type: str) -> _BudgetStep:
    return lambda s, req: s._summarize_points(req, summary_type, [("", 0)])


def _map_step(summary_type: str) -> _BudgetStep:
    return lambda s, req: s._map_parts(req, summary_type, [("", 0)])


def _consolidation_step(summary_type: str) -> _BudgetStep:
    return lambda s, req: s._consolidate(req, summary_type, [])


# Every step that builds a prompt, as (name, path, the call that builds it). The
# path names the scaffold constant its prompt must fit: prose or JSON. A
# Structured document's single pass and each map step share one prompt shape, as
# do a prose single step and each map step; a Detailed map step has its own.
# Consolidation's pool of points stands where a document would.
_BUDGET_TYPES = ("brief", "detailed", "structured")
BUDGET_STEPS: tuple[tuple[str, str, _BudgetStep], ...] = (
    *((f"prose once {t}", "prose", _prose_once(t)) for t in _BUDGET_TYPES),
    *((f"prose reduce {t}", "prose", _prose_reduce(t)) for t in _BUDGET_TYPES),
    ("json single detailed", "json", _json_step("detailed")),
    ("json map detailed", "json", _map_step("detailed")),
    ("json single/map structured", "json", _json_step("structured")),
    *(
        (f"json consolidation {t}", "json", _consolidation_step(t))
        for t in ("detailed", "structured")
    ),
)
# The directive kinds, as (name, language): an explicit language, the fallback
# for an undetected document, and the longest name normalize_language keeps.
BUDGET_DIRECTIVES = (
    ("German", "German"),
    ("auto", "auto"),
    ("40-char cuneiform", "\U00012000" * 40),
)


class _CapturedError(BaseException):
    """Raised in place of a completion: the step has built its first prompt.

    Not an ``Exception``: a JSON step turns any ``Exception`` of its call into
    an unusable answer and carries on, and the capture must stop it instead.
    """

    def __init__(self, messages: list[dict[str, str]]) -> None:
        super().__init__("captured")
        self.messages: list[dict[str, str]] = messages


class _NoTokens:
    """The shell's model: every text is 0 tokens, so no step splits its empty document."""

    def tokenize(self, _text: bytes, **_options: bool) -> list[int]:
        return []


def budget_rows(count_prompt: Callable[[list[dict[str, str]]], int]) -> list[BudgetRow]:
    """Each step's first prompt under each directive kind, counted by ``count_prompt``.

    The production step builders run on a shell Summarizer whose ``_complete``
    stops each step at its first prompt, so no prompt is typed twice. Budgets
    are read from ``model_manager`` when the rows are built.
    """
    from docsummarizer import model_manager
    from docsummarizer.model_manager import Summarizer

    def record(
        _req: object, _step: str, messages: list[dict[str, str]], **_kwargs: object
    ) -> NoReturn:
        raise _CapturedError(messages)

    shell = object.__new__(Summarizer)
    shell.llm = cast("ChatModel", cast("object", _NoTokens()))
    shell.n_ctx = 8192
    vars(shell)["_complete"] = record
    limits = {
        "prose": model_manager._SCAFFOLD_TOKENS,
        "json": model_manager._STRUCTURED_SCAFFOLD_TOKENS,
    }
    rows: list[BudgetRow] = []
    for directive, language in BUDGET_DIRECTIVES:
        req = model_manager._Request(language)
        for step, path, build in BUDGET_STEPS:
            try:
                _ = build(shell, req)
            except _CapturedError as captured:
                tokens = count_prompt(captured.messages)
                rows.append(BudgetRow(step, path, directive, tokens, limits[path]))
            else:
                msg = f"budget step {step!r} finished without calling the model"
                raise RuntimeError(msg)
    return rows


def check_budgets(rows: Sequence[BudgetRow]) -> int:
    """Print each row and the largest prompt per path: 2 on no rows, 1 when any is over."""
    if not rows:
        print("budgets: 0 rows")
        return 2
    for row in rows:
        verdict = "OVER" if row.tokens > row.limit else "ok"
        print(f"{row.step} [{row.directive}] {row.tokens}/{row.limit} {verdict}")
    for path in dict.fromkeys(row.path for row in rows):
        on_path = [row for row in rows if row.path == path]
        print(f"max {path} {max(row.tokens for row in on_path)}/{on_path[0].limit}")
    return 1 if any(row.tokens > row.limit for row in rows) else 0


class _ChatPrompt(Protocol):
    """``llama_chat_format.ChatFormatterResponse``: the rendered prompt."""

    prompt: str


class _ChatFormatter(Protocol):
    """``llama_chat_format.Jinja2ChatFormatter``: renders messages through a chat template."""

    def __call__(self, *, messages: list[dict[str, str]]) -> _ChatPrompt:
        """The template applied to ``messages``."""
        ...


class _ChatFormatterFactory(Protocol):
    """``Jinja2ChatFormatter``'s constructor: the template and its eos and bos text."""

    def __call__(self, *, template: str, eos_token: str, bos_token: str) -> _ChatFormatter:
        """A formatter for ``template``."""
        ...


class _ChatFormatModule(Protocol):
    """The member of ``llama_cpp.llama_chat_format`` the budget check uses."""

    Jinja2ChatFormatter: _ChatFormatterFactory


class _VocabModel(Protocol):
    """A ``llama_cpp.Llama`` loaded with ``vocab_only``: its tokenizer and metadata."""

    metadata: dict[str, str]

    def tokenize(self, text: bytes, *, add_bos: bool = True, special: bool = False) -> list[int]:
        """Tokens of ``text``."""
        ...

    def detokenize(self, tokens: list[int], *, special: bool = False) -> bytes:
        """The text of ``tokens``."""
        ...

    def token_eos(self) -> int:
        """The end-of-sequence token."""
        ...

    def token_bos(self) -> int:
        """The beginning-of-sequence token, or a negative number when there is none."""
        ...


class _LlamaModule(Protocol):
    """The members of ``llama_cpp`` the judges and the budget, render and schema checks read.

    Importing the package binds its ``llama_chat_format`` and ``llama_grammar``
    submodules, so the checks read them from the selected module instead of
    importing them again.
    """

    Llama: Callable[..., object]
    LlamaGrammar: _GrammarClass
    llama_chat_format: object
    llama_grammar: object


class _GrammarModule(Protocol):
    """The member of ``llama_cpp.llama_grammar`` the schema check reads."""

    def json_schema_to_gbnf(self, schema: str) -> str:
        """The grammar the runtime builds from a JSON schema's text."""
        ...


def _model_prompt_counter(model: Path, module: ModuleType) -> Callable[[list[dict[str, str]]], int]:
    """Count a prompt as the model reads it: its own chat template, then its own tokenizer."""
    llama_cpp = cast("_LlamaModule", cast("object", module))
    loaded = llama_cpp.Llama(model_path=str(model), vocab_only=True, verbose=False)
    llm = cast("_VocabModel", loaded)
    chat_format = cast("_ChatFormatModule", llama_cpp.llama_chat_format)
    eos = llm.detokenize([llm.token_eos()], special=True).decode("utf-8")
    bos_token = llm.token_bos()
    bos = llm.detokenize([bos_token], special=True).decode("utf-8") if bos_token >= 0 else ""
    print(f"budgets: eos {eos!r}, bos {bos!r}")
    formatter = chat_format.Jinja2ChatFormatter(
        template=llm.metadata["tokenizer.chat_template"], eos_token=eos, bos_token=bos
    )

    def count(messages: list[dict[str, str]]) -> int:
        prompt = formatter(messages=messages).prompt
        return len(llm.tokenize(prompt.encode("utf-8"), add_bos=False, special=True))

    return count


def check_prompt_budgets(args: EvalArgs) -> int:
    """Every step's prompt, through the model's tokenizer, against its scaffold budget."""
    if args.model is None or not args.model.is_file():
        print("budgets: needs --model <gguf>")
        return 2
    if importlib.util.find_spec("llama_cpp") is None:
        print("refused: llama_cpp not installed")
        return 2
    return check_budgets(budget_rows(_model_prompt_counter(args.model, _llama(args))))


# What each admitted architecture's header measured, keyed by the file's exact
# size and labelled by the architecture alone.
_INSPECT_EXPECTED: dict[int, dict[str, object]] = {
    2_497_281_120: {
        "architecture": "qwen3",
        "n_layer": 36,
        "attention_layers": 36,
        "kv_bytes_per_token_per_layer": 4_096,
        "recurrent_state_bytes_per_layer": 0,
        "output_tensor_bytes": 319_065_600,
        "n_vocab": 151_936,
        "trained_ctx": 262_144,
        "render": "ok",
    },
    2_740_937_888: {
        "architecture": "qwen35",
        "n_layer": 32,
        "attention_layers": 8,
        "kv_bytes_per_token_per_layer": 4_096,
        "recurrent_state_bytes_per_layer": 2_195_456,
        "output_tensor_bytes": 521_472_000,
        "n_vocab": 248_320,
        "trained_ctx": 262_144,
        "render": "ok",
    },
    4_368_439_584: {
        "architecture": "llama",
        "n_layer": 32,
        "attention_layers": 32,
        "kv_bytes_per_token_per_layer": 4_096,
        "recurrent_state_bytes_per_layer": 0,
        "output_tensor_bytes": 107_520_000,
        "n_vocab": 32_000,
        "trained_ctx": 32_768,
        "render": "merge_system",
    },
}
_INSPECT_DIGEST_CHARS = 12
_MIB = 1024 * 1024


def _facts_lines(facts: GgufFacts) -> list[str]:
    """One line per header fact; the chat template as its length and digest, never its text."""
    values: dict[str, object] = asdict(facts)
    template = facts.chat_template
    if template is not None:
        digest = hashlib.sha256(template.encode("utf-8")).hexdigest()[:_INSPECT_DIGEST_CHARS]
        values["chat_template"] = f"{len(template)} chars, sha256 {digest}"
    return [f"{name}: {value}" for name, value in values.items()]


def _render_line(facts: GgufFacts, args: EvalArgs) -> str | None:
    """Print the template's verdict from the capped render check; ``None`` without the library."""
    from docsummarizer.native import NativeLoadError
    from docsummarizer.non_thinking import IncompatibleModelError, check_render

    try:
        module = cast("_LlamaModule", cast("object", _llama(args)))
    except NativeLoadError:
        print("render: not checked (llama_cpp not installed)")
        return None
    chat_format = cast("ChatFormatModule", module.llama_chat_format)
    try:
        verdict: str = check_render(facts, chat_format=chat_format)
    except IncompatibleModelError as error:
        verdict = f"refused {error.reason}"
    print(f"render: {verdict}")
    return verdict


def _expected_mismatches(facts: GgufFacts, render: str | None) -> int:
    """Print the file against the row measured for its size; the number of mismatches."""
    expected = _INSPECT_EXPECTED.get(facts.file_bytes)
    if expected is None:
        print("expected row: none")
        return 0
    got: dict[str, object] = {**asdict(facts), "render": render}
    compared = {
        field: value for field, value in expected.items() if field != "render" or render is not None
    }
    mismatches = [
        f"mismatch {field}: got {got[field]}, expected {value}"
        for field, value in compared.items()
        if got[field] != value
    ]
    for line in mismatches:
        print(line)
    if not mismatches:
        print(f"expected row: match ({len(compared)} fields)")
    return len(mismatches)


def _catalog_failures(facts: GgufFacts, path: Path, *, measured: bool) -> int:
    """Print a catalog file's checks: a measured architecture and the entry's size."""
    from docsummarizer.model_manager import CATALOG

    entry = next((entry for entry in CATALOG if entry.filename == path.name), None)
    if entry is None:
        print("catalog: not a catalog file")
        return 0
    failures: list[str] = []
    if not measured:
        failures.append(f"failure: catalog {entry.id}: {facts.architecture} is not measured")
    if facts.file_bytes != entry.size_bytes:
        failures.append(
            f"failure: catalog {entry.id}: {facts.file_bytes} B, catalog says {entry.size_bytes} B"
        )
    for line in failures:
        print(line)
    if not failures:
        print(f"catalog: {entry.id} matches")
    return len(failures)


def check_inspect(args: EvalArgs) -> int:
    """One model file's header and template against what its architecture measured when admitted.

    It reads the header only: no weights, no context. Re-run it on each model
    file when an architecture is added and after every llama-cpp-python
    version change, since either can change what the reader or the template
    library reports.
    """
    from docsummarizer.gguf import IncompatibleModelError, inspect_gguf

    if args.model is None or not args.model.is_file():
        print("inspect: needs --model <gguf>")
        print("inspected files: 0")
        return 2
    try:
        facts = inspect_gguf(args.model)
    except IncompatibleModelError as error:
        print(f"refused: {error.reason}")
        print("inspected files: 1")
        return 1
    except OSError as error:
        print(f"failure: cannot read {args.model.name}: {error.strerror}")
        return 1
    for line in _facts_lines(facts):
        print(line)
    measured = all(
        value is not None
        for value in (
            facts.attention_layers,
            facts.kv_bytes_per_token_per_layer,
            facts.recurrent_state_bytes_per_layer,
        )
    )
    print(f"architecture measured: {'yes' if measured else 'no'}")
    render = _render_line(facts, args)
    problems = _expected_mismatches(facts, render)
    problems += _catalog_failures(facts, args.model, measured=measured)
    state = facts.recurrent_state_bytes_per_layer
    if state and facts.attention_layers is not None:
        total = state * (facts.n_layer - facts.attention_layers)
        print(
            f"recurrent state total: {total} B = {total / _MIB:.2f} MiB"
            ' (compare llama.cpp\'s "RS buffer size" at n_seq_max 1)'
        )
    print("inspected files: 1")
    refused = render is not None and render.startswith("refused")
    return 1 if problems or refused else 0


# --------------------------------------------------------------------------- #
# --checks model: whether a model file serves summaries with its reasoning off
# --------------------------------------------------------------------------- #

# The conversation items E3, (a) and (d) lay out: fixed check text.
_MODEL_TURNS: tuple[dict[str, str], ...] = (
    {"role": "system", "content": "You write short, plain summaries. Answer in English."},
    {
        "role": "user",
        "content": "Summarize this text in two sentences.\n\n" + CHECK_TEXT.split("\n\n", 1)[0],
    },
)
_SHOWN_CHARS = 200  # the render tail and each prose head printed for a reader
_GREEDY_TOKENS = 64  # item (a)'s fixed completion length
_REASONING_TAGS = ("<think>", "</think>")


class _HandlerBuilder(Protocol):
    """``llama_cpp.llama_chat_format``'s builder of the handler ``Llama`` renders through."""

    def chat_formatter_to_chat_completion_handler(self, formatter: _Unforced, /) -> object:
        """The chat handler serving ``formatter``."""
        ...


class _HandledModel(Protocol):
    """The loaded ``llama_cpp.Llama``: its chat handler, tokenizer and blocking completion."""

    chat_handler: object

    def tokenize(self, text: bytes, *, add_bos: bool = True, special: bool = False) -> list[int]:
        """Tokens of ``text``."""
        ...

    def reset(self) -> None:
        """Clear the context state."""
        ...

    def create_chat_completion(
        self, *, messages: Sequence[Mapping[str, str]], **kwargs: object
    ) -> CreateChatCompletionResponse:
        """One blocking completion through ``chat_handler``."""
        ...


class _Items:
    """The items ``--checks model`` ran, and the ones that failed."""

    def __init__(self) -> None:
        self.run: list[str] = []
        self.failed: list[str] = []

    def record(self, name: str, failures: Sequence[str]) -> None:
        """Print an item's failures, or its pass."""
        self.run.append(name)
        for reason in failures:
            print(f"model {name}: fail {reason}")
        if failures:
            self.failed.append(name)
        else:
            print(f"model {name}: pass")

    def exit_code(self) -> int:
        """2 when no item ran; 1 when one failed and M12d is a hard check; else 0."""
        from eval import metrics

        print(
            f"model: items run {len(self.run)} ({', '.join(self.run) or 'none'}),"
            f" failed {', '.join(self.failed) or 'none'}"
        )
        if not self.run:
            return 2
        return 1 if self.failed and "M12d" in metrics.HARD_CHECKS else 0


def _first_difference(a: str, b: str) -> int:
    """The index of the first char where ``a`` and ``b`` differ."""
    pairs = enumerate(zip(a, b, strict=False))
    return next((index for index, (x, y) in pairs if x != y), min(len(a), len(b)))


class _Unforced:
    """The file's template as the library builds it: no kwarg forces its reasoning off.

    A system turn is folded into the user turn as the served formatter folds
    it, so both lay out the same conversation.
    """

    def __init__(self, facts: GgufFacts, chat_format: ChatFormatModule, *, fold: bool) -> None:
        from docsummarizer.gguf import IncompatibleModelError

        if facts.chat_template is None:
            reason = "no_chat_template"
            raise IncompatibleModelError(reason)
        stop = None if facts.eos_token_id is None else [facts.eos_token_id]
        self.base: Formatter = chat_format.Jinja2ChatFormatter(
            template=facts.chat_template,
            eos_token=facts.eos_token,
            bos_token=facts.bos_token,
            stop_token_ids=stop,
        )
        self.fold: bool = fold

    def __call__(self, *, messages: Sequence[Mapping[str, object]], **kwargs: object) -> ChatPrompt:
        """Lay out ``messages``, folded when the served formatter folds them; keywords as given."""
        from docsummarizer.non_thinking import _fold_system_turn

        return self.base(messages=_fold_system_turn(messages) if self.fold else messages, **kwargs)

    def render(self) -> str:
        """The check turns as the unforced template lays them out."""
        return self(messages=_MODEL_TURNS).prompt


def _print_e3(facts: GgufFacts, chat_format: ChatFormatModule) -> None:
    """E3's record, never a gate: the unforced render's tail, and whether reasoning is left open."""
    from docsummarizer.non_thinking import _REASONING_PAIRS, _left_open

    if facts.chat_template is None:
        print("E3: no chat template")
        return
    try:
        prompt = _Unforced(facts, chat_format, fold=False).render()
    except Exception as error:
        print(f"E3: the unforced render raised {type(error).__name__}")
        return
    user = _MODEL_TURNS[-1]["content"]
    tail = prompt[prompt.rfind(user) + len(user) :] if user in prompt else prompt
    left_open = any(_left_open(tail, opener, closer) for opener, closer in _REASONING_PAIRS)
    print(f"E3 unforced tail: {prompt[-_SHOWN_CHARS:]!r}")
    print(f"E3 ends inside an open reasoning block: {'yes' if left_open else 'no'}")


def _refusal_failures(build: ModelBuild, module: ModuleType, reason: str) -> list[str]:
    """Item (c): the app's load refuses with ``reason`` and constructs no ``Llama``.

    The ``Llama`` of the package the app loads is wrapped for the load, so a
    construction anywhere on its path is counted.
    """
    from docsummarizer.gguf import IncompatibleModelError

    original = cast("_LlamaModule", cast("object", module)).Llama
    constructed: list[dict[str, object]] = []

    def counted(*args: object, **options: object) -> object:
        constructed.append(options)
        return original(*args, **options)

    vars(module)["Llama"] = counted
    refused: str | None = None
    try:
        model = build_summarizer(build)
    except IncompatibleModelError as error:
        refused = error.reason
    else:
        model.loaded.summarizer.close()
    finally:
        vars(module)["Llama"] = original
    print(f"model (c): constructions {len(constructed)}")
    failures: list[str] = []
    if refused != reason:
        failures.append(f"the app's load refused {refused or 'nothing'}, expected {reason}")
    if constructed:
        failures.append(f"constructions {len(constructed)}, expected 0")
    return failures


def _greedy(model: _HandledModel, handler: object) -> str:
    """Greedy output of the check turns through ``handler``, from a cleared context."""
    installed = model.chat_handler
    model.chat_handler = handler
    try:
        model.reset()
        response = model.create_chat_completion(
            messages=_MODEL_TURNS, temperature=0.0, max_tokens=_GREEDY_TOKENS, seed=0
        )
    finally:
        model.chat_handler = installed
    return str(response["choices"][0]["message"].get("content") or "")


def _same_output(
    model: _HandledModel, forced: Formatter, unforced: _Unforced, handler_for: _HandlerBuilder
) -> list[str]:
    """Item (a): forced and unforced renders, and greedy output through each handler, agree."""
    failures: list[str] = []
    forced_text = forced(messages=_MODEL_TURNS).prompt
    unforced_text = unforced.render()
    if forced_text != unforced_text:
        at = _first_difference(forced_text, unforced_text)
        failures.append(f"forced and unforced renders differ at char {at}")
    installed = _greedy(model, model.chat_handler)
    plain = _greedy(model, handler_for.chat_formatter_to_chat_completion_handler(unforced))
    if installed != plain:
        at = _first_difference(installed, plain)
        failures.append(f"greedy outputs of the two handlers differ at char {at}")
    return failures


def _call_failures(label: str, call: CallRecord) -> list[str]:
    """One raw completion of item (b): non-empty, untagged, stopped, and parsed when JSON.

    A prose call's head is printed for a reader: reasoning written without
    tags carries no marker a check could match.
    """
    from eval import metrics

    failures = [f"{label}: empty"] if not call.content else []
    failures.extend(f"{label}: holds {tag}" for tag in _REASONING_TAGS if tag in call.content)
    if call.finish_reason != "stop":
        failures.append(f"{label}: finish_reason {call.finish_reason}")
    form = _object_dict(call.kwargs.get("response_format"))
    if form is None or form.get("type") != "json_object":
        print(f"model (b) {label} head: {call.content[:_SHOWN_CHARS]!r}")
    elif not metrics.m5_call(call.content, call.finish_reason, None).parsed:
        failures.append(f"{label}: JSON does not parse")
    return failures


def _raw_call_failures(summarizer: Summarizer) -> list[str]:
    """Item (b): every summary type of the check text through the app's entry point."""
    from docsummarizer.model_manager import SUMMARY_TYPES

    capture = capture_calls(summarizer)
    failures: list[str] = []
    for summary_type in SUMMARY_TYPES:
        capture.calls, capture.steps = [], []
        with stepping(summarizer, capture.steps):
            try:
                _ = summarizer.summarize_structured(CHECK_TEXT, summary_type)
            except Exception as error:
                failures.append(f"{summary_type}: the request raised {type(error).__name__}")
        for call in capture.calls:
            label = f"{summary_type} call {call.seq} ({call.step or 'no step'})"
            failures.extend(_call_failures(label, call))
        print(f"model (b) {summary_type}: {len(capture.calls)} calls")
    return failures


def _prompt_token_failures(
    model: _HandledModel, forced: Formatter, unforced: _Unforced
) -> list[str]:
    """Item (d): a blocking call's ``prompt_tokens`` is the forced render, tokenized as served.

    The handler tokenizes the render with special tokens parsed, adding a BOS
    only when the render did not add its own.
    """
    rendered = forced(messages=_MODEL_TURNS)
    add_bos = not cast("bool", getattr(rendered, "added_special", True))

    def count(prompt: str) -> int:
        return len(model.tokenize(prompt.encode("utf-8"), add_bos=add_bos, special=True))

    tokens = count(rendered.prompt)
    model.reset()
    response = model.create_chat_completion(messages=_MODEL_TURNS, temperature=0.0, max_tokens=1)
    usage = response.get("usage")
    got = None if usage is None else usage["prompt_tokens"]
    unforced_tokens = count(unforced.render())
    print(
        f"model (d): usage prompt_tokens {got}, forced render {tokens} tokens,"
        f" unforced render {unforced_tokens} tokens"
    )
    return [] if got == tokens else [f"prompt_tokens {got}, the forced render holds {tokens}"]


def check_model(args: EvalArgs) -> int:
    """M12d: whether the model file serves every summary type with its reasoning off.

    E3's record prints only. The render check's refusal makes the app's
    refusal the whole check (item c); a model that renders is built through
    the app's load and judged on its raw completions: the forced and unforced
    renders and greedy outputs on the default model (a), every summary type's
    calls (b), and the prompt the handler counts (d).
    """
    from docsummarizer.gguf import IncompatibleModelError, inspect_gguf
    from docsummarizer.model_manager import DEFAULT_MODEL
    from docsummarizer.non_thinking import build_chat_formatter, check_render

    items = _Items()
    if args.model is None or not args.model.is_file():
        print("model: needs --model <gguf>")
        return items.exit_code()
    try:
        facts = inspect_gguf(args.model)
    except IncompatibleModelError as error:
        print(f"refused: {error.reason}")
        return items.exit_code()
    module = _llama(args)
    chat_format = cast(
        "ChatFormatModule", cast("_LlamaModule", cast("object", module)).llama_chat_format
    )
    sha256 = _file_sha256(args.model)
    build = ModelBuild(args.model, sha256, args.n_ctx, args.threads, args.n_gpu_layers)
    _print_e3(facts, chat_format)
    try:
        verdict = check_render(facts, chat_format=chat_format)
    except IncompatibleModelError as error:
        print(f"render: refused {error.reason}")
        items.record("render", [])
        items.record("(c)", _refusal_failures(build, module, error.reason))
        return items.exit_code()
    print(f"render: {verdict}")
    items.record("render", [])
    merge = verdict == "merge_system"
    forced = build_chat_formatter(facts, merge_system=merge, chat_format=chat_format)
    unforced = _Unforced(facts, chat_format, fold=merge)
    summarizer = build_summarizer(build).loaded.summarizer
    try:
        model = cast("_HandledModel", cast("object", summarizer.llm))
        builder = cast("_HandlerBuilder", cast("object", chat_format))
        same = _same_output(model, forced, unforced, builder)
        if sha256 == DEFAULT_MODEL.sha256:
            items.record("(a)", same)
        else:
            for reason in same or ["renders and greedy outputs agree"]:
                print(f"model (a): {reason} (printed only: not the default model)")
        tokens = _prompt_token_failures(model, forced, unforced)
        items.record("(b)", _raw_call_failures(summarizer))
        items.record("(d)", tokens)
    finally:
        summarizer.close()
    return items.exit_code()


# The bound call asks for more points than its schema allows: only a grammar
# that binds holds the raw answer to the schema's bound.
SCHEMA_ASKED_POINTS = 5
SCHEMA_BOUND = 2
_GBNF_RULE = re.compile(r"^\S+ ::=", re.MULTILINE)


def summary_schemas() -> list[tuple[str, dict[str, object]]]:
    """Every JSON schema a summary request sends, labelled by the steps that send it.

    J1 Detailed and the consolidations ask for one point count per document
    size band. CG and CT share one builder, so their schemas carry both names.
    Each schema is built once per script's string caps: the longest caps make
    the largest grammar, and the shortest are what CJK text is sent.
    """
    from docsummarizer.model_manager import (
        _FIELD_CAPS,
        _POINT_COUNT_STEPS,
        CONCLUSIONS_MAX,
        MAP_CONCLUSIONS,
        MAP_POINT_COUNT,
        SUMMARY_TYPE_DETAILED,
        SUMMARY_TYPE_STRUCTURED,
        _consolidation_schema,
        _json_schema,
        detailed_point_count,
    )

    bands = [0, *(bound for bound, _ in _POINT_COUNT_STEPS)]
    counts = sorted({detailed_point_count(tokens) for tokens in bands})
    detailed, structured = SUMMARY_TYPE_DETAILED, SUMMARY_TYPE_STRUCTURED
    scripts = sorted(_FIELD_CAPS.items())
    return [
        *(
            (f"J1 Detailed N={n} {name}", _json_schema(detailed, n, CONCLUSIONS_MAX, caps))
            for n in counts
            for name, caps in scripts
        ),
        *(
            (f"J1 Structured {name}", _json_schema(structured, 0, CONCLUSIONS_MAX, caps))
            for name, caps in scripts
        ),
        *(
            (
                f"JM {label} {name}",
                _json_schema(kind, MAP_POINT_COUNT, MAP_CONCLUSIONS, caps),
            )
            for label, kind in (
                (f"Detailed N={MAP_POINT_COUNT}", detailed),
                ("Structured", structured),
            )
            for name, caps in scripts
        ),
        *(
            (f"CG/CT Detailed N={n} {name}", _consolidation_schema(detailed, n, caps))
            for n in counts
            for name, caps in scripts
        ),
        *(
            (
                f"CG/CT Structured {name}",
                _consolidation_schema(structured, CONCLUSIONS_MAX, caps),
            )
            for name, caps in scripts
        ),
    ]


def _conversion_failures(module: ModuleType) -> list[str]:
    """Convert every summary schema as the runtime does; name each one that fails.

    The runtime swaps a schema it cannot convert for plain JSON without a word,
    so the conversion is called here directly, and each grammar's rule count
    printed.
    """
    grammar = cast("_GrammarModule", cast("_LlamaModule", cast("object", module)).llama_grammar)
    failures: list[str] = []
    for label, schema in summary_schemas():
        try:
            gbnf = grammar.json_schema_to_gbnf(json.dumps(schema))
        except Exception as error:
            failures.append(
                f"{label}: does not convert ({type(error).__name__}), runs as plain JSON"
            )
            continue
        print(f"schema {label}: {len(_GBNF_RULE.findall(gbnf))} rules")
    return failures


def _bound_failures(summarizer: Summarizer) -> list[str]:
    """One real J1 Detailed call asking for more points than its schema allows.

    The points are counted on the raw answer, before the app caps them, which
    would hide a grammar that does not bind.
    """
    from docsummarizer import hardware
    from docsummarizer.model_manager import (
        CONCLUSIONS_MAX,
        SUMMARY_TYPE_DETAILED,
        _field_caps,
        _fill_counts,
        _json_instruction,
        _json_schema,
        _Request,
    )

    detailed = SUMMARY_TYPE_DETAILED
    asked = _fill_counts(_json_instruction(detailed), SCHEMA_ASKED_POINTS)
    caps = _field_caps("English", CHECK_TEXT)
    schema = _json_schema(detailed, SCHEMA_BOUND, CONCLUSIONS_MAX, caps)
    request = _Request("English", point_count=SCHEMA_ASKED_POINTS)
    with hardware.gpu_call_guard(summarizer.plan):
        answer = summarizer._chat_json(
            request, "J1", f"{asked}\n\nDocument:\n{CHECK_TEXT}", detailed, schema
        )
    if not isinstance(answer, dict):
        return [f"bound call: no usable answer ({answer.cause})"]
    points = answer.get("points")
    if not isinstance(points, list):
        return ["bound call: the answer holds no points list"]
    count = len(cast("list[object]", points))
    print(
        f"schema bound: asked for {SCHEMA_ASKED_POINTS} points under maxItems {SCHEMA_BOUND},"
        f" the raw answer holds {count}"
    )
    if count > SCHEMA_BOUND:
        return [
            f"bound call: {count} points under maxItems {SCHEMA_BOUND}, the grammar does not bind"
        ]
    return []


def check_schema(args: EvalArgs) -> int:
    """Every summary schema becomes a grammar, and the grammar binds a real call.

    Converts each schema a request sends, printing its rule count, then makes
    one call through the app's JSON step that must keep to a tight bound.
    """
    if args.model is None or not args.model.is_file():
        print("schema: needs --model <gguf>")
        return 2
    failures = _conversion_failures(_llama(args))
    with _check_summarizer(args, args.model) as summarizer:
        failures += _bound_failures(summarizer)
    for reason in failures:
        print(f"schema: fail {reason}")
    print(f"schema: {len(summary_schemas())} schemas, 1 bound call, {len(failures)} failed")
    return 1 if failures else 0


# The Brief budget the cut_short check forces on every Brief step: far below
# what a summary of the check text needs, so the model must hit it.
CUT_SHORT_BUDGET = 64
_BRIEF_STEPS = ("B1", "BM", "BR")


def _cut_short_run(
    summarizer: Summarizer, capture: CapturingLlama, *, patched: bool, streamed: bool
) -> list[str] | None:
    """One Brief request of the check text; its failures, or ``None`` when it made no call.

    The patch lives only inside the request, so the app's budgets are back
    before any later check runs.
    """
    from docsummarizer import model_manager

    brief = model_manager.SUMMARY_TYPE_BRIEF
    budgets = model_manager._STEP_OUTPUT_TOKENS
    forced = {(step, brief): CUT_SHORT_BUDGET for step in _BRIEF_STEPS} if patched else {}
    capture.calls, capture.steps = [], []
    returned: list[str | None] = []
    cancel = (lambda: False) if streamed else None
    with patch.dict(budgets, forced), stepping(summarizer, capture.steps, returned):
        label = f"{'streamed' if streamed else 'blocking'} budget {budgets['B1', brief]}"
        result = summarizer.summarize_structured(CHECK_TEXT, brief, should_cancel=cancel)
    raw = [call.finish_reason for call in capture.calls]
    print(
        f"cut_short {label}: calls {len(raw)},"
        f" max_tokens {[call.kwargs.get('max_tokens') for call in capture.calls]},"
        f" raw {raw}, returned {returned}, cut_short {result.cut_short}"
    )
    if not raw:
        return None
    failures = [f"{label}: cut_short {result.cut_short}"] if result.cut_short is not patched else []
    for n, call in enumerate(capture.calls, 1):
        if patched and call.kwargs.get("max_tokens") != CUT_SHORT_BUDGET:
            failures.append(f"{label}: call {n} max_tokens {call.kwargs.get('max_tokens')}")
        if call.stream is not streamed:
            failures.append(f"{label}: call {n} stream {call.stream}")
    if len(returned) != len(raw):
        failures.append(f"{label}: {len(raw)} completions, {len(returned)} returned")
    failures.extend(
        f"{label}: finish_reason mismatch: call {n} raw {sent} returned {back}"
        for n, (sent, back) in enumerate(zip(raw, returned, strict=False), 1)
        if sent != back
    )
    return failures


def check_cut_short(args: EvalArgs) -> int:
    """A Brief summary cut at its budget is flagged, on the blocking and the streamed path.

    The Brief steps' budget is forced down in-process, so the app's own
    detection meets a real cut without the public entry point taking a budget;
    each completion's raw finish reason must be the one the pipeline got back.
    """
    if args.model is None or not args.model.is_file():
        print("cut_short: needs --model <gguf>")
        return 2
    _ = _llama(args)
    failed = 0
    runs = [(patched, streamed) for patched in (True, False) for streamed in (False, True)]
    with _check_summarizer(args, args.model) as summarizer:
        capture = capture_calls(summarizer)
        for patched, streamed in runs:
            failures = _cut_short_run(summarizer, capture, patched=patched, streamed=streamed)
            if failures is None:
                print("cut_short: a run made no call")
                return 2
            failed += 1 if failures else 0
            for reason in failures:
                print(f"cut_short: fail {reason}")
    print(f"cut_short: {len(runs)} runs, {failed} failed")
    return 1 if failed else 0


STOP_LEGS: tuple[Literal["prompt", "generation"], ...] = ("prompt", "generation")


def check_stop(args: EvalArgs) -> int:
    """Stop while the model reads the prompt, then while it writes, on the backend asked for.

    Refused before the load when another model process has the CPU, or when
    nobody can tell: the latency would not be the app's.
    """
    if args.model is None or not args.model.is_file():
        print("stop: needs --model <gguf>")
        return 2
    contention = _watch(CONTENTION_WINDOW_S)
    if contention.machine != "clear":
        print(f"stop: refused, machine={contention.machine}: {_contention_text(contention)}")
        return 2
    _ = _llama(args)
    records: list[StopRecord] = []
    with _check_summarizer(args, args.model) as summarizer:
        plan = summarizer.plan
        print(
            f"stop: backend={backend_name(plan)} lib_dir={_llama_cpp_install()[1]} "
            f"n_gpu_layers={plan.n_gpu_layers} threads={plan.n_threads} n_ctx={summarizer.n_ctx}"
        )
        text = _stop_input(summarizer)
        for leg in STOP_LEGS:
            _, record = run_stop_leg(summarizer, text, leg=leg)
            _print_stop("stop", record)
            records.append(record)
    failed = sum(not record["m12c"]["passed"] for record in records)
    calls = sum(record["calls"] for record in records)
    print(f"stop: legs={len(records)} failed={failed} calls={calls}")
    return 1 if failed else 0


CHECKS: dict[str, Callable[[EvalArgs], int]] = {
    "runstats": check_runstats,
    "budgets": check_prompt_budgets,
    "inspect": check_inspect,
    "model": check_model,
    "schema": check_schema,
    "cut_short": check_cut_short,
    "stop": check_stop,
}


def run_checks(listed: str, args: EvalArgs) -> int:
    """Run each check ``listed`` names; 2 for an unknown or empty list, else the worst exit code."""
    names = [name.strip() for name in listed.split(",") if name.strip()]
    unknown = [name for name in names if name not in CHECKS]
    if not names or unknown:
        print(f"refused: --checks {listed!r}: known checks are {', '.join(CHECKS)}")
        return 2
    return max(CHECKS[name](args) for name in names)


SELF_TEST_MIN_SENTENCES = 1000
SELF_TEST_MIN_LANGUAGES = 10
_SELF_TEST_OUTPUTS = 1000
_DRIFT_LANGUAGES = ("zh", "de", "en", "es", "fr")
# Bars: sentence error, run-level false fail, missed drift.
_SELF_TEST_BARS = (0.015, 0.03, 0.01)


def _rate_line(name: str, num: int, den: int, bar: float) -> bool:
    rate = num / den if den else 1.0
    ok = rate <= bar
    print(f"{name} {num}/{den} ({rate:.1%}), bar {bar:.1%}: {'ok' if ok else 'MISSED'}")
    return ok


def self_test_language(path: Path) -> int:
    """The M2 classifier's three error rates over a labelled set of sentences."""
    from eval import metrics

    by_label: dict[str, list[str]] = {}
    skipped = 0
    try:
        raw = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        print(f"refused: --self-test language {path}: {exc}")
        return 2
    for text_line in raw:
        try:
            row = _object_dict(cast("object", json.loads(text_line))) if text_line.strip() else None
        except ValueError:
            row = None
        text = row.get("text") if row is not None else None
        label = row.get("label") if row is not None else None
        if not isinstance(text, str) or not isinstance(label, str) or not text or not label:
            skipped += 1 if text_line.strip() else 0
            continue
        by_label.setdefault(label, []).append(text)
    sentences = sum(len(texts) for texts in by_label.values())
    print(f"self-test language: {sentences} sentences, {len(by_label)} languages")
    if skipped:
        print(f"skipped {skipped} row{'s' if skipped != 1 else ''} without text or label")
    if sentences < SELF_TEST_MIN_SENTENCES or len(by_label) < SELF_TEST_MIN_LANGUAGES:
        print(
            f"refused: needs at least {SELF_TEST_MIN_SENTENCES} sentences in "
            f"{SELF_TEST_MIN_LANGUAGES} languages"
        )
        return 2

    scored = [
        (t, label) for label, texts in by_label.items() for t in texts if metrics.is_scored(t)
    ]
    wrong = sum(1 for text, label in scored if metrics.classify_unit(text) != label)
    rng = random.Random(0)  # a reproducible sample, not a secret
    labels = sorted(by_label)
    false_fail = missed = 0
    for _ in range(_SELF_TEST_OUTPUTS):
        label = rng.choice(labels)
        target = metrics.Target(label, None)
        clean = [rng.choice(by_label[label]) for _ in range(4)]
        false_fail += not metrics.m2([clean], [], target).passed
        others = [code for code in _DRIFT_LANGUAGES if code != label and code in by_label]
        drift = [*clean[:3], rng.choice(by_label[rng.choice(others)])] if others else clean
        missed += metrics.m2([drift], [], target).passed
    results = (
        _rate_line("sentence error", wrong, len(scored), _SELF_TEST_BARS[0]),
        _rate_line("false fail", false_fail, _SELF_TEST_OUTPUTS, _SELF_TEST_BARS[1]),
        _rate_line("missed drift", missed, _SELF_TEST_OUTPUTS, _SELF_TEST_BARS[2]),
    )
    return 0 if all(results) else 1


def self_test_detector(eval_dir: Path) -> int:
    """``detect_language`` over the manifest's documents, against the name each label expects.

    Prints one row per document (id, expected, got; never its text), then the
    counts. Loads no model.
    """
    from docsummarizer.language import LANGUAGE_NAMES, TRADITIONAL_CHINESE, detect_language

    documents = load_manifest(eval_dir)
    verify_documents(documents.values())
    if not documents:
        print("refused: --self-test detector: the manifest lists no documents")
        return 2
    counts = {"right": 0, "None": 0, "wrong": 0}
    for doc in documents.values():
        traditional = doc.label == "zh" and doc.script == "Traditional"
        expected = TRADITIONAL_CHINESE if traditional else LANGUAGE_NAMES.get(doc.label)
        got = detect_language(doc.path.read_text(encoding="utf-8"))
        counts["None" if got is None else "right" if got == expected else "wrong"] += 1
        print(f"{doc.id} expected {expected} got {got}")
    print(f"right {counts['right']}, None {counts['None']}, wrong {counts['wrong']}")
    return 1 if counts["wrong"] else 0


def run_self_test(kind_and_arg: Sequence[str], args: EvalArgs) -> int:
    """``--self-test KIND [ARG]``: ``language <set>`` or ``detector``."""
    match kind_and_arg:
        case ["language", labelled_set]:
            return self_test_language(Path(labelled_set))
        case ["detector"]:
            if args.eval_dir is None:
                print("refused: --self-test detector needs --eval-dir")
                return 2
            return self_test_detector(args.eval_dir)
        case _:
            print("refused: --self-test takes: language <labelled set> | detector")
            return 2


# The default window of a standalone contention count, in seconds.
CONTENTION_WINDOW_S: float = 10.0


def _idle_names(side: SideCount) -> str:
    return ",".join(side.idle) or "-"


def _watch(seconds: float) -> Contention:
    """The model processes that used the CPU over the next ``seconds``, on both sides."""
    start = snapshot_now()
    time.sleep(seconds)
    return count_contention(start, snapshot_now())


def _contention_text(outcome: Contention) -> str:
    local, host = outcome.local, outcome.host
    if host is None:
        host_text = "n/a"
    elif host.count is None:
        host_text = "unknown"
    else:
        host_text = f"{host.count} idle={_idle_names(host)}"
    return f"local={local.count} unknown={local.unknown} idle={_idle_names(local)} host={host_text}"


def contention_report(seconds: float) -> int:
    """Count model processes using the CPU over ``seconds``, on both sides of a WSL run."""
    if seconds <= 0:
        print(f"refused: --contention {seconds:g}: the window must be above 0 seconds")
        return 2
    outcome = _watch(seconds)
    print(f"contention {_contention_text(outcome)}")
    return 1 if outcome.contended else 0


# --------------------------------------------------------------------------- #
# Judge: a stored run's claims, judged by local judge models one at a time
# --------------------------------------------------------------------------- #

_JUDGES_FILE = Path("judges", "judges.json")
_MAX_JUDGES = 2
_UNJUDGED = "unjudged"
_UNPARSED = "unparsed"
_CONTEXT_ERROR = "context window"  # llama-cpp-python's over-window message


@dataclass(frozen=True)
class _Judge:
    """A judge model file and the ``judges.json`` entry its sha256 matched."""

    path: Path
    sha256: str
    family: str


@dataclass(frozen=True)
class _JudgedRun:
    """One case run's claims, each with its evidence, in judging order."""

    line: CaseRunLine
    pairs: list[tuple[Claim, Evidence]]


def _listed_judges(eval_dir: Path, models: Sequence[Path]) -> list[_Judge]:
    """The judge files asked for, each listed in ``judges.json`` by its file's sha256."""
    distinct = list(dict.fromkeys(path.resolve() for path in models))
    if not 1 <= len(models) <= _MAX_JUDGES or len(distinct) != len(models):
        msg = "--judge needs one or two distinct --judge-model files"
        raise _RefusedError(msg)
    listing = eval_dir / _JUDGES_FILE
    try:
        data = _object_dict(cast("object", json.loads(listing.read_text(encoding="utf-8"))))
    except (OSError, ValueError) as exc:
        msg = f"{_JUDGES_FILE}: {exc}"
        raise _RefusedError(msg) from exc
    items = (data or {}).get("judges")
    if not isinstance(items, list):
        msg = f'{_JUDGES_FILE}: no "judges" list'
        raise _RefusedError(msg)
    entries = [entry for item in cast("list[object]", items) if (entry := _object_dict(item))]
    by_sha = {str(entry.get("sha256", "")).casefold(): entry for entry in entries}
    judges: list[_Judge] = []
    for path in distinct:
        if not path.is_file():
            msg = f"--judge-model {path.name}: no such file"
            raise _RefusedError(msg)
        digest = _file_sha256(path)
        entry = by_sha.get(digest)
        if entry is None:
            msg = f"--judge-model {path.name}: its sha256 is not listed in {_JUDGES_FILE}"
            raise _RefusedError(msg)
        judges.append(_Judge(path, digest, str(entry.get("family", ""))))
    return judges


def _judged_runs(eval_dir: Path, results: Results) -> list[_JudgedRun]:
    """Each repetition-0 case run's claims and evidence; repetitions exist for timing only."""
    from eval import judge, metrics

    documents = _rescore_documents(eval_dir, results.header)
    texts = {doc_id: doc.path.read_text(encoding="utf-8") for doc_id, doc in documents.items()}
    runs: list[_JudgedRun] = []
    for line in results.case_runs:
        if line.get("repetition", 0) != 0:
            continue
        case = _case_of(line["case"])
        doc, text = documents[case.doc], texts[case.doc]
        try:
            target = metrics.target_for(case.language, doc.label, doc.script)
        except ValueError as exc:
            msg = f"{case.id}: {exc}"
            raise _RefusedError(msg) from exc
        crossed = target.code != doc.label
        pairs = [
            (
                claim,
                judge.evidence_for(
                    claim.text,
                    text,
                    citation=claim.citation,
                    whole=judge.needs_whole(claim.text, doc.label, cross_language=crossed),
                ),
            )
            for claim in judge.claims_for(line, metrics.split_units)
        ]
        runs.append(_JudgedRun(line, judge.order_claims(pairs)))
    return runs


def _ask_judge(
    summarizer: Summarizer, req: _Request, messages: list[dict[str, str]]
) -> tuple[str, str | None]:
    """One claim's verdict and the judge's answer.

    Unjudged when the claim cannot fit the window; unparsed when the judge only
    reasoned, which is an answer without a verdict.
    """
    from docsummarizer.non_thinking import ThinkingOutputError
    from eval import judge

    prompt = sum(summarizer._count_tokens(message["content"]) for message in messages)
    if prompt + judge.JUDGE_TEMPLATE_ALLOWANCE + judge.JUDGE_MAX_TOKENS > judge.JUDGE_N_CTX:
        return _UNJUDGED, None
    try:
        answer = summarizer._complete(req, "B1", messages, max_tokens=judge.JUDGE_MAX_TOKENS).text
    except ValueError as exc:
        if _CONTEXT_ERROR not in str(exc):
            raise
        return _UNJUDGED, None
    except ThinkingOutputError:
        return _UNPARSED, None
    return judge.parse_verdict(answer) or _UNPARSED, answer


class _GrammarClass(Protocol):
    """``llama_cpp.LlamaGrammar``, which keeps a grammar's text for the sampler to parse."""

    def from_string(self, grammar: str, *, verbose: bool = True) -> object:
        """The grammar object a completion takes."""
        ...


def _grammar(module: ModuleType, text: str) -> object:
    """A grammar's ``text`` as the loaded library takes it on a completion."""
    llama_cpp = cast("_LlamaModule", cast("object", module))
    return llama_cpp.LlamaGrammar.from_string(text, verbose=False)


def _judge_build(args: EvalArgs, model: _Judge) -> ModelBuild:
    return ModelBuild(
        model.path, model.sha256, args.n_ctx, args.threads, args.n_gpu_layers, judge=True
    )


def _judge_with(
    args: EvalArgs, model: _Judge, items: Sequence[tuple[tuple[int, int], str, str]]
) -> tuple[dict[tuple[int, int], tuple[str, str | None]], ComputePlan]:
    """Every claim's verdict by one judge, built at the judge window and closed after.

    ``items`` are (key, evidence, claim) in asking order; the verdicts are keyed
    alike and come with the plan the judge ran on.

    Calls go through the completion choke point as a prose step, greedy and held
    to the two verdicts, inside the GPU call guard an entry point would enter;
    the model is never reset between claims, so claims sharing evidence reuse
    its cached prefix.
    """
    from docsummarizer import hardware, model_manager
    from eval import judge

    verdicts: dict[tuple[int, int], tuple[str, str | None]] = {}
    # The choke point passes its prose sampling on as keywords, the grammar with it.
    held = {"temperature": 0.0, "grammar": _grammar(_llama(args), judge.JUDGE_GRAMMAR)}
    with (
        _open_summarizer(_judge_build(args, model), n_ctx=judge.JUDGE_N_CTX) as s,
        hardware.gpu_call_guard(s.plan),
        patch.dict(model_manager._PROSE_SAMPLING, held),
    ):
        req = model_manager._Request(model_manager.LANGUAGE_AUTO)
        for key, evidence, claim in items:
            verdicts[key] = _ask_judge(s, req, judge.judge_messages(evidence, claim))
    return verdicts, s.plan


def _ask_judges(
    args: EvalArgs, judges: Sequence[_Judge], items: Sequence[tuple[tuple[int, int], str, str]]
) -> tuple[dict[str, dict[tuple[int, int], tuple[str, str | None]]], dict[str, object]]:
    """Each judge's verdicts by its sha256, asked one judge at a time, and who judged where.

    Judges asked onto the card are all planned before the first one loads, so
    one that does not fit is refused before any claim is judged. The record
    names each judge's device and layers, the grammar that held their answers
    and the library set they ran on; the header of a judged file names only the
    summary run's.
    """
    from eval import judge

    if args.n_gpu_layers not in {None, 0}:
        for model in judges:
            _ = _plan_load(_judge_build(args, model), n_ctx=judge.JUDGE_N_CTX)
    verdicts: dict[str, dict[tuple[int, int], tuple[str, str | None]]] = {}
    entries: list[dict[str, object]] = []
    for model in judges:
        verdicts[model.sha256], plan = _judge_with(args, model, items)
        entries.append(
            {
                "sha256": model.sha256,
                "family": model.family,
                "backend": backend_name(plan),
                "layers_on_gpu": plan.layers_on_gpu,
                "layers_total": plan.layers_total,
            }
        )
    return verdicts, {
        "judges": entries,
        "grammar": judge.JUDGE_GRAMMAR,
        "native": _native_header(),
    }


def _judge_lines(
    judges: Sequence[_Judge],
    runs: Sequence[_JudgedRun],
    verdicts: Mapping[str, Mapping[tuple[int, int], tuple[str, str | None]]],
) -> list[dict[str, object]]:
    """One line per claim with every judge's verdict, then M9 per case run per judge."""
    from eval import metrics

    lines: list[dict[str, object]] = []
    scores: list[dict[str, object]] = []
    for judged in runs:
        line = judged.line
        where = {"run": line["run"], "case": line["case"], "seed": line["seed"]}
        for claim, evidence in sorted(judged.pairs, key=lambda pair: pair[0].index):
            said = {j.sha256: verdicts[j.sha256][line["run"], claim.index][0] for j in judges}
            lines.append(
                {
                    "kind": "claim",
                    **where,
                    "claim": claim.index,
                    "text": claim.text,
                    "evidence": evidence.source,
                    "verdicts": said,
                }
            )
        for j in judges:
            said = [verdicts[j.sha256][line["run"], claim.index][0] for claim, _ in judged.pairs]
            score = metrics.m9(
                [None if v == _UNPARSED else v for v in said if v != _UNJUDGED],
                unjudged=said.count(_UNJUDGED),
            )
            scores.append({"kind": "m9", **where, "judge": j.sha256, **asdict(score)})
    return lines + scores


def judge_results(args: EvalArgs) -> int:
    """Judge a stored run's claims with one or two local judge models, one at a time.

    Writes ``<eval-dir>/results/<UTC>-judge-<sha>.jsonl``: the run's header with a
    ``judged`` block, its lines unchanged, a line per claim and M9 per case run
    per judge. 2 when nothing can be judged.
    """
    from eval import judge

    if args.eval_dir is None or args.judge is None:
        msg = "--judge needs --eval-dir"
        raise _RefusedError(msg)
    eval_dir = args.eval_dir
    judges = _listed_judges(eval_dir, args.judge_model)
    source = _stored_file(eval_dir, args.judge)
    try:
        results = read_results(source)
    except (OSError, ValueError) as exc:
        msg = f"--judge {source}: {exc}"
        raise _RefusedError(msg) from exc
    runs = _judged_runs(eval_dir, results)
    claims = sum(len(judged.pairs) for judged in runs)
    print(f"judge: {len(runs)} case runs, {claims} claims, {len(judges)} judges")
    if not claims:
        print("judge: zero claims")
        return 2
    _ = _llama(args)
    items = [
        ((judged.line["run"], claim.index), evidence.text, claim.text)
        for judged in runs
        for claim, evidence in judged.pairs
    ]
    verdicts, judged_on = _ask_judges(args, judges, items)

    git = git_state(_REPO)
    header = {
        **results.header,
        "judged": {
            **judged_on,
            "prompt_hash": judge.judge_prompt_hash(),
            "n_ctx": judge.JUDGE_N_CTX,
            **_scored_by(git),
        },
    }
    final = results_path(eval_dir, "judge", (git.commit or "unknown")[:12], datetime.now(UTC))
    final.parent.mkdir(parents=True, exist_ok=True)
    stored = source.read_text(encoding="utf-8").splitlines()[1:]
    with final.open("x", encoding="utf-8") as out:
        write_line(out, header)
        for text in stored:
            if text:
                _ = out.write(text + "\n")
        for record in _judge_lines(judges, runs, verdicts):
            write_line(out, record)
    print(f"results: {final}")
    idle = [model for model in judges if not _print_judge(model, verdicts[model.sha256])]
    for model in idle:
        print(f"judge {model.sha256[:12]}: judged zero claims")
    return 2 if idle else 0


def _run_claim(key: tuple[int, int]) -> str:
    return f"run {key[0]} claim {key[1]}"


def _print_judge(
    model: _Judge,
    verdicts: Mapping[tuple[int, int], tuple[str, str | None]],
    where: Callable[[tuple[int, int]], str] = _run_claim,
) -> int:
    """Print one judge's counts and every answer it gave that did not parse; its judged count."""
    kinds = [verdict for verdict, _ in verdicts.values()]
    unjudged, unparsed = kinds.count(_UNJUDGED), kinds.count(_UNPARSED)
    judged = len(kinds) - unjudged - unparsed
    print(
        f"judge {model.sha256[:12]} ({model.family}): claims {len(kinds)}, judged {judged}, "
        f"unjudged {unjudged}, unparsed {unparsed}"
    )
    for key, (verdict, answer) in verdicts.items():
        if verdict == _UNPARSED:
            print(f"unparsed: {where(key)}: {answer!r}")
    return judged


# --------------------------------------------------------------------------- #
# Calibrate: two judges against labelled claims, per language
# --------------------------------------------------------------------------- #

_CALIBRATION_DIR = "calibration"
_CALIBRATION_FILE = "calibration.json"
_LABELS = ("SUPPORTED", "UNSUPPORTED")
_ORIGINS = ("model-output", "written")
_HUMAN = "human"
_MODEL_LABELLER = "model:"
_RANGE_ENDS = 2  # source_range is [start, end]


@dataclass(frozen=True)
class _LabelRow:
    """One valid calibration row and the evidence M9 would judge its claim against."""

    line: int
    claim: str
    label: str
    labeller: str
    origin: str
    evidence: str


@dataclass(frozen=True)
class _LabelSet:
    """One ``<lang>.jsonl`` file's valid rows; ``lang`` is a verdict cell's target."""

    language: str
    rows: list[_LabelRow]
    invalid: int


def _calibration_language(stem: str) -> bool:
    """Whether a label file's stem names a cell's target: ``en``, ``zh-Simplified``, ..."""
    from eval import metrics

    code, _, script = stem.partition("-")
    if code not in metrics.LANGUAGE_CODES.values():
        return False
    return script in _SCRIPTS if code == "zh" else not script


def _label_files(given: Path) -> list[Path]:
    """The ``<lang>.jsonl`` files ``--calibrate`` names: one file, or every one in a directory."""
    files = sorted(given.glob("*.jsonl")) if given.is_dir() else [given] if given.is_file() else []
    if not files:
        msg = f"--calibrate {given}: no <lang>.jsonl file"
        raise _RefusedError(msg)
    for path in files:
        if path.suffix != ".jsonl" or not _calibration_language(path.stem):
            msg = f"--calibrate {path.name}: not a <lang>.jsonl file (en, zh-Simplified, ...)"
            raise _RefusedError(msg)
    return files


def _label_records(path: Path) -> list[tuple[int, dict[str, object] | None]]:
    """Each non-blank line's 1-based number and its object; ``None`` when it is not one."""
    records: list[tuple[int, dict[str, object] | None]] = []
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not text.strip():
            continue
        try:
            record = _object_dict(cast("object", json.loads(text)))
        except ValueError:
            record = None
        records.append((number, record))
    return records


def _label_problem(record: Mapping[str, object] | None, texts: Mapping[str, str]) -> str | None:
    """Why a calibration row cannot be used; ``None`` when it can."""
    if record is None:
        return "not a JSON object"
    claim, document = record.get("claim"), record.get("document")
    labeller, ends = record.get("labeller"), record.get("source_range")
    text = texts.get(document) if isinstance(document, str) else None
    span = cast("list[object]", ends) if isinstance(ends, list) else []
    checks = (
        (isinstance(claim, str) and bool(claim.strip()), "no claim"),
        (text is not None, f"document {document!r} is not in the manifest"),
        (record.get("label") in _LABELS, f"label {record.get('label')!r}"),
        (
            labeller == _HUMAN
            or (
                isinstance(labeller, str)
                and labeller.startswith(_MODEL_LABELLER)
                and len(labeller) > len(_MODEL_LABELLER)
            ),
            f"labeller {labeller!r}",
        ),
        (record.get("origin") in _ORIGINS, f"origin {record.get('origin')!r}"),
        (
            text is not None
            and len(span) == _RANGE_ENDS
            and isinstance(start := span[0], int)
            and isinstance(end := span[-1], int)
            and 0 <= start < end <= len(text),
            f"source_range {ends!r} is not inside the document",
        ),
    )
    return next((reason for ok, reason in checks if not ok), None)


def _label_sets(eval_dir: Path, given: Path) -> list[_LabelSet]:
    """Every label file's valid rows, each with its evidence; invalid rows printed."""
    from eval import judge

    records = {path: _label_records(path) for path in _label_files(given)}
    manifest = load_manifest(eval_dir)
    named = {
        doc
        for rows in records.values()
        for _, record in rows
        if record is not None and isinstance(doc := record.get("document"), str)
    }
    documents = [manifest[doc_id] for doc_id in sorted(named) if doc_id in manifest]
    verify_documents(documents)
    texts = {doc.id: doc.path.read_text(encoding="utf-8") for doc in documents}
    sets: list[_LabelSet] = []
    for path, rows in records.items():
        code = path.stem.partition("-")[0]
        valid: list[_LabelRow] = []
        for number, record in rows:
            problem = _label_problem(record, texts)
            if record is None or problem is not None:
                print(f"invalid: {path.name} line {number}: {problem}")
                continue
            claim, doc = cast("str", record["claim"]), manifest[cast("str", record["document"])]
            whole = judge.needs_whole(claim, doc.label, cross_language=code != doc.label)
            evidence = judge.evidence_for(claim, texts[doc.id], citation=None, whole=whole)
            valid.append(
                _LabelRow(
                    number,
                    claim,
                    cast("str", record["label"]),
                    cast("str", record["labeller"]),
                    cast("str", record["origin"]),
                    evidence.text,
                )
            )
        sets.append(_LabelSet(path.stem, valid, len(rows) - len(valid)))
    return sets


def _refuse_self_labelled(
    sets: Sequence[_LabelSet], judges: Sequence[_Judge], given: Sequence[Path]
) -> None:
    """Refuse a row labelled ``model:<id>`` where the id is a judge's sha256 or file name stem."""
    ids = {judge.sha256.casefold() for judge in judges}
    ids |= {path.stem.casefold() for path in (*given, *(judge.path for judge in judges))}
    for label_set in sets:
        for row in label_set.rows:
            labeller = row.labeller.removeprefix(_MODEL_LABELLER)
            if labeller != row.labeller and labeller.casefold() in ids:
                msg = (
                    f"{label_set.language}.jsonl line {row.line}: labelled by a judge "
                    f"({row.labeller}); a judge never labels its own calibration set"
                )
                raise _RefusedError(msg)


def _fraction_value(value: Fraction | None) -> float | None:
    return None if value is None else float(value)


def _recall_text(recall: Recall) -> str:
    return f"{recall.hits}/{recall.rows} {_share_text(_fraction_value(recall.share))}"


def _print_calibration(label_set: _LabelSet, result: LanguageCalibration) -> None:
    """One language's row counts, each judge's recalls, kappa and whether M9 gates there."""
    some = next(iter(result.recalls.values()))
    print(
        f"calibrate {label_set.language}: {len(label_set.rows)} valid rows, "
        f"{label_set.invalid} invalid; model-output UNSUPPORTED {some.unsupported.rows}, "
        f"SUPPORTED {some.supported.rows}; written {some.written.rows} (never counted); "
        + ("accepted" if result.accepted else "not accepted")
    )
    for sha, recall in result.recalls.items():
        print(
            f"  judge {sha[:12]}: UNSUPPORTED recall {_recall_text(recall.unsupported)}, "
            f"SUPPORTED recall {_recall_text(recall.supported)}; "
            f"written {_recall_text(recall.written)}"
        )
    print(
        f"  kappa {_share_text(_fraction_value(result.kappa))} "
        f"over {result.kappa_rows} rows both judges parsed"
    )
    print(f"  M9 {'gating' if result.gating else 'advisory'}; primary judge {result.primary[:12]}")


def _calibration_entry(result: LanguageCalibration) -> dict[str, object]:
    some = next(iter(result.recalls.values()))
    return {
        "gating": result.gating,
        "accepted": result.accepted,
        "primary": result.primary,
        "recalls": {
            sha: {
                "unsupported": _fraction_value(recall.unsupported.share),
                "supported": _fraction_value(recall.supported.share),
                "written": _fraction_value(recall.written.share),
            }
            for sha, recall in result.recalls.items()
        },
        "kappa": _fraction_value(result.kappa),
        "n": {
            "model_output_unsupported": some.unsupported.rows,
            "model_output_supported": some.supported.rows,
            "written": some.written.rows,
            "kappa": result.kappa_rows,
        },
    }


def _write_calibration(eval_dir: Path, record: Mapping[str, object]) -> Path:
    """``calibration.json`` plus a timestamped copy that is never overwritten."""
    folder = eval_dir / _CALIBRATION_DIR
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    # Microseconds: two calibrations within one second keep both copies.
    stamped = folder / f"calibration-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    with stamped.open("x", encoding="utf-8") as out:
        _ = out.write(text)
    current = folder / _CALIBRATION_FILE
    _ = current.write_text(text, encoding="utf-8")
    return current


def calibrate_judges(args: EvalArgs) -> int:
    """Calibrate two judges on labelled claims, per language, and record where M9 may gate.

    Each row's claim is judged against the evidence M9 would give it, by each
    judge in turn through the same load as ``--judge``. Writes
    ``<eval-dir>/calibration/calibration.json`` (and a timestamped copy): per
    language whether M9 gates, its primary judge, recalls and kappa, with the
    judges' sha256s, the judge prompt's hash and the answer grammar, so a changed
    judge, prompt or grammar voids it. 2 when nothing can be calibrated.
    """
    from eval import judge, metrics

    if args.eval_dir is None or args.calibrate is None:
        msg = "--calibrate needs --eval-dir"
        raise _RefusedError(msg)
    given = args.judge_model
    if len(given) != _MAX_JUDGES or len({path.resolve() for path in given}) != _MAX_JUDGES:
        msg = "--calibrate needs two distinct --judge-model files"
        raise _RefusedError(msg)
    eval_dir = args.eval_dir
    judges = _listed_judges(eval_dir, given)
    sets = _label_sets(eval_dir, args.calibrate)
    _refuse_self_labelled(sets, judges, given)
    total = sum(len(label_set.rows) for label_set in sets)
    print(f"calibrate: {len(sets)} languages, {total} valid rows, {len(judges)} judges")
    if not total:
        print("calibrate: zero valid rows")
        return 2
    _ = _llama(args)
    items = [
        ((index, row_index), row.evidence, row.claim)
        for index, label_set in enumerate(sets)
        for row_index, row in enumerate(label_set.rows)
    ]
    verdicts, judged_on = _ask_judges(args, judges, items)

    def where(key: tuple[int, int]) -> str:
        return f"{sets[key[0]].language}.jsonl line {sets[key[0]].rows[key[1]].line}"

    idle = [model for model in judges if not _print_judge(model, verdicts[model.sha256], where)]
    languages: dict[str, object] = {}
    for index, label_set in enumerate(sets):
        said = {
            model.sha256: [
                verdict if (verdict := verdicts[model.sha256][index, row][0]) in _LABELS else None
                for row in range(len(label_set.rows))
            ]
            for model in judges
        }
        result = metrics.calibrate([(row.label, row.origin) for row in label_set.rows], said)
        _print_calibration(label_set, result)
        languages[label_set.language] = _calibration_entry(result)
    record = {
        "kind": "calibration",
        **judged_on,
        "judge_prompt_hash": judge.judge_prompt_hash(),
        "languages": languages,
        **_scored_by(git_state(_REPO)),
    }
    print(f"calibration: {_write_calibration(eval_dir, record)}")
    for model in idle:
        print(f"judge {model.sha256[:12]}: judged zero rows")
    return 2 if idle else 0


def _run_mode(args: EvalArgs) -> int:
    """The one mode the command line chose; a tier run when no other is."""
    if args.rescore is not None and args.eval_dir is not None:
        return rescore(args.eval_dir, args.rescore)
    if args.compare is not None:
        baseline, candidate = args.compare
        return compare(args.eval_dir, baseline, candidate)
    if args.checks is not None:
        return run_checks(args.checks, args)
    if args.self_test is not None:
        return run_self_test(args.self_test, args)
    if args.contention is not None:
        return contention_report(args.contention)
    return _judge_or_tier(args)


def _judge_or_tier(args: EvalArgs) -> int:
    """``--calibrate``, ``--verdict``, ``--judge``, or a tier run when no mode is."""
    if args.calibrate is not None:
        return calibrate_judges(args)
    if args.verdict is not None:
        return decide_default(args.eval_dir, args.verdict)
    return judge_results(args) if args.judge is not None else _run_tier(args)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse, bootstrap app data, then run the chosen mode."""
    args = build_parser().parse_args(argv, namespace=EvalArgs())
    if args.rescore is not None and args.eval_dir is None:
        print("refused: --rescore needs --eval-dir")
        return 2
    if args.eval_dir is not None:
        app_data = args.eval_dir / "appdata"
    else:
        app_data = Path(tempfile.mkdtemp(prefix="docsummarizer-eval-"))
        print(f"app data: {app_data}")
    bootstrap(app_data)
    try:
        return _run_mode(args)
    except (_RefusedError, ManifestError) as exc:
        print(f"refused: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
