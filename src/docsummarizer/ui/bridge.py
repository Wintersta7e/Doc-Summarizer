# SPDX-License-Identifier: MIT
"""The Python <-> QML bridge: a ``ConsoleBridge`` QObject exposed to QML.

This is the controller for the redesigned UI — the Qt successor to the old
CustomTkinter ``DocSummarizerApp``. It owns the document/summary state and a
lock-guarded ``Summarizer``, runs long operations on a ``QThreadPool``, and
surfaces everything to QML as properties (with NOTIFY signals) and slots.

Model metadata (name/size/quant) is read from the resolved active model and the
context size from the loaded one, so the UI can never drift from the actual
model. Structured summaries are marshalled to a plain dict (a ``QVariant`` map)
since QML cannot consume a frozen dataclass.
"""

from __future__ import annotations

import functools
import math
import os.path
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import accumulate
from pathlib import Path
from types import MappingProxyType
from typing import Literal, NamedTuple, Protocol, TypeVar, cast

from PySide6.QtCore import (
    Property,
    QCoreApplication,
    QMutex,
    QObject,
    QThreadPool,
    QTimer,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QDesktopServices
from PySide6.QtQml import QJSValue
from typing_extensions import override

from docsummarizer import __version__, document_parser, hardware, native
from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    LOADABLE_STATUSES,
    MAX_ATTEMPTS,
    AcquisitionCancelledError,
    AcquisitionError,
    DownloadInfo,
    DownloadState,
    FileStatus,
    TransferProgress,
    adopt_interrupted,
    delete_partial,
    disk_need,
    download,
    download_host,
    download_url,
    downloadable_entry,
    file_status,
    idle_download_info,
    import_file,
    is_offline,
    load_gate,
    read_sidecar,
    sidecar_path,
    swap_in,
    verify,
)
from docsummarizer.document_parser import (
    SUPPORTED_EXTENSION_SET,
    DocumentStats,
    ExtractFailure,
    Extraction,
    ScanCancelledError,
)
from docsummarizer.gguf import IncompatibleModelError, inspect_gguf
from docsummarizer.hardware import (
    ComputePlan,
    HardwareReport,
    PlanReason,
    TierRecommendation,
    recommend_tier,
)
from docsummarizer.io_helpers import (
    EXPORT_FORMATS,
    SKIPPED_EXISTS,
    FolderRunRefusedError,
    ItemOutcome,
    ItemSummarizer,
    PlannedOutput,
    SaveRefusedError,
    export_summary,
    output_lost,
    plan_folder_run,
    prepare_output_dir,
    publish_planned,
    resolve_save_target,
    same_file,
    step_label,
    summarize_item,
    summary_filename,
)
from docsummarizer.logger import get_logger, log_debug, log_error, log_info, log_warning
from docsummarizer.model_files import (
    Missing,
    Resolved,
    Unset,
    list_models,
    remove_model,
    resolve_active_model,
    resolve_models_dir,
)
from docsummarizer.model_manager import (
    CATALOG,
    DEFAULT_MODEL_ID,
    OUTPUT_LANGUAGES,
    SUMMARY_TYPES,
    CancelledRun,
    ModelConfig,
    ModelRecord,
    StructuredSummary,
    SummarizationCancelledError,
    SummaryPoint,
    SummaryProgress,
    local_n_ctx,
    normalize_language,
    resolve_n_ctx,
)
from docsummarizer.model_manager import summarizer_factory as _summarizer_factory
from docsummarizer.native import NativeLoadError
from docsummarizer.non_thinking import ChatFormatModule, check_render, refusal_message
from docsummarizer.paths import app_data_dir
from docsummarizer.settings import (
    GPU_MODE_AUTO,
    GPU_MODES,
    Settings,
    load_settings,
    save_settings,
)
from docsummarizer.ui.issues import (
    ISSUE_ACTION_LABELS,
    failure_text,
    is_displaced,
    is_ended_by,
    issue_actions,
    issue_words,
    model_actions,
    model_facts,
    replaces,
)
from docsummarizer.ui.workers import DaemonWorker, Worker, WorkError, attempt


class SummaryEngine(ItemSummarizer, Protocol):
    """The part of ``Summarizer`` the bridge calls; previews and tests pass stand-ins."""

    # The context window the model was built with, in tokens.
    n_ctx: int

    @override
    def summarize_structured(
        self,
        text: str,
        summary_type: str,
        /,
        *,
        should_cancel: Callable[[], bool] | None,
        language: str,
        seed: int = 0,
        on_progress: Callable[[SummaryProgress], None] | None = None,
    ) -> StructuredSummary:
        """The summary of ``text``, every completion sampled at ``seed``."""
        ...

    def warm_up(self) -> None:
        """Run one content-free completion, so the first summary starts warm."""
        ...

    def set_threads(self, n: int) -> None:
        """Use ``n`` threads from the next request on, with no reload."""
        ...

    def close(self) -> None:
        """Free the model."""
        ...


SummarizerFactory = Callable[[ModelRecord, ComputePlan, int], SummaryEngine]

LoadTrigger = Literal["startup", "acquired", "graphics", "switch"]
LoadPhase = Literal["idle", "building", "warming"]
LoadErrorKind = Literal["load-failed", "out-of-memory", "refused"]
LoadError = tuple[LoadErrorKind, str]
ModelState = Literal["missing", "downloading", "loading", "preparing", "ready", "failed"]
DocState = Literal["none", "extracting", "ready", "failed"]
SummaryState = Literal["idle", "queued", "running", "stopping", "done", "stopped", "failed"]
# What a summary is once its stopped call has returned.
StoppedAs = Literal["stopped", "queued", "done"]
SlotHolder = Literal["summary", "batch", "load", "file"]
BatchState = Literal["idle", "scanning", "running", "stopping"]
# A file's change time and size; ``None`` for one that is not there.
_Stamp = tuple[int, int] | None

# A summary was asked for and has not ended yet.
_ASKED_STATES: frozenset[SummaryState] = frozenset({"queued", "running", "stopping"})
# The least time between two progress reports on screen.
_PROGRESS_EVERY_S = 0.25
# What a waiting summary waits for while no model is ready.
_QUEUED_FOR_MODEL: dict[ModelState, str] = {
    "missing": "model-missing",
    "downloading": "model-downloading",
    "loading": "model-loading",
    "preparing": "model-loading",
    "failed": "model-failed",
}

# Download states that decide the model state ahead of a load error...
_ACTIVE_DOWNLOAD_STATES: dict[DownloadState, ModelState] = {
    "downloading": "downloading",
    "importing": "loading",
    "verifying": "loading",
}
# ...and the ones a load error overrides.
_AT_REST_DOWNLOAD_STATES: dict[DownloadState, ModelState] = {
    "damaged": "failed",
    "verified": "loading",
    "imported": "loading",
    "missing": "missing",
    "partial": "missing",
    "failed": "missing",
}

# What a failed job says, one text per error kind. ``incompatible`` has none:
# it shows the inspection's own refusal. No text offers a way past a check.
_ERROR_COPY: dict[str, str] = {
    "network": (
        f"Could not reach the download server after {MAX_ATTEMPTS} attempts. "
        "Retry, or use a model file you already have."
    ),
    "http": "The server refused the download.",
    "size": (
        "The server offered a file that does not match the published model. Nothing was kept."
    ),
    "hash": (
        "The download did not match the published model and was deleted. "
        "Retry starts from the beginning."
    ),
    "offline": (
        "Downloads are turned off on this computer (HF_HUB_OFFLINE). "
        "Use a model file you already have."
    ),
    "disk": "Not enough free space: {needed} needed, {free} free.",
    "folder": "The models folder is missing or cannot be read: {folder}",
    "locked": "Another DocSummarizer window is downloading this model.",
    "in_use": (
        "The repaired copy is ready, but another program is using the old file. Repair again later."
    ),
    "source": (
        "The file could not be read, or it changed while it was copied. Choose another file."
    ),
    "exists": "That model is already in the models folder.",
    "tls": (
        "The secure connection to {host} could not be verified. "
        "Get the model file another way, then use it here."
    ),
    "unreachable": (
        "The download server cannot be reached from this computer. "
        "Use a model file you already have."
    ),
    "busy": (
        "The model is about to reload. Repair works once the current summary "
        "finishes or is stopped."
    ),
}
# Where a kind's cause changes what the user should do next.
_ERROR_COPY_BY_REASON: dict[tuple[str, str], str] = {
    ("tls", "clock"): "This computer's date or time looks wrong. Correct it, then Retry.",
    ("source", "gate"): (
        "The model file could not be read, or it changed while it was checked. "
        "Close any program using it, then try again."
    ),
    ("folder", "denied"): (
        "The app may not save files in the models folder, {folder}. "
        "Choose another folder in Config, or allow writing there, then try again."
    ),
    ("exists", "name-taken"): (
        "Another file with that name is already in the models folder. "
        "Rename the file you chose, then add it again."
    ),
    ("busy", "import"): (
        "The model is about to reload. Import the file again once the current "
        "summary finishes or is stopped."
    ),
}


def _error_text(kind: str, reason: str = "", **facts: str) -> str:
    """The words a failure of ``kind`` (and ``reason``) shows, with ``facts`` filled in.

    Raises:
        KeyError: ``kind`` has no text (``incompatible``), or a fact the text names is absent.
    """
    template = _ERROR_COPY_BY_REASON.get((kind, reason)) or _ERROR_COPY[kind]
    return template.format(**facts)


# What a model's row says after its load failed; the exact error is in the log only.
_LAST_ERROR_COPY: dict[LoadErrorKind, str] = {
    "load-failed": "did not load last time; the log has details",
    "out-of-memory": "not enough memory to load it last time",
    "refused": "refused when it was loaded last time",
}

# A new download or another model stops the running call; a graphics reload waits.
_STOPPING_TRIGGERS: frozenset[LoadTrigger] = frozenset({"acquired", "switch"})
# The problems that are about the models folder's files: another folder ends them.
_FOLDER_ISSUES: tuple[str, ...] = (
    "download-failed",
    "models-folder-missing",
    "model-file-missing",
    "model-load-failed",
    "model-out-of-memory",
    "model-refused",
)
# What the model strip above a waiting summary offers already.
_STRIP_ACTIONS: frozenset[str] = frozenset({"download-model", "retry-download"})
_FOLDER_LOCKED = "The models folder cannot change while a model is loading, copied or checked"
_JOB_RUNNING = "Another model file is being downloaded, copied or checked. Try again after that."
# What the model strip and card say of a file that nothing loads, as when it came by hand.
_NOT_CHECKED = "This model file has not been checked yet."
_NOT_LOADED = "This model file has not been loaded yet."
_NO_SUCH_FOLDER = "That folder does not exist"
# What the screens call each file format a summary is written in.
_EXPORT_FORMAT_LABELS = {"txt": "Text", "md": "Markdown", "docx": "Word document"}
# What a Batch row says of a summary that is there already and will be written anew.
_REPLACES = "will replace the existing summary"
# What the end of a batch counts, and the row status each count is of.
_BATCH_COUNTS = {
    "written": "DONE",
    "skipped": "SKIPPED",
    "failed": "FAILED",
    "stopped": "STOPPED",
    "notRun": "QUEUED",
}
BatchEndCause = Literal["error", "model", "reload", "stop"]
# Why a batch ended before its last file.
_BATCH_END_CAUSES: dict[BatchEndCause, str] = {
    "error": "an error ended the run",
    "model": "the model was switched, repaired or released",
    "reload": "the model could not be loaded again",
    "stop": "you stopped it",
}
# With no model to rebuild, a graphics-mode change is only saved.
_SAVE_ONLY_STATES: frozenset[ModelState] = frozenset({"missing", "downloading", "failed"})


@dataclass(frozen=True)
class _LoadRequest:
    """A load waiting for the slot."""

    record: ModelRecord
    trigger: LoadTrigger
    on_loaded: Callable[[], None] | None
    on_failed: Callable[[LoadError], None] | None
    stop: bool


@dataclass(frozen=True)
class _LoadSnapshot:
    """What a load reads on the GUI thread before it starts; the worker reads only this."""

    request: str
    threads: int | None
    guard_suspended: bool
    session_fallback: PlanReason | None
    report: HardwareReport | None
    ram_total: int
    models_dir: Path


@dataclass(frozen=True)
class _RamLow:
    """A load whose plan may need more memory than is free; it goes ahead anyway."""

    need_bytes: int
    available_bytes: int


@dataclass(frozen=True)
class _LoadJob:
    """A load building or loaded, with the key that makes a repeat request a no-op."""

    request: _LoadRequest
    key: tuple[Path, int, ComputePlan]
    # Its last build's memory warning; ``None`` = there was room.
    ram_low: _RamLow | None = None


@dataclass(frozen=True)
class _GateHash:
    """The load gate hashes the file: started (``progress`` ``None``), or this far along."""

    progress: TransferProgress | None = None


# What a load job reports while it runs: a new phase, a memory warning, or the gate's hash.
_LoadPost = LoadPhase | _RamLow | _GateHash


class _QuitDuringLoadError(AcquisitionCancelledError, hardware.LoadCancelledError):
    """The app is closing: the gate's hash and the build both end at it as called off."""


@dataclass(frozen=True)
class _JobResult:
    """A finished load, and the machine it read when the bridge had no report yet."""

    outcome: hardware.Loaded[SummaryEngine] | LoadError
    read: HardwareReport | None
    # The gate's hash ended without a verdict: the file could not be read, or it changed.
    unhashed: bool = False


@dataclass(frozen=True)
class _Subject:
    """The model the download map describes; ``path`` is ``None`` for a missing local file."""

    model_id: str
    name: str
    config: ModelConfig | None
    path: Path | None
    size_bytes: int


@dataclass(frozen=True)
class _JobFailure:
    """The last acquisition job failed: the map's model then, the error's kind and words.

    ``chosen_file`` marks a failed import: its words are about the file the user
    chose, so no listed model's row shows them. ``check`` marks a Verify that
    could not finish: the file's status is from before it, so it answers nothing.
    """

    model_id: str
    error: tuple[str, str]
    chosen_file: bool = False
    check: bool = False


@dataclass(frozen=True)
class _ActiveFacts:
    """What the screens show of the active model and the loaded context size."""

    key: str = ""
    path: Path | None = None
    name: str = ""
    size_bytes: int = 0
    n_ctx: int = 0


@dataclass(frozen=True)
class _GpuFatal:
    """A call the graphics card failed fatally: its error's class, never its message."""

    exc_class: str


@dataclass
class _SummaryRequest:
    """One summary of the document on show: what was asked for, and its own Stop."""

    # The document's number: once another is on show, the result is dropped.
    token: int
    summary_type: str
    # As the setting reads, ``auto`` included, never the language it led to.
    language: str
    model_id: str
    seed: int = 0
    cancel: threading.Event = field(default_factory=threading.Event)
    # What a call that was stopped leaves once it returns. ``queued`` = stopped for
    # a change the user made elsewhere: the summary waits again, for whatever model
    # and type are in place by then. ``done`` = a finished one is on show instead.
    then: StoppedAs = "stopped"
    # When it started: on the wall clock, in ms, for the time on screen, and on the
    # clock nobody can set, for the estimate.
    started_ms: float = 0.0
    started: float = 0.0
    # Its worker's last report, and when the count of finished steps last went up.
    report: SummaryProgress | None = None
    stepped: float = 0.0
    # What the screens were told of its reports, and when.
    shown: dict[str, object] = field(default_factory=dict)
    shown_at: float = 0.0


@dataclass(frozen=True)
class _Retained:
    """A finished summary and the request it answers."""

    request: _SummaryRequest
    result: StructuredSummary


@dataclass(frozen=True)
class _SaveOffer:
    """What a Save writes: a summary, its document's file, and the name proposed for it."""

    result: StructuredSummary
    source: Path
    name: str


def _same_save(failed: _SaveOffer, saved: _SaveOffer) -> bool:
    """Whether ``saved`` makes up for ``failed``: the same document's summary of the same type."""
    return (failed.source, failed.result.summary_type) == (saved.source, saved.result.summary_type)


@dataclass
class _BatchRun:
    """One Batch run: what it was asked for and how far it is; it outlives a reload."""

    request: _BatchRequest
    # Every file listed, and which of them the run works on, in order.
    planned: list[PlannedOutput]
    to_run: list[int]
    language: str
    # Inputs that already stopped a leg on the graphics card; each gets one retry.
    retried: set[int] = field(default_factory=set)
    on_gpu: bool = False
    # The input that runs stops, and no other starts.
    cancel: threading.Event = field(default_factory=threading.Event)
    # What ended it before its last file: the first cause counts. A quit gives none.
    cause: BatchEndCause | None = None
    # Why its output folder takes no more summaries, once a write has failed for that.
    lost: str = ""
    # Whether that folder was there when a worker last looked: a share that does
    # not answer would hold the window up.
    out_there: bool = False


@dataclass(frozen=True)
class _FileStamps:
    """An input and its summary as they were when the input's row last changed."""

    source: _Stamp
    target: _Stamp


@dataclass(frozen=True)
class _RowChange:
    """What a batch's worker says of one file: the values that change in its row."""

    index: int
    values: dict[str, object]
    files: _FileStamps | None = None


class _Reread(NamedTuple):
    """A folder read again: its rows, and the outputs in it that are finished."""

    rows: list[dict[str, object]]
    finished: frozenset[Path]


def _gpu_fatal(exc: BaseException, *, on_gpu: bool) -> bool:
    """Whether ``exc`` means the graphics card the model runs on is gone for good."""
    return on_gpu and hardware.is_gpu_fatal_decode(exc)


def model_state(
    *,
    loaded: bool,
    load_phase: LoadPhase,
    load_error: LoadError | None,
    download_state: DownloadState,
) -> ModelState:
    """Return the one model state the screens show; first matching rule wins.

    Raises:
        KeyError: ``download_state`` has no row in either table.
    """
    if load_phase == "building":
        return "loading"
    if load_phase == "warming":
        return "preparing"
    if loaded:
        return "ready"
    active = _ACTIVE_DOWNLOAD_STATES.get(download_state)
    if active is not None:
        return active
    at_rest = _AT_REST_DOWNLOAD_STATES[download_state]
    return "failed" if load_error is not None else at_rest


def _context_size(record: ModelRecord, ram_total: int) -> tuple[int, int, int | None]:
    """The context a record loads at, the model's own window and the memory ceiling.

    The ceiling (``None`` = no cap) only guards against running out of memory:
    it reads the installed RAM, never the free RAM.
    """
    facts = record.facts
    if record.config is not None:
        model_n_ctx = record.config.n_ctx
    else:
        model_n_ctx = local_n_ctx(None if facts is None else facts.trained_ctx)
    ceiling = None if facts is None else hardware.max_ctx(facts, ram_total)
    return resolve_n_ctx(model_n_ctx, ceiling), model_n_ctx, ceiling


def _load_key(record: ModelRecord, snapshot: _LoadSnapshot) -> tuple[Path, int, ComputePlan]:
    """The file, its context size and the plan's identity: what makes a repeat load a no-op."""
    n_ctx, _, _ = _context_size(record, snapshot.ram_total)
    # A plan compares by its request and its two GPU switches only, so the layer
    # count, threads and reason here are placeholders; the device itself is
    # planned on the worker.
    plan = hardware.plan_from_layers(
        0, 0, request=snapshot.request, reason=hardware.REASON_USER_OFF
    )
    identity = replace(
        plan,
        guard_suspended=snapshot.guard_suspended,
        session_fallback=snapshot.session_fallback,
    )
    return (record.path.resolve(), n_ctx, identity)


# The problem each reason for a document without text is shown as.
_FILE_ISSUES: dict[ExtractFailure, str] = {
    ExtractFailure.not_found: "file-not-found",
    ExtractFailure.unsupported: "file-unsupported",
    ExtractFailure.unreadable: "file-unreadable",
    ExtractFailure.no_text: "file-no-text",
}

# What the log keeps of a problem's facts: codes, counts and file names. Never an
# error's message, which can quote the document, nor a name read from inside a model file.
_LOGGED_FACTS = frozenset(
    {
        "available_bytes",
        "error",
        "field",
        "file",
        "key",
        "kind",
        "need_bytes",
        "op",
        "parts_failed",
        "parts_total",
        "reason",
        "status",
    }
)


@dataclass(frozen=True)
class _Issue:
    """One problem as the banner shows it."""

    kind: str
    title: str
    detail: str
    actions: tuple[dict[str, str], ...]
    # What it is about, for a kind that ends with it: a model's key, or a file's name.
    key: str = ""

    def as_map(self) -> dict[str, object]:
        """What QML reads."""
        return {
            "kind": self.kind,
            "title": self.title,
            "detail": self.detail,
            "actions": list(self.actions),
        }


@dataclass(frozen=True)
class _Listing:
    """One read of the models folder: its rows, and each row's file status by key."""

    rows: list[ModelRecord]
    statuses: dict[str, FileStatus]


@dataclass
class _ModelList:
    """The models folder as the screens show it."""

    rows: list[ModelRecord] = field(default_factory=list)
    # Each row's file status, by key.
    statuses: dict[str, FileStatus] = field(default_factory=dict)
    # Why a row's last load failed this session, by key; never saved.
    last_errors: dict[str, str] = field(default_factory=dict)
    # Listings are numbered as they start: the last one started, and the one shown.
    started: int = 0
    shown: int = 0
    # The maps the screens were last told about.
    published: list[dict[str, object]] = field(default_factory=list)

    def keep(self, number: int, listing: _Listing) -> None:
        """Show ``listing``, unless one that started after it is already shown."""
        if number > self.shown:
            self.shown = number
            self.rows, self.statuses = listing.rows, listing.statuses


def _row_status(record: ModelRecord, models_dir: Path) -> FileStatus:
    """``record``'s file status; a file that cannot be read has not been checked."""
    try:
        return file_status(models_dir, record.config, record.path)
    except OSError as exc:
        log_warning(f"model file unreadable ({type(exc).__name__}): {record.path.name}")
        return "unchecked"


def _list_folder(models_dir: Path) -> _Listing | OSError:
    """The models folder's rows, or why it could not be read; not on the GUI thread."""
    try:
        rows = list_models(models_dir, CATALOG, chat_format=_chat_format())
    except OSError as exc:  # the folder exists but cannot be read
        return exc
    return _Listing(rows, {row.key: _row_status(row, models_dir) for row in rows})


def _with_progress(info: DownloadInfo, progress: TransferProgress) -> DownloadInfo:
    """``info`` with ``progress``'s counts, rate, time left, attempt and retry wait."""
    info["bytesDone"] = float(progress.bytes_done)
    info["bytesTotal"] = float(progress.bytes_total)
    info["rate"] = progress.rate
    info["etaSeconds"] = -1.0 if progress.eta_seconds is None else progress.eta_seconds
    info["attempt"] = progress.attempt
    info["retryInSeconds"] = progress.retry_in_seconds
    return info


def _gb(size: int) -> str:
    """A byte count as the copy shows it."""
    return f"{size / 1e9:.1f} GB"


@dataclass
class _AcquisitionJob:
    """The one acquisition job: its kind, the catalog model it is for, and its Cancel flag.

    ``cancel`` is an event because the transfer polls it from its own helper
    thread. ``worker`` holds the running worker, so its signals outlive the call.
    A Repair is one job through all its steps: ``kind`` is ``download`` while
    it transfers and ``repair`` while it moves the file. An import's copy that
    must replace an unverified file is ``import`` while it is swapped in.
    ``droppable`` holds while a Repair's first move still waits for the slot:
    nothing has happened yet, and Cancel drops the job.
    """

    kind: Literal["download", "verify", "repair", "import"]
    entry: ModelConfig
    cancel: threading.Event = field(default_factory=threading.Event)
    worker: DaemonWorker | None = None
    droppable: bool = False


@dataclass
class _FirstRun:
    """What decides whether the first-run panel shows, beside the saved model and the jobs."""

    # The last listing resolved to no saved model and nothing present.
    unset: bool = False
    # Not now was pressed this session.
    dismissed: bool = False
    # The map the screens were last told about.
    published: dict[str, object] = field(default_factory=dict)


@dataclass
class _ImportJob:
    """An import's copy: the user's file as the map shows it, and its Cancel flag.

    Which catalog model the file is, if any, is known only once its copy is hashed.
    """

    subject: _Subject
    kind: Literal["import"] = "import"
    cancel: threading.Event = field(default_factory=threading.Event)
    worker: DaemonWorker | None = None


# Where an import's copy landed and the catalog model it is, or why it stopped.
_ImportResult = tuple[Path, ModelConfig | None] | AcquisitionError | AcquisitionCancelledError


class _LlamaRuntime(Protocol):
    """The member of the ``llama_cpp`` package the listing reads."""

    @property
    def llama_chat_format(self) -> ChatFormatModule:
        """The chat-format library that checks a template's render."""
        ...


def _chat_format() -> ChatFormatModule | None:
    """The runtime's chat-format library; ``None`` without a runtime (templates unchecked).

    It may import the runtime, so it is called on a worker.
    """
    try:
        # Through ``object``: a module and a protocol share no declared members.
        runtime = cast("_LlamaRuntime", cast("object", native.load_llama_cpp()))
    except NativeLoadError:
        return None
    return runtime.llama_chat_format


def _inspect_model(
    path: Path, chat_format: ChatFormatModule | None, cancel: threading.Event
) -> None:
    """Refuse a file the app cannot load: its header, then its template's render.

    Without a runtime (``chat_format`` ``None``) the template is not checked,
    as in the listing. The render starts a capped child process, so this runs
    on the import's worker. The copy is inspected after the copy stopped
    polling ``cancel``, so a Cancel pressed meanwhile is honoured here.

    Raises:
        IncompatibleModelError: The file cannot be loaded, with the reason.
        AcquisitionCancelledError: ``cancel`` was set before the inspection returned.
    """
    facts = inspect_gguf(path)
    if chat_format is not None:
        _ = check_render(facts, chat_format=chat_format)
    if cancel.is_set():
        raise AcquisitionCancelledError


def _tier_card(tier: TierRecommendation, report: HardwareReport) -> str:
    """The card a graphics-card pick runs on, by its own name; ``""`` for a processor pick.

    The pick names the largest card whatever stops the graphics card from
    being used, so a processor pick names none.
    """
    entry = next((entry for entry in CATALOG if entry.id == tier.entry_id), None)
    if entry is None or entry.min_vram_gb is None:
        return ""
    card = next((gpu for gpu in report.gpus if gpu.name == tier.device), None)
    return "" if card is None else card.description or card.name


def _load_failure(exc: BaseException, record: ModelRecord) -> LoadError:
    """Name what kind of failure stopped a load, with the words the screen shows."""
    if isinstance(exc, hardware.LoadFailedError):
        return (exc.kind, exc.message)
    if isinstance(exc, IncompatibleModelError):
        trained_ctx = None if record.facts is None else record.facts.trained_ctx
        return ("refused", refusal_message(exc.reason, record.path.name, trained_ctx=trained_ctx))
    kind: LoadErrorKind = "out-of-memory" if isinstance(exc, MemoryError) else "load-failed"
    return (kind, f"{type(exc).__name__}: {exc}")


_T = TypeVar("_T")


def _caught(op: Callable[[], _T]) -> _T | AcquisitionError:
    """``op``'s result, or the acquisition failure it raised; runs on a worker."""
    try:
        return op()
    except AcquisitionError as exc:
        return exc


def _adopt(entry: ModelConfig, models_dir: Path, path: Path) -> AcquisitionError | None:
    """Move the app's own interrupted download back into the part, if that is what ``path`` is.

    Returns why it could not, or ``None``; runs on a worker.
    """
    try:
        _ = adopt_interrupted(entry, models_dir, path)
    except AcquisitionError as exc:
        return exc
    return None


def _quant_label(filename: str) -> str:
    """Extract a quantization label (e.g. ``Q4_K_M``) from a GGUF filename."""
    stem = filename.removesuffix(".gguf")
    for part in reversed(stem.split("-")):
        if part.upper().startswith("Q") and any(ch.isdigit() for ch in part):
            return part
    return ""


def _disk_need(entry: ModelConfig, models_dir: Path) -> tuple[int, int]:
    """What ``entry``'s download still needs and what is free: nothing where that is unreadable."""
    try:
        return disk_need(entry, models_dir)
    except OSError:
        return entry.size_bytes + DISK_HEADROOM_BYTES, 0


def _is_folder(path: Path) -> bool:
    """Whether ``path`` is absolute and an existing folder; one that cannot be looked at is not."""
    try:
        return path.is_absolute() and path.is_dir()
    except OSError:
        return False


_DRIVE_LETTER_RE = re.compile(r"^/([A-Za-z]:)")


def _url_to_path(url: str) -> str:
    """Convert a QML ``file://`` URL, or an already-local path, to a local path.

    Cross-platform. A QML ``FileDialog`` returns ``file:///C:/x`` on Windows and
    ``file:///home/x`` on POSIX. Qt only strips the leading slash before a
    Windows drive letter on Windows builds, so normalise that ourselves —
    otherwise ``/C:/x`` reaches the parser and the open silently fails.
    """
    if url.startswith("file:"):
        return _DRIVE_LETTER_RE.sub(r"\1", QUrl(url).toLocalFile())
    return url


# A character printed as wide as two Latin letters, in scripts without blanks between words.
_WIDE = re.compile("[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff01-\uff60\U00020000-\U0003ffff]")
_LIST_ITEM = re.compile(
    r"[-*\u00b7\u2013\u2014\u2022\u2023\u2043\u25aa\u25cf\u25e6]\s"
    r"|[(\uff08]?\d{1,3}(?:[.)]\s|[\u3001\uff0e\uff09])"
)
# The least share of the usual line that a full one takes. Where even that line is narrower
# than a column of prose, the text is verse or a list, and every break stays.
_FULL_LINE = 0.8
_NARROWEST_COLUMN = 40
_NO_BLANK = "\u200b"  # takes no room


def join_printed_lines(text: str) -> str:
    """``text`` of a PDF, which breaks where the page did, as running text of the same length.

    One character stands in for each break taken out, so a place in ``text`` is
    the same place in the result. A break stays beside a blank line, after a line
    clearly shorter than the usual one (a heading, a paragraph's end, a verse, a
    table's row) and before the item of a list.
    """
    lines = text.split("\n")
    bare = [line.strip() for line in lines]
    widths = [len(line) + len(_WIDE.findall(line)) for line in bare]
    # The usual line: half of the text stands in lines at least as wide.
    ranked = sorted(widths, reverse=True)
    half = sum(widths) / 2
    usual = next(w for w, so_far in zip(ranked, accumulate(ranked), strict=True) if so_far >= half)
    if usual < _NARROWEST_COLUMN:
        return text
    parts = lines[:1]
    for n, after in enumerate(bare[1:]):
        gap = "\n"
        if widths[n] >= _FULL_LINE * usual and after and not _LIST_ITEM.match(after):
            gap = _NO_BLANK if _WIDE.match(bare[n][-1]) and _WIDE.match(after) else " "
            if lines[n].endswith("\r"):  # of a Windows line end's two, the first is the gap
                parts[-1], gap = lines[n][:-1] + gap, _NO_BLANK
        parts += gap, lines[n + 1]
    return "".join(parts)


def _stats_map(stats: DocumentStats) -> dict[str, object]:
    """``stats`` as QML reads them: no pages is -1, no encoding an empty string."""
    return {
        "format": stats["format"],
        "pages": -1 if stats["pages"] is None else stats["pages"],
        "words": stats["words"],
        "chars": stats["chars"],
        "encoding": stats["encoding"] or "",
        "parser": stats["parser"],
    }


def _point_to_variant(point: SummaryPoint) -> dict[str, object]:
    """Marshal a SummaryPoint (+ optional citation) to a QML-friendly dict."""
    citation = point.citation
    return {
        "text": point.text,
        "hasCitation": citation is not None,
        "start": citation.start if citation else -1,
        "end": citation.end if citation else -1,
        "quote": citation.quote if citation else "",
        "score": citation.score if citation else 0.0,
    }


def summary_to_variant(summary: StructuredSummary) -> dict[str, object]:
    """Marshal a ``StructuredSummary`` to a plain dict QML can read.

    QML cannot consume a frozen dataclass, so points become dicts and section
    lists become a dict of lists. Citation offsets are preserved for the
    source-pane provenance highlight. ``elapsedSec`` is -1 when the result says
    nothing of its cost.
    """
    stats = summary.run_stats
    return {
        "summaryType": summary.summary_type,
        "lead": summary.lead or "",
        "points": [_point_to_variant(p) for p in summary.points],
        "sections": {
            name: [_point_to_variant(p) for p in pts]
            for name, pts in (summary.sections or {}).items()
        },
        "text": summary.text,
        "degraded": summary.degraded_reason is not None,
        "cutShort": summary.cut_short,
        "partsTotal": summary.parts_total,
        "partsFailed": summary.parts_failed,
        "language": summary.language or "",
        "elapsedSec": -1.0 if stats is None else stats.wall_seconds,
        "words": document_parser.count_words(summary.text),
    }


@dataclass(frozen=True)
class _BatchRequest:
    """What one Batch run is asked for."""

    folder: Path
    out: Path
    summary_type: str
    fmt: str
    recursive: bool
    overwrite: bool
    # The folder on show is read again: what became of its files stays.
    again: bool = False
    # What the runs since the last new scan wrote: finished, so not replaced again.
    finished: frozenset[Path] = frozenset()

    def skips(self, item: PlannedOutput) -> bool:
        """Whether the run leaves ``item`` alone: its output is there already, or cannot be."""
        if item.refusal:
            return True
        return item.exists and (not self.overwrite or item.target in self.finished)


def _batch_request(
    folder_path: str, out_dir: str, options: object, default_type: str
) -> _BatchRequest:
    """The run QML asks for; an option it leaves out gets its default."""
    given = cast("object", options.toVariant()) if isinstance(options, QJSValue) else options
    chosen = cast("dict[str, object]", given) if isinstance(given, dict) else {}
    return _BatchRequest(
        folder=Path(_url_to_path(folder_path)),
        out=Path(_url_to_path(out_dir)),
        summary_type=str(chosen.get("summaryType", default_type)),
        fmt=str(chosen.get("format", "txt")),
        recursive=bool(chosen.get("recursive", False)),
        overwrite=bool(chosen.get("overwrite", False)),
        again=bool(chosen.get("again", False)),
    )


def _plan_batch(
    request: _BatchRequest, cancelled: Callable[[], bool]
) -> list[PlannedOutput] | str | None:
    """The outputs ``request`` plans, or why it cannot run. It writes nothing.

    ``None`` when ``cancelled`` said so before the folder was read.
    """
    if request.summary_type not in SUMMARY_TYPES or request.fmt not in EXPORT_FORMATS:
        return f"There is no {request.summary_type} summary in the format {request.fmt}"
    try:
        if not request.folder.is_dir():
            return f"The folder {request.folder} does not exist"
        return plan_folder_run(
            request.folder,
            request.out,
            summary_type=request.summary_type,
            fmt=request.fmt,
            recursive=request.recursive,
            should_cancel=cancelled,
        )
    except ScanCancelledError:
        return None
    except FolderRunRefusedError as refused:
        return refused.reason
    except OSError as error:
        return f"Can't read {request.folder}: {error.strerror}"


def _prepare_batch(run: _BatchRun) -> tuple[list[PlannedOutput] | str | None, str]:
    """The plan of a run about to start, and why its output folder cannot take it.

    The output folder is made here, unless nothing would be written into it.
    """
    request, cancelled = run.request, run.cancel.is_set
    plan = _plan_batch(request, cancelled)
    if plan is None or isinstance(plan, str) or all(request.skips(item) for item in plan):
        return plan, ""
    refusal = None
    if not cancelled():
        refusal = prepare_output_dir(request.out, overwrite=request.overwrite)
    run.out_there = os.path.lexists(request.out)
    return plan, refusal or ""


def _planned_row(request: _BatchRequest, planned: PlannedOutput) -> dict[str, object]:
    """The batch row of an input that has not run.

    An output that already exists was found by the planner, before any
    inference: one that ``request`` skips starts ``SKIPPED`` and is left alone.
    ``refused`` tells an input that can have no summary from one that has it.
    """
    skipped = request.skips(planned)
    replaces = _REPLACES if planned.exists else ""
    return {
        "name": planned.name,
        "status": "SKIPPED" if skipped else "QUEUED",
        "reason": planned.refusal or (SKIPPED_EXISTS if skipped else replaces),
        "refused": planned.refusal != "",
        "detail": "",
        "seconds": 0.0,
        "step": "",
    }


def _stamp(path: Path) -> _Stamp:
    """What tells ``path`` from a later version of itself; ``None`` when it is not there."""
    try:
        found = path.stat()
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size


def _reread_batch(
    request: _BatchRequest,
    shown: Mapping[object, dict[str, object]],
    files: Mapping[Path, _FileStamps],
    cancelled: Callable[[], bool],
) -> _Reread | str | None:
    """The rows of a folder read again, or why it cannot be run.

    A file that ran keeps the row it has in ``shown``, by name, while it and
    its summary are as they were. An input that changed since is not finished
    any more; a summary that changed is somebody's work, so it still is, and so
    is one whose input is only away for now.
    """
    plan = _plan_batch(request, cancelled)
    if plan is None or isinstance(plan, str):
        return plan
    now = {item.target: _stamp(item.source) for item in plan if item.target in files}
    same = {target for target, source in now.items() if files[target].source == source}
    changed = {target for target in now.keys() - same if now[target] is not None}
    request = replace(request, finished=request.finished - changed)
    rows: list[dict[str, object]] = []
    for item in plan:
        unchanged = item.target in same and files[item.target].target == _stamp(item.target)
        kept = shown.get(item.name) if unchanged else None
        rows.append(kept or _planned_row(request, item))
    return _Reread(rows, request.finished)


def _report_map(request: _SummaryRequest, report: SummaryProgress) -> dict[str, object]:
    """``report`` as the screens read it, with the time ``request`` may still take.

    The estimate is the mean time of the steps finished, for each step left.
    """
    eta = -1.0
    if report.steps > 1 and report.step > 0:
        mean = (request.stepped - request.started) / report.step
        eta = mean * (report.steps - report.step)
    return {"stage": report.stage, "step": report.step, "steps": report.steps, "etaSec": eta}


def _failure_words(outcome: ItemOutcome, file: str) -> str:
    """Why ``file`` failed, in the words the same problem of a single document has."""
    if outcome.failure is None or outcome.failure is ExtractFailure.unreadable:
        return failure_text(outcome.error_class)
    title, _ = issue_words(_FILE_ISSUES[outcome.failure], {"file": file})
    return title


def _failed_row(reason: str, message: str) -> dict[str, object]:
    """What changes in the row of an input that failed: plain words, and the error's own."""
    return {"status": "FAILED", "reason": reason, "detail": message, "step": ""}


def _ended_row(outcome: ItemOutcome, file: str, seconds: float) -> dict[str, object]:
    """What changes in the row of ``file``, whose input came to its end after ``seconds``."""
    if outcome.status == "written" and outcome.result is not None:
        return {
            "status": "DONE",
            "reason": " · ".join(outcome.notes),
            "seconds": round(seconds, 1),
            "step": "",
        }
    if outcome.status == "skipped":  # another writer created the file after the plan
        return {"status": "SKIPPED", "reason": outcome.reason, "step": ""}
    return _failed_row(_failure_words(outcome, file), outcome.reason)


def _log_batch_failure(run: _BatchRun, index: int, error_class: str) -> None:
    """Name the failed file by its place, and the class only: a message can quote the document."""
    log_error(f"batch file {index + 1}/{len(run.planned)} failed: {error_class}")


def _step_poster(
    index: int, post: Callable[[_RowChange], None]
) -> Callable[[SummaryProgress], None]:
    """What tells row ``index`` its step, each time that one is another."""
    shown = ""

    def on_progress(progress: SummaryProgress) -> None:
        nonlocal shown
        label = step_label(progress)
        if label != shown:
            shown = label
            post(_RowChange(index, {"step": label}))

    return on_progress


def _publish_in_batch(run: _BatchRun, item: PlannedOutput, summary: StructuredSummary) -> bool:
    """Write a summary of ``run``; a write that fails looks whether the next one could work."""
    overwrite = run.request.overwrite
    try:
        return publish_planned(item, summary, fmt=run.request.fmt, replace=overwrite)
    except OSError as error:
        run.lost = output_lost(run.request.out, error, overwrite=overwrite) or ""
        raise


def _batch_end_toast(counts: Mapping[str, int], cause: BatchEndCause | None, lost: str = "") -> str:
    """The line a batch ends with; files it never ran, or not to their end, are named.

    ``lost`` says what ended a run without a ``cause``.
    """
    written, failed, not_run = counts["written"], counts["failed"], counts["notRun"]
    if not (counts["stopped"] or not_run):
        return f"Batch finished: {written} written · {counts['skipped']} skipped · {failed} failed"
    unfinished = "".join(f" · {counts[end]} {end}" for end in ("failed", "stopped") if counts[end])
    why = lost if cause is None else _BATCH_END_CAUSES[cause]
    ended = f"Batch stopped: {written} written{unfinished} · {not_run} not run"
    return f"{ended} — {why}" if why else ended


_GIB = 2**30


class ConsoleBridge(QObject):
    """Controller object registered with the QML engine as ``bridge``."""

    # Property-change notifications.
    busyChanged: Signal = Signal()
    modelReadyChanged: Signal = Signal()
    docChanged: Signal = Signal()
    settingsChanged: Signal = Signal()
    summaryTypeChanged: Signal = Signal()
    # The request's state, the summary on show, or whether that one is current.
    summaryChanged: Signal = Signal()
    summaryProgressChanged: Signal = Signal()
    downloadChanged: Signal = Signal()
    firstRunChanged: Signal = Signal()
    computeChanged: Signal = Signal()
    # The active model's facts or the loaded context size changed.
    activeModelChanged: Signal = Signal()
    # A model's row changed: its file, its status, or which one is active.
    modelsChanged: Signal = Signal()
    issueChanged: Signal = Signal()
    networkActiveChanged: Signal = Signal()

    # One-shot events.
    toast: Signal = Signal(str)
    savedFlash: Signal = Signal()
    batchProgress: Signal = Signal(int, int, str)
    # A map: how many files were written, skipped, failed, stopped and notRun, their total,
    # and the output folder as outFolder and, when it is there, outUrl.
    batchComplete: Signal = Signal(dict)
    # The rows, or why there are none.
    batchRowsChanged: Signal = Signal()
    batchStateChanged: Signal = Signal()

    # What the screens were last told about the active model.
    _published_model: _ActiveFacts = _ActiveFacts()
    # The models folder before this session's last change, as ``setModelsDir``
    # takes it (``""`` = the default one); ``None`` until one changes it.
    _previous_models_dir: str | None = None
    # The document on show, or the one being read: its path, file name and text.
    _current_path: str = ""
    _current_file: str = ""
    _extracted_text: str = ""
    _doc_state: DocState = "none"
    # Goes up with every load and unload: a result that started under another
    # number is about a document that is gone.
    _doc_token: int = 0
    # The document that was open when a file was last refused beside it: the end of
    # its reading says nothing about that file, whose problem stays.
    _refused_beside: int | None = None
    # What the open Save dialog is for, whatever comes on show behind it.
    _save_offer: _SaveOffer | None = None
    # What the last failed Save was to write: its notice offers that one again.
    _failed_save: _SaveOffer | None = None
    # ``queued`` is itself the claim: one summary waits at most, and any other
    # state ends the wait.
    _summary_state: SummaryState = "idle"
    # The seed the waiting summary starts with; all else is read when it starts.
    _queued_seed: int = 0
    # The model that seed was counted for: on another one the summary is the first.
    _queued_for: str = ""
    # The summary request holding the slot, until its worker returns.
    _request: _SummaryRequest | None = None
    # The batch, from its start to its ``batchComplete``, a reload between two legs included.
    _batch: _BatchRun | None = None
    # Why the folder last scanned cannot be run; ``""`` when it can.
    _batch_refusal: str = ""
    # Goes up with every scan: the rows an older one brings are not shown.
    _scan_generation: int = 0
    # The newest scan is still reading its folder.
    _batch_scanning: bool = False
    # The outputs written since the last new scan: Process All goes on without them.
    _batch_finished: frozenset[Path] = frozenset()
    # The files that ran since then, by output; never changed in place, as a scan reads it.
    _batch_files: Mapping[Path, _FileStamps] = MappingProxyType({})
    # The clock a summary's reports are timed by, and the one that says when it started.
    _clock: Callable[[], float] = time.monotonic
    _wall_clock: Callable[[], float] = time.time
    # What the screens were last told about its progress.
    _published_progress: dict[str, object] | None = None
    # Who may use the model or its file now. One at a time: a second one would
    # close the model under a running call.
    _slot_holder: SlotHolder | None = None
    # ``_pump`` is handing out the slot; a nested call leaves it to that one.
    _pumping: bool = False
    # The problem on show, and the notices waiting behind it, the oldest first.
    _issue: _Issue | None = None
    _pending_issues: tuple[_Issue, ...] = ()
    # The settings that changed and are not on disk, for want of a write that worked.
    _unsaved_settings: frozenset[str] = frozenset()
    # Why no library set loads, a stable code; the answer holds for the whole process.
    _engine_error: str | None = None
    # The last build's memory shortfall, until a build that has room.
    _ram_shortfall: _RamLow | None = None
    # The models whose memory warning was raised; each warns once per session.
    _ram_low_keys: frozenset[str] = frozenset()

    def __init__(
        self,
        *,
        summarizer_factory: SummarizerFactory | None = None,
        synchronous: bool = False,
        hardware_probe: Callable[[], HardwareReport] | None = None,
        parent: QObject | None = None,
    ) -> None:
        """Load the settings and read the CPU.

        ``synchronous`` runs every operation inline (tests); ``hardware_probe``
        reads the machine at start-up, by default through the chosen library set.
        """
        super().__init__(parent)
        self._settings: Settings = load_settings()
        self._summarizer: SummaryEngine | None = None
        self._mutex: QMutex = QMutex()
        self._pool: QThreadPool = QThreadPool.globalInstance()
        self._synchronous: bool = synchronous
        self._factory: SummarizerFactory = summarizer_factory or _summarizer_factory
        self._probe: Callable[[], HardwareReport] = hardware_probe or _native_report
        # The CPU half is read now, so the thread figures never wait for the probe.
        self._cpu_report: HardwareReport = hardware.detect_cpu()
        self._report: HardwareReport | None = None
        # A fallback this session chose; the next load plans with it.
        self._session_fallback: PlanReason | None = None
        # The plan the loaded model was built with.
        self._loaded_plan: ComputePlan | None = None
        # The GPU fallback notice is raised once per session.
        self._gpu_fallback_posted: bool = False
        # A Batch run waiting for the processor reload, told whether the model loaded.
        self._resume_after_reload: Callable[[bool], None] | None = None
        # A graphics-mode change waits for the running call or load to end.
        self._pending_switch: bool = False
        # Resuming the GPU took effect on disk; this process needs a restart to use it.
        self._restart_needed: bool = False

        # What the headers say about the document; empty until it is read.
        self._doc_stats: dict[str, object] = {}
        self._summary_type: str = self._settings.summary_type
        # The one acquisition job (download, import, hash) running, if any.
        self._acq: _AcquisitionJob | _ImportJob | None = None
        # A transfer may be on the network: from its start until its worker returns.
        self._network_active: bool = False
        # A download or import finished this session.
        self._acquisition_succeeded: bool = False
        # The catalog model this machine fits, once the start-up report is read.
        self._tier: TierRecommendation | None = None
        self._first_run: _FirstRun = _FirstRun()
        self._job_failure: _JobFailure | None = None
        # Whether the map's subject is a catalog model a download may fetch.
        self._downloadable: bool = False
        # Nothing is known until the start-up listing publishes the real state;
        # until then the screens show the model as loading.
        self._download_info: DownloadInfo = idle_download_info(
            state="verifying", model_id="", name="", bytes_total=0.0
        )
        self._download_info["allowed"] = False
        # The models folder's last listing, and what it resolved to.
        self._models: _ModelList = _ModelList()
        self._active: ModelRecord | None = None
        self._active_missing: Missing | None = None
        # The listing's failure: its error kind and the words the screen shows.
        self._failure: tuple[str, str] | None = None
        # The last load's gate hash ended without a verdict: no hash is coming for that file.
        self._gate_failure: tuple[str, str] | None = None
        # The model whose last load failed.
        self._failed_key: str | None = None
        self._batch_rows: list[dict[str, object]] = []
        # The last finished summary of the document on show, by the type asked for.
        self._retained: dict[str, _Retained] = {}
        # By type: how often Regenerate ran, and for which document, type and
        # language as asked for; the count starts over when one of them changes.
        self._regen: dict[str, tuple[tuple[int, str, str], int]] = {}
        # Hold running workers: QThreadPool.start() does not keep a Python
        # reference, so without this the Worker (and its signals) is GC'd before
        # run() finishes and the done/failed signal is silently lost.
        self._active_workers: set[Worker] = set()
        # The load entry point: what is loaded, building and waiting for the slot.
        self.load_phase: LoadPhase = "idle"
        self.load_error: LoadError | None = None
        self._loaded: _LoadJob | None = None
        self._inflight: _LoadJob | None = None
        self._pending: _LoadRequest | None = None
        self._queued: list[Callable[[], None]] = []
        self._quitting: bool = False
        # Sends a progress report that came too soon after the one on screen.
        self._progress_timer: QTimer = QTimer(self, singleShot=True)
        _ = self._progress_timer.timeout.connect(self._show_report)
        # canSummarize and the reason a summary waits hang on the model, the document
        # and the summary as well as the slot, but a Qt Property has a single NOTIFY.
        for changed in (self.modelReadyChanged, self.docChanged, self.summaryChanged):
            _ = changed.connect(self.busyChanged)
        _ = self.busyChanged.connect(self._publish_progress)
        _ = self.modelReadyChanged.connect(self._pump)

    # -- threading seam ----------------------------------------------------- #
    def _run(
        self,
        op: str,
        work: Callable[[], _T],
        on_done: Callable[[_T], None],
        *,
        on_failed: Callable[[str, str], None] | None = None,
        waits_on_quit: bool = False,
    ) -> None:
        """Run ``work`` off-thread (or inline in synchronous/test mode).

        Logs the operation's start, completion (with duration), and failure
        under the name ``op``, so a silent hang shows up in the log as a
        "started" with no matching "done". An exception goes to ``on_failed`` as
        its class and message; by default it is shown as a problem and nothing
        else. Work that took the slot frees it in its own ``on_failed``. That
        work, and a write to the user's own file, sets ``waits_on_quit``.
        """
        self._start_worker(op, Worker(work, waits_on_quit=waits_on_quit), on_done, on_failed)

    def _run_posting(
        self,
        op: str,
        work: Callable[[Callable[[object], None]], _T],
        on_done: Callable[[_T], None],
        on_post: Callable[[object], None],
        *,
        on_failed: Callable[[str, str], None] | None = None,
    ) -> None:
        """As ``_run``; ``work`` gets a ``post`` whose values reach ``on_post`` on this thread.

        Posts arrive in the order made, all before ``on_done``. For work that
        holds the slot, so the quit waits for it.
        """
        worker = Worker(lambda: work(worker.post), waits_on_quit=True)
        _ = worker.signals.post.connect(on_post)
        self._start_worker(op, worker, on_done, on_failed)

    def _start_worker(
        self,
        op: str,
        worker: Worker,
        on_done: Callable[[_T], None],
        on_failed: Callable[[str, str], None] | None,
    ) -> None:
        """Run ``worker``, whose work returns what ``on_done`` takes; log it as ``op``."""
        fail = on_failed or functools.partial(self._report_error, op)
        if self._synchronous:
            outcome = attempt(worker.fn)
            if isinstance(outcome, WorkError):
                fail(outcome.error_class, outcome.message)
            else:
                on_done(cast("_T", outcome))
            return
        started = time.monotonic()
        self._active_workers.add(worker)  # keep alive until run() finishes
        log_debug(f"{op}: started")

        def on_success(result: object) -> None:
            self._active_workers.discard(worker)
            log_info(f"{op}: done in {time.monotonic() - started:.2f}s")
            on_done(cast("_T", result))  # the signal carries work()'s own result

        def on_failure(error_class: str, message: str) -> None:
            self._active_workers.discard(worker)
            log_error(f"{op}: failed after {time.monotonic() - started:.2f}s — {error_class}")
            fail(error_class, message)

        _ = worker.signals.done.connect(on_success)
        _ = worker.signals.failed.connect(on_failure)
        if worker.own_thread:
            threading.Thread(target=worker.run, name=op, daemon=True).start()
        else:
            self._pool.start(worker)

    def _report_error(self, op: str, error_class: str, message: str) -> None:
        """Show an error ``op`` did not foresee; the slot is its holder's to free."""
        facts = {"op": op, "error": error_class, "message": message}
        self._post_issue("uncaught", facts)

    def _fail_holder(self, op: str, error_class: str, message: str) -> None:
        """End ``op``, which holds the slot, on an error it did not foresee."""
        self._report_error(op, error_class, message)
        self._release_slot()

    # -- issues -------------------------------------------------------------- #
    def _get_issue(self) -> dict[str, object]:
        return {} if self._issue is None else self._issue.as_map()

    # The problem on show: its kind, title, detail and actions; empty when there is none.
    issue: Property = Property(dict, _get_issue, notify=issueChanged)

    def _action(self, action_id: str, arg: str = "") -> dict[str, str]:
        """One of a problem's buttons; ``arg`` is what its slot is called with."""
        return {"id": action_id, "label": ISSUE_ACTION_LABELS[action_id], "arg": arg}

    def _raise_issue(
        self,
        kind: str,
        title: str,
        detail: str = "",
        actions: Sequence[dict[str, str]] = (),
        *,
        key: str = "",
    ) -> None:
        """Show a problem in place of the one on show; a notice waits behind a failure.

        A notice a failure takes the place of is the first to show again. One of
        each kind waits, the newest. ``key`` is the model or file it is about.
        """
        issue = _Issue(kind, title, detail, tuple(actions), key)
        waiting = tuple(other for other in self._pending_issues if other.kind != kind)
        shown = self._issue
        if replaces(None if shown is None else shown.kind, kind):
            if shown is not None and is_displaced(shown.kind, kind):
                waiting = (shown, *waiting)
            self._pending_issues = waiting
            self._issue = issue
            self.issueChanged.emit()
        else:
            self._pending_issues = (*waiting, issue)

    def _drop_issues(self, ended: Callable[[_Issue], bool]) -> None:
        """Forget every problem that ``ended``; the oldest waiting one shows next."""
        waiting = tuple(issue for issue in self._pending_issues if not ended(issue))
        if self._issue is not None and ended(self._issue):
            self._issue, waiting = (waiting[0], waiting[1:]) if waiting else (None, ())
            self._pending_issues = waiting
            self.issueChanged.emit()
        else:
            self._pending_issues = waiting

    def _clear_issue(self, *kinds: str) -> None:
        """Forget the problems of ``kinds``, shown or waiting."""
        self._drop_issues(lambda issue: issue.kind in kinds)

    def _issue_event(self, event: str, key: str = "") -> None:
        """Forget the problems ``event`` ends; one with a ``key`` spares other models' problems."""
        self._drop_issues(
            lambda issue: (
                is_ended_by(issue.kind, event, issue.key) and (not key or issue.key in {"", key})
            )
        )

    def _end_settled_issues(self) -> None:
        """Forget what was said of a model file that the listing on show proves wrong."""
        statuses = self._models.statuses
        files = {row.path.name for row in self._models.rows if row.present}

        def settled(issue: _Issue) -> bool:
            if issue.kind == "model-remove-failed":
                return issue.key not in files
            return issue.kind == "download-failed" and statuses.get(issue.key) in LOADABLE_STATUSES

        self._drop_issues(settled)

    def _end_settled_failure(self) -> bool:
        """Forget why a job failed once the listing on show has its model's file, and good."""
        failure = self._job_failure
        if failure is None or failure.chosen_file or failure.check:
            return False
        if self._models.statuses.get(failure.model_id) not in LOADABLE_STATUSES:
            return False
        self._job_failure = None
        return True

    def _post_issue(self, kind: str, detail: Mapping[str, object]) -> None:
        """Report a problem in the words and with the actions its kind has.

        ``detail`` holds the facts the words name and the actions work on. Only
        codes, counts and file names among them reach the log, a model's
        ``key`` by its file name.
        """
        logged = {name: value for name, value in detail.items() if name in _LOGGED_FACTS}
        if "key" in logged:
            logged["key"] = Path(str(logged["key"])).name
        fields = " ".join(f"{name}={value}" for name, value in sorted(logged.items()))
        log_warning(f"Issue {kind}: {fields}")
        title, text = issue_words(kind, detail)
        actions = [self._action(action_id, arg) for action_id, arg in issue_actions(kind, detail)]
        about = detail.get("file" if kind == "model-remove-failed" else "key", "")
        self._raise_issue(kind, title, text, actions, key=str(about))

    def report_uncaught(self, error_class: str) -> None:
        """Show that an exception nothing caught ended something; the log has it."""
        self._post_issue("uncaught", {"error": error_class})

    @Slot()
    def dismissIssue(self) -> None:
        """Forget the problem on show; the oldest one waiting shows next."""
        shown = self._issue
        self._drop_issues(lambda issue: issue is shown)

    @Slot()
    def openLogFolder(self) -> None:
        """Open the logs folder in the system's file manager, or say where it is."""
        folder = app_data_dir("logs")
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.toast.emit(f"The logs are in {folder}")

    # -- read-state properties --------------------------------------------- #
    def _get_app_version(self) -> str:
        return __version__

    appVersion: Property = Property(str, _get_app_version, constant=True)

    def _get_busy(self) -> bool:
        return self._slot_holder is not None

    busy: Property = Property(bool, _get_busy, notify=busyChanged)

    def _get_model_name(self) -> str:
        return "" if self._active is None else self._active.name

    modelName: Property = Property(str, _get_model_name, notify=activeModelChanged)

    def _get_model_size(self) -> float:
        return 0.0 if self._active is None else round(self._active.size_bytes / 1e9, 1)

    modelSizeGb: Property = Property(float, _get_model_size, notify=activeModelChanged)

    def _get_model_quant(self) -> str:
        return "" if self._active is None else _quant_label(self._active.path.name)

    modelQuant: Property = Property(str, _get_model_quant, notify=activeModelChanged)

    def _get_context_size(self) -> int:
        summarizer = self._get_summarizer()
        return 0 if summarizer is None else summarizer.n_ctx

    # The loaded model's own window; 0 while none is loaded.
    contextSize: Property = Property(int, _get_context_size, notify=activeModelChanged)

    def _get_models(self) -> list[dict[str, object]]:
        """The model list: catalog rows in catalog order, then the folder's other files.

        Memory is in GiB, as the requirements are; ``-1`` stands for a
        requirement nobody rated, a machine not read yet or no discrete card.
        """
        report = self._report
        ram = vram = -1.0
        if report is not None:
            ram = report.ram_total / _GIB
            cards = [gpu.vram_total for gpu in report.gpus if gpu.kind == hardware.KIND_DISCRETE]
            vram = max(cards) / _GIB if cards else vram
        in_use = self._in_use_keys()
        return [
            {**self._model_row(record, ram, vram), "inUse": record.key in in_use}
            for record in self._models.rows
        ]

    def _in_use_keys(self) -> set[str]:
        """The models loaded, loading and waiting to load."""
        return {request.record.key for request in self._load_requests()}

    def _load_requests(self) -> list[_LoadRequest]:
        """The requests waiting, building and loaded; each may be another model's."""
        requests = [self._pending, *(job and job.request for job in (self._inflight, self._loaded))]
        return [request for request in requests if request is not None]

    def _model_row(self, record: ModelRecord, ram: float, vram: float) -> dict[str, object]:
        """``record`` as the screens read it, on a machine with ``ram`` and ``vram`` GiB."""
        config, reason = record.config, record.refusal or ""
        min_vram = None if config is None else config.min_vram_gb
        return {
            "key": record.key,
            "name": record.name,
            "source": "local" if config is None else "catalog",
            "path": str(record.path),
            "link": record.link,
            "present": record.present,
            "sizeBytes": float(record.size_bytes),
            "quant": _quant_label(record.path.name),
            "license": record.license or "",
            "status": self._models.statuses[record.key],
            "active": self._active is not None and self._active.key == record.key,
            "recommended": self._tier is not None and self._tier.entry_id == record.key,
            "retired": config is not None and config.retired,
            "compatible": record.present and not reason,
            "reason": reason,
            "reasonText": refusal_message(reason, record.path.name) if reason else "",
            "minRamGb": -1.0 if config is None else config.min_ram_gb,
            "minVramGb": -1.0 if min_vram is None else min_vram,
            "ramTotalGb": ram,
            "vramTotalGb": vram,
            "lastError": self._last_error(record.key),
        }

    def _last_error(self, key: str) -> str:
        """Why the last job for model ``key`` failed, else its last load; empty if neither did."""
        failure = self._job_failure
        if failure is not None and failure.model_id == key and not failure.chosen_file:
            return failure.error[1]
        return self._models.last_errors.get(key, "")

    models: Property = Property(list, _get_models, notify=modelsChanged)

    def _get_models_dir(self) -> str:
        return str(self._models_dir())

    # The folder in use; it need not exist.
    modelsDir: Property = Property(str, _get_models_dir, notify=settingsChanged)

    def _get_models_dir_is_default(self) -> bool:
        return self._settings.models_dir is None

    modelsDirIsDefault: Property = Property(
        bool, _get_models_dir_is_default, notify=settingsChanged
    )

    def _get_download_attempts(self) -> int:
        return MAX_ATTEMPTS

    # The attempts a dropped transfer gets; an unreachable host stops at its second.
    downloadAttempts: Property = Property(int, _get_download_attempts, constant=True)

    def _get_model_downloadable(self) -> bool:
        return self._downloadable

    # Whether a download may fetch the download map's model: a catalog model that
    # is not retired. A damaged retired file can be verified, never repaired.
    modelDownloadable: Property = Property(bool, _get_model_downloadable, notify=downloadChanged)

    def _get_engine_missing(self) -> bool:
        return self._engine_error is not None

    # Whether no model can run in this process, so that none is worth a download.
    engineMissing: Property = Property(bool, _get_engine_missing, notify=modelReadyChanged)

    def _compute_placement(self, *, guard: bool) -> tuple[str, int, int, str]:
        """Device, layers on it, layers in all and why: from what loaded, else a preview."""
        plan = self._loaded_plan
        if plan is not None:
            device = plan.device
            on_gpu, total, reason = plan.layers_on_gpu, plan.layers_total, str(plan.reason)
        elif self._report is not None:
            device, preview = hardware.preview_plan(
                self._report,
                request=self._settings.gpu_mode,
                guard_suspended=guard,
                session_fallback=self._session_fallback,
            )
            on_gpu, total, reason = 0, 0, preview or ""
        else:
            return "", 0, 0, ""
        label = "" if device is None else device.description or device.name
        return label, on_gpu, total, reason

    def _get_compute(self) -> dict[str, object]:
        guard = self._guard_suspended()
        report = self._report
        device, on_gpu, total, reason = self._compute_placement(guard=guard)
        plan, low = self._loaded_plan, self._ram_shortfall
        return {
            "loaded": plan is not None,
            "onGpu": plan is not None and plan.device is not None,
            "device": device,
            "layersOnGpu": on_gpu,
            "layersTotal": total,
            "threads": self._get_threads(),
            "reason": reason,
            "libSet": "" if report is None else report.lib_set,
            "libReason": "" if report is None else report.lib_reason,
            "suspended": guard
            or (report is not None and report.lib_reason == native.REASON_VULKAN_PROBE_CRASHED),
            "pendingSwitch": self._pending_switch,
            "restartNeeded": self._restart_needed,
            "ramShortfall": {}
            if low is None
            else {
                "needGb": round(low.need_bytes / _GIB, 1),
                "availableGb": round(low.available_bytes / _GIB, 1),
            },
        }

    compute: Property = Property(dict, _get_compute, notify=computeChanged)

    def _get_compute_label(self) -> str:
        compute = self._get_compute()
        if compute["onGpu"]:
            layers = f"{compute['layersOnGpu']}/{compute['layersTotal']} LAYERS"
            return f"GPU · {compute['device']} · {layers}"
        if not compute["loaded"] and (self._report is None or compute["device"]):
            return ""
        return f"CPU · {compute['threads']} THREAD{'' if compute['threads'] == 1 else 'S'}"

    # Where the loaded model runs, or would on a machine without a usable card;
    # empty while that is open: before the machine is read, and while a card
    # waits for a model that nothing has put on it yet.
    computeLabel: Property = Property(str, _get_compute_label, notify=computeChanged)

    def _get_gpu_mode(self) -> str:
        return self._settings.gpu_mode

    gpuMode: Property = Property(str, _get_gpu_mode, notify=settingsChanged)

    def _get_threads(self) -> int:
        return hardware.effective_threads(
            self._report or self._cpu_report, self._settings.n_threads
        )

    threads: Property = Property(int, _get_threads, notify=settingsChanged)

    def _get_threads_auto(self) -> bool:
        return self._settings.n_threads is None

    threadsAuto: Property = Property(bool, _get_threads_auto, notify=settingsChanged)

    def _get_auto_threads(self) -> int:
        return hardware.default_threads(self._cpu_report)

    autoThreads: Property = Property(int, _get_auto_threads, constant=True)

    def _get_cpu_count(self) -> int:
        return self._cpu_report.cpu_logical

    cpuCount: Property = Property(int, _get_cpu_count, constant=True)

    def _get_appearance(self) -> str:
        return self._settings.appearance

    appearance: Property = Property(str, _get_appearance, notify=settingsChanged)

    def _get_output_language(self) -> str:
        return self._settings.output_language

    outputLanguage: Property = Property(str, _get_output_language, notify=settingsChanged)

    def _get_output_languages(self) -> list[str]:
        return list(OUTPUT_LANGUAGES)

    outputLanguages: Property = Property(list, _get_output_languages, constant=True)

    def _get_has_doc(self) -> bool:
        return bool(self._extracted_text)

    hasDoc: Property = Property(bool, _get_has_doc, notify=docChanged)

    def _get_doc_state(self) -> str:
        return self._doc_state

    # none · extracting · ready · failed
    docState: Property = Property(str, _get_doc_state, notify=docChanged)

    def _get_doc_stats(self) -> dict[str, object]:
        return self._doc_stats

    # format, pages (-1 without any), words, chars, encoding ("" when none) and
    # parser of the document on show; empty unless ``docState`` is ``ready``.
    docStats: Property = Property(dict, _get_doc_stats, notify=docChanged)

    def _get_supported_extensions(self) -> list[str]:
        return sorted(SUPPORTED_EXTENSION_SET)

    supportedExtensions: Property = Property(list, _get_supported_extensions, constant=True)

    def _get_can_summarize(self) -> bool:
        return (
            self._doc_state == "ready"
            and self._get_model_state() == "ready"
            and self._slot_holder is None
            and self._summary_state not in _ASKED_STATES
        )

    # Whether a summary asked for now would start at once.
    canSummarize: Property = Property(bool, _get_can_summarize, notify=busyChanged)

    def _get_current_file(self) -> str:
        return self._current_file

    currentFileName: Property = Property(str, _get_current_file, notify=docChanged)

    def _get_extracted_text(self) -> str:
        return self._extracted_text

    extractedText: Property = Property(str, _get_extracted_text, notify=docChanged)

    def _get_source_text(self) -> str:
        if Path(self._current_file).suffix.lower() == ".pdf":
            return join_printed_lines(self._extracted_text)
        return self._extracted_text

    # The document as the source pane shows it, character for character its text
    # but for a PDF's printed line ends.
    sourceText: Property = Property(str, _get_source_text, notify=docChanged)

    @Slot(int, result=int)
    def sourcePosition(self, index: int) -> int:
        """Where the document's character ``index`` stands in a QML item showing ``sourceText``.

        QML counts a character outside the basic plane, such as an emoji, as two,
        and a Windows line end as one.
        """
        before = self._get_source_text()[:index]
        astral = sum(char > "\uffff" for char in before)
        return len(before) + astral - before.count("\r\n")

    def _get_summary_type(self) -> str:
        return self._summary_type

    summaryType: Property = Property(str, _get_summary_type, notify=summaryTypeChanged)

    def _get_summary_types(self) -> list[str]:
        return list(SUMMARY_TYPES)

    summaryTypes: Property = Property(list, _get_summary_types, constant=True)

    def _get_summary_state(self) -> str:
        return self._summary_state

    # idle · queued · running · stopping · done · stopped · failed
    summaryState: Property = Property(str, _get_summary_state, notify=summaryChanged)

    def _queued_reason(self) -> str:
        if self._summary_state != "queued":
            return ""
        waiting = "batch-running" if self._slot_holder == "batch" else "finishing"
        return _QUEUED_FOR_MODEL.get(self._get_model_state(), waiting)

    def _waiting_actions(self) -> list[dict[str, str]]:
        """What a summary waiting for a model that is not on its way offers.

        Read from the model itself, so dismissing the problem on show changes
        nothing; what the model strip on the same screen offers is left out.
        """
        if self._summary_state != "queued":
            return []
        if self._engine_error is not None:
            offered = issue_actions("engine-unavailable", {})
        else:
            offered = model_actions(
                self._get_model_state(),
                None if self.load_error is None else self.load_error[0],
                self._download_info["state"],
                catalog_id=self._fetchable(self._subject().config),
                fallback_key=self.fallback_candidate(),
            )
        return [self._action(name, arg) for name, arg in offered if name not in _STRIP_ACTIONS]

    def _get_summary_progress(self) -> dict[str, object]:
        progress: dict[str, object] = {
            "stage": "",
            "step": 0,
            "steps": 0,
            "startedAtMs": 0.0,
            "etaSec": -1.0,
            "reason": self._queued_reason(),
            "actions": self._waiting_actions(),
        }
        if self._request is not None and self._summary_state == "running":
            progress |= {**self._request.shown, "startedAtMs": self._request.started_ms}
        return progress

    # How far the running summary is: ``SummaryProgress``'s three fields, blank until its
    # first report; when it started, on the wall clock; and the seconds it may still take,
    # -1 without an estimate. ``reason`` is what a queued one waits for: ``model-…``,
    # ``batch-running``, or ``finishing`` for anything else holding the slot; ``actions`` is
    # what the user can do about a model that is not coming by itself.
    summaryProgress: Property = Property(dict, _get_summary_progress, notify=summaryProgressChanged)

    def _get_summary(self) -> dict[str, object]:
        shown = self._shown()
        if shown is None:
            return {}
        return {**summary_to_variant(shown.result), "current": self._is_current(shown)}

    # The document's last finished summary of the chosen type, as
    # ``summary_to_variant`` has it, and whether a new one would be asked for the
    # same way (``current``); empty when there is none.
    summary: Property = Property(dict, _get_summary, notify=summaryChanged)

    def _get_model_state(self) -> ModelState:
        return model_state(
            loaded=self._get_summarizer() is not None,
            load_phase=self.load_phase,
            load_error=self.load_error,
            download_state=self._download_info["state"],
        )

    modelState: Property = Property(str, _get_model_state, notify=modelReadyChanged)

    def _get_network_active(self) -> bool:
        return self._network_active

    # Whether a model download may be on the network, its retries and their waits included.
    networkActive: Property = Property(bool, _get_network_active, notify=networkActiveChanged)

    def _get_download_info(self) -> dict[str, object]:
        return dict(self._download_info)

    downloadInfo: Property = Property(dict, _get_download_info, notify=downloadChanged)

    def _get_first_run(self) -> dict[str, object]:
        return self._first_run_info()

    firstRun: Property = Property(dict, _get_first_run, notify=firstRunChanged)

    def _first_run_info(self) -> dict[str, object]:
        """The first-run panel's map: whether it shows, and the model this machine fits.

        It shows only on a first launch: no saved model and nothing in the
        folder, never after Not now or a finished download or import this
        session. The pick is empty until the start-up report is read.
        """
        visible = (
            self._settings.active_model is None
            and self._first_run.unset
            and not self._first_run.dismissed
            and not self._acquisition_succeeded
        )
        tier, report = self._tier, self._report
        if tier is None or report is None:
            return {
                "visible": visible,
                "recommendedId": "",
                "device": "",
                "ramTotalBytes": 0.0,
                "belowMinimum": False,
            }
        return {
            "visible": visible,
            "recommendedId": tier.entry_id,
            "device": _tier_card(tier, report),
            "ramTotalBytes": float(report.ram_total),
            "belowMinimum": tier.below_minimum,
        }

    def _publish_first_run(self) -> None:
        """Re-read the first-run map; tell the screens when it changed."""
        info = self._first_run_info()
        if info != self._first_run.published:
            self._first_run.published = info
            self.firstRunChanged.emit()

    @Slot()
    def dismissFirstRun(self) -> None:
        """Not now: hide the first-run panel for this session; a running job goes on."""
        self._first_run.dismissed = True
        self._publish_first_run()

    def _get_batch_rows(self) -> list[dict[str, object]]:
        return self._batch_rows

    # One map per file, in the order they run: name, status, reason, detail, seconds, step.
    # ``status`` is QUEUED, SKIPPED, PROCESSING, DONE, FAILED or STOPPED.
    batchRows: Property = Property(list, _get_batch_rows, notify=batchRowsChanged)

    def _get_batch_refusal(self) -> str:
        return self._batch_refusal

    batchRefusal: Property = Property(str, _get_batch_refusal, notify=batchRowsChanged)

    def _get_batch_state(self) -> BatchState:
        if self._batch is None:
            return "scanning" if self._batch_scanning else "idle"
        return "stopping" if self._batch.cancel.is_set() else "running"

    # A batch runs from its start to its end, a reload between two files included. While
    # a folder is read (``scanning``) the rows on show are from before, and one can start.
    batchState: Property = Property(str, _get_batch_state, notify=batchStateChanged)

    def _get_export_formats(self) -> list[dict[str, str]]:
        return [{"label": _EXPORT_FORMAT_LABELS[ext], "ext": ext} for ext in EXPORT_FORMATS]

    exportFormats: Property = Property(list, _get_export_formats, constant=True)

    # -- the inference slot -------------------------------------------------- #
    def _claim_slot(self, holder: SlotHolder) -> None:
        """Take the slot, which is free, for ``holder``; it frees it when its work ends."""
        self._slot_holder = holder
        self.busyChanged.emit()

    def _release_slot(self) -> None:
        """The holder's work ended: free the slot and hand it to what waits."""
        self._slot_holder = None
        self.busyChanged.emit()
        self._pump()

    # A slot, because a signal connects to it: a plain method would give each bridge
    # a metaobject of its own, which dies with it and crashes whoever still reads it.
    @Slot()
    def _pump(self) -> None:
        """Hand the free slot out until someone holds it or nothing waits that may run.

        Whatever is granted can end at once, or find nothing to do and never
        take the slot, so one grant is not enough. Nothing is granted while the
        app quits.
        """
        if self._pumping:
            return
        self._pumping = True
        try:
            while self._slot_holder is None and not self._quitting:
                grant = self._next_grant()
                if grant is None:
                    return
                grant()
        finally:
            self._pumping = False

    def _next_grant(self) -> Callable[[], None] | None:
        """What gets the free slot next, taken out of the line; ``None`` when nothing may run.

        Releases, file operations and a batch's continuation go in the order
        they came: each was asked for with the model in place, so a load that
        waits goes after them, never before. The summary goes last, on the model
        that load brings, and only it needs one that is ready.
        """
        if self._queued:
            return self._queued.pop(0)
        if self._pending is not None:
            return self._start_load_job
        summarizer = self._get_summarizer()
        if (
            summarizer is not None
            and self._summary_state == "queued"
            and self._get_model_state() == "ready"
        ):
            return functools.partial(self._start_summary, summarizer)
        return None

    # -- internal state setters (emit on change) --------------------------- #
    def _set_summary_state(self, state: SummaryState) -> None:
        self._summary_state = state
        self._progress_timer.stop()  # a report held back is of the state that ends here
        self.summaryChanged.emit()

    def _shown(self) -> _Retained | None:
        """The finished summary on show: the document's last one of the chosen type."""
        return self._retained.get(self._summary_type)

    def _is_current(self, shown: _Retained) -> bool:
        """Whether a summary asked for now would be asked for the way ``shown`` was.

        Its document and type are today's: another document drops it, and the
        type is what it was found by.
        """
        asked = shown.request
        now = (self._settings.output_language, self._active_key())
        return (asked.language, asked.model_id) == now

    def _active_key(self) -> str:
        return "" if self._active is None else self._active.key

    def _set_download_info(self, info: DownloadInfo) -> None:
        """Store the download map; the model state re-derives when its state moved.

        ``allowed`` is derived here: a download click would start now. The
        subject is a catalog model a download may fetch, no acquisition job or
        hash runs, downloads are not turned off, and the folder exists with the
        space. A summary or a load holding the slot does not block it. Reading
        a file on disk again needs none of that.
        """
        info["allowed"] = self._unread_model() is not None or (
            self._downloadable
            and self._acq is None
            and info["state"] != "verifying"
            and not is_offline()
            and self._models_dir().is_dir()
            and info["diskFree"] >= info["diskNeeded"]
        )
        if info == self._download_info:
            return
        moved = info["state"] != self._download_info["state"]
        self._download_info = info
        self.downloadChanged.emit()
        if moved:
            self.modelReadyChanged.emit()

    def _publish_active(self) -> None:
        """Tell the screens when the active model or the loaded context size changed."""
        record = self._active
        n_ctx = self._get_context_size()
        facts = (
            _ActiveFacts(n_ctx=n_ctx)
            if record is None
            else _ActiveFacts(record.key, record.path, record.name, record.size_bytes, n_ctx)
        )
        if facts != self._published_model:
            switched = facts.key != self._published_model.key
            self._published_model = facts
            self.activeModelChanged.emit()
            if switched:
                self.summaryChanged.emit()  # the shown one is another model's now
        self._publish_models()

    def _publish_models(self) -> None:
        """Re-read the model list; tell the screens when it changed."""
        rows = self._get_models()
        if rows != self._models.published:
            self._models.published = rows
            self.modelsChanged.emit()
            self._publish_progress()  # a waiting summary may offer one of them

    def _get_summarizer(self) -> SummaryEngine | None:
        self._mutex.lock()
        try:
            return self._summarizer
        finally:
            self._mutex.unlock()

    def _set_summarizer(self, summarizer: SummaryEngine | None) -> None:
        self._mutex.lock()
        old = self._summarizer
        self._summarizer = summarizer
        self._mutex.unlock()
        # Close the previous model outside the lock (frees RAM/VRAM).
        if old is not None and old is not summarizer:
            old.close()
        self.modelReadyChanged.emit()

    # -- model lifecycle ---------------------------------------------------- #
    def start_up(self) -> None:
        """Read the hardware on a worker, then check the model; the window never waits."""

        def probe() -> HardwareReport | NativeLoadError:
            try:
                return self._probe()
            except NativeLoadError as exc:
                return exc

        def done(result: HardwareReport | NativeLoadError) -> None:
            if isinstance(result, NativeLoadError):
                self._on_no_engine(result.reason)
            else:
                self._on_hardware_report(result)

        def failed(error_class: str, message: str) -> None:
            self._report_error(what, error_class, message)
            self.checkModel()  # the load reads the machine again

        what = "Reading the hardware"
        self._run(what, probe, done, on_failed=failed)

    def _on_no_engine(self, reason: str) -> None:
        """No model can load in this process: say so, and list the folder without a load."""
        self._engine_error = reason
        self._post_issue("engine-unavailable", {"reason": reason})
        words, _ = issue_words("engine-unavailable", {"reason": reason})
        self._gate_failure = ("engine", words)  # an unchecked file gets no hash either
        self._set_load_error(("load-failed", words))

        def listed(listing: _Listing | OSError) -> None:
            self._on_relisted(listing)
            self._refresh_download_info()

        self._list_models(listed)

    def _on_hardware_report(self, report: HardwareReport) -> None:
        """Keep the start-up report and pick the model this machine fits; then check the model.

        The pick comes first, so the first map the check publishes already
        names the recommended model.
        """
        self._keep_report(report)
        self._pick_model()
        self.checkModel()

    def _pick_model(self) -> None:
        """Pick the model this machine fits under the graphics mode and crash guard as they are.

        Every screen that recommends a model reads this one pick. With no model
        to describe, the download map describes the pick, so it moves along.
        """
        report = self._report
        if report is None:  # the start-up read picks
            return
        before = self._subject().model_id
        self._tier = recommend_tier(
            report, CATALOG, self._settings.gpu_mode, guard_suspended=self._guard_suspended()
        )
        self._publish_first_run()
        self._publish_models()
        if self._models.shown and self._subject().model_id != before:
            self._refresh_download_info()

    def _keep_report(self, report: HardwareReport | None) -> None:
        """Store a machine report; ``None`` (nothing new was read) keeps the stored one."""
        if report is None:
            return
        self._report = report
        self.settingsChanged.emit()  # the effective thread count reads it
        self.computeChanged.emit()

    def _models_dir(self) -> Path:
        return resolve_models_dir(self._settings.models_dir)

    def _in_folder(self, record: ModelRecord) -> bool:
        """Whether ``record`` lies in the models folder in use, not in one left behind."""
        return record.path.parent == self._models_dir()

    def checkModel(self) -> None:
        """List the models folder off the GUI thread, then load the saved model or say why not."""
        self._list_models(self._on_listing)

    def _list_models(
        self,
        then: Callable[[_Listing | OSError], None],
        *,
        on_failed: Callable[[str, str], None] | None = None,
    ) -> None:
        """List the models folder off the GUI thread, keep the rows, then call ``then``.

        ``then`` runs even for a listing that a newer one overtook, since it may
        start a load; only the rows are dropped. A listing of a folder left
        behind meanwhile is dropped whole.
        """
        self._models.started += 1
        number = self._models.started
        models_dir = self._models_dir()

        def done(listing: _Listing | OSError) -> None:
            if models_dir != self._models_dir():
                log_debug("Listing the models: dropped, the models folder changed")
                return
            settled = False
            if isinstance(listing, _Listing):
                self._models.keep(number, listing)
                self._end_settled_issues()
                settled = self._end_settled_failure()
            then(listing)
            self._publish_models()
            if settled:  # the download map may still show it
                self._refresh_download_info()

        work = functools.partial(_list_folder, models_dir)
        self._run("Listing the models", work, done, on_failed=on_failed)

    @Slot()
    def refreshModels(self) -> None:
        """List the models folder again; loads nothing."""
        self._relist()

    def _relist(self) -> None:
        """List the folder for the screens only: no load, no status text, and never the slot."""

        def failed(_error_class: str, _message: str) -> None:  # the class is logged already
            log_warning("The model list was not refreshed; the last one stays")

        self._list_models(self._on_relisted, on_failed=failed)

    def _on_relisted(self, listing: _Listing | OSError) -> None:
        """Find the active model in the rows now shown; an unreadable folder changes nothing.

        A model loaded, loading or waiting stays the active one, whatever is
        saved and even when its file is gone. One still loaded from a folder
        left behind says nothing here: the folder change settles it.
        """
        if isinstance(listing, OSError):
            log_warning(f"models folder unreadable ({type(listing).__name__}); the last list stays")
            return
        current = self._current_request()
        if current is not None:
            record = current.record
            if not self._in_folder(record):
                return
            rows = (row for row in self._models.rows if row.key == record.key)
            self._active, self._active_missing = next(rows, record), None
            stale = self._failure is not None
            self._folder_reads()
        elif self._acq is not None or self._models.shown != self._models.started:
            return  # a job may have the file mid-move, or a newer listing is on its way
        else:
            resolution = resolve_active_model(self._settings.active_model, self._models.rows)
            found = resolution.record if isinstance(resolution, Resolved) else None
            stale = found != self._active
            if self._failure is not None and self._models_dir().is_dir():
                stale = True
                self._folder_reads()
            self._active = found
            if found is not None:
                self._clear_issue("model-file-missing")
            self._active_missing = resolution if isinstance(resolution, Missing) else None
        self._publish_active()
        if stale:  # the download map still names another file, or the folder's old failure
            self._refresh_download_info()

    def _refresh_status(self, key: str) -> None:
        """Read row ``key``'s file status again; the listing holds the rest.

        A listing under way may have read the old status already, so one more follows it.
        """
        row = next((row for row in self._models.rows if row.key == key), None)
        if row is not None:
            self._models.statuses[key] = _row_status(row, self._models_dir())
        self._publish_models()
        if self._models.started != self._models.shown:
            self._relist()

    def _fail_folder(self) -> None:
        """The models folder is gone or cannot be read: the download map and a problem say so."""
        folder = str(self._models_dir())
        self._failure = ("folder", _error_text("folder", folder=folder))
        facts = {"folder": folder}
        if resolve_models_dir(None) != self._models_dir():
            facts["default_folder"] = ""
        self._post_issue("models-folder-missing", facts)

    def _folder_reads(self) -> None:
        """The models folder can be read: nothing says otherwise any more."""
        self._failure = None
        self._clear_issue("models-folder-missing")

    def _on_listing(self, listing: _Listing | OSError) -> None:
        """Resolve the saved model: load it, or keep it missing with nothing substituted."""
        self._active = None
        self._active_missing = None
        self._first_run.unset = False
        if isinstance(listing, OSError):
            log_warning(f"models folder unreadable ({type(listing).__name__})")
            self._models.rows = []
            self._fail_folder()
            self._publish_active()
            self._refresh_download_info()
            self._publish_first_run()
            return
        # A chosen folder that is gone lists every model absent; say why.
        if self._models_dir().is_dir():
            self._folder_reads()
        else:
            self._fail_folder()
        resolution = resolve_active_model(self._settings.active_model, listing.rows)
        self._first_run.unset = isinstance(resolution, Unset)
        match resolution:
            case Resolved(record):
                self._active = record
                self.request_load(record, "startup")
            case Missing(key, config) as missing:
                self._active_missing = missing
                if self._failure is None:  # else the folder is the reason
                    name = Path(key).name if config is None else config.name
                    file = Path(key).name if config is None else config.filename
                    self._post_file_missing({"name": name, "file": file}, config)
            case Unset():
                pass
        self._publish_active()
        self._refresh_download_info()
        self._publish_first_run()

    def _subject(self) -> _Subject:
        """The model the download map describes.

        The running job's model, else the resolved one, else the missing one,
        else the default; a missing local path has no file to look at.
        """
        job = self._acq
        if isinstance(job, _ImportJob):
            return job.subject
        if job is not None:
            return self._entry_subject(job.entry)
        if self._active is not None:
            return self._record_subject(self._active)
        if self._active_missing is not None:
            key, config = self._active_missing.key, self._active_missing.config
            if config is None:
                return _Subject(key, Path(key).name, None, None, 0)
            return self._entry_subject(config)
        wanted = DEFAULT_MODEL_ID if self._tier is None else self._tier.entry_id
        return self._entry_subject(next(entry for entry in CATALOG if entry.id == wanted))

    def _record_subject(self, record: ModelRecord) -> _Subject:
        return _Subject(record.key, record.name, record.config, record.path, record.size_bytes)

    def _entry_subject(self, entry: ModelConfig) -> _Subject:
        path = self._models_dir() / entry.filename
        return _Subject(entry.id, entry.name, entry, path, entry.size_bytes)

    def _refresh_download_info(self) -> None:
        """Publish the download map for the current subject; a running job publishes its own."""
        if self._acq is None:
            self._set_download_info(self._rest_info())

    def _publish_job_end(self, entry: ModelConfig) -> None:
        """Publish the download map once a job for ``entry`` ended.

        It is the active model's again: the other one's row tells how its job
        went. With no active model it stays at ``entry``, whose job the next
        click may take up again.
        """
        if self._active is not None:
            self._refresh_download_info()
        else:
            self._set_download_info(self._rest_info(self._entry_subject(entry)))

    def _rest_info(self, subject: _Subject | None = None) -> DownloadInfo:
        """The download map for ``subject`` (by default the current one), read from its files."""
        subject = subject or self._subject()
        models_dir = self._models_dir()
        entry = subject.config
        info = self._download_info.copy()
        info["state"], failure = self._at_rest(subject, models_dir)
        info["errorKind"], info["error"] = failure
        info["modelId"] = subject.model_id
        info["name"] = subject.name
        info["bytesTotal"] = float(subject.size_bytes)
        info["rate"] = 0.0
        info["etaSeconds"] = -1.0
        info["attempt"] = 1
        info["retryInSeconds"] = None
        info["host"] = download_host()
        info["url"] = "" if entry is None else download_url(entry)
        info["sha256"] = "" if entry is None else entry.sha256
        sidecar = None if subject.path is None else read_sidecar(subject.path)
        info["hashedAt"] = "" if sidecar is None else sidecar.hashed_at
        needed = free = done = 0
        if entry is not None and models_dir.is_dir():
            needed, free = _disk_need(entry, models_dir)
            # The part a download would resume from: what the need leaves out.
            done = entry.size_bytes + DISK_HEADROOM_BYTES - needed
        info["bytesDone"] = float(done)
        info["diskNeeded"] = float(needed)
        info["diskFree"] = float(free)
        if self._acq is None:  # a job's own subject is never the one a click would fetch
            self._downloadable = self._fetchable(entry) is not None
        return info

    def _fetchable(self, entry: ModelConfig | None) -> str | None:
        """``entry``'s id, if a download may fetch it: never without an engine to run it."""
        if entry is None or entry.retired or self._engine_error is not None:
            return None
        return entry.id

    def _at_rest(
        self, subject: _Subject, models_dir: Path
    ) -> tuple[DownloadState, tuple[str, str]]:
        """The subject's state with no job running, and its error's kind and words.

        The last failure decides, else the file's status. A damaged file whose
        Repair failed stays ``damaged`` while a model is in use: its next step is
        that Repair. An unchecked file reads as ``verifying``: its load hashes it
        before anything calls it good or bad, so ``unchecked`` never reaches the
        screens. One the gate's hash could not finish reads as ``failed``, and
        so does a file that nothing loads, or that changed under its loaded model.
        """
        if self._failure is not None:
            return "failed", self._failure
        failure = self._job_failure_of(subject)
        path = subject.path
        status = "missing" if path is None else file_status(models_dir, subject.config, path)
        if failure is not None:
            repairable = status == "damaged" and self._loaded is not None
            return ("damaged" if repairable else "failed"), failure
        if status == "unchecked" and self._gate_failure is not None:
            return "failed", self._gate_failure
        changed = status == "unchecked" and path is not None and self._runs_unwatched(path)
        if changed or self._unloaded(status):
            return "failed", ("source", _NOT_CHECKED if status == "unchecked" else _NOT_LOADED)
        return ("verifying" if status == "unchecked" else status), ("", "")

    def _unloaded(self, status: FileStatus) -> bool:
        """Whether a file of ``status`` waits for a load that nobody asked for.

        One came into the folder by hand, and listing the folder loads nothing.
        A file that was checked and then failed to load has had its load.
        """
        if self._current_request() is not None or self._engine_error is not None:
            return False
        good = status in {"verified", "imported"} and self.load_error is None
        return good or status == "unchecked"

    def _runs_unwatched(self, path: Path) -> bool:
        """Whether the loaded model runs from ``path`` and no load waits that would hash it."""
        return self._pending is None and self._is_loaded(path)

    def _unread_model(self) -> ModelRecord | None:
        """The active model if its file waits for a load to read it: none came, or none could."""
        record = self._active
        if record is None or self._acq is not None:
            return None
        return record if self._unloaded(_row_status(record, self._models_dir())) else None

    def _job_failure_of(self, subject: _Subject) -> tuple[str, str] | None:
        """How the last acquisition job for ``subject`` failed, if it did."""
        if self._job_failure is None or self._job_failure.model_id != subject.model_id:
            return None
        return self._job_failure.error

    def _post_file_missing(self, facts: dict[str, object], config: ModelConfig | None) -> None:
        """The saved model has no file here: name both, and offer the ways to get one."""
        facts["folder"] = str(self._models_dir())
        facts |= model_facts("missing", catalog_id=self._fetchable(config), fallback_key=None)
        previous = self._previous_models_dir
        if previous is not None and _is_folder(resolve_models_dir(previous or None)):
            facts["previous_folder"] = previous
        self._post_issue("model-file-missing", facts)

    def _post_load_failure(
        self, record: ModelRecord, error: LoadError, *, failed: ModelRecord | None = None
    ) -> None:
        """Report that ``record`` did not load, by the failure's kind and its file's status.

        ``failed`` is the model whose own failure brought ``record`` back.
        """
        if self._engine_error is not None:  # no model is to blame
            self._post_issue("engine-unavailable", {"reason": self._engine_error})
            return
        kind, message = error
        status = _row_status(record, self._models_dir())
        facts: dict[str, object] = {"name": record.name, "file": record.path.name}
        if failed is not None:
            facts["failed"] = failed.name
        if kind == "load-failed":
            if status in {"missing", "partial"}:
                self._post_file_missing(facts, record.config)
                return
            facts["status"] = status if self._gate_failure is None else "unread"
            facts |= model_facts(
                status,
                catalog_id=self._fetchable(record.config),
                fallback_key=self.fallback_candidate(),
            )
        elif kind == "refused":
            # The refusal found in the listing is a bare code.
            code = record.refusal
            facts["message"] = refusal_message(code, record.path.name) if code else message
        self._post_issue(f"model-{kind}", facts)

    def fallback_candidate(self) -> str | None:
        """After a failed load: the model the unset rule picks among those that did not fail."""
        if self._failed_key is None:
            return None
        rows = [row for row in self._models.rows if row.key not in self._models.last_errors]
        resolution = resolve_active_model(None, rows)
        return resolution.record.key if isinstance(resolution, Resolved) else None

    def _persist_active_model(self, record: ModelRecord, *, replace: bool = False) -> None:
        """Save ``record`` as the model to start with.

        A saved one stays, unless ``replace``: the user chose ``record`` and it loaded.
        """
        saved = self._settings.active_model
        if saved == record.key or (saved is not None and not replace):
            return
        self._settings.active_model = record.key
        _ = self._save_setting("active_model")
        self._publish_first_run()

    @Slot(str)
    def selectModel(self, key: str) -> None:
        """Switch to model ``key``; if it cannot load, the model it replaces comes back.

        A running summary is stopped and starts over on the model that loads.
        Nothing happens for a key with no usable file, or for the model already
        loaded, loading or waiting to load.
        """
        record = next((row for row in self._models.rows if row.key == key), None)
        if record is None or not record.present or record.refusal is not None:
            log_warning(f"Select ignored, no usable model file: {Path(key).name}")
            return
        current = self._current_request()
        if current is not None and current.record.key == key:
            log_debug("Select ignored: the model is loaded, loading or waiting to load")
            return
        # The model in place, else the one building; one that only waits was never loaded.
        held = self._loaded or self._inflight
        self._switch_to(record, None if held is None else held.request.record)

    def _switch_to(self, target: ModelRecord, previous: ModelRecord | None) -> None:
        """Load ``target`` and save it as the model to start with, or fall back to ``previous``."""
        self.request_load(
            target,
            "switch",
            on_loaded=functools.partial(self._on_switched, target),
            on_failed=functools.partial(self._on_switch_failed, target, previous),
        )

    def _on_switched(self, target: ModelRecord) -> None:
        """The chosen model is in place: name it and save it as the one to start with."""
        self._follow(target)
        self._persist_active_model(target, replace=True)

    def _on_switch_failed(
        self, target: ModelRecord, previous: ModelRecord | None, error: LoadError
    ) -> None:
        """Bring back the model ``target`` replaced, unless the user already chose another.

        One in a models folder left behind never comes back.
        """
        waiting = self._pending
        if waiting is not None and waiting.record.key != target.key:
            # Should that one fail too, it falls back past the model that just did.
            self._pending = replace(
                waiting,
                on_failed=functools.partial(self._on_switch_failed, waiting.record, previous),
            )
            return
        if previous is None or previous.key == target.key:
            self._post_load_failure(target, error)
            return
        if not self._in_folder(previous):
            self._post_load_failure(target, error)
            self._relist()  # finds the saved model again, or that it is not here
            return
        self._follow(previous)
        issue = {
            "failed": target.name,
            "key": target.key,
            "kind": error[0],
            "kept": previous.name,
        }
        self.request_load(
            previous,
            "switch",
            on_loaded=functools.partial(self._post_issue, "model-switch-failed", issue),
            on_failed=functools.partial(self._on_rollback_failed, previous, target),
        )

    def _on_rollback_failed(
        self, previous: ModelRecord, target: ModelRecord, error: LoadError
    ) -> None:
        """Neither model loads: say so and stop; nothing else is tried."""
        self._post_load_failure(previous, error, failed=target)

    @Slot(str)
    def removeModel(self, key: str) -> None:
        """Delete model ``key``'s file; one in use is refused, and nothing is stopped for it.

        A running summary ends first, and the question is asked again then: a
        message says that it waits. A link loses only itself. A delete that
        fails or is refused is reported.
        """
        record = next((row for row in self._models.rows if row.key == key), None)
        if record is None or not self._may_remove(record):
            log_warning(f"Remove ignored, no model file or one in use: {Path(key).name}")
            if record is not None and os.path.lexists(record.path):
                self._refuse_remove(record)
            return
        sidecar = None if record.config is None else sidecar_path(record.path)

        def remove() -> OSError | None:
            try:
                remove_model(record, sidecar=sidecar)
            except OSError as exc:
                return exc
            return None

        waits = self._slot_holder is not None
        if not self.run_model_file_op(
            record.path,
            remove,
            on_done=functools.partial(self._on_removed, record),
            should_run=functools.partial(self._may_remove, record),
        ):
            log_warning(f"Remove refused, the model file is about to load: {record.path.name}")
            self._refuse_remove(record)
        elif waits:
            name = record.path.name
            self.toast.emit(
                f"{name} will be deleted when the current work ends. Keep the app open until then."
            )

    def _refuse_remove(self, record: ModelRecord) -> None:
        """Say that something here still uses ``record``'s file."""
        facts = {"file": record.path.name, "reason": "in-use"}
        self._post_issue("model-remove-failed", facts)

    def _may_remove(self, record: ModelRecord) -> bool:
        """Whether ``record``'s file is still in the models folder and nothing here uses it.

        The active model, one loaded, loading or waiting to, and a running
        job's model are in use, by whichever path they reach the file.
        """
        if not self._in_folder(record) or not os.path.lexists(record.path):
            return False
        paths = [request.record.path for request in self._load_requests()]
        if self._active is not None:
            paths.append(self._active.path)
        job_path = None if self._acq is None else self._subject().path
        if job_path is not None:
            paths.append(job_path)
        return not any(same_file(path, record.path) for path in paths)

    def _on_removed(self, record: ModelRecord, error: OSError | None) -> None:
        """List the folder again, and report a delete that failed."""
        if error is not None:
            detail = {"file": record.path.name, "error": type(error).__name__}
            self._post_issue("model-remove-failed", detail)
        if not os.path.lexists(record.path):  # gone, even if its verification record stayed
            _ = self._models.last_errors.pop(record.key, None)
            # Another model's failed job stays on the map; it may have waited for this space.
            if self._download_info["modelId"] in {record.key, self._subject().model_id}:
                self._refresh_download_info()
        self._relist()

    def _follow(self, record: ModelRecord) -> None:
        """Make ``record`` the model the screens describe; a newer row of it stays."""
        if self._active is None or self._active.key != record.key:
            self._active, self._active_missing = record, None
            self._publish_active()
            self._refresh_download_info()

    def request_load(
        self,
        target: ModelRecord | None,
        trigger: LoadTrigger,
        *,
        on_loaded: Callable[[], None] | None = None,
        on_failed: Callable[[LoadError], None] | None = None,
    ) -> None:
        """Ask for ``target`` to become the loaded model.

        One load runs at a time and one request waits for the slot; a newer
        request replaces the waiting one. A request for what is loaded or
        loading is a no-op, unless it takes back another model's waiting one.
        ``None`` re-requests the waiting target, else the one building, else the
        loaded one; a graphics reload keeps all that was asked of a waiting one.
        A model loaded from a models folder left behind is never re-requested.
        ``on_loaded`` runs once the model is in place; ``on_failed`` receives the
        failure after ``load_error`` holds it, and reports it: without one the
        failure is raised as a problem here. Both run before the slot is free.
        """
        if self._quitting:
            return
        if target is None:
            current = self._current_request()
            if current is None:
                log_debug(f"load ({trigger}): nothing to load")
                return
            target = current.record
            if not self._in_folder(target):
                log_debug(f"load ({trigger}): ignored, the models folder changed")
                return
            if current is self._pending and trigger == "graphics":
                trigger = current.trigger
                on_loaded, on_failed = current.on_loaded, current.on_failed
        key = _load_key(target, self._snapshot())
        waiting = self._pending
        if (waiting is None or waiting.record.key == target.key) and any(
            job is not None and job.key == key for job in (self._loaded, self._inflight)
        ):
            log_debug(f"load ({trigger}): already loaded or loading")
            return
        stop = trigger in _STOPPING_TRIGGERS or (waiting is not None and waiting.stop)
        self._pending = _LoadRequest(target, trigger, on_loaded, on_failed, stop=stop)
        self._publish_models()  # its row offers no Select from here on
        if self._active is not None and self._active.key == target.key:
            self._refresh_download_info()  # a file that nothing loaded is being read now
        if self._slot_holder is None:
            self._pump()
        elif stop:
            self._stop_for_model_change()

    def _current_request(self) -> _LoadRequest | None:
        """The load that is waiting, else the one building, else the one loaded."""
        return (
            self._pending
            or (self._inflight.request if self._inflight else None)
            or (self._loaded.request if self._loaded else None)
        )

    def release_model(self) -> None:
        """Free the loaded model; a batch ends, a running summary waits for the next one."""
        self._stop_for_model_change()
        self._enqueue(self._unload)

    def run_model_file_op(
        self,
        path: Path,
        op: Callable[[], _T],
        *,
        on_done: Callable[[_T], None] | None = None,
        on_crashed: Callable[[], None] | None = None,
        should_run: Callable[[], bool] | None = None,
    ) -> bool:
        """Run ``op`` on a model file once nothing uses it; ``False`` = refused.

        While ``path`` is being loaded or waits to be, nothing runs or queues
        and nothing is emitted. The loaded file is unloaded first: a running
        call is stopped and ends before that. ``op`` runs off the GUI thread,
        holding the slot; ``on_done`` gets its result here once the slot is free.
        ``on_crashed`` runs in its place after an error ``op`` did not foresee,
        which is reported here.
        ``should_run`` is asked here when the slot frees: ``False`` drops the
        operation, and nothing unloads, runs or reports.
        """
        loading = (self._pending, self._inflight.request if self._inflight else None)
        if any(request is not None and same_file(request.record.path, path) for request in loading):
            log_debug("model file operation refused: the file is being loaded")
            return False
        what = "Model file operation"
        unload = self._is_loaded(path)
        if unload:
            self._stop_for_model_change()

        def finished(result: _T) -> None:
            self._release_slot()
            if on_done is not None:
                on_done(result)

        def crashed(error_class: str, message: str) -> None:
            self._fail_holder(what, error_class, message)
            if on_crashed is not None:
                on_crashed()

        def run() -> None:
            if should_run is not None and not should_run():
                return
            self._claim_slot("file")
            if unload:
                self._unload()
            self._run(what, op, finished, on_failed=crashed, waits_on_quit=True)

        self._enqueue(run)
        return True

    def _is_loaded(self, path: Path) -> bool:
        """Whether the loaded model runs from ``path``."""
        loaded = self._loaded
        return loaded is not None and same_file(loaded.request.record.path, path)

    def _guard_suspended(self) -> bool:
        """Whether a crash inside a GPU call turned the GPU off for this version."""
        return hardware.gpu_guard_check(__version__).suspended

    def _snapshot(self) -> _LoadSnapshot:
        return _LoadSnapshot(
            request=self._settings.gpu_mode,
            threads=self._settings.n_threads,
            guard_suspended=self._guard_suspended(),
            session_fallback=self._session_fallback,
            report=self._report,
            ram_total=(self._report or self._cpu_report).ram_total,
            models_dir=self._models_dir(),
        )

    def _enqueue(self, action: Callable[[], None]) -> None:
        """Run ``action`` once the slot is free, after what was queued before it."""
        self._queued.append(action)
        self._pump()

    def _unload(self) -> None:
        self._loaded = None
        self._loaded_plan = None
        self._set_summarizer(None)
        self._publish_active()
        self.computeChanged.emit()

    def _set_pending_switch(self, *, pending: bool) -> None:
        if self._pending_switch != pending:
            self._pending_switch = pending
            self.computeChanged.emit()

    def _start_load_job(self) -> None:
        """Start the waiting load, re-keyed with the settings now; free the old model first.

        The device is planned on the worker, after the free, so it sees the
        memory the old model gave back.
        """
        request = self._pending
        self._pending = None
        if request is None or self._quitting:
            return
        snapshot = self._snapshot()
        self._set_pending_switch(pending=False)  # a waiting switch is applied, or was reverted
        key = _load_key(request.record, snapshot)
        if self._loaded is not None and self._loaded.key == key:
            log_debug(f"load ({request.trigger}): already loaded")
            self._follow(request.record)  # a listing may have named the model given up for it
            self._publish_models()  # the model given up for it is not waiting any more
            self._queue_resume(loaded=True)  # a batch waiting for this reload goes on
            return
        self._claim_slot("load")
        self._inflight = _LoadJob(request, key)
        self._gate_failure = None  # this load's gate hashes again
        self._set_load_phase("building")
        self._unload()  # two models never coexist (a reload would run out of VRAM)
        self._run_posting(
            "Loading the model",
            lambda post: self._load_job_worker(request.record, snapshot, post),
            self._on_load_job_done,
            self._on_load_post,
            on_failed=self._on_load_job_crashed,
        )

    def _on_load_job_crashed(self, error_class: str, _message: str) -> None:
        """An error the load did not foresee is a failed load like any other."""
        self._on_load_job_done(_JobResult(("load-failed", failure_text(error_class)), None))

    def _load_job_worker(
        self, record: ModelRecord, snapshot: _LoadSnapshot, post: Callable[[_LoadPost], None]
    ) -> _JobResult:
        """Gate the file, size the context, plan the device and build, off the GUI thread.

        The gate hashes a catalog file that was never checked, once, and lets
        only a verified catalog file or a local one through. A failure comes
        back as its ``LoadError``. Each plan built, the CPU fallback's too,
        posts ``building`` and checks the free memory first. A machine report
        the job had to read itself comes back with the result, so the bridge
        shows the counts the plan was made from. Once the app is closing, the
        load ends before its next step; what it returns then is never shown.
        """

        def step(post_next: _LoadPost) -> None:
            self._end_load_at_quit()
            post(post_next)

        try:
            status = load_gate(
                record.config,
                record.path,
                snapshot.models_dir,
                on_verifying=lambda: post(_GateHash()),
                on_progress=lambda progress: step(_GateHash(progress)),
            )
        except OSError as exc:  # no sidecar was written; the file stays unchecked
            return _JobResult(("load-failed", str(exc)), None, unhashed=True)
        if status not in LOADABLE_STATUSES:
            return _JobResult(("load-failed", status), None, unhashed=status == "unchecked")
        facts = record.facts
        if facts is None:
            return _JobResult(("refused", record.refusal or "model file missing"), None)
        read: HardwareReport | None = None
        try:
            report = hardware.refresh(snapshot.report or self._probe())
            read = None if snapshot.report is not None else report
            n_ctx, model_n_ctx, ceiling = _context_size(record, report.ram_total)
            log_info(
                f"n_ctx {n_ctx} (model {model_n_ctx}, "
                f"ceiling {'none' if ceiling is None else ceiling})"
            )

            def plan(session_fallback: PlanReason | None) -> ComputePlan:
                self._end_load_at_quit()  # after the hash, and before a fallback build
                return hardware.plan_compute(
                    report,
                    facts,
                    n_ctx=n_ctx,
                    request=snapshot.request,
                    threads=snapshot.threads,
                    guard_suspended=snapshot.guard_suspended,
                    session_fallback=session_fallback,
                )

            def job_factory(job: ModelRecord, job_plan: ComputePlan, job_ctx: int) -> SummaryEngine:
                post("building")
                now = hardware.refresh(report)
                if hardware.ram_is_low(job_plan, now):
                    post(_RamLow(need_bytes=job_plan.ram_need, available_bytes=now.ram_available))
                self._end_load_at_quit()
                return self._factory(job, job_plan, job_ctx)

            loaded = hardware.build_summarizer(
                job_factory,
                record,
                n_ctx=n_ctx,
                plan=plan(snapshot.session_fallback),
                allow_fallback=snapshot.request == GPU_MODE_AUTO,
                on_preparing=lambda: step("warming"),
                plan_cpu=lambda: plan(hardware.REASON_FALLBACK_LOAD),
                ceiling=ceiling,
            )
        except hardware.LoadCancelledError:
            return _JobResult(("load-failed", "the app is closing"), read)
        except Exception as exc:  # the native loader's errors have no common base
            logger = get_logger()
            logger.debug("Loading the model failed", exc_info=True)
            return _JobResult(_load_failure(exc, record), read)
        return _JobResult(loaded, read)

    def _end_load_at_quit(self) -> None:
        """Raise when the app is closing; the load's worker asks before each step.

        The flag needs no lock: the GUI thread sets it once and never takes it
        back, and a step that just missed it is the last one.
        """
        if self._quitting:
            raise _QuitDuringLoadError

    def _on_load_post(self, post: object) -> None:
        """Show a phase the running load reached, its gate's hash, or its memory warning."""
        if isinstance(post, _RamLow):
            self._note_ram(post)
        elif isinstance(post, _GateHash):
            if self._acq is not None:  # a running job publishes its own map
                return
            info = self._download_info.copy()
            if self._inflight is not None:
                record = self._inflight.request.record
                if info["modelId"] != record.key:  # the map still describes the model before it
                    info = self._rest_info(self._record_subject(record))
            info["state"] = "verifying"
            progress = post.progress or TransferProgress(0, int(info["bytesTotal"]), 0.0, None)
            self._set_download_info(_with_progress(info, progress))
        else:
            if post == "building":  # each build is checked anew
                self._note_ram(None)
            self._set_load_phase(cast("LoadPhase", post))

    def _note_ram(self, low: _RamLow | None) -> None:
        """Keep the running load's memory warning; how the load ends decides what it says."""
        if self._inflight is not None:
            self._inflight = replace(self._inflight, ram_low=low)

    def _settle_ram(self, job: _LoadJob, *, loaded: bool) -> None:
        """Keep, raise or end the memory warning, now that ``job``'s last build is over.

        Config states a shortfall either way. A warning needs a smaller model to
        point to; a build that failed for want of memory says so itself.
        """
        low, record = job.ram_low, job.request.record
        if low is None:
            if loaded:
                self._ram_shortfall = None
                self._issue_event("unwarned-build")
            return
        self._ram_shortfall = low
        if loaded and record.key not in self._ram_low_keys and self._has_smaller(record):
            self._ram_low_keys |= {record.key}
            facts = {
                "name": record.name,
                "need_bytes": low.need_bytes,
                "available_bytes": low.available_bytes,
            }
            self._post_issue("ram-low", facts)

    def _has_smaller(self, record: ModelRecord) -> bool:
        """Whether the catalog holds a smaller model than ``record`` that this machine can run."""
        ram = (self._report or self._cpu_report).ram_total / _GIB
        return any(
            not entry.retired
            and entry.id != record.key
            and entry.size_bytes < record.size_bytes
            and entry.min_ram_gb <= ram
            for entry in CATALOG
        )

    def _on_load_job_done(self, done: _JobResult) -> None:
        """Publish the model or record why it failed, tell the caller, then free the slot."""
        job = self._inflight
        self._inflight = None
        if job is None:
            return
        self._keep_report(done.read)  # before the publish compares the thread counts
        result = done.outcome
        error, loaded = (result, None) if isinstance(result, tuple) else (None, result)
        if self._quitting:
            if loaded is not None:
                loaded.summarizer.close()
            self._set_load_phase("idle")
            self._release_slot()
            return
        request = job.request
        self._settle_ram(job, loaded=loaded is not None)
        if loaded is not None:
            _ = self._models.last_errors.pop(request.record.key, None)
            failure = self._job_failure
            # The map is this model's from here on, and no chosen file's.
            if failure and (failure.chosen_file or failure.model_id == request.record.key):
                self._job_failure = None
            self._keep_loaded(job, loaded)
            self._issue_event("failed-key-loaded", request.record.key)
            self._issue_event("model-ready")
            if request.on_loaded is not None:
                request.on_loaded()
            self._publish_active()
            self._persist_active_model(request.record)
        self._failed_key = None if error is None else request.record.key
        if error is not None:  # its row says so until it loads
            self._models.last_errors[request.record.key] = _LAST_ERROR_COPY[error[0]]
        self._set_load_error(error)
        self._gate_failure = ("source", _error_text("source", "gate")) if done.unhashed else None
        self._refresh_download_info()  # the gate may have hashed the file
        self._refresh_status(request.record.key)
        self._set_load_phase("idle")
        self.computeChanged.emit()
        if error is not None:
            self._report_load_failure(request, error)
        self._queue_resume(loaded=error is None)
        self._release_slot()

    def _report_load_failure(self, request: _LoadRequest, error: LoadError) -> None:
        """Log a failed load and tell the caller who asked for it, else raise it as a problem."""
        log_error(f"Loading the model failed ({error[0]}): {error[1]}")
        if request.on_failed is None:
            self._post_load_failure(request.record, error)
        else:
            request.on_failed(error)

    def _keep_loaded(self, job: _LoadJob, loaded: hardware.Loaded[SummaryEngine]) -> None:
        """Publish a built model; one that fell back from the GPU keeps the session on the CPU."""
        self._loaded_plan = loaded.plan
        if loaded.fallback_reason is not None:
            self._session_fallback = hardware.REASON_FALLBACK_LOAD
            path, n_ctx, identity = job.key
            # The key the next load computes now, so asking for this model again stays a no-op.
            fallen_back = replace(identity, session_fallback=self._session_fallback)
            job = replace(job, key=(path, n_ctx, fallen_back))
            log_info("GPU off for the rest of the session: the model loaded on the CPU")
            self._post_gpu_fallback()
        threads = self._get_threads()
        if threads != loaded.plan.n_threads:  # the count changed while the model was building
            loaded.summarizer.set_threads(threads)
        self._loaded = job
        self._set_summarizer(loaded.summarizer)

    def _post_gpu_fallback(self) -> None:
        """Raise the fallback notice once per session; one notice covers both fallbacks."""
        if not self._gpu_fallback_posted:
            self._gpu_fallback_posted = True
            self._post_issue("gpu-fallback", {"reason": self._session_fallback})

    def _on_gpu(self) -> bool:
        """Whether the loaded model runs on a graphics card; read on the GUI thread."""
        plan = self._loaded_plan
        return plan is not None and plan.device is not None

    def _on_gpu_fatal(
        self, op: str, fatal: _GpuFatal, resume: Callable[[bool], None] | None
    ) -> None:
        """Keep the session on the processor and reload there once the slot is free.

        ``resume`` is told whether the reload loaded; the caller frees the slot.
        """
        self._session_fallback = hardware.REASON_FALLBACK_INFERENCE
        # The class only: an exception's message can carry document text.
        log_warning(f"{op}: the graphics card failed ({fatal.exc_class}); reloading on the CPU")
        self._post_gpu_fallback()
        self._resume_after_reload = resume
        self.request_load(None, "graphics")

    def _queue_resume(self, *, loaded: bool) -> None:
        """Hand a waiting continuation the reload's result; it runs on the slot the load frees."""
        resume, self._resume_after_reload = self._resume_after_reload, None
        if resume is not None:
            self._enqueue(functools.partial(resume, loaded))

    def _set_load_phase(self, phase: LoadPhase) -> None:
        if self.load_phase != phase:
            self.load_phase = phase
            self.modelReadyChanged.emit()

    def _set_load_error(self, error: LoadError | None) -> None:
        if self.load_error != error:
            self.load_error = error
            self.modelReadyChanged.emit()

    @Slot(str)
    def beginDownload(self, model_id: str) -> None:
        """Download, resume, retry or repair ``model_id`` (``""`` = the subject) on a daemon job.

        An id outside the catalog, or retired, is refused before any check and
        changes nothing. One acquisition job runs at a time: a click while one
        runs is ignored. A damaged file is repaired; one that no load has read
        to its end is loaded, which reads it. A file that is here already counts
        as downloaded, and a downloaded one loads only when no model is loaded,
        loading or waiting.
        """
        unread = self._unread_model()
        if unread is not None and unread.key == (model_id or self._subject().model_id):
            self._load_unread(unread)
            return
        entry = downloadable_entry(model_id or self._subject().model_id, CATALOG)
        if entry is None:
            return
        if self._engine_error is not None:  # gigabytes that nothing here could run
            self._post_issue("engine-unavailable", {"reason": self._engine_error})
            return
        if self._acq is not None:
            log_info(f"download {entry.id}: ignored, a {self._acq.kind} job is running")
            self.toast.emit(_JOB_RUNNING)
            return
        models_dir = self._models_dir()
        status = file_status(models_dir, entry, models_dir / entry.filename)
        if status == "damaged":
            self._repair(entry)
            return
        if status not in {"missing", "partial"}:
            log_info(f"download {entry.id}: the file is {status}; nothing to download")
            self._list_models(functools.partial(self._on_acquired, entry.id))
            return
        self._job_failure = None
        job = _AcquisitionJob("download", entry)
        self._start_transfer(job, functools.partial(self._on_download_done, entry))

    def _load_unread(self, record: ModelRecord) -> None:
        """Load the active model ``record``, whose file no load has read to its end.

        The user asked for it, so once it loads it is the one to start with.
        """
        log_info(f"retry {record.key}: loading the file that is here")
        self._job_failure = None
        saved = functools.partial(self._persist_active_model, record, replace=True)
        self.request_load(record, "startup", on_loaded=saved)

    def _start_transfer(
        self,
        job: _AcquisitionJob,
        on_done: Callable[[Path | AcquisitionError | AcquisitionCancelledError], None],
    ) -> None:
        """Run ``job``'s pinned transfer; ``on_done`` gets where the bytes are, or why not.

        Not once the app quits: Repair's first move can end that late.
        """
        if self._quitting:
            return
        entry, models_dir = job.entry, self._models_dir()
        job.kind = "download"

        def work(
            post: Callable[[object], None],
        ) -> Path | AcquisitionError | AcquisitionCancelledError:
            try:
                return download(
                    entry, models_dir, on_progress=post, should_cancel=job.cancel.is_set
                )
            except (AcquisitionError, AcquisitionCancelledError) as exc:
                return exc

        self._set_network_active(active=True)
        self._start_acquisition(job, work, on_done, self._on_transfer_post)

    def _repair(self, entry: ModelConfig) -> None:
        """Replace a damaged catalog file with a fresh copy; the old one stays until it verifies.

        First the app's own interrupted download, if that is what the file is,
        moves back into the part; then the transfer fetches or finishes the
        part; then the verified part is swapped in. Both moves go through
        ``run_model_file_op``, so nothing reads the file while it moves. A
        model running from the file keeps running through the transfer: it
        passed the size check when it loaded, so there is no interrupted
        download to move back.
        """
        models_dir = self._models_dir()
        path = models_dir / entry.filename
        job = _AcquisitionJob("repair", entry)
        self._job_failure = None
        self._show_job(job, "downloading")
        if self._is_loaded(path):
            self._start_transfer(job, functools.partial(self._on_repair_transfer_done, job))
            return
        job.droppable = True
        self._repair_file_op(
            job,
            path,
            functools.partial(_adopt, entry, models_dir, path),
            functools.partial(self._on_adopted, job),
        )

    def _first_move_starts(self, job: _AcquisitionJob) -> bool:
        """Whether Repair's first move may run now; Cancel dropped it while it waited if not."""
        if self._acq is not job:
            return False
        job.droppable = False  # from here the moves run to the end
        return True

    def _repair_file_op(
        self,
        job: _AcquisitionJob,
        path: Path,
        op: Callable[[], _T],
        on_done: Callable[[_T], None],
    ) -> None:
        """Run a Repair's or an import's move through the load entry point, or say why not now.

        A refusal means the file is about to load: nothing ran and nothing will
        report, so the job ends as ``busy`` in its kind's words, and the next
        click starts over.
        """
        self._acq = job
        # A job that Cancel may still drop asks, when the slot frees, whether it was.
        waits = functools.partial(self._first_move_starts, job) if job.droppable else None
        crashed = functools.partial(self._on_move_crashed, job)
        if self.run_model_file_op(path, op, on_done=on_done, on_crashed=crashed, should_run=waits):
            return
        self._acq = None
        text = _error_text("busy", "import" if job.kind == "import" else "")
        log_warning(f"{job.kind} {job.entry.id}: refused, the file is about to load")
        self._job_failure = _JobFailure(job.entry.id, ("busy", text))
        self._publish_job_end(job.entry)
        self._publish_models()
        self._post_job_failure(job.kind, job.entry, "busy", text)

    def _on_move_crashed(self, job: _AcquisitionJob) -> None:
        """End ``job``, whose move broke off, and show the files as they are now."""
        self._acq = None
        self._publish_job_end(job.entry)
        self._relist()

    def _on_adopted(self, job: _AcquisitionJob, error: AcquisitionError | None) -> None:
        """Repair's first move ended: fetch the fresh copy, or say why the file could not move."""
        if error is not None:
            self._acq = None
            self._fail_job(job.entry, error, "repair")
            return
        self._start_transfer(job, functools.partial(self._on_repair_transfer_done, job))

    def _on_repair_transfer_done(
        self,
        job: _AcquisitionJob,
        result: Path | AcquisitionError | AcquisitionCancelledError,
    ) -> None:
        """Swap in the verified part; a copy placed where no old file was needs no swap."""
        entry = job.entry
        if not isinstance(result, Path):
            self._on_download_done(entry, result)  # the old file stays as it was
            return
        self._set_network_active(active=False)
        models_dir = self._models_dir()
        dest = models_dir / entry.filename
        if result == dest:
            self._relist_after(entry.id, "repair", self._on_repaired)
            return
        job.kind = "repair"
        self._repair_file_op(
            job,
            dest,
            lambda: _caught(lambda: swap_in(entry, models_dir, source="download")),
            functools.partial(self._on_swapped, entry),
        )

    def _on_swapped(self, entry: ModelConfig, result: Path | AcquisitionError) -> None:
        """Repair's swap ended: list the fresh file, or say why the old one stays."""
        self._acq = None
        if isinstance(result, AcquisitionError):
            self._fail_job(entry, result, "repair")
            return
        self._relist_after(entry.id, "repair", self._on_repaired)

    def _on_repaired(self, key: str, listing: _Listing | OSError) -> None:
        """Publish the repaired file; load it when it is the active model and nothing is loaded.

        A model that ran from the old file was unloaded for the swap, so it loads again.
        """
        if isinstance(listing, OSError):
            self._on_job_listing_failed(listing)
            return
        self._folder_reads()
        record = next((row for row in listing.rows if row.key == key and row.present), None)
        if record is None or self._active is None or self._active.key != key:
            self._refresh_download_info()
            return
        self._active = record
        self._publish_active()
        self._refresh_download_info()
        if self._loaded is None:
            self.request_load(record, "acquired")

    @Slot()
    def verifyModel(self) -> None:
        """Hash the active catalog model's file in full on a daemon job: no connection, no load.

        A file that waits for a load gets that instead, which hashes it first.
        A local model has no published hash to check it against, and one job
        runs at a time: either way the click is logged and starts nothing.
        """
        record = self._active
        entry = None if record is None else record.config
        if record is None or entry is None or not self._in_folder(record):
            log_info("verify: no catalog model is active")
            return
        unread = self._unread_model()
        if unread is not None:
            self._load_unread(unread)
            return
        if self._acq is not None:
            log_info(f"verify {entry.id}: ignored, a {self._acq.kind} job is running")
            self.toast.emit(_JOB_RUNNING)
            return
        path, models_dir = record.path, self._models_dir()
        self._job_failure = None

        def work(post: Callable[[object], None]) -> FileStatus | OSError:
            try:
                return verify(entry, path, models_dir, on_progress=post)
            except OSError as exc:
                return exc

        self._start_acquisition(
            _AcquisitionJob("verify", entry),
            work,
            functools.partial(self._on_verified, entry),
            self._on_transfer_post,
            state="verifying",
        )

    def _on_verified(self, entry: ModelConfig, result: FileStatus | OSError) -> None:
        """Say what the hash found; a hash with no verdict fails with the file's reason."""
        outcome = type(result).__name__ if isinstance(result, OSError) else result
        log_info(f"verify {entry.id}: {outcome}")
        if result == "verified":
            self.toast.emit("Model verified")
        elif isinstance(result, OSError) or result == "unchecked":
            # Unreadable, or changed while it was hashed: nothing was recorded.
            text = _error_text("source", "gate")
            self._job_failure = _JobFailure(entry.id, ("source", text), check=True)
        self._publish_job_end(entry)
        self._relist()

    @Slot(str)
    def importModelFile(self, url: str) -> None:
        """Copy the user's model file at ``url`` into the models folder on a daemon job.

        The file is inspected before a byte is copied, and its copy again
        before it can be listed; with the runtime that renders its template in
        a capped child process, never here. A copy equal to a catalog model's
        pin is that model, verified, and replaces an unverified file of that
        name only through the load entry point. A placed file loads as a
        download's does. One acquisition job runs at a time: a click while one
        runs is ignored. The source is only read.
        """
        if self._acq is not None:
            log_info(f"import: ignored, a {self._acq.kind} job is running")
            self.toast.emit(_JOB_RUNNING)
            return
        source = Path(_url_to_path(url))
        try:
            size = source.stat().st_size
        except OSError:
            size = 0  # the copy says why it cannot read the file
        models_dir = self._models_dir()
        job = _ImportJob(_Subject(source.name, source.name, None, None, size))

        def work(post: Callable[[object], None]) -> _ImportResult:
            # Read on the worker: it may import the runtime.
            inspect = functools.partial(
                _inspect_model, chat_format=_chat_format(), cancel=job.cancel
            )
            try:
                return import_file(
                    source,
                    models_dir,
                    CATALOG,
                    inspect=inspect,
                    on_progress=post,
                    should_cancel=job.cancel.is_set,
                )
            except (AcquisitionError, AcquisitionCancelledError) as exc:
                return exc

        self._start_acquisition(
            job,
            work,
            functools.partial(self._on_import_copied, job),
            self._on_transfer_post,
            state="importing",
        )

    def _on_import_copied(self, job: _ImportJob, result: _ImportResult) -> None:
        """Place what the copy became: list it, swap it in over an unverified file, or say why not.

        A cancelled copy is gone and changed nothing: the map from before it comes back.
        """
        if isinstance(result, AcquisitionCancelledError):
            log_info("import: cancelled")
            self._refresh_download_info()
            self._relist()
            return
        self._job_failure = None
        if isinstance(result, AcquisitionError):
            self._fail_import(job, result)
            return
        placed, entry = result
        if entry is None:
            self._relist_after(str(placed.absolute()), "import", self._on_acquired)
            return
        models_dir = self._models_dir()
        dest = models_dir / entry.filename
        if placed == dest:
            self._relist_after(entry.id, "import", self._on_acquired)
            return
        # The verified copy waits as the part; the next import or Repair finds it complete.
        self._repair_file_op(
            _AcquisitionJob("import", entry),
            dest,
            lambda: _caught(lambda: swap_in(entry, models_dir, source="import")),
            functools.partial(self._on_import_swapped, entry),
        )

    def _on_import_swapped(self, entry: ModelConfig, result: Path | AcquisitionError) -> None:
        """The copy replaced the unverified file: load it as a download's, or say why not."""
        self._acq = None
        if isinstance(result, AcquisitionError):
            self._fail_job(entry, result, "import")
            return
        self._relist_after(entry.id, "import", self._on_acquired)

    def _fail_import(self, job: _ImportJob, error: AcquisitionError) -> None:
        """Say why the copy failed; with no model in use the map shows it until the next job."""
        if error.kind == "incompatible":
            text = refusal_message(error.reason, job.subject.name)
        else:
            models_dir = self._models_dir()
            free = shutil.disk_usage(models_dir).free if models_dir.is_dir() else 0
            text = self._error_words(error, job.subject.size_bytes + DISK_HEADROOM_BYTES, free)
        log_warning(f"import: failed ({error.kind})")
        if self._current_request() is None:  # one in use has nothing to do with the chosen file
            shown = self._subject().model_id
            self._job_failure = _JobFailure(shown, (error.kind, text), chosen_file=True)
        self._refresh_download_info()
        self._relist()
        facts = {"op": "import", "reason": error.kind, "message": text}
        self._post_issue("download-failed", facts)

    @Slot()
    def cancelDownload(self) -> None:
        """Ask the running download to stop; its own end publishes the resumable part.

        Only the flag is set: the transfer polls it, closes its own socket and
        returns within seconds even from a stalled server. The job keeps the
        part's lock until then, so no other job is offered meanwhile. A Verify,
        or a Repair while it moves the file, is not a download and goes on;
        Repair's transfer stops like any download, keeping the old file. A
        Repair still waiting for its first move has done nothing yet: it is
        dropped, and the map shows the file as it is. An import's
        copy stops like a download and is deleted; its swap, a move, goes on.
        """
        job = self._acq
        if job is None:
            return
        if isinstance(job, _ImportJob):
            log_info("import: cancel asked")
            job.cancel.set()
            return
        if job.droppable:
            log_info(f"repair {job.entry.id}: cancelled before its first move")
            self._acq = None
            self._publish_job_end(job.entry)
            return
        if job.kind != "download":
            log_info(f"{job.kind} {job.entry.id}: not a download; cancel ignored")
            return
        log_info(f"{job.kind} {job.entry.id}: cancel asked")
        job.cancel.set()

    @Slot()
    def discardPartialDownload(self) -> None:
        """Delete the resumable part the map shows, unless a job runs or another window holds it."""
        if self._acq is not None:
            log_info(f"discard partial: ignored, a {self._acq.kind} job is running")
            return
        shown = self._download_info["modelId"]
        entry = next((entry for entry in CATALOG if entry.id == shown), None)
        if entry is None:
            return
        try:
            delete_partial(entry, self._models_dir())
        except AcquisitionError as exc:
            text = self._job_error_text(entry, exc)
            log_warning(f"discard partial {entry.id}: failed ({exc.kind})")
            self._job_failure = _JobFailure(entry.id, (exc.kind, text))
        else:
            log_info(f"discard partial {entry.id}: deleted")
            self._job_failure = None
        self._publish_job_end(entry)
        self._refresh_status(entry.id)

    def _show_job(self, job: _AcquisitionJob | _ImportJob, state: DownloadState) -> None:
        """Make ``job`` the running one; the map shows its model in ``state``."""
        self._acq = job
        info = self._rest_info()
        info["state"] = state
        info["errorKind"] = info["error"] = ""
        self._set_download_info(info)
        if state != "verifying":
            self._issue_event("transfer-started")

    def _start_acquisition(
        self,
        job: _AcquisitionJob | _ImportJob,
        work: Callable[[Callable[[object], None]], _T],
        on_done: Callable[[_T], None],
        on_post: Callable[[object], None],
        *,
        state: DownloadState = "downloading",
    ) -> None:
        """Run ``job``'s ``work`` on a daemon thread (inline when synchronous).

        The job never holds the slot a load or a summary takes, and quitting
        never waits for it. The map shows the job's model in ``state`` while
        it runs; ``on_done`` runs here once the job no longer counts as running.
        """
        self._show_job(job, state)

        def finish(result: _T) -> None:
            self._acq = None
            on_done(result)

        def done(result: object) -> None:
            finish(cast("_T", result))  # the signal carries work()'s own result

        def crashed(error_class: str, message: str) -> None:
            self._acq = None
            self._set_network_active(active=False)
            self._report_error(job.kind, error_class, message)
            self._refresh_download_info()
            self._relist()

        if self._synchronous:
            finish(work(on_post))
            return
        worker = DaemonWorker(work)
        job.worker = worker
        _ = worker.signals.post.connect(on_post)
        _ = worker.signals.done.connect(done)
        _ = worker.signals.failed.connect(crashed)
        worker.start()

    def _on_transfer_post(self, post: object) -> None:
        """Show a job's progress: its counts, rate, attempt and retry wait."""
        self._set_download_info(
            _with_progress(self._download_info.copy(), cast("TransferProgress", post))
        )

    def _set_network_active(self, *, active: bool) -> None:
        """Whether a transfer may be on the network: from its start until its worker returns."""
        if self._network_active != active:
            self._network_active = active
            self.networkActiveChanged.emit()

    def _on_download_done(
        self, entry: ModelConfig, result: Path | AcquisitionError | AcquisitionCancelledError
    ) -> None:
        """Say why the download stopped, or list the folder again and load what arrived."""
        self._set_network_active(active=False)
        if isinstance(result, AcquisitionCancelledError):
            log_info(f"download {entry.id}: cancelled")
            self._publish_job_end(entry)
            self._relist()
        elif isinstance(result, AcquisitionError):
            self._fail_job(entry, result, "download")
        else:
            self._relist_after(entry.id, "download", self._on_acquired)

    def _fail_job(self, entry: ModelConfig, error: AcquisitionError, what: str) -> None:
        """Show why ``what`` (a download, repair or import) failed until the next job starts."""
        text = self._job_error_text(entry, error)
        log_warning(f"{what} {entry.id}: failed ({error.kind})")
        self._job_failure = _JobFailure(entry.id, (error.kind, text))
        self._publish_job_end(entry)
        self._relist()
        self._post_job_failure(what, entry, error.kind, text)

    def _post_job_failure(self, what: str, entry: ModelConfig, reason: str, text: str) -> None:
        """Report that ``what`` failed for ``entry``, with a retry where one can help.

        An import has nothing to fetch again, and downloads that are turned off
        stay off while the app runs.
        """
        facts: dict[str, object] = {
            "op": what,
            "reason": reason,
            "name": entry.name,
            "message": text,
        }
        catalog_id = self._fetchable(entry)
        if catalog_id is not None and what != "import" and reason != "offline":
            facts["download"] = catalog_id
        if what != "import":  # the file that was not added is no listed model's
            facts["key"] = entry.id
        self._post_issue("download-failed", facts)

    def _relist_after(
        self,
        key: str,
        what: str,
        then: Callable[[str, _Listing | OSError], None],
    ) -> None:
        """``what`` placed row ``key``'s file: list the folder off the GUI thread, then ``then``."""
        log_info(f"{what} {Path(key).name}: done")
        self._acquisition_succeeded = True
        self._publish_first_run()
        if self._active is not None and self._active.key != key:
            self._refresh_download_info()  # the active model has nothing to wait for
        self._list_models(functools.partial(then, key))

    def _on_job_listing_failed(self, error: OSError) -> None:
        """A job ended but the folder could not be listed: show it on the download map.

        A model loaded, loading or waiting stays named, with the last list;
        with none, the failure is the model check's.
        """
        if self._current_request() is None:
            self._on_listing(error)
            return
        log_warning(f"models folder unreadable ({type(error).__name__}); the last list stays")
        self._fail_folder()
        self._refresh_download_info()

    def _job_error_text(self, entry: ModelConfig, error: AcquisitionError) -> str:
        """The words ``error`` shows for ``entry``'s file."""
        models_dir = self._models_dir()
        needed, free = _disk_need(entry, models_dir) if models_dir.is_dir() else (0, 0)
        return self._error_words(error, needed, free)

    def _error_words(self, error: AcquisitionError, needed: int, free: int) -> str:
        """The words ``error`` shows, with the host, folder and space it may name."""
        return _error_text(
            error.kind,
            error.reason,
            host=download_host(),
            folder=str(self._models_dir()),
            needed=_gb(needed),
            free=_gb(free),
        )

    def _on_acquired(self, key: str, listing: _Listing | OSError) -> None:
        """Publish the new file's state; load it when nothing is loaded, loading or waiting."""
        if isinstance(listing, OSError):
            self._on_job_listing_failed(listing)
            return
        self._folder_reads()
        record = next((row for row in listing.rows if row.key == key and row.present), None)
        if record is None or self._current_request() is not None:
            self._refresh_download_info()
            return
        self._active, self._active_missing = record, None
        self._publish_active()
        # The user asked for this model, so once it loads it is the one to start with.
        saved = functools.partial(self._persist_active_model, record, replace=True)
        self.request_load(record, "acquired", on_loaded=saved)

    # -- document + summary ------------------------------------------------- #
    @Slot(str, result=str)
    def urlToPath(self, url: str) -> str:
        """Cross-platform file-URL → local-path conversion, callable from QML."""
        return _url_to_path(url)

    @Slot(str, result=bool)
    def readsFormat(self, file_path: str) -> bool:
        """Whether the app reads files named like ``file_path`` (a URL or a path)."""
        return Path(_url_to_path(file_path)).suffix.lower() in SUPPORTED_EXTENSION_SET

    @Slot(str)
    def loadDocument(self, file_path: str) -> None:
        """Extract the text of the document at ``file_path`` (a URL or a path).

        It takes the place of the one on show whatever else runs; a summary of
        that one is stopped. What by its name is nothing the app reads, as most
        folders are, is told without costing the open document its place.
        """
        path = _url_to_path(file_path)
        if not path:
            return
        is_open = self._doc_state in {"extracting", "ready"}
        if is_open and not self.readsFormat(path):
            self._refused_beside = self._doc_token
            self._post_issue("file-unsupported", {"file": Path(path).name})
            return
        self._replace_document(path, "extracting")

        def work() -> tuple[Extraction, dict[str, object]]:
            extraction = document_parser.extract(path)
            if extraction.failure is not None:
                return extraction, {}
            stats = document_parser.analyze_document(path, text=extraction.text)
            return extraction, _stats_map(stats)

        # Reading never takes the slot, so it can end during another's call.
        token = self._doc_token

        def done(result: tuple[Extraction, dict[str, object]]) -> None:
            self._on_extracted(token, *result)

        self._start_worker(
            "extract",
            Worker(work, own_thread=True),
            done,
            functools.partial(self._on_extract_crashed, token),
        )

    @Slot()
    def unloadDocument(self) -> None:
        """Forget the current document, its text and its summary."""
        self._issue_event("unloaded")
        self._replace_document("", "none")

    def _replace_document(self, path: str, state: DocState) -> None:
        """Put the one at ``path`` in the current document's place.

        Whatever still runs for the old one is stale from here on.
        """
        self._doc_token += 1
        if self._request is not None:
            self._request.cancel.set()
        self._current_path = path
        self._current_file = Path(path).name
        self._extracted_text = ""
        self._doc_stats = {}
        self._retained = {}
        self._regen = {}
        self._issue_event("document-changed")
        self._set_summary_state("idle")
        self._set_doc_state(state)

    def _set_doc_state(self, state: DocState) -> None:
        self._doc_state = state
        self.docChanged.emit()

    def _is_stale(self, op: str, token: int) -> bool:
        """Whether the document ``op`` started with is gone; its result is then dropped."""
        if token == self._doc_token:
            return False
        log_info(f"{op}: stale result discarded (token {token}, current {self._doc_token})")
        return True

    def _on_extracted(self, token: int, extraction: Extraction, stats: dict[str, object]) -> None:
        """Show the document that was read, or say why it gave no text."""
        if self._is_stale("extract", token):
            return
        if extraction.failure is not None:
            self._set_doc_state("failed")
            facts = {
                "file": self._current_file,
                "error": extraction.error_class,
                "message": extraction.message or "",
            }
            self._post_issue(_FILE_ISSUES[extraction.failure], facts)
            return
        self._extracted_text = extraction.text
        self._doc_stats = stats
        if token != self._refused_beside:
            self._issue_event("extracted")
        self._set_doc_state("ready")
        self.summarize()  # every document gets one summary unasked

    def _on_extract_crashed(self, token: int, error_class: str, message: str) -> None:
        """Fail the document on an error reading it did not foresee."""
        if self._is_stale("extract", token):
            return
        self._set_doc_state("failed")
        self._report_error("extract", error_class, message)

    @Slot(str)
    def setSummaryType(self, summary_type: str) -> None:
        """Switch the summary type, also for the next session, and show the document that way.

        A summary of that type that is still current is shown as it is, and one
        that waits or runs is dropped for it. Otherwise a new one is asked for: a
        running summary is stopped and starts over as the new type, one the user
        had just stopped too, since the type was chosen after that.
        """
        if summary_type not in SUMMARY_TYPES or summary_type == self._summary_type:
            return
        self._summary_type = self._settings.summary_type = summary_type
        _ = self._save_setting("summary_type")
        self._issue_event("type-changed")
        self.summaryTypeChanged.emit()
        self.summaryChanged.emit()  # the one on show is of the type chosen
        shown = self._shown()
        if shown is not None and self._is_current(shown):
            self._settle_for_shown()
            return
        self._tell_missing_parts()  # an older one stays on show until the new one is done
        _ = self._regen.pop(summary_type, None)
        if self._summary_state == "queued":
            self._queued_seed = 0
        elif self._request is not None and self._summary_state in _ASKED_STATES:
            self._request.seed = 0
            self._stop_running(self._request, then="queued")
        else:
            self.summarize()

    def _settle_for_shown(self) -> None:
        """End whatever was asked for: the finished summary on show answers it."""
        self._issue_event("summary-done")
        if self._request is None:
            self._set_summary_state("done")
        else:
            self._stop_running(self._request, then="done")
        self._tell_missing_parts()

    def _tell_missing_parts(self) -> None:
        """Say so when parts of the document gave the summary on show no points."""
        shown = self._shown()
        if shown is not None and shown.result.parts_failed:
            facts = {
                "parts_failed": shown.result.parts_failed,
                "parts_total": shown.result.parts_total,
                "degraded": shown.result.degraded,
            }
            self._post_issue("parts-failed", facts)

    @Slot()
    def summarize(self) -> None:
        """Ask for a summary of the document on show.

        It starts now, or by itself once a model is ready and the slot is free.
        Nothing happens while one already waits or runs.
        """
        self._ask_summary(reword=False)

    @Slot()
    def regenerate(self) -> None:
        """Ask for the summary in a new wording; it takes the shown one's place once done."""
        self._ask_summary(reword=True)

    def _ask_summary(self, *, reword: bool) -> None:
        """Queue a summary: seed 0, or for a new wording the next one not used yet."""
        if self._doc_state != "ready" or self._summary_state in _ASKED_STATES:
            return
        self._issue_event("summary-asked")
        self._queued_seed = self._next_regenerate() if reword else 0
        self._queued_for = self._active_key()
        self._summary_state = "queued"
        self._pump()
        if self._get_summary_state() == "queued":  # told only when it has to wait
            self.summaryChanged.emit()

    def _next_regenerate(self) -> int:
        """Take the next Regenerate number, spent however that summary ends."""
        key = (self._doc_token, self._summary_type, self._settings.output_language)
        counted, count = self._regen.get(self._summary_type, (key, 0))
        number = count + 1 if counted == key else 1
        self._regen[self._summary_type] = (key, number)
        return number

    @Slot()
    def _publish_progress(self) -> None:
        """Tell the screens when the progress map changed."""
        progress = self._get_summary_progress()
        if progress != self._published_progress:
            self._published_progress = progress
            self.summaryProgressChanged.emit()

    def _on_summary_report(self, request: _SummaryRequest, report: object) -> None:
        """Note what ``request``'s worker reported, and show it now or a moment later."""
        latest = cast("SummaryProgress", report)  # the worker posts nothing else
        if latest.step > (0 if request.report is None else request.report.step):
            request.stepped = self._clock()
        request.report = latest
        self._show_report()

    @Slot()
    def _show_report(self) -> None:
        """Show the last report, or come back for it once the one on screen stood long enough.

        Those of a summary that was told to end are not shown.
        """
        request = self._request
        if request is None or request.report is None or self._summary_state != "running":
            return
        wait = request.shown_at + _PROGRESS_EVERY_S - self._clock()
        if wait > 0:
            if not self._progress_timer.isActive():
                self._progress_timer.start(math.ceil(wait * 1000))
            return
        self._progress_timer.stop()
        request.shown = _report_map(request, request.report)
        request.shown_at = self._clock()
        self._publish_progress()

    def _start_summary(self, summarizer: SummaryEngine) -> None:
        """Run the summary that waited, with the type, language and model of this moment."""
        text = self._extracted_text
        language, model = self._settings.output_language, self._active_key()
        seed = self._queued_seed if self._queued_for == model else 0
        request = _SummaryRequest(self._doc_token, self._summary_type, language, model, seed)
        on_gpu = self._on_gpu()

        def work(
            post: Callable[[object], None],
        ) -> StructuredSummary | CancelledRun | _GpuFatal | None:
            try:
                return summarizer.summarize_structured(
                    text,
                    request.summary_type,
                    should_cancel=request.cancel.is_set,
                    language=request.language,
                    seed=request.seed,
                    on_progress=post,
                )
            except SummarizationCancelledError as stopped:
                return stopped.result
            except RuntimeError as exc:
                if not _gpu_fatal(exc, on_gpu=on_gpu):
                    raise
                return _GpuFatal(type(exc).__name__)

        request.started_ms = self._wall_clock() * 1000
        request.started = request.shown_at = self._clock()
        self._request = request
        # Told first, or the claim would show a summary that waits for itself.
        self._set_summary_state("running")
        self._claim_slot("summary")
        self._run_posting(
            "summary",
            work,
            functools.partial(self._on_summary_done, request),
            functools.partial(self._on_summary_report, request),
            on_failed=functools.partial(self._on_summary_failed, request),
        )

    def _on_summary_done(
        self,
        request: _SummaryRequest,
        result: StructuredSummary | CancelledRun | _GpuFatal | None,
    ) -> None:
        """Show what ``request`` gave, unless it was stopped or its document is gone.

        Of a stopped run only the counts are read, for the log. A fatal
        graphics-card error reloads the model, which stops the summary like any
        other model change: it runs again on the processor.
        """
        if isinstance(result, _GpuFatal):
            self._stop_for_model_change()
            self._on_gpu_fatal("summary", result, None)
            if self._pending is None:  # no reload comes, and nothing may run on this one again
                self.release_model()
        elif not isinstance(result, StructuredSummary):
            total, failed = (
                (-1, -1) if result is None else (result.parts_total, result.parts_failed)
            )
            log_info(f"summary: cancelled parts_total={total} parts_failed={failed}")
        if not self._is_stale("summary", request.token) and request.then != "queued":
            if isinstance(result, StructuredSummary) and not request.cancel.is_set():
                self._retained[request.summary_type] = _Retained(request, result)
                self._issue_event("summary-done")
                self._set_summary_state("done")
                self._tell_missing_parts()
            else:
                self._set_summary_state(request.then)
        self._end_request()

    def _on_summary_failed(self, request: _SummaryRequest, error_class: str, message: str) -> None:
        """End ``request`` on an error; the user hears of it while its document is on show.

        One that runs again says nothing: should the error stay, that run tells it.
        One told to end ends as it was told to; the log has its error.
        """
        if not self._is_stale("summary", request.token) and request.then != "queued":
            if request.cancel.is_set():
                self._set_summary_state(request.then)
            else:
                self._set_summary_state("failed")
                facts = {"op": "summary", "error": error_class, "message": message}
                self._post_issue("summary-failed", facts)
        self._end_request()

    def _end_request(self) -> None:
        """The summary's worker returned: free the slot, last, for what waits to take it.

        A summary that runs again waits before that, or the slot would be
        handed out without it. It keeps its seed in its own language and on its
        own model; in or on another one it is the first summary there.
        """
        request, self._request = self._request, None
        if request is not None and request.then == "queued" and request.token == self._doc_token:
            same = request.language == self._settings.output_language
            self._queued_seed, self._queued_for = request.seed if same else 0, request.model_id
            self._set_summary_state("queued")
        self._release_slot()

    @Slot()
    def cancelSummarize(self) -> None:
        """The user's Stop: the summary that waits is dropped, or the running one ends.

        It is final, also for one that was stopping only to run again.
        """
        if self._summary_state == "queued":
            self._set_summary_state("stopped")
        elif self._request is not None:
            self._stop_running(self._request, then="stopped")

    def _stop_for_model_change(self) -> None:
        """Stop the running summary because its model goes; it runs again on the next one.

        One already stopped stays as that left it, so the user's Stop holds. One
        that waits is left alone: it runs on the next model anyway. A batch ends,
        also one that only waits for its reload.
        """
        self._stop_batch("model")
        request = self._request
        if request is not None and not request.cancel.is_set():
            self._stop_running(request, then="queued")

    def _stop_running(self, request: _SummaryRequest, *, then: StoppedAs) -> None:
        """Abort ``request``'s call and start no other of its calls; ``then`` is what it leaves."""
        request.then = then
        if not request.cancel.is_set():
            self._set_summary_state("stopping")
            request.cancel.set()

    def _offer_save(self, fmt: str) -> _SaveOffer | None:
        """The summary on show, with the name proposed for it as ``fmt``; ``None`` is told."""
        shown = self._shown()
        if shown is None:
            self._post_issue("save-failed", {"reason": "no-summary"})
            return None
        source = Path(self._current_path)
        return _SaveOffer(
            shown.result, source, summary_filename(source, shown.result.summary_type, fmt)
        )

    @Slot(str, result=str)
    @Slot(str, str, result=str)
    def beginSave(self, fmt: str, what: str = "") -> str:
        """The file URL the Save dialog opens on, for a file of format ``fmt``.

        The summary on show now is what the dialog saves, whatever is on show when
        it closes; with ``what`` = ``"failed"`` it is the one the last failed Save
        was to write. Empty when there is none, which is told as a problem.
        """
        failed = self._failed_save if what == "failed" else None
        if failed is None:
            offer = self._offer_save(fmt)
        else:
            name = summary_filename(failed.source, failed.result.summary_type, fmt)
            offer = replace(failed, name=name)
        self._save_offer = offer
        if offer is None:
            return ""
        proposed = offer.source.absolute().with_name(offer.name)
        return QUrl.fromLocalFile(str(proposed)).toString(
            QUrl.ComponentFormattingOption.FullyEncoded
        )

    @Slot(str)
    @Slot(str, str)
    def saveSummary(self, file_path: str, picked: str = "") -> None:
        """Write a finished summary to ``file_path`` (a URL or a path); its ending is the format.

        ``picked`` is the format chosen in the Save dialog: that saves what the
        dialog was opened for. Without it the summary on show is saved. Never asks
        the model again, and never touches the slot.
        """
        path = Path(_url_to_path(file_path))
        offer, self._save_offer = (self._save_offer if picked else None), None
        offer = offer or self._offer_save(picked or "txt")
        if offer is None or not path.name:
            return

        def work() -> tuple[str, str]:
            """Write; the file's name, and why nothing was written."""
            try:
                target, fmt, replaces = resolve_save_target(
                    path, source=offer.source, proposed=offer.name, picked=picked or "txt"
                )
            except SaveRefusedError as refused:
                return path.name, refused.reason
            written = export_summary(
                target, offer.result, source_name=offer.source.name, fmt=fmt, replace=replaces
            )
            return target.name, "" if written else f"{target.name} already exists"

        def done(ended: tuple[str, str]) -> None:
            name, refused = ended
            if refused:
                self._failed_save = offer
                self._post_issue("save-failed", {"file": name, "refused": refused})
                return
            if self._failed_save is None or _same_save(self._failed_save, offer):
                self._failed_save = None
                self._issue_event("save-succeeded")
            self.toast.emit(f"Saved: {name}")

        def failed(error_class: str, message: str) -> None:
            self._failed_save = offer
            facts = {"file": path.name, "error": error_class, "message": message}
            self._post_issue("save-failed", facts)

        self._run("Saving the summary", work, done, on_failed=failed, waits_on_quit=True)

    # -- settings ----------------------------------------------------------- #
    def _save_setting(self, field_name: str) -> bool:
        """Write one setting, with those an earlier write lost.

        A write that fails is a problem on show until none is left to write.
        """
        self._unsaved_settings |= {field_name}
        saved = save_settings(self._settings, *sorted(self._unsaved_settings))
        if saved:
            self._unsaved_settings = frozenset()
            self._clear_issue("settings-save-failed")
        else:
            self._post_issue("settings-save-failed", {"field": field_name})
        return saved

    @Slot(str)
    def setGpuMode(self, mode: str) -> None:
        """Set the graphics mode; saved now, the model rebuilt once the slot is free.

        A running summary, batch or load is never stopped: the rebuild waits
        for it. An unknown mode is ignored.
        """
        if mode not in GPU_MODES:
            return
        self._settings.gpu_mode = mode
        if self._save_setting("gpu_mode"):
            self.savedFlash.emit()
        self.settingsChanged.emit()
        self._pick_model()
        self._graphics_changed()

    @Slot()
    def resumeGpu(self) -> None:
        """Turn the GPU back on after a crash turned it off.

        When this process already offers a discrete GPU the model is rebuilt
        on it; otherwise the GPU comes back at the next launch.
        """
        report = self._report or self._cpu_report
        restart = hardware.resume_gpu(report, rearm=native.rearm_vulkan_probe)
        self._pick_model()
        if restart:
            self._restart_needed = True
            self.computeChanged.emit()
        else:
            self._graphics_changed()

    def _graphics_changed(self) -> None:
        """Forget this session's GPU fallback and rebuild the model when nothing holds the slot."""
        self._session_fallback = None
        self.computeChanged.emit()
        if self._get_model_state() in _SAVE_ONLY_STATES:
            return
        self.request_load(None, "graphics")
        self._set_pending_switch(pending=self._get_busy() and self._pending is not None)

    @Slot(str)
    def setModelsDir(self, url: str) -> None:
        """Use the folder at ``url`` as the models folder; ``""`` is the default one.

        Nothing is moved, copied or deleted. The saved model loads from the new
        folder; when it is not there the loaded one is released, and none takes
        its place. Anything but an existing folder is refused with a message,
        and so is a change while a job or a load runs: both write into the
        folder they started in. The folder in use is only read again, and only
        after it could not be.
        """
        if self._acq is not None or self._inflight is not None:
            log_warning("Models folder not changed: a model job or a load is running")
            self.toast.emit(_FOLDER_LOCKED)
            return
        chosen = str(Path(_url_to_path(url))) if url else None
        if chosen is not None and not _is_folder(Path(chosen)):
            log_warning("Models folder not changed: the choice is not an existing folder")
            self.toast.emit(_NO_SUCH_FOLDER)
            return
        if resolve_models_dir(chosen).resolve() == self._models_dir().resolve():
            if self._failure is not None and self._current_request() is None:
                self.checkModel()
            return
        self._previous_models_dir = self._settings.models_dir or ""
        self._settings.models_dir = chosen
        if self._save_setting("models_dir"):
            self.savedFlash.emit()
        self.settingsChanged.emit()
        # What is known, waits or failed is about files of the folder just left.
        self._pending = self._failed_key = None
        self._failure = self._job_failure = self._gate_failure = None
        self._set_pending_switch(pending=False)
        self._set_load_error(None)
        self._clear_issue(*_FOLDER_ISSUES)
        self._models.rows, self._models.statuses, self._models.last_errors = [], {}, {}
        self._publish_models()
        self._list_models(
            self._on_folder_listed,
            on_failed=lambda _class, message: self._on_folder_listed(OSError(message)),
        )

    def _on_folder_listed(self, listing: _Listing | OSError) -> None:
        """Load the saved model from the folder just chosen, or let the loaded one go."""
        if self._pending is not None or self._inflight is not None:
            self._on_relisted(listing)  # the user already chose one here
            return
        resolution = resolve_active_model(self._settings.active_model, self._models.rows)
        if not isinstance(resolution, Resolved):
            self._stop_for_model_change()
            self._enqueue(functools.partial(self._leave_model, self._models_dir(), listing))
            return
        record, loaded = resolution.record, self._loaded
        self._active, self._active_missing = record, None
        self._first_run.unset = False
        if loaded is not None and self._is_loaded(record.path):
            self._loaded = replace(loaded, request=replace(loaded.request, record=record))
            # Loads nothing, unless the graphics changed and the change dropped that reload.
            self.request_load(record, "graphics")
            self._set_pending_switch(pending=self._get_busy() and self._pending is not None)
        else:
            self.request_load(record, "switch")
        self._publish_active()
        self._refresh_download_info()
        self._publish_first_run()

    def _leave_model(self, models_dir: Path, listing: _Listing | OSError) -> None:
        """With the slot free: unload the old folder's model and check ``models_dir``'s."""
        if self._pending is not None or models_dir != self._models_dir():
            return  # a later choice decides
        self._unload()
        self._queue_resume(loaded=False)  # a batch waiting for that model's reload ends
        rows = self._models.rows  # a later listing may have found more
        self._on_listing(_Listing(rows, self._models.statuses) if rows else listing)

    @Slot(int)
    def setThreads(self, n_threads: int) -> None:
        """Set the inference thread count; persists now, the loaded model uses it next summary.

        ``n_threads <= 0`` goes back to the automatic count; any other value is
        clamped to the logical CPUs.
        """
        self._settings.n_threads = (
            None if n_threads <= 0 else min(n_threads, self._cpu_report.cpu_logical)
        )
        if self._save_setting("n_threads"):
            self.savedFlash.emit()
        self.settingsChanged.emit()
        self.computeChanged.emit()
        summarizer = self._get_summarizer()
        if summarizer is not None:
            summarizer.set_threads(self._get_threads())

    @Slot(str)
    def setAppearance(self, mode: str) -> None:
        """Set the System / Light / Dark appearance; persists and applies now."""
        self._settings.appearance = mode
        saved = self._save_setting("appearance")  # persists + applies now
        self.settingsChanged.emit()
        if saved:
            self.savedFlash.emit()

    @Slot(str)
    def setOutputLanguage(self, language: str) -> None:
        """Set the summary's language. Applies to the next summary, not the model.

        The language lives in the prompt, so the loaded model is unaffected
        and only the next run changes.
        """
        chosen = normalize_language(language)
        if chosen == self._settings.output_language:
            return
        self._settings.output_language = chosen
        self._queued_seed = 0  # a waiting summary is the first one in this language
        saved = self._save_setting("output_language")  # persists immediately
        self.settingsChanged.emit()
        self.summaryChanged.emit()  # the shown one is not what the next would be
        if saved:
            self.savedFlash.emit()

    # -- batch -------------------------------------------------------------- #
    @Slot(str, result=str)
    def defaultBatchOutput(self, folder_path: str) -> str:
        """The output folder a batch over ``folder_path`` gets unless the user picks one."""
        return str(Path(_url_to_path(folder_path)) / "summaries") if folder_path else ""

    @Slot(str, str, "QVariant")
    def batchScan(self, folder_path: str, out_dir: str, options: object) -> None:
        """List what a batch would do to each file of a folder; nothing runs or is written.

        ``options`` is a map of ``summaryType``, ``format``, ``recursive`` and
        ``overwrite``. A folder that cannot be run gives no rows and a
        ``batchRefusal``. The model is not needed, so a scan works during a
        summary; while a batch runs the rows are its own. ``batchState`` is
        ``scanning`` until the newest scan ends.

        ``again`` in ``options`` says that the folder and the options are those
        on show: a file that ran keeps its row while it and its summary are
        unchanged, and a folder that cannot be run now keeps every row.
        """
        if self._batch is not None:
            return
        self._scan_generation += 1
        generation = self._scan_generation
        request = _batch_request(folder_path, out_dir, options, self._summary_type)
        self._set_batch_scanning(scanning=True)
        on_failed = functools.partial(self._on_batch_scan_broken, generation, request)

        def outdated() -> bool:
            return self._quitting or generation != self._scan_generation

        if request.again:
            request = replace(request, finished=self._batch_finished)
            shown = {row["name"]: row for row in self._batch_rows}
            self._run(
                "Batch scan",
                functools.partial(_reread_batch, request, shown, self._batch_files, outdated),
                functools.partial(self._on_batch_reread, generation),
                on_failed=on_failed,
            )
            return
        self._batch_finished = frozenset()
        self._batch_files = {}
        self._run(
            "Batch scan",
            functools.partial(_plan_batch, request, outdated),
            functools.partial(self._on_batch_scanned, generation, request),
            on_failed=on_failed,
        )

    def _set_batch_scanning(self, *, scanning: bool) -> None:
        self._batch_scanning = scanning
        self.batchStateChanged.emit()

    def _on_batch_scanned(
        self, generation: int, request: _BatchRequest, plan: list[PlannedOutput] | str | None
    ) -> None:
        """Show what a scan found, unless a newer scan or a batch came after it."""
        if plan is not None and generation == self._scan_generation:
            self._show_batch_plan(request, plan)
            self._set_batch_scanning(scanning=False)

    def _on_batch_reread(self, generation: int, found: _Reread | str | None) -> None:
        """Show what changed in the folder on show; a long list is sent only when it did."""
        if found is None or generation != self._scan_generation:
            return
        rows, refusal = self._batch_rows, ""
        if isinstance(found, str):
            refusal = found
        else:
            rows, self._batch_finished = found
        if (rows, refusal) != (self._batch_rows, self._batch_refusal):
            self._batch_rows, self._batch_refusal = rows, refusal
            self.batchRowsChanged.emit()
        self._set_batch_scanning(scanning=False)

    def _on_batch_scan_broken(
        self, generation: int, request: _BatchRequest, error_class: str, message: str
    ) -> None:
        """An error the scan did not foresee: rows of another folder must not pass for its own."""
        if generation == self._scan_generation:
            if not request.again:
                self._show_batch_plan(request, [])
            self._set_batch_scanning(scanning=False)
        self._report_error("Batch scan", error_class, message)

    def _show_batch_plan(
        self, request: _BatchRequest, plan: list[PlannedOutput] | str, refusal: str = ""
    ) -> None:
        """Show the files ``request`` runs, or why it cannot run; ``refusal`` keeps its files."""
        refused = isinstance(plan, str)
        self._batch_refusal = plan if refused else refusal
        self._batch_rows = [] if refused else [_planned_row(request, item) for item in plan]
        self.batchRowsChanged.emit()

    def _set_batch(self, run: _BatchRun | None) -> None:
        self._batch = run
        self.batchStateChanged.emit()

    @Slot(str, str, "QVariant")
    def batchProcess(self, folder_path: str, out_dir: str, options: object) -> None:
        """Summarize a folder's supported documents, each into a file of its own.

        ``options`` is as ``batchScan`` takes it, and the folder is planned anew,
        off the GUI thread, while the batch already holds the slot. An output is
        ``<name>.<type>.<format>``, and one that exists is left alone, its input
        skipped without inference, unless ``overwrite`` is set.
        What the runs since the last new ``batchScan`` wrote is finished and left
        alone in any case, so a run that was stopped goes on where it was.
        ``batchRows`` shows each file as it goes from QUEUED over PROCESSING to
        DONE, FAILED, STOPPED or SKIPPED: ``reason`` says why it was skipped or failed, or
        carries a DONE summary's notes; ``detail`` is a failure's own message,
        which can quote the document; ``seconds`` is what a DONE file took;
        ``step`` is ``"k/m"`` while a many-step summary runs, else ``""``. A run
        that cannot start says why in ``batchRefusal``; one that ends sends
        ``batchComplete`` once.
        """
        if self._batch is not None or self._slot_holder is not None:
            log_info(f"Batch not started: the slot is with {self._slot_holder or 'batch'}")
            return
        summarizer = self._get_summarizer()
        if summarizer is None or self._get_model_state() != "ready":
            log_info(f"Batch not started: the model is {self._get_model_state()}")
            return
        self._scan_generation += 1  # a scan still under way must not replace the run's rows
        self._batch_scanning = False  # told with the start of the batch
        asked = _batch_request(folder_path, out_dir, options, self._summary_type)
        request = replace(asked, finished=self._batch_finished)
        run = _BatchRun(request, [], [], self._settings.output_language)
        self._set_batch(run)
        self._claim_slot("batch")
        self._run(
            "Batch plan",
            functools.partial(_prepare_batch, run),
            functools.partial(self._on_batch_planned, run, summarizer),
            on_failed=self._on_batch_plan_broken,
            waits_on_quit=True,
        )

    def _on_batch_planned(
        self,
        run: _BatchRun,
        summarizer: SummaryEngine,
        prepared: tuple[list[PlannedOutput] | str | None, str],
    ) -> None:
        """Start on the files found; a run that is refused or has none to do never started.

        Nor did one stopped before its folder was read: the rows on show stay.
        """
        plan, refusal = prepared
        if plan is not None:
            self._show_batch_plan(run.request, plan, refusal)
        if isinstance(plan, list) and not refusal:
            run.planned = plan
            run.to_run = [i for i, item in enumerate(plan) if not run.request.skips(item)]
        if run.to_run and not run.cancel.is_set():
            self._start_batch_leg(run, 0, summarizer)
            return
        if run.to_run:
            self._end_batch(run)
        else:
            self._set_batch(None)
        self._release_slot()

    def _on_batch_plan_broken(self, error_class: str, message: str) -> None:
        """An error the plan did not foresee: the run never started."""
        self._set_batch(None)
        self._fail_holder("Batch", error_class, message)

    def _start_batch_leg(self, run: _BatchRun, start: int, summarizer: SummaryEngine) -> None:
        """Run the batch from its ``start``-th file on; the caller holds the slot."""
        run.on_gpu = self._on_gpu()

        def work(post: Callable[[_RowChange], None]) -> tuple[int, _GpuFatal] | None:
            try:
                return self._run_batch(run, start, summarizer, post)
            finally:
                run.out_there = os.path.lexists(run.request.out)

        self._run_posting(
            "Batch",
            work,
            functools.partial(self._on_batch_leg_done, run),
            functools.partial(self._on_batch_row, run),
            on_failed=functools.partial(self._on_batch_broken, run),
        )

    def _on_batch_broken(self, run: _BatchRun, error_class: str, message: str) -> None:
        """End the batch on an error no input explains; the file that ran gets the blame."""
        for index, row in enumerate(self._batch_rows):
            if row["status"] == "PROCESSING":
                _log_batch_failure(run, index, error_class)
                failed = _failed_row(failure_text(error_class), message)
                self._on_batch_row(run, _RowChange(index, failed))
        run.cause = run.cause or "error"
        self._end_batch(run)
        self._fail_holder("Batch", error_class, message)

    def _end_batch(self, run: _BatchRun) -> None:
        """Nothing of ``run`` runs any more: say what became of it.

        A file still under way was stopped, and nothing was written for it. A
        quit leaves its row alone.
        """
        for index, row in enumerate(self._batch_rows):
            if row["status"] == "PROCESSING" and not self._quitting:
                stopped = _RowChange(index, {"status": "STOPPED", "reason": "", "step": ""})
                self._on_batch_row(run, stopped)
        self._set_batch(None)
        ended = [row["status"] for row in self._batch_rows]
        counts = {name: ended.count(status) for name, status in _BATCH_COUNTS.items()}
        out = str(run.request.out)
        result = {**counts, "total": len(ended), "outFolder": out}
        # A run stopped early never made the folder, and one on a drive can be gone.
        if run.out_there:
            result["outUrl"] = QUrl.fromLocalFile(out).toString()
        self.batchComplete.emit(result)
        if not self._quitting:
            self.toast.emit(_batch_end_toast(counts, run.cause, run.lost))

    def _on_batch_leg_done(self, run: _BatchRun, stop: tuple[int, _GpuFatal] | None) -> None:
        """Finish the batch, or hand the slot to a processor reload that resumes it.

        One told to end does so here: the model reloads for whatever comes next.
        """
        if stop is None or run.cancel.is_set():
            if stop is not None:
                self._on_gpu_fatal("batch", stop[1], None)
            self._end_batch(run)
        else:
            start, fatal = stop
            self._on_gpu_fatal(
                "batch", fatal, lambda loaded: self._resume_batch(run, start, loaded=loaded)
            )
        self._release_slot()  # what waits takes it: the reload, or a summary

    def _resume_batch(self, run: _BatchRun, start: int, *, loaded: bool) -> None:
        """Go on from the ``start``-th file on the reloaded model; without one, or stopped, end.

        The files from ``start`` on stay queued when nothing loaded: they never ran.
        """
        summarizer = self._get_summarizer() if loaded else None
        if summarizer is None or run.cancel.is_set():
            run.cause = run.cause or "reload"
            self._end_batch(run)
            return
        self._claim_slot("batch")
        self._start_batch_leg(run, start, summarizer)

    @Slot()
    def cancelBatch(self) -> None:
        """The user's Stop: the file under way is given up, no other starts, the rest can resume."""
        self._stop_batch("stop")

    def _stop_batch(self, cause: BatchEndCause) -> None:
        """Tell the batch to end, if there is one; the first ``cause`` it gets is its cause."""
        run = self._batch
        if run is not None and not run.cancel.is_set():
            run.cause = cause
            run.cancel.set()
            self.batchStateChanged.emit()

    def _on_batch_row(self, run: _BatchRun, posted: object) -> None:
        """Show what became of one row. The rows change here alone, on the GUI thread."""
        change = cast("_RowChange", posted)
        rows = [*self._batch_rows]
        rows[change.index] = {**rows[change.index], **change.values}
        self._batch_rows = rows
        self.batchRowsChanged.emit()
        if change.files is not None:
            target = run.planned[change.index].target
            self._batch_files = {**self._batch_files, target: change.files}
        if change.values.get("status") == "DONE":
            self._batch_finished |= {run.planned[change.index].target}
        if change.values.get("status") == "PROCESSING":
            done, name = run.to_run.index(change.index), run.planned[change.index].name
            self.batchProgress.emit(done, len(run.to_run), name)

    def _run_batch(
        self,
        run: _BatchRun,
        start: int,
        summarizer: SummaryEngine,
        post: Callable[[_RowChange], None],
    ) -> tuple[int, _GpuFatal] | None:
        """Summarize the files of ``run`` from its ``start``-th on; ``post`` gets each row's change.

        Returns where a fatal graphics-card error stopped the leg: that input
        goes back to the queue, for one retry after the reload. A cancelled run
        ends where it is and leaves the row of its file to ``_end_batch``. One
        whose output folder is lost ends too: each further summary would be made
        for nothing.
        """
        request = run.request
        for place in range(start, len(run.to_run)):
            if run.cancel.is_set():
                break
            index = run.to_run[place]
            item = run.planned[index]
            files = _FileStamps(_stamp(item.source), _stamp(item.target))
            post(_RowChange(index, {"status": "PROCESSING", "reason": ""}, files))
            retry = index in run.retried
            started = time.monotonic()
            try:
                outcome = summarize_item(
                    summarizer,
                    item.source,
                    summary_type=request.summary_type,
                    language=run.language,
                    publish=functools.partial(_publish_in_batch, run, item),
                    should_cancel=run.cancel.is_set,
                    on_progress=_step_poster(index, post),
                    fatal=None if retry else functools.partial(_gpu_fatal, on_gpu=run.on_gpu),
                )
            except RuntimeError as exc:  # summarize_item raises only what `fatal` accepted
                run.retried.add(index)
                if not run.cancel.is_set():  # a run told to end stopped the file here
                    post(_RowChange(index, _planned_row(request, item)))
                return place, _GpuFatal(type(exc).__name__)
            if outcome.status == "stopped":
                break
            if outcome.status == "failed":
                # One word for every input without text, as in the CLI's log.
                extracted = outcome.failure is None
                _log_batch_failure(run, index, outcome.error_class if extracted else "extraction")
            seconds = time.monotonic() - started
            files = replace(files, target=_stamp(item.target))
            row = _ended_row(outcome, item.name, seconds)
            if run.lost:
                row["reason"] = run.lost[0].upper() + run.lost[1:]
            post(_RowChange(index, row, files))
            if run.lost:
                break
        return None

    def begin_quit(self) -> None:
        """The window closes: tell what runs to end and drop what waits; ``shutdown`` waits.

        A quit is final: from here on nothing loads and nothing gets the slot, so
        a close must never be taken back. Calling it again changes nothing.
        """
        self._quitting = True
        self._pending = None
        self._resume_after_reload = None
        if self._queued:
            log_warning(
                f"UI closing: {len(self._queued)} waiting operations dropped; "
                "any model file waiting for removal stays"
            )
        self._queued.clear()
        if self._summary_state == "queued":
            self._set_summary_state("idle")
        for running in (self._request, self._batch, self._acq):
            if running is not None:
                running.cancel.set()
        if self._batch is not None and self._slot_holder != "batch":
            self._end_batch(self._batch)  # it waited for a reload, which now resumes nothing

    @Slot()
    def shutdown(self) -> None:
        """Quit: end what runs, wait for what uses the model or writes a file, free the model.

        The wait has no limit, since a model freed under a running call crashes
        the process. Nothing here waits for a document's read, a transfer, a
        listing or the start-up read.
        """
        self.begin_quit()
        waiting = [worker for worker in self._active_workers if worker.waits_on_quit]
        log_info(f"UI shutting down; waiting for {len(waiting)} running operations")
        started = time.monotonic()
        for worker in waiting:
            _ = worker.finished.wait()
        # The event loop is over, so nothing else would deliver what they returned;
        # a model that was still loading is in there, and is closed on arrival.
        QCoreApplication.sendPostedEvents()
        log_info(f"UI shut down after {time.monotonic() - started:.2f}s; releasing model")
        self._unload()


def _native_report() -> HardwareReport:
    """Choose this process's library set, then read the machine through it.

    Slow (a library load and a device walk), so it runs on a worker.

    Raises:
        NativeLoadError: No library set loads.
    """
    selection = native.select_native()
    return hardware.detect_hardware(
        lib_set=selection.set,
        lib_reason=selection.reason,
        lib_dir=selection.lib_dir,
        gpu_device_count=selection.gpu_device_count,
    )
