# SPDX-License-Identifier: MIT
"""The problems the banner shows: their kinds, words, actions and what ends each.

Plain data and pure functions, with no Qt import: the bridge holds the problem
on screen and the ones waiting, and reads everything else from here. An
exception's class picks the words but never shows; its message may show in the
detail line only, and is never logged, since it can quote the document.
"""

from __future__ import annotations

from pathlib import PurePath
from typing import TYPE_CHECKING, cast

from docsummarizer.document_parser import SUPPORTED_EXTENSION_SET

if TYPE_CHECKING:
    from collections.abc import Mapping

ISSUE_KINDS: tuple[str, ...] = (
    "file-not-found",
    "file-unsupported",
    "file-unreadable",
    "file-no-text",
    "model-file-missing",
    "model-load-failed",
    "model-out-of-memory",
    "model-refused",
    "model-switch-failed",
    "model-remove-failed",
    "gpu-fallback",
    "ram-low",
    "download-failed",
    "summary-failed",
    "parts-failed",
    "save-failed",
    "settings-save-failed",
    "uncaught",
    "engine-unavailable",
    "models-folder-missing",
)

# What each action's button says; Main.qml carries out every id here.
ISSUE_ACTION_LABELS: dict[str, str] = {
    "choose-file": "Choose a file",
    "choose-model": "Choose a model",
    "open-config": "Open Config",
    "download-model": "Download the model",
    "retry-download": "Try again",
    "repair-model": "Repair the model",
    "use-model": "Use another model",
    "summarize-again": "Summarize again",
    "open-log-folder": "Open the log folder",
    "save-elsewhere": "Save somewhere else",
    "choose-folder": "Choose a folder",
    "use-default-folder": "Use the default folder",
    "use-previous-folder": "Use the previous folder",
}

# The actions a kind may offer, the first to try first; ``issue_actions`` leaves out
# what does not apply.
ISSUE_ACTIONS: dict[str, tuple[str, ...]] = {
    "file-not-found": ("choose-file",),
    "file-unsupported": ("choose-file",),
    "file-unreadable": ("choose-file",),
    "file-no-text": ("choose-file",),
    "model-file-missing": ("download-model", "choose-model", "use-previous-folder"),
    "model-load-failed": ("repair-model", "use-model", "choose-model"),
    "model-out-of-memory": ("open-config",),
    "model-refused": ("choose-model",),
    "model-switch-failed": ("choose-model",),
    "model-remove-failed": ("open-log-folder",),
    "gpu-fallback": ("open-config",),
    "ram-low": ("choose-model",),
    "download-failed": ("retry-download", "open-config"),
    "summary-failed": ("summarize-again", "open-log-folder"),
    "parts-failed": ("open-log-folder",),
    "save-failed": ("save-elsewhere",),
    "settings-save-failed": ("open-log-folder",),
    "uncaught": ("open-log-folder",),
    "engine-unavailable": ("open-log-folder",),
    "models-folder-missing": ("choose-folder", "use-default-folder"),
}

# The fact an action's slot is called with: without it the action has nothing to work
# on and is not offered. ``download`` and ``repair`` are catalog ids, ``use_instead`` a
# model's key, the folders what ``setModelsDir`` takes.
_ACTION_FACTS: dict[str, str] = {
    "download-model": "download",
    "retry-download": "download",
    "repair-model": "repair",
    "use-model": "use_instead",
    "use-previous-folder": "previous_folder",
    "use-default-folder": "default_folder",
}

# The events that end a kind. A failed switch outlives the old model's return:
# only the model that failed, once it loads, proves it wrong. A look at the models
# folder ends some too: a failed download whose file is good, a failed delete whose file is gone.
ISSUE_CLEARED_BY: dict[str, tuple[str, ...]] = {
    "file-not-found": ("dismissed", "extracted", "unloaded"),
    "file-unsupported": ("dismissed", "extracted", "unloaded"),
    "file-unreadable": ("dismissed", "extracted", "unloaded"),
    "file-no-text": ("dismissed", "extracted", "unloaded"),
    "model-file-missing": ("dismissed", "model-ready"),
    "model-load-failed": ("dismissed", "model-ready"),
    "model-out-of-memory": ("dismissed", "model-ready"),
    "model-refused": ("dismissed", "model-ready"),
    "model-switch-failed": ("dismissed", "failed-key-loaded"),
    "model-remove-failed": ("dismissed",),
    "gpu-fallback": ("dismissed",),
    "ram-low": ("dismissed", "unwarned-build"),
    "download-failed": ("dismissed", "transfer-started", "model-ready"),
    "summary-failed": ("dismissed", "summary-asked", "summary-done", "document-changed"),
    "parts-failed": ("dismissed", "type-changed", "summary-done", "document-changed"),
    "save-failed": ("dismissed", "save-succeeded", "document-changed"),
    "settings-save-failed": ("dismissed", "settings-saved"),
    "uncaught": ("dismissed",),
    "engine-unavailable": ("dismissed",),
    "models-folder-missing": ("dismissed", "model-ready"),
}

# Notices about something that goes on anyway.
INFORMATIONAL_KINDS: frozenset[str] = frozenset({"ram-low", "gpu-fallback", "settings-save-failed"})


def is_ended_by(kind: str, event: str, key: str) -> bool:
    """Whether ``event`` ends a problem of ``kind`` about model ``key``.

    A failed import has no ``key``: no model's row keeps its reason, so a model
    that is ready does not end it.
    """
    if kind == "download-failed" and event == "model-ready" and not key:
        return False
    return event in ISSUE_CLEARED_BY[kind]


# What the model a failed switch returns to may meet itself.
_AFTER_A_SWITCH: frozenset[str] = frozenset(
    {"model-file-missing", "model-load-failed", "model-out-of-memory", "model-refused"}
)

_FAILURE_TEXT: dict[str, str] = {
    "FileNotFoundError": "A file could not be found",
    "PermissionError": "Access to a file or folder was refused",
    "OSError": "A file or folder could not be read or written",
    "MemoryError": "There was not enough memory",
    "RuntimeError": "The operation stopped on an error",
    "ValueError": "Something was not in the expected form",
    "UnicodeDecodeError": "The text uses an encoding that could not be read",
    "BadZipFile": "The document file is damaged",
    "PackageNotFoundError": "The document file is damaged",
    "TimeoutError": "Something took too long to answer",
    "ThinkingOutputError": "This model wrote its reasoning instead of a summary",
    "ProtectedPdfError": "The PDF is encrypted or needs a password",
}
# What to do about an error, for a class whose own message helps nobody.
_FAILURE_ADVICE: dict[str, str] = {
    "ThinkingOutputError": "Try again, or choose another model in Config.",
    "ProtectedPdfError": (
        "Save a copy without the protection in a PDF program, then use that copy."
    ),
}
_UNKNOWN_FAILURE = "Something went wrong"

# Each kind's title and detail; the facts a detail names are filled in.
_ISSUE_COPY: dict[str, tuple[str, str]] = {
    "download-failed": ("The model could not be downloaded", "{name}: {message}"),
    "engine-unavailable": (
        "The summary engine could not start",
        "This copy of the app cannot summarize. Installing it again usually helps.",
    ),
    "file-no-text": (
        "No text was found in the file",
        "{file} may be a scanned image. The app cannot read text inside pictures.",
    ),
    "file-not-found": (
        "The file could not be found",
        "{file} may have been moved, renamed or deleted.",
    ),
    "file-unreadable": ("The file could not be read", "{file}: {cause}. {message}"),
    "file-unsupported": (
        "This is not a file the app can read",
        "{refused}. The app reads {supported} files.",
    ),
    "gpu-fallback": (
        "The graphics card is not in use",
        (
            "It could not run the model, so the processor is used until the app restarts or "
            "the graphics setting changes."
        ),
    ),
    "model-file-missing": (
        "The model file is missing",
        "{name} is not in the models folder, {folder}.",
    ),
    "model-load-failed": (
        "The model could not be loaded",
        "{name} did not start. The log file has the details.",
    ),
    "model-out-of-memory": (
        "There was not enough memory for the model",
        (
            "{name} needs more memory than was free. Close other programs and select it again "
            "in Config, or use a smaller model."
        ),
    ),
    "model-refused": ("The model cannot be used", "{message}"),
    "model-remove-failed": ("The model file could not be deleted", "{file}: {cause}."),
    "model-switch-failed": (
        "The model could not be changed",
        "{failed} did not load, so {kept} is back in use.",
    ),
    "models-folder-missing": (
        "The models folder could not be used",
        "{folder} is missing or cannot be read.",
    ),
    "parts-failed": (
        "Part of the document could not be summarized",
        (
            "{parts_failed} of {parts_total} parts could not be summarized, so the summary may "
            "miss what they say. The log file has the details."
        ),
    ),
    "ram-low": (
        "Memory is short for this model",
        (
            "{name} needs about {need} and {available} was free. It is in use anyway, but may be "
            "slow; closing other programs or choosing a smaller model helps."
        ),
    ),
    "save-failed": ("The summary could not be saved", "{file}: {cause}. {message}"),
    "settings-save-failed": (
        "Your settings could not be saved",
        "The change applies until you close the app.",
    ),
}
# What a failed load's file says about it; ``unread`` = its check ended with no verdict.
_LOAD_FAILED_BY_STATUS: dict[str, str] = {
    "damaged": "{name} does not match the published model, so it was not used.",
    "unread": (
        "{name} could not be read, or it changed while it was checked. "
        "Close any program using it, then try again."
    ),
    "verified": "{name} did not start, though its file is complete. The log file has the details.",
}
# Why a switch fell back, for a load that failed for a reason the user can act on.
_SWITCH_FAILED_BY_KIND: dict[str, str] = {
    "out-of-memory": (
        "{failed} needs more memory than was free, so {kept} is back in use. "
        "Close other programs and select it again, or use a smaller model."
    ),
    "refused": "{failed} cannot be used by this app, so {kept} is back in use.",
}
# The other jobs that end in ``download-failed``.
_JOB_COPY: dict[str, tuple[str, str]] = {
    "repair": ("The model file could not be repaired", "{name}: {message}"),
    "import": ("The model file could not be added", "{message}"),
}
# A blank file of a format that holds text only, so no scan.
_TEXT_ONLY: frozenset[str] = frozenset({".txt", ".md", ".text"})
_TEXT_EMPTY = "{file} is empty or has only blank lines."
# A Save that wrote nothing by choice, not on an error.
_SAVE_REFUSED = "{refused}. Choose another name or folder."
_NOTHING_TO_SAVE = "There was no summary to save. Summarize the document first."
_REMOVE_IN_USE = (
    "The app is using {file}, or the file it links to. It can be deleted once nothing uses it."
)
# A summary with no points: every part failed, so it is plain text.
_PLAIN_SUMMARY_TITLE = "The summary has no separate points"
_PLAIN_SUMMARY = (
    "{what} be summarized into points, so this is a plain summary with no links to the text. "
    "The log file has the details."
)
_ENGINE_TOO_OLD = "This computer's processor is too old for it."


def replaces(shown: str | None, new: str) -> bool:
    """Whether a ``new`` problem takes the place of the ``shown`` kind at once.

    A notice never replaces a failure, whose actions the user may still need.
    """
    return new not in INFORMATIONAL_KINDS or shown is None or shown in INFORMATIONAL_KINDS


def is_displaced(shown: str, new: str) -> bool:
    """Whether the ``shown`` kind waits for a ``new`` problem to end instead of going.

    Only a notice does, and only for a failure: a newer notice is the news now.
    """
    return shown in INFORMATIONAL_KINDS and new not in INFORMATIONAL_KINDS


def failure_text(error_class: str) -> str:
    """Plain words for an exception class; they never name the class."""
    return _FAILURE_TEXT.get(error_class, _UNKNOWN_FAILURE)


def _gigabytes(size: object) -> str:
    return f"{cast('int', size) / 2**30:.1f} GB"


def _refused(name: str) -> str:
    """Why a file or folder ``name`` is not a document the app opens."""
    extension = PurePath(name).suffix.lower()
    if not extension:
        return f"{name} has no file extension"
    # A file with one of the app's own extensions is never refused; a folder is.
    if extension in SUPPORTED_EXTENSION_SET:
        return f"{name} is a folder"
    return f"{name} ends in {extension}"


def issue_actions(kind: str, facts: Mapping[str, object]) -> list[tuple[str, str]]:
    """The actions a problem of ``kind`` offers with these ``facts``: each id and its argument."""
    offered: list[tuple[str, str]] = []
    if kind == "save-failed" and facts.get("reason") == "no-summary":
        return offered  # nothing to save elsewhere either
    for action in ISSUE_ACTIONS[kind]:
        fact = _ACTION_FACTS.get(action)
        if fact is None:
            offered.append((action, ""))
        elif fact in facts:
            offered.append((action, str(facts[fact])))
    return offered


def model_facts(
    file_state: str, *, catalog_id: str | None, fallback_key: str | None
) -> dict[str, object]:
    """What the actions of a model's problem work on.

    ``file_state`` is its file's status or its download's state; ``catalog_id``
    is ``None`` for a model that no download can fetch.
    """
    facts: dict[str, object] = {}
    if catalog_id is not None and file_state == "damaged":
        facts["repair"] = catalog_id
    if catalog_id is not None and file_state in {"missing", "partial", "failed"}:
        facts["download"] = catalog_id
    if fallback_key is not None:
        facts["use_instead"] = fallback_key
    return facts


def model_actions(
    model_state: str,
    load_error_kind: str | None,
    download_state: str,
    *,
    catalog_id: str | None,
    fallback_key: str | None,
) -> list[tuple[str, str]]:
    """What can be done about a model that is not ready; empty while it is on its way."""
    if model_state not in {"missing", "failed"}:
        return []
    kind = load_error_kind or "load-failed"
    no_file = kind == "load-failed" and download_state in {"missing", "partial"}
    problem = "model-file-missing" if model_state == "missing" or no_file else f"model-{kind}"
    facts = model_facts(download_state, catalog_id=catalog_id, fallback_key=fallback_key)
    return issue_actions(problem, facts)


def _parts_words(facts: Mapping[str, object]) -> tuple[str, str]:
    """What a summary with failed parts lacks: what those parts say, or all its points."""
    if not facts["degraded"]:
        title, detail = _ISSUE_COPY["parts-failed"]
        return title, detail.format(**facts)
    total = facts["parts_total"]
    what = "The document could not" if total == 1 else f"None of the {total} parts could"
    return _PLAIN_SUMMARY_TITLE, _PLAIN_SUMMARY.format(what=what)


def _copy(kind: str, facts: Mapping[str, object]) -> tuple[str, str]:
    """The title and detail template of ``kind``, in the variant ``facts`` ask for."""
    title, detail = _ISSUE_COPY[kind]
    match kind:
        case "download-failed":
            return _JOB_COPY.get(str(facts["op"]), (title, detail))
        case "engine-unavailable" if facts["reason"] == "cpu-lacks-sse42":
            detail = _ENGINE_TOO_OLD
        case "file-no-text" if PurePath(str(facts["file"])).suffix.lower() in _TEXT_ONLY:
            detail = _TEXT_EMPTY
        case "model-load-failed":
            detail = _LOAD_FAILED_BY_STATUS.get(str(facts["status"]), detail)
        case "model-remove-failed" if facts.get("reason") == "in-use":
            detail = _REMOVE_IN_USE
        case "model-switch-failed":
            detail = _SWITCH_FAILED_BY_KIND.get(str(facts.get("kind")), detail)
        case "save-failed" if facts.get("reason") == "no-summary":
            detail = _NOTHING_TO_SAVE
        case "save-failed" if "refused" in facts:
            detail = _SAVE_REFUSED
        case _:
            pass
    return title, detail


def issue_words(kind: str, facts: Mapping[str, object]) -> tuple[str, str]:
    """The title and detail a problem of ``kind`` shows, with ``facts`` filled in.

    A model's problem that names a ``failed`` model as well followed a switch to it.

    Raises:
        KeyError: ``kind`` has no words here, or a fact they name is absent.
    """
    if kind in {"uncaught", "summary-failed"}:
        error = str(facts["error"])
        message = _FAILURE_ADVICE.get(error) or str(facts.get("message", ""))
        return failure_text(error), message or "The log file has the details."
    if kind == "parts-failed":
        return _parts_words(facts)
    title, detail = _copy(kind, facts)
    match kind:
        case "file-unreadable" | "save-failed" if "error" in facts:
            error = str(facts["error"])
            cause = failure_text(error)
            message = _FAILURE_ADVICE.get(error) or facts["message"]
            detail = detail.format(file=facts["file"], cause=cause, message=message).rstrip()
        case "file-unsupported":
            supported = ", ".join(sorted(SUPPORTED_EXTENSION_SET))
            detail = detail.format(refused=_refused(str(facts["file"])), supported=supported)
        case "model-remove-failed" if "error" in facts:
            cause = failure_text(str(facts["error"]))
            detail = detail.format(file=facts["file"], cause=cause)
        case "ram-low":
            need, available = facts["need_bytes"], facts["available_bytes"]
            detail = detail.format(
                name=facts.get("name", "It"), need=_gigabytes(need), available=_gigabytes(available)
            )
        case _:
            detail = detail.format(**facts)
    if kind in _AFTER_A_SWITCH and "failed" in facts:
        detail = f"{detail} {facts['failed']} did not load either."
    return title, detail
