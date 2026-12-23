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

# The actions a kind may offer; whoever raises it leaves out what does not apply.
ISSUE_ACTIONS: dict[str, tuple[str, ...]] = {
    "file-not-found": ("choose-file",),
    "file-unsupported": ("choose-file",),
    "file-unreadable": ("choose-file",),
    "file-no-text": ("choose-file",),
    "model-file-missing": ("download-model", "choose-model", "use-previous-folder"),
    "model-load-failed": ("use-model", "choose-model", "repair-model"),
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

# The events that end a kind. A failed switch outlives the old model's return:
# only the model that failed, once it loads, proves it wrong.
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
    "download-failed": ("dismissed", "transfer-started", "transfer-succeeded"),
    "summary-failed": ("dismissed", "summary-done", "document-changed"),
    "parts-failed": ("dismissed", "summary-done", "document-changed"),
    "save-failed": ("dismissed", "save-succeeded"),
    "settings-save-failed": ("dismissed", "settings-saved"),
    "uncaught": ("dismissed",),
    "engine-unavailable": ("dismissed",),
    "models-folder-missing": ("dismissed", "model-ready"),
}

# Notices about something that goes on anyway.
INFORMATIONAL_KINDS: frozenset[str] = frozenset({"ram-low", "gpu-fallback", "settings-save-failed"})

_FAILURE_TEXT: dict[str, str] = {
    "FileNotFoundError": "A file could not be found",
    "PermissionError": "Access to a file or folder was refused",
    "OSError": "A file or folder could not be read or written",
    "MemoryError": "There was not enough memory",
    "RuntimeError": "The operation stopped on an error",
    "ValueError": "Something was not in the expected form",
    "UnicodeDecodeError": "The text uses an encoding that could not be read",
    "BadZipFile": "The document file is damaged",
    "TimeoutError": "Something took too long to answer",
}
_UNKNOWN_FAILURE = "Something went wrong"

# Each kind's title and detail; the facts a detail names are filled in.
_ISSUE_COPY: dict[str, tuple[str, str]] = {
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
    "model-remove-failed": ("The model file could not be deleted", "{file}: {cause}."),
    "model-switch-failed": (
        "The model could not be changed",
        "{failed} did not load, so {kept} is back in use.",
    ),
    "ram-low": (
        "Memory is short for this model",
        (
            "It needs about {need} and {available} is free. It loads anyway, but may be slow; "
            "closing other programs helps."
        ),
    ),
    "settings-save-failed": (
        "Your settings could not be saved",
        "The change applies until you close the app.",
    ),
}
_ENGINE_TOO_OLD = "This computer's processor is too old for it."
_GPU_LOST = "The graphics card failed, so the model reloads on the processor."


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


def issue_words(kind: str, facts: Mapping[str, object]) -> tuple[str, str]:
    """The title and detail a problem of ``kind`` shows, with ``facts`` filled in.

    Raises:
        KeyError: ``kind`` has no words here, or a fact they name is absent.
    """
    if kind in {"uncaught", "summary-failed"}:
        message = _GPU_LOST if facts.get("reason") == "gpu" else str(facts.get("message", ""))
        return failure_text(str(facts["error"])), message or "The log file has the details."
    title, detail = _ISSUE_COPY[kind]
    match kind:
        case "engine-unavailable" if facts["reason"] == "cpu-lacks-sse42":
            detail = _ENGINE_TOO_OLD
        case "file-no-text" | "file-not-found":
            detail = detail.format(file=facts["file"])
        case "file-unreadable":
            cause = failure_text(str(facts["error"]))
            message = facts["message"]
            detail = detail.format(file=facts["file"], cause=cause, message=message).rstrip()
        case "file-unsupported":
            supported = ", ".join(sorted(SUPPORTED_EXTENSION_SET))
            detail = detail.format(refused=_refused(str(facts["file"])), supported=supported)
        case "model-remove-failed":
            cause = failure_text(str(facts["error"]))
            detail = detail.format(file=facts["file"], cause=cause)
        case "model-switch-failed":
            detail = detail.format(failed=facts["failed"], kept=facts["kept"])
        case "ram-low":
            need, available = facts["need_bytes"], facts["available_bytes"]
            detail = detail.format(need=_gigabytes(need), available=_gigabytes(available))
        case _:
            pass
    return title, detail
