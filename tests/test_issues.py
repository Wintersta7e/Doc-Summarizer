# SPDX-License-Identifier: MIT
"""The table behind the banner is complete, and loads without Qt."""

from __future__ import annotations

import logging
import subprocess
import sys

import pytest

from docsummarizer import document_parser
from docsummarizer.document_parser import SUPPORTED_EXTENSION_SET
from docsummarizer.ui import issues

_LOG = logging.getLogger(__name__)
# What a problem's words may be filled in with.
_FACTS: dict[str, object] = {
    "failed": "Failed Model",
    "kept": "Kept Model",
    "file": "gone.gguf",
    "name": "Named Model",
    "folder": "models-elsewhere",
    "status": "verified",
    "error": "PermissionError",
    "reason": "import-failed",
    "need_bytes": 6 * 2**30,
    "available_bytes": 4 * 2**30,
    "message": "",
    "op": "download",
    "parts_failed": 2,
    "parts_total": 5,
    "degraded": False,
}


def test_issue_table_total() -> None:
    """Every kind of problem offers a labelled action and has an event that ends it.

    Mutation caught: a kind added to ``ISSUE_KINDS`` with no actions or no
    clearing event; a failed switch that any loaded model would clear.
    """
    broken = [
        kind
        for kind in issues.ISSUE_KINDS
        if not issues.ISSUE_ACTIONS.get(kind)
        or not set(issues.ISSUE_ACTIONS[kind]) <= set(issues.ISSUE_ACTION_LABELS)
        or "dismissed" not in issues.ISSUE_CLEARED_BY.get(kind, ())
    ]
    _LOG.info("kinds=%d", len(issues.ISSUE_KINDS))
    assert len(set(issues.ISSUE_KINDS)) == 20
    assert broken == []
    assert set(issues.ISSUE_ACTIONS) == set(issues.ISSUE_CLEARED_BY) == set(issues.ISSUE_KINDS)
    offered = {action for actions in issues.ISSUE_ACTIONS.values() for action in actions}
    assert offered == set(issues.ISSUE_ACTION_LABELS)
    assert all(issues.ISSUE_ACTION_LABELS.values())
    assert set(issues.INFORMATIONAL_KINDS) < set(issues.ISSUE_KINDS)
    assert issues.ISSUE_CLEARED_BY["model-switch-failed"] == ("dismissed", "failed-key-loaded")


def test_issue_table_needs_no_qt() -> None:
    """A fresh interpreter loads the table with no PySide6 module in it.

    Mutation caught: ``from PySide6.QtCore import QObject`` in the module.
    """
    code = (
        "import sys, docsummarizer.ui.issues as issues;"
        "print(len(issues.ISSUE_KINDS), any(m.startswith('PySide6') for m in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["20", "False"]


def test_failure_text_never_names_a_class() -> None:
    """Each known error class has plain words, and any other gets the general ones."""
    known = list(issues._FAILURE_TEXT)
    texts = [issues.failure_text(name) for name in known]
    _LOG.info("classes=%d", len(known))
    assert known
    assert all(texts)
    assert [name for name in known for text in texts if name.casefold() in text.casefold()] == []
    assert issues.failure_text("NoSuchClassError") not in texts
    assert "NoSuchClassError" not in issues.failure_text("NoSuchClassError")


@pytest.mark.parametrize(
    ("kind", "said"),
    [
        ("download-failed", ["Named Model"]),
        ("engine-unavailable", []),
        ("file-no-text", ["gone.gguf"]),
        ("file-not-found", ["gone.gguf"]),
        ("file-unreadable", ["gone.gguf", issues.failure_text("PermissionError")]),
        ("file-unsupported", [".gguf", *sorted(SUPPORTED_EXTENSION_SET)]),
        ("gpu-fallback", []),
        ("model-file-missing", ["Named Model", "models-elsewhere", "Failed Model"]),
        ("model-load-failed", ["Named Model", "Failed Model"]),
        ("model-out-of-memory", ["Named Model", "Failed Model"]),
        ("model-refused", ["Failed Model"]),
        ("model-remove-failed", ["gone.gguf", issues.failure_text("PermissionError")]),
        ("model-switch-failed", ["Failed Model", "Kept Model"]),
        ("models-folder-missing", ["models-elsewhere"]),
        ("parts-failed", ["2 of 5 parts"]),
        ("ram-low", ["Named Model", "6.0 GB", "4.0 GB"]),
        ("save-failed", ["gone.gguf", issues.failure_text("PermissionError")]),
        ("settings-save-failed", []),
        ("uncaught", []),
    ],
)
def test_issue_words_name_the_facts_not_the_codes(kind: str, said: list[str]) -> None:
    """The words carry names and sizes; a class or reason code never shows."""
    title, detail = issues.issue_words(kind, _FACTS)
    assert title
    assert detail
    assert [fact for fact in said if fact not in detail] == []
    assert "PermissionError" not in title + detail
    assert "import-failed" not in title + detail


@pytest.mark.parametrize("status", ["damaged", "unread", "verified", "imported"])
def test_load_words_fit_the_files_status(status: str) -> None:
    """Only a file known to be whole is called complete, and no status shows as the bare word.

    Mutation caught: a file that passed its check called damaged; ``damaged`` itself shown.
    """
    _, detail = issues.issue_words("model-load-failed", {"name": "{m}", "status": status})
    assert detail.startswith("{m} ")
    assert status not in detail
    assert ("complete" in detail) is (status == "verified")
    assert ("does not match" in detail) is (status == "damaged")
    assert ("could not be read" in detail) is (status == "unread")
    # The strip beside it reads the file again on a click, so nothing needs a restart.
    assert detail.endswith("then try again.") is (status == "unread")


def test_switch_words_give_the_reason() -> None:
    """A model that needs more memory, one the app cannot use and a failed start each read so.

    Mutation caught: ``did not load`` for all three, with the reason in a row nobody looks at.
    """
    names = {"failed": "{f}", "kept": "{k}"}
    details = {
        kind: issues.issue_words("model-switch-failed", {**names, "kind": kind})[1]
        for kind in ("load-failed", "out-of-memory", "refused")
    }
    assert [text for text in details.values() if "{f}" not in text or "{k}" not in text] == []
    assert "did not load" in details["load-failed"]
    assert "memory" in details["out-of-memory"]
    assert "cannot be used" in details["refused"]


def test_an_action_is_offered_only_with_what_it_works_on() -> None:
    """An action whose slot needs a model or a folder is left out when there is none.

    Mutation caught: a button that calls its slot with nothing, which does nothing.
    """
    facts = {"download": "model-a", "previous_folder": ""}
    assert issues.issue_actions("model-file-missing", {}) == [("choose-model", "")]
    assert issues.issue_actions("model-file-missing", facts) == [
        ("download-model", "model-a"),
        ("choose-model", ""),
        ("use-previous-folder", ""),
    ]


@pytest.mark.parametrize(
    ("file", "said"),
    [
        ("report.pdf", "report.pdf is a folder"),
        ("notes.ODT", "notes.ODT ends in .odt"),
        ("notes", "notes has no file extension"),
    ],
)
def test_unsupported_words_fit_the_choice(file: str, said: str) -> None:
    """A folder is called one: only a folder is turned away under an extension the app reads."""
    _, detail = issues.issue_words("file-unsupported", {"file": file})
    assert said in detail


@pytest.mark.parametrize("extension", sorted(SUPPORTED_EXTENSION_SET))
def test_no_text_words_fit_the_format(extension: str) -> None:
    """A text file holds no pictures, so a blank one is empty and never a scan.

    Mutation caught: one sentence for all; a plain-text format left out.
    """
    _, detail = issues.issue_words("file-no-text", {"file": f"{{f}}{extension.upper()}"})
    plain = extension in document_parser._TEXT_EXTENSIONS
    assert detail.startswith(f"{{f}}{extension.upper()} ")
    assert ("empty" in detail, "scanned" in detail) == (plain, not plain)


def test_engine_words_say_when_the_processor_is_the_cause() -> None:
    """Installing again cannot help a processor that is too old, so nobody is told to."""
    _, usual = issues.issue_words("engine-unavailable", {"reason": "import-failed"})
    _, too_old = issues.issue_words("engine-unavailable", {"reason": "cpu-lacks-sse42"})
    assert "processor" in too_old
    assert too_old != usual


def test_an_error_message_shows_only_in_the_detail() -> None:
    """An unforeseen error's own message is the detail; the title is plain words."""
    title, detail = issues.issue_words("uncaught", {"error": "OSError", "message": "disk on fire"})
    assert (title, detail) == (issues.failure_text("OSError"), "disk on fire")


@pytest.mark.parametrize(
    ("shown", "new", "expected"),
    [
        (None, "ram-low", True),
        ("uncaught", "ram-low", False),
        ("uncaught", "summary-failed", True),
        ("ram-low", "uncaught", True),
        ("ram-low", "gpu-fallback", True),
    ],
)
def test_a_notice_never_replaces_a_failure(shown: str | None, new: str, *, expected: bool) -> None:
    assert issues.replaces(shown, new) is expected


@pytest.mark.parametrize(
    ("model_state", "error", "download_state", "expected"),
    [
        ("missing", None, "missing", ["download-model", "choose-model"]),
        ("missing", None, "partial", ["download-model", "choose-model"]),
        ("missing", None, "failed", ["download-model", "choose-model"]),
        ("failed", "load-failed", "missing", ["download-model", "choose-model"]),
        ("failed", "load-failed", "verified", ["use-model", "choose-model"]),
        ("failed", "load-failed", "damaged", ["repair-model", "use-model", "choose-model"]),
        ("failed", None, "damaged", ["repair-model", "use-model", "choose-model"]),
        ("failed", "out-of-memory", "verified", ["open-config"]),
        ("failed", "refused", "imported", ["choose-model"]),
        ("ready", None, "verified", []),
        ("loading", None, "verified", []),
        ("downloading", None, "downloading", []),
    ],
)
def test_model_actions_fit_the_state(
    model_state: str, error: str | None, download_state: str, expected: list[str]
) -> None:
    """A model that is not on its way has a next step, and one that is has none.

    Mutation caught: a repair for a file that is whole; an action without the
    model it works on.
    """
    full = issues.model_actions(
        model_state, error, download_state, catalog_id="this", fallback_key="other"
    )
    bare = issues.model_actions(
        model_state, error, download_state, catalog_id=None, fallback_key=None
    )
    args = {"download-model": "this", "repair-model": "this", "use-model": "other"}
    assert full == [(action, args.get(action, "")) for action in expected]
    assert bare == [(action, "") for action in expected if action not in args]
