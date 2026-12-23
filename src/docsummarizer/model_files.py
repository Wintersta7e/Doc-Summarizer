# SPDX-License-Identifier: MIT
"""The models folder as the app lists it.

The folder is the registry: a catalog entry's file is found by its catalog
name, and every other top-level ``.gguf`` file becomes a local row. Every
present file is inspected, so an incompatible one is listed with its reason
rather than dropped, and an unreadable catalog file stays present, never
absent, so no download can replace it. With the chat-format library loaded,
one listing checks every readable file's template in one capped render
process. Nothing here creates a folder the user set, follows a link out of
the folder, or hashes a file.

The saved model resolves against a listing: an unset choice takes the first
catalog file on disk, a saved one that is gone or unknown is reported missing
and never swapped for another, and a local file matches however its folder
path is spelled, as long as it sits directly inside the listed folder.

Remove deletes a row's file before its verification record, so a failed
delete leaves both.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import TYPE_CHECKING

from docsummarizer.io_helpers import same_file
from docsummarizer.logger import log_info, log_warning
from docsummarizer.model_manager import ModelRecord, build_model_record
from docsummarizer.non_thinking import check_renders
from docsummarizer.paths import app_data_dir

if TYPE_CHECKING:
    from collections.abc import Sequence

    from docsummarizer.model_manager import ModelConfig
    from docsummarizer.non_thinking import ChatFormatModule

__all__ = [
    "Missing",
    "Resolution",
    "Resolved",
    "Unset",
    "list_models",
    "remove_model",
    "resolve_active_model",
    "resolve_models_dir",
]

_SUFFIX = ".gguf"


def resolve_models_dir(models_dir: str | None) -> Path:
    """The models folder: the app-data default, created, or the user's, never created.

    Args:
        models_dir: The saved folder, an absolute path, or ``None`` for the default.

    Returns:
        The folder.
    """
    if models_dir is None:
        return app_data_dir("models")
    return Path(models_dir)


def _catalog_rows(models_dir: Path, catalog: Sequence[ModelConfig]) -> list[ModelRecord]:
    """One row per non-retired entry, and per retired entry whose file is present."""
    rows: list[ModelRecord] = []
    for entry in catalog:
        path = models_dir / entry.filename
        try:
            record = build_model_record(path, entry)
        except OSError:
            log_warning(f"model file unreadable, listed as present: {path.name}")
            record = ModelRecord(
                key=entry.id,
                config=entry,
                path=path,
                present=True,
                size_bytes=entry.size_bytes,
                name=entry.name,
                license=entry.license,
                facts=None,
                render=None,
                refusal=None,
            )
        if record.present or not entry.retired:
            rows.append(record)
    return rows


def _local_rows(models_dir: Path, catalog: Sequence[ModelConfig]) -> list[ModelRecord]:
    """One row per other top-level ``.gguf`` file, by name; the path is never resolved.

    A folder that ignores case finds a catalog file under any capitals: the file
    itself, never its spelling alone, says that it has its catalog row already.
    """
    if not models_dir.is_dir():
        return []
    catalog_files = {entry.filename.casefold(): models_dir / entry.filename for entry in catalog}
    rows: list[ModelRecord] = []
    with os.scandir(models_dir) as entries:
        for entry in entries:
            name = entry.name
            listed = catalog_files.get(name.casefold())
            if (
                name.startswith(".")
                or not name.casefold().endswith(_SUFFIX)
                or (listed is not None and same_file(models_dir / name, listed))
            ):
                continue
            try:
                record = build_model_record(models_dir / name, None)
            except OSError:
                record = None
            if record is None or not record.present:
                log_warning(f"model file skipped, not a readable file: {name}")
                continue
            rows.append(record)
    return sorted(rows, key=lambda row: (row.name.casefold(), row.path.name.casefold()))


def _with_render(rows: list[ModelRecord], chat_format: ChatFormatModule) -> list[ModelRecord]:
    """Each readable row with its template's verdict; a refused template refuses the row."""
    checked = [(index, row.facts) for index, row in enumerate(rows) if row.facts is not None]
    outcomes = check_renders([facts for _, facts in checked], chat_format=chat_format)
    judged = list(rows)
    for (index, _), outcome in zip(checked, outcomes, strict=True):
        match outcome:
            case "ok" | "merge_system":
                judged[index] = dataclasses.replace(rows[index], render=outcome)
            case _:
                judged[index] = dataclasses.replace(rows[index], facts=None, refusal=outcome)
    return judged


def list_models(
    models_dir: Path, catalog: Sequence[ModelConfig], *, chat_format: ChatFormatModule | None
) -> list[ModelRecord]:
    """List the catalog's rows, then the folder's other model files.

    Catalog rows come in ``catalog`` order; local rows follow, sorted by name.
    A folder that is not a directory lists every catalog row absent and no
    local row, and is not created.

    Args:
        models_dir: The models folder.
        catalog: The catalog entries.
        chat_format: The loaded chat-format library; ``None`` when the runtime
            is absent, which leaves every template unchecked.

    Returns:
        The rows.
    """
    rows = _catalog_rows(models_dir, catalog) + _local_rows(models_dir, catalog)
    if chat_format is None:
        return rows
    return _with_render(rows, chat_format)


@dataclasses.dataclass(frozen=True)
class Resolved:
    """The saved model's row; a refused file still resolves and fails at load."""

    record: ModelRecord


@dataclasses.dataclass(frozen=True)
class Missing:
    """A saved model with no file to load.

    Attributes:
        key: The saved value, as saved.
        config: The catalog entry when the value names a listed catalog row, so
            a download may be offered; ``None`` otherwise.
    """

    key: str
    config: ModelConfig | None


@dataclasses.dataclass(frozen=True)
class Unset:
    """No model saved and no catalog file on disk."""


Resolution = Resolved | Missing | Unset


def _resolve_local(active_model: str, records: Sequence[ModelRecord]) -> Resolution:
    """The local row that is ``active_model``, directly inside the listed folder."""
    folder = Path(active_model).parent
    for record in records:
        if (
            record.config is None
            and same_file(active_model, record.path)
            and same_file(folder, record.path.parent)
        ):
            return Resolved(record)
    return Missing(active_model, None)


def resolve_active_model(active_model: str | None, records: Sequence[ModelRecord]) -> Resolution:
    """Resolve the saved model against a listing.

    Args:
        active_model: The saved catalog id or local file path; ``None`` when unset.
        records: The listing, as ``list_models`` returns it.

    Returns:
        ``Resolved`` with the row; ``Missing`` for a saved model that is gone or
        that no row names; ``Unset`` when nothing is saved and no catalog file
        is present.
    """
    if active_model is None:
        first = next((r for r in records if r.config is not None and r.present), None)
        return Unset() if first is None else Resolved(first)
    if Path(active_model).is_absolute():
        return _resolve_local(active_model, records)
    record = next((r for r in records if r.config is not None and r.key == active_model), None)
    if record is None:
        log_warning(f"saved model names no listed model: {active_model}")
        return Missing(active_model, None)
    return Resolved(record) if record.present else Missing(active_model, record.config)


def remove_model(record: ModelRecord, *, sidecar: Path | None) -> None:
    """Delete a listed model file, then a catalog file's verification record.

    The row's own path is deleted, so a link row loses the link and never its
    target. Any row is removable, a refused one included; whether the file may
    be removed now is the caller's decision.

    Args:
        record: The row to remove.
        sidecar: The file's verification record; ignored for a local row.

    Raises:
        OSError: The file could not be deleted, and nothing changed; or the
            record could not be deleted after the file was.
    """
    record.path.unlink()
    log_info(f"model file removed: {record.path.name}")
    if record.config is not None and sidecar is not None:
        sidecar.unlink(missing_ok=True)
