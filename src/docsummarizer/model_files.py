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
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import TYPE_CHECKING

from docsummarizer.logger import log_warning
from docsummarizer.model_manager import ModelRecord, build_model_record
from docsummarizer.non_thinking import check_renders
from docsummarizer.paths import app_data_dir

if TYPE_CHECKING:
    from collections.abc import Sequence

    from docsummarizer.model_manager import ModelConfig
    from docsummarizer.non_thinking import ChatFormatModule

__all__ = ["list_models", "resolve_models_dir"]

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
    """One row per other top-level ``.gguf`` file, by name; the path is never resolved."""
    if not models_dir.is_dir():
        return []
    catalog_names = {os.path.normcase(entry.filename) for entry in catalog}
    rows: list[ModelRecord] = []
    with os.scandir(models_dir) as entries:
        for entry in entries:
            name = entry.name
            if (
                name.startswith(".")
                or not name.casefold().endswith(_SUFFIX)
                or os.path.normcase(name) in catalog_names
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
