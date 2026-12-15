# SPDX-License-Identifier: MIT
"""Synthetic model bytes and catalog entries for the acquisition tests.

Every entry is a copy of the real catalog's first entry with a project-written
name and the pin of the bytes the test wrote, so no real model is ever read.
"""

from __future__ import annotations

import dataclasses
import hashlib

from docsummarizer.model_manager import CATALOG, ModelConfig


def payload(n: int, seed: int = 0) -> bytes:
    """Return ``n`` deterministic bytes: sha256 blocks of ``seed`` and a counter."""
    blocks = (n + 31) // 32
    data = b"".join(hashlib.sha256(f"{seed}:{i}".encode()).digest() for i in range(blocks))
    return data[:n]


def entry_for(data: bytes, **changes: object) -> ModelConfig:
    """Return a catalog entry pinned to ``data``: its sha256 and size, a test name."""
    fields: dict[str, object] = {
        "id": "test-model",
        "repo_id": "owner/test-model",
        "filename": "test-model.gguf",
        "revision": "0" * 40,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
        "retired": False,
    }
    fields.update(changes)
    return dataclasses.replace(CATALOG[0], **fields)
