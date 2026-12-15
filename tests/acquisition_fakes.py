# SPDX-License-Identifier: MIT
"""Synthetic model bytes and catalog entries for the acquisition tests.

Every entry is a copy of the real catalog's first entry with a project-written
name and the pin of the bytes the test wrote, so no real model is ever read.
"""

from __future__ import annotations

import dataclasses
import hashlib
import socket
from typing import TYPE_CHECKING, NoReturn

from docsummarizer.model_manager import CATALOG, ModelConfig

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest


def refuse_connections(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make every connect and name lookup raise ``OSError``; return the list they are logged to."""
    attempts: list[str] = []

    def _guard(name: str) -> Callable[..., NoReturn]:
        def refuse(*args: object, **_kwargs: object) -> NoReturn:
            target = next((arg for arg in args if not isinstance(arg, socket.socket)), None)
            attempts.append(f"{name} {target!r}")
            msg = f"a connection was attempted: {name} {target!r}"
            raise OSError(msg)

        return refuse

    monkeypatch.setattr(socket.socket, "connect", _guard("connect"))
    monkeypatch.setattr(socket.socket, "connect_ex", _guard("connect_ex"))
    monkeypatch.setattr(socket, "create_connection", _guard("create_connection"))
    monkeypatch.setattr(socket, "getaddrinfo", _guard("getaddrinfo"))
    return attempts


def snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    """Map every file under ``root`` (relative, ``/``-separated) to its bytes and ``mtime_ns``."""
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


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
