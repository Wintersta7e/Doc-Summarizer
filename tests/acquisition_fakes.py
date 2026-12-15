# SPDX-License-Identifier: MIT
"""Synthetic model bytes, catalog entries, guards and child processes for the acquisition tests.

Every entry is a copy of the real catalog's first entry with a project-written
name and the pin of the bytes the test wrote, so no real model is ever read.
Run as a script, this file is a child process in one of ``main``'s modes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from docsummarizer.acquisition import _PartLock
from docsummarizer.model_manager import CATALOG, ModelConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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


_SRC = Path(__file__).resolve().parents[1] / "src"


def run_child(*args: str) -> subprocess.Popen[str]:
    """Start this file as a child process in mode ``args[0]``; its stdout is a text pipe."""
    env = {**os.environ, "PYTHONPATH": str(_SRC)}
    return subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), *args],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )


def main(argv: Sequence[str]) -> int:
    """Run a child mode. ``hold-lock <models_dir> <stem>``: hold the part lock, say ``held``."""
    mode, *rest = argv
    if mode == "hold-lock":
        models_dir, stem = rest
        with _PartLock(Path(models_dir), stem):
            _ = sys.stdout.write("held\n")
            _ = sys.stdout.flush()
            time.sleep(60)
        return 0
    msg = f"unknown child mode: {mode}"
    raise SystemExit(msg)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
