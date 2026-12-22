# SPDX-License-Identifier: MIT
"""A seeded models folder and a counting model factory, for the tests of the model list."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
from PySide6.QtCore import QCoreApplication

from tests.gguf_writer import write_model_gguf
from tests.test_ui_bridge import _FakeSummarizer

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from docsummarizer.hardware import ComputePlan
    from docsummarizer.model_manager import ModelConfig, ModelRecord
    from tests.acquisition_support import ModelsRoot

# A stalled wait's whole allowance; a passing run never uses it up.
WAIT_S = 60.0


def wait_until(done: Callable[[], bool], what: str) -> None:
    """Run queued signals until ``done()``; the sleep lets the workers have the interpreter."""
    deadline = time.monotonic() + WAIT_S
    while not done():
        if time.monotonic() > deadline:
            pytest.fail(f"never {what}")
        QCoreApplication.processEvents()
        time.sleep(0.002)


class FakeFactory:
    """Builds models whose window is ``n_ctx``, whatever was asked for, or raises ``error``."""

    def __init__(self, *, n_ctx: int = 4096) -> None:
        """Build nothing yet."""
        self.n_ctx: int = n_ctx
        # The key of every model asked for, in order.
        self.builds: list[str] = []
        self.error: BaseException | None = None

    def __call__(self, record: ModelRecord, _plan: ComputePlan, _n_ctx: int) -> _FakeSummarizer:
        """Build ``record``'s stand-in."""
        self.builds.append(record.key)
        if self.error is not None:
            raise self.error
        model = _FakeSummarizer()
        model.n_ctx = self.n_ctx
        return model


def seed_models(
    root: ModelsRoot,
    *,
    verified: Sequence[ModelConfig] = (),
    unchecked: Sequence[ModelConfig] = (),
    local: Sequence[str] = (),
    refused: Sequence[str] = (),
) -> dict[str, Path]:
    """Fill the models folder: catalog files by entry, other files by name.

    A ``refused`` file holds bytes that are no model at all.

    Returns:
        Each file's path, by its row's key.
    """
    paths = {entry.id: root.write_verified(entry) for entry in verified}
    paths |= {entry.id: root.write_unchecked(entry) for entry in unchecked}
    for name in local:
        path = write_model_gguf(root.path / name, chat_template="shape:ok")
        paths[str(path.absolute())] = path
    for name in refused:
        path = root.path / name
        _ = path.write_bytes(b"not a model file")
        paths[str(path.absolute())] = path
    return paths
