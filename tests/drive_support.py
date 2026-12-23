# SPDX-License-Identifier: MIT
"""A drive or share that went away: every look at its folder is an error of its own."""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import pytest

# What such a look raises, as the arguments of its `OSError`.
DRIVE_ERRORS: dict[str, tuple[object, ...]] = {
    "not connected": (errno.ENOTCONN, "Transport endpoint is not connected"),
    "stale": (errno.ESTALE, "Stale file handle"),
    "input/output": (errno.EIO, "Input/output error"),
    "refused": (errno.EACCES, "Permission denied"),
    "network name": (None, "", None, 64),  # Windows: the network name is gone
}


def break_looks(folder: Path, trouble: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Let every look at `folder`, or at what is in it, raise the error `trouble` names.

    `realpath` raises here on every system, as it does on Windows for a lost share.
    """

    def failing(real: Callable[..., object]) -> Callable[..., object]:
        def look(path: int | str | os.PathLike[str], *args: object, **options: object) -> object:
            if not isinstance(path, int):
                asked = Path(path)
                if asked == folder or folder in asked.parents:
                    raise OSError(*DRIVE_ERRORS[trouble])
            return real(path, *args, **options)

        return look

    monkeypatch.setattr(os, "stat", failing(os.stat))
    monkeypatch.setattr(os, "lstat", failing(os.lstat))
    monkeypatch.setattr(os.path, "realpath", failing(os.path.realpath))
