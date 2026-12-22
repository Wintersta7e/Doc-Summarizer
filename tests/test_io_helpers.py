# SPDX-License-Identifier: MIT
"""Tests for the output-folder probe a folder run calls before any model step."""

from __future__ import annotations

import errno
import os
import sys
import tempfile
from typing import TYPE_CHECKING, NoReturn

import pytest

from docsummarizer.io_helpers import prepare_output_dir

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_CANNOT_WRITE = "can't write to"
_CANNOT_LINK = "cannot add files without risking an overwrite"


def _raising(error: OSError) -> Callable[..., NoReturn]:
    """A stand-in for a filesystem call that raises `error`."""

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    return fail


_NO_LINKS = ("link", _raising(OSError(errno.EPERM, "not permitted")))
_NO_FILES = ("mkstemp", _raising(PermissionError(errno.EACCES, "denied")))

# (case id, folder under tmp_path, overwrite, the patched call or None, expected copy or None)
_CASES: list[tuple[str, str, bool, tuple[str, Callable[..., NoReturn]] | None, str | None]] = [
    ("a missing nested folder is created", "a/b/c", False, None, None),
    ("an unwritable folder", "denied", False, _NO_FILES, _CANNOT_WRITE),
    ("replace mode needs no hard link", "replace", True, _NO_LINKS, None),
]
if sys.platform != "win32":  # Windows publishes with a rename, never a hard link
    _CASES.append(("skip mode without hard links", "skip", False, _NO_LINKS, _CANNOT_LINK))


def test_prepare_output_dir_cases(tmp_path: Path) -> None:
    """The probe creates the folder and returns the copy for the one thing that fails.

    Catches a probe that links in replace mode (the replace case gets the link
    copy), and one that leaves its temp file behind.
    """
    cases = 0
    for case_id, name, overwrite, patch, expected in _CASES:
        folder = tmp_path / name
        with pytest.MonkeyPatch.context() as mp:
            if patch is not None:
                target, stand_in = patch
                mp.setattr(os if target == "link" else tempfile, target, stand_in)
            message = prepare_output_dir(folder, overwrite=overwrite)
        if expected is None:
            assert message is None, case_id
        else:
            assert message is not None, case_id
            assert expected in message, case_id
        assert folder.is_dir(), case_id
        assert [p.name for p in folder.iterdir() if p.name.startswith(".docsummarizer-")] == []
        cases += 1

    _ = sys.stdout.write(f"cases={cases}\n")
    assert cases > 0
