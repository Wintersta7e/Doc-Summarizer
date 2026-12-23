# SPDX-License-Identifier: MIT
"""The suite's audit-hook guard: no test leaves a hook behind for the ones after it.

On Python 3.11 one idle hook is enough for a thread that starts under coverage
to die in ``sys.settrace``: too rarely to notice, often enough to turn a build
red. This catches the guard's loss on every Python, in every run.
"""

from __future__ import annotations

import sys

import pytest


def test_the_test_process_takes_no_audit_hook() -> None:
    with pytest.raises(RuntimeError, match="child process"):
        sys.addaudithook(lambda _event, _args: None)
