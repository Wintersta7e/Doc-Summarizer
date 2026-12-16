#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""DocSummarizer - Offline Document Summarization Tool.

Main entry point.
"""

import importlib.util
import multiprocessing
import os
import sys
from pathlib import Path


class _NullWriter:
    """Discard writes when stdout/stderr is unavailable (Windows GUI mode)."""

    def write(self, _text: str) -> int:
        return len(_text)

    def flush(self) -> None:
        pass


# Windows GUI processes can have sys.stdout / sys.stderr set to None. Libraries
# like huggingface_hub write to stdout during downloads and would crash with
# "'NoneType' object has no attribute 'write'".
if sys.stdout is None:
    sys.stdout = _NullWriter()
if sys.stderr is None:
    sys.stderr = _NullWriter()

# Running from source without `pip install -e .`. Make src/ importable.
if importlib.util.find_spec("docsummarizer") is None:
    sys.path.insert(0, str(Path(__file__).parent / "src"))

# A frozen build starts helper processes through this executable; hand
# them off before the app and its UI toolkit are imported. The self-test
# checks the bundle from inside it, also before the UI toolkit loads, and
# helper processes never import the UI at all.
if __name__ == "__main__":
    multiprocessing.freeze_support()
    if report := os.environ.get("DOCSUMMARIZER_SELF_TEST"):
        from docsummarizer.selftest import main as self_test

        sys.exit(self_test(Path(report)))

    from docsummarizer.ui.app import main

    sys.exit(main())
