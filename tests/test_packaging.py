# SPDX-License-Identifier: MIT
"""Packaging promises the source tree makes about what gets installed."""

from __future__ import annotations

import ast
import logging
import tomllib
from pathlib import Path
from typing import cast

_LOG = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[1]


def test_runtime_extra_pins_jinja2_floor() -> None:
    """Dropping the floor lets the runtime extra install a sandbox with known escapes."""
    project = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    extras = cast("dict[str, dict[str, dict[str, list[str]]]]", project)["project"]
    runtime = extras["optional-dependencies"]["runtime"]
    _LOG.info("runtime extra: %s", runtime)
    assert "jinja2>=3.1.6" in runtime


def test_run_py_freezes_support_before_app_import() -> None:
    """Catches the call missing, or placed after the app import.

    A frozen build's helper process runs ``run.py`` from the top; after the app
    import, every one would load the UI toolkit before handing off.
    """
    tree = ast.parse((_REPO / "run.py").read_text(encoding="utf-8"))
    handoffs = [
        node.lineno
        for node in tree.body
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "__name__ == '__main__'"
        and ast.unparse(node.body[0]) == "multiprocessing.freeze_support()"
    ]
    app_imports = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("docsummarizer")
    ]
    _LOG.info("freeze_support at %s, first app import at %s", handoffs, min(app_imports))
    assert handoffs
    assert handoffs[0] < min(app_imports)
