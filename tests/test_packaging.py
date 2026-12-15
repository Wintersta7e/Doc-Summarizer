# SPDX-License-Identifier: MIT
"""Packaging promises the source tree makes about what gets installed."""

from __future__ import annotations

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
