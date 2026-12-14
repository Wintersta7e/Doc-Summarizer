# SPDX-License-Identifier: MIT
"""Settings files written by earlier releases still load.

Each ``fixtures/upgrade/<tag>/settings.json`` was written by that release's own
``save_settings``, run from a checkout of the tag: its defaults with every
field it knew changed once. The current code must read each file without a
warning, keep every value the file holds, and give fields added since then
their defaults. A retired key is read as its migration says, never ignored
unnamed.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import shutil
from pathlib import Path
from typing import cast

import pytest

from docsummarizer.settings import Settings, load_settings, settings_path

_FIXTURES = Path(__file__).parent / "fixtures" / "upgrade"

# Every release that shipped a settings file; each later release adds its own.
_RELEASES = ("v2.0.0", "v2.0.1")

# Each retired key, with the field that replaced it and the value it loads as:
# a stored use_gpu (true or false) starts every upgrader on automatic graphics.
_MIGRATIONS: dict[str, tuple[str, object]] = {"use_gpu": ("gpu_mode", "auto")}


@pytest.mark.parametrize("release", _RELEASES)
def test_release_settings_still_load(release: str, caplog: pytest.LogCaptureFixture) -> None:
    """A release's settings file loads with its values kept and new fields defaulted.

    Mutations caught: a loader that drops a field it still knows (the value
    falls back to its default), one that rejects a value an earlier release
    wrote, one that no longer reads the file at all, and a retired key read
    into its successor instead of the migration's value.
    """
    fixture = _FIXTURES / release / "settings.json"
    written = cast("dict[str, object]", json.loads(fixture.read_text(encoding="utf-8")))
    defaults = dataclasses.asdict(Settings())
    kept = {name: value for name, value in written.items() if name not in _MIGRATIONS}
    migrated = dict(_MIGRATIONS[name] for name in written if name in _MIGRATIONS)
    assert set(kept) <= set(defaults), "a field this release wrote is neither known nor migrated"
    assert set(migrated) <= set(defaults), "a migration names a field that does not exist"
    assert all(kept[name] != defaults[name] for name in kept), "fixture holds a default"
    _ = shutil.copyfile(fixture, settings_path())

    with caplog.at_level(logging.WARNING):
        loaded = dataclasses.asdict(load_settings())

    assert [record.getMessage() for record in caplog.records] == []
    assert loaded == defaults | kept | migrated
