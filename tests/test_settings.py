# SPDX-License-Identifier: MIT
"""Tests for ``docsummarizer.settings`` — the persisted settings file.

These exercise the per-key load rules, the field-scoped save that keeps keys
it does not know, the ``use_gpu`` migration and the reported save failure. The
autouse ``_isolated_app_dirs`` fixture in conftest redirects the app-data dir
to a per-test tmp dir, so every ``settings_path()`` lands under ``tmp_path``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import TYPE_CHECKING, cast

import pytest

from docsummarizer.settings import (
    GPU_MODE_AUTO,
    GPU_MODE_OFF,
    Settings,
    load_settings,
    save_settings,
    settings_path,
)

if TYPE_CHECKING:
    from pathlib import Path

_LOG = logging.getLogger(__name__)

# Marks a key left out of the file.
_ABSENT = object()
# Stands for an absolute folder under the test's tmp dir.
_ABSOLUTE = "<absolute>"

# (key, value in the file, value loaded); one key alone per row.
_ROWS: tuple[tuple[str, object, object], ...] = (
    ("n_threads", 6, 6),
    ("n_threads", _ABSENT, None),
    ("n_threads", "6", None),
    ("n_threads", True, None),
    ("n_threads", 0, None),
    ("gpu_mode", GPU_MODE_OFF, GPU_MODE_OFF),
    ("gpu_mode", _ABSENT, GPU_MODE_AUTO),
    ("gpu_mode", 1, GPU_MODE_AUTO),
    ("gpu_mode", "require", GPU_MODE_AUTO),
    ("appearance", "Dark", "Dark"),
    ("appearance", _ABSENT, "System"),
    ("appearance", 3, "System"),
    ("appearance", "Chartreuse", "System"),
    ("output_language", "Swahili", "Swahili"),
    ("output_language", _ABSENT, "auto"),
    ("output_language", 42, "auto"),
    ("output_language", "   ", "auto"),
    ("active_model", "model-a", "model-a"),
    ("active_model", _ABSENT, None),
    ("active_model", 5, None),
    ("active_model", "", None),
    ("models_dir", _ABSOLUTE, _ABSOLUTE),
    ("models_dir", _ABSENT, None),
    ("models_dir", ["x"], None),
    ("models_dir", "", None),
    ("models_dir", "models", None),
    ("summary_type", "brief", "brief"),
    ("summary_type", _ABSENT, "detailed"),
    ("summary_type", 1, "detailed"),
    ("summary_type", "short", "detailed"),
)
_ROW_IDS = [
    f"{key}-{'absent' if raw is _ABSENT else type(raw).__name__}-{index}"
    for index, (key, raw, _) in enumerate(_ROWS)
]


def _write(data: object) -> None:
    _ = settings_path().write_text(json.dumps(data), encoding="utf-8")


def _on_disk() -> dict[str, object]:
    return cast("dict[str, object]", json.loads(settings_path().read_text(encoding="utf-8")))


@pytest.mark.parametrize(("key", "raw", "expected"), _ROWS, ids=_ROW_IDS)
def test_load_rules_table(key: str, raw: object, expected: object, tmp_path: Path) -> None:
    """Each key loads by its own rule; a bad value falls back to that key's default only."""
    _LOG.info("load rule rows: %s", len(_ROWS))
    assert _ROWS
    folder = tmp_path / "nope"
    absolute = str(folder)
    value = absolute if raw == _ABSOLUTE else raw
    _write({} if value is _ABSENT else {key: value})
    loaded = cast("object", getattr(load_settings(), key))
    assert loaded == (absolute if expected == _ABSOLUTE else expected)
    assert not folder.exists()  # load never creates the models folder


@pytest.mark.parametrize(
    "text", ["{not valid json", "[1, 2]", '"text"'], ids=["corrupt", "list", "string"]
)
def test_unusable_file_loads_defaults(text: str) -> None:
    _ = settings_path().write_text(text, encoding="utf-8")
    assert load_settings() == Settings()  # must not raise


def test_missing_file_loads_defaults() -> None:
    assert load_settings() == Settings()
    assert not settings_path().exists()  # load writes nothing


def test_one_good_key_survives_six_bad() -> None:
    _write(
        {
            "n_threads": "x",
            "gpu_mode": "x",
            "appearance": "x",
            "output_language": 1,
            "active_model": 1,
            "models_dir": "rel",
            "summary_type": "brief",
        }
    )
    assert load_settings() == Settings(summary_type="brief")


def test_settings_path_under_isolated_dir(tmp_path: Path) -> None:
    p = settings_path()
    assert str(p).startswith(str(tmp_path))
    assert p.name == "settings.json"
    assert p.parent.is_dir()  # config dir auto-created


def test_save_then_load_roundtrip(tmp_path: Path) -> None:
    saved = Settings(
        n_threads=6,
        gpu_mode=GPU_MODE_OFF,
        appearance="Light",
        output_language="Chinese",
        active_model="model-a",
        models_dir=str(tmp_path / "models"),
        summary_type="brief",
    )
    assert save_settings(saved) is True
    assert load_settings() == saved


def test_save_writes_every_known_field_in_order() -> None:
    assert save_settings(Settings(n_threads=4)) is True
    assert list(_on_disk().items()) == [
        ("n_threads", 4),
        ("gpu_mode", "auto"),
        ("appearance", "System"),
        ("output_language", "auto"),
        ("active_model", None),
        ("models_dir", None),
        ("summary_type", "detailed"),
    ]


def test_save_rejects_an_unknown_field() -> None:
    with pytest.raises(ValueError, match="colour"):
        _ = save_settings(Settings(), "colour")


def test_save_keeps_unknown_keys() -> None:
    """Unknown keys survive a named save and a full one, after the known keys, in file order.

    Fails against the old fixed four-key payload, which erased them.
    """
    _write({"zeta": "x", "appearance": "Dark", "alpha": [1, 2], "mid": {"k": None}})
    assert save_settings(Settings(appearance="Light"), "appearance") is True
    assert list(_on_disk().items()) == [
        ("appearance", "Light"),
        ("zeta", "x"),
        ("alpha", [1, 2]),
        ("mid", {"k": None}),
    ]
    assert save_settings(Settings(appearance="Light")) is True
    assert list(_on_disk())[-3:] == ["zeta", "alpha", "mid"]
    assert _on_disk()["alpha"] == [1, 2]


def test_named_save_keeps_an_invalid_known_value() -> None:
    """A known key's bad value stays on disk until that field is saved."""
    _write({"n_threads": "lots", "appearance": "Dark"})
    assert save_settings(Settings(appearance="Light"), "appearance") is True
    assert _on_disk() == {"n_threads": "lots", "appearance": "Light"}


def test_save_over_an_unusable_file_writes_every_known_field() -> None:
    _ = settings_path().write_text("[1, 2]", encoding="utf-8")
    assert save_settings(Settings(appearance="Dark"), "appearance") is True
    assert _on_disk() == dataclasses.asdict(Settings(appearance="Dark"))


@pytest.mark.parametrize("use_gpu", [True, False], ids=["true", "false"])
def test_use_gpu_migration(*, use_gpu: bool) -> None:
    """A v2.0.x file loads as automatic graphics; its ``use_gpu`` leaves at the first save."""
    original = {
        "n_threads": 6,
        "use_gpu": use_gpu,
        "appearance": "Dark",
        "output_language": "French",
    }
    _write(original)
    before = settings_path().read_bytes()
    loaded = load_settings()
    assert loaded.gpu_mode == GPU_MODE_AUTO
    assert settings_path().read_bytes() == before  # load writes nothing

    assert save_settings(loaded, "appearance") is True
    written = _on_disk()
    _LOG.info("read=%s written=%s", original, written)
    assert "use_gpu" not in written
    assert "gpu_mode" not in written  # not named, so not written
    assert written["n_threads"] == 6
    assert written["output_language"] == "French"

    _write({"use_gpu": True, "gpu_mode": "off"})
    assert load_settings().gpu_mode == GPU_MODE_OFF


def test_failed_save_returns_false(caplog: pytest.LogCaptureFixture) -> None:
    path = settings_path()
    path.mkdir()
    with caplog.at_level(logging.WARNING):
        assert save_settings(Settings(appearance="Dark"), "appearance") is False
    assert any("Could not save settings" in record.getMessage() for record in caplog.records)
    assert list(path.parent.glob("*.tmp")) == []


def test_save_uses_unique_temp_name() -> None:
    """A directory at the old fixed temp name cannot block a save.

    Fails against a save that always wrote ``settings.json.tmp``.
    """
    path = settings_path()
    path.with_name(path.name + ".tmp").mkdir()
    assert save_settings(Settings(appearance="Dark"), "appearance") is True
    assert load_settings().appearance == "Dark"
    assert [p.name for p in path.parent.glob("*.tmp") if p.is_file()] == []


def test_unusable_output_language_falls_back_to_auto() -> None:
    """A hand-edited file must never put junk into the prompt."""
    for junk in ("", "   ", 42, None, ["English"]):
        _write({"output_language": junk})
        assert load_settings().output_language == "auto"
