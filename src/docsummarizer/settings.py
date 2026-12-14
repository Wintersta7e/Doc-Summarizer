# SPDX-License-Identifier: MIT
"""Persisted user settings.

Threads, graphics mode, appearance, output language, active model, models
folder and summary type, in a tiny JSON file under the app-data ``config``
dir. Everything is optional and tolerant: a missing or corrupt file yields
defaults rather than raising, so the app always starts even if the file was
hand-edited into nonsense. Each key is validated alone, so one bad key never resets
another. Settings act as *defaults* — the CLI's flags override them at
call time, and the CLI never writes the file.

A save re-reads the file and writes only the fields it names, keeping every
other key as it is on disk: a key this build does not know, or one another
window wrote, survives.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from docsummarizer.logger import log_debug, log_warning
from docsummarizer.model_manager import (
    LANGUAGE_AUTO,
    SUMMARY_TYPE_DETAILED,
    SUMMARY_TYPES,
    normalize_language,
)
from docsummarizer.paths import app_data_dir

GPU_MODE_AUTO = "auto"
GPU_MODE_OFF = "off"
GPU_MODES = (GPU_MODE_AUTO, GPU_MODE_OFF)

# Appearance modes accepted by the GUI (the Config screen's segmented
# control). Anything else falls back to "System".
_VALID_APPEARANCES = ("System", "Light", "Dark")
_DEFAULT_APPEARANCE = "System"

# Earlier releases stored the GPU choice here; it is never read and leaves the
# file at the first save of any field.
_RETIRED_KEYS = frozenset({"use_gpu"})


def settings_path() -> Path:
    """Path to the settings JSON file (its parent ``config`` dir is created)."""
    return app_data_dir("config") / "settings.json"


@dataclass
class Settings:
    """User-tunable runtime settings.

    Attributes:
        n_threads: CPU threads for inference. ``None`` means automatic.
        gpu_mode: ``"auto"`` (offload when the runtime can) or ``"off"``.
        appearance: GUI theme, one of ``System``/``Light``/``Dark``.
        output_language: Language the summary is written in. ``"auto"`` (the
            default) matches the document; any other name pins it.
        active_model: The model last loaded, or ``None``.
        models_dir: An absolute folder holding the models, or ``None`` for
            the app-data default. Never created by loading.
        summary_type: The summary type the next run produces.
    """

    n_threads: int | None = None
    gpu_mode: str = GPU_MODE_AUTO
    appearance: str = _DEFAULT_APPEARANCE
    output_language: str = LANGUAGE_AUTO
    active_model: str | None = None
    models_dir: str | None = None
    summary_type: str = SUMMARY_TYPE_DETAILED


# The known keys, in the order a save writes them.
_FIELDS = (
    "n_threads",
    "gpu_mode",
    "appearance",
    "output_language",
    "active_model",
    "models_dir",
    "summary_type",
)


def _load_threads(value: object) -> int | None:
    # bool is an int subclass, so exclude it explicitly.
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    return None


def _load_choice(value: object, choices: tuple[str, ...], default: str) -> str:
    return value if isinstance(value, str) and value in choices else default


def _load_name(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _load_models_dir(value: object) -> str | None:
    # A relative folder would resolve against whatever the working directory
    # happens to be, so only an absolute one is kept. No filesystem access.
    name = _load_name(value)
    return name if name is not None and Path(name).is_absolute() else None


def _load_language(value: object) -> str:
    # Deliberately not restricted to the GUI's picker list: a hand-edited
    # language the picker doesn't offer is still honoured, and anything
    # unusable (empty, wrong type, a pasted paragraph) normalizes to "auto".
    return normalize_language(value) if isinstance(value, str) else LANGUAGE_AUTO


def _read_object(path: Path) -> dict[str, object] | None:
    """The file's JSON object, ``{}`` when the file is missing, ``None`` when unusable."""
    if not path.exists():
        return {}
    try:
        data = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        log_warning(f"Could not read settings file ({exc!s})")
        return None
    if not isinstance(data, dict):
        log_warning("Settings file is not a JSON object")
        return None
    return cast("dict[str, object]", data)


def load_settings() -> Settings:
    """Load settings, each key alone, falling back to its default on any problem.

    Loading never writes the file and never touches the folders it names.

    Returns:
        The settings.
    """
    path = settings_path()
    if not path.exists():
        log_debug("No settings file; using defaults")
        return Settings()
    fields = _read_object(path)
    if fields is None:
        log_warning("Using default settings")
        return Settings()
    return Settings(
        n_threads=_load_threads(fields.get("n_threads")),
        gpu_mode=_load_choice(fields.get("gpu_mode"), GPU_MODES, GPU_MODE_AUTO),
        appearance=_load_choice(fields.get("appearance"), _VALID_APPEARANCES, _DEFAULT_APPEARANCE),
        output_language=_load_language(fields.get("output_language")),
        active_model=_load_name(fields.get("active_model")),
        models_dir=_load_models_dir(fields.get("models_dir")),
        summary_type=_load_choice(fields.get("summary_type"), SUMMARY_TYPES, SUMMARY_TYPE_DETAILED),
    )


def _payload(settings: Settings, names: tuple[str, ...], on_disk: dict[str, object]) -> str:
    written = {name: cast("object", getattr(settings, name)) for name in names}
    known = {
        name: written[name] if name in written else on_disk[name]
        for name in _FIELDS
        if name in written or name in on_disk
    }
    unknown = {
        key: value
        for key, value in on_disk.items()
        if key not in _FIELDS and key not in _RETIRED_KEYS
    }
    return json.dumps(known | unknown, indent=2)


def save_settings(settings: Settings, *fields: str) -> bool:
    """Write the named fields to the file, keeping every other key on disk.

    Args:
        settings: The values to write.
        *fields: The fields to write; none means every known field.

    Returns:
        ``True`` once the file holds the values; ``False`` when it could not
        be written (the warning is logged).

    Raises:
        ValueError: A name is not a settings field.
    """
    unknown = [name for name in fields if name not in _FIELDS]
    if unknown:
        msg = f"not a settings field: {', '.join(unknown)}"
        raise ValueError(msg)
    path = settings_path()
    on_disk = _read_object(path)
    # An unusable file has nothing to keep: every known field replaces it.
    names = fields if fields and on_disk is not None else _FIELDS
    text = _payload(settings, names, on_disk or {})
    tmp: Path | None = None
    try:
        # A unique sibling temp file, then an atomic replace: a crash mid-write
        # never leaves a half-written file, and a stray file at a fixed temp
        # name cannot block the save.
        handle, name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        tmp = Path(name)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            _ = stream.write(text)
        _ = tmp.replace(path)
    except OSError as exc:
        log_warning(f"Could not save settings file ({exc!s})")
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        return False
    log_debug(f"Settings saved to {path}")
    return True
