# SPDX-License-Identifier: MIT
"""Self-test of the packaged app, run inside the binary before Qt starts.

``run.py`` calls :func:`main` when ``DOCSUMMARIZER_SELF_TEST`` names a report
path. The packaged app is GUI-only, so this is the one way to check from
outside that its library set loads and stays its own, that the bindings and
the app carry the versions the build expects, that the language data and the
CPU table the set choice reads are bundled, and that every package module
imports. No model is loaded and no socket opened. Each check runs on its own,
so the report is written whatever fails.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import pkgutil
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeAlias, cast

import docsummarizer
from docsummarizer import native
from docsummarizer.language import detect_language

if TYPE_CHECKING:
    from collections.abc import Callable

SELF_TEST_ENV: Final = "DOCSUMMARIZER_SELF_TEST"
LLAMA_CPP_ENV: Final = "DOCSUMMARIZER_SELF_TEST_LLAMA_CPP"
APP_VERSION_ENV: Final = "DOCSUMMARIZER_SELF_TEST_APP_VERSION"

# The libraries only the chosen set may provide, and the CPU features the set
# choice reads.
_OWNED_PREFIXES: Final = ("ggml", "llama", "libggml", "libllama")
_CPU_KEYS: Final = ("SSE42", "AVX2", "FMA3", "F16C", "BMI2")
# Project-written German text for the language check.
_GERMAN: Final = (
    "Die kleine Bibliothek am Marktplatz öffnet jeden Morgen um acht Uhr. "
    "Kinder und Erwachsene lesen dort Bücher und Zeitungen aus der ganzen Stadt, "
    "bevor der Tag mit Arbeit und Schule beginnt."
)

Check: TypeAlias = dict[str, object]


def _inside(path: Path, home: Path) -> bool:
    return Path(os.path.normcase(path.resolve())).is_relative_to(
        Path(os.path.normcase(home.resolve()))
    )


def _native() -> Check:
    selection = native.select_native()
    foreign = [
        str(path)
        for path in selection.modules
        if path.name.lower().startswith(_OWNED_PREFIXES) and not _inside(path, selection.lib_dir)
    ]
    return {
        "ok": bool(selection.modules) and not foreign,
        "set": selection.set,
        "reason": selection.reason,
        "lib_dir": str(selection.lib_dir),
        "version": selection.version,
        "module_count": len(selection.modules),
        "foreign": len(foreign),
        "foreign_modules": foreign,
        "gpu_device_count": selection.gpu_device_count,
        "gpu_offload": selection.gpu_offload,
    }


def _expected(name: str, actual: str) -> Check:
    expected = os.environ.get(name)
    if not expected:
        return {"ok": False, "actual": actual, "error": f"expected value not supplied ({name})"}
    return {"ok": actual == expected, "actual": actual, "expected": expected}


def _llama_cpp() -> Check:
    version = cast("object", getattr(native.load_llama_cpp(), "__version__", None))
    return _expected(LLAMA_CPP_ENV, str(version))


def _app_version() -> Check:
    return _expected(APP_VERSION_ENV, importlib.metadata.version("docsummarizer"))


def _language() -> Check:
    detected = detect_language(_GERMAN)
    return {"ok": detected == "German", "language": detected}


def _modules() -> Check:
    found = sorted(
        info.name for info in pkgutil.walk_packages(docsummarizer.__path__, "docsummarizer.")
    )
    failures: list[dict[str, str]] = []
    for name in found:
        # Any error is this module's failure; the report keeps its class only.
        try:
            _ = importlib.import_module(name)
        except Exception as exc:
            failures.append({"module": name, "error": type(exc).__name__})
    return {
        "ok": bool(found) and not failures,
        "found": found,
        "imported": len(found) - len(failures),
        "failures": failures,
    }


def _cpu_table() -> Check:
    table = native.numpy_cpu_table()
    keys = [key for key in _CPU_KEYS if table is not None and key in table]
    return {"ok": table is not None and "BMI2" in table, "keys": keys}


_CHECKS: Final[dict[str, Callable[[], Check]]] = {
    "native": _native,
    "llama_cpp": _llama_cpp,
    "app_version": _app_version,
    "language": _language,
    "modules": _modules,
    "cpu_table": _cpu_table,
}


def _run_check(check: Callable[[], Check]) -> Check:
    """``check``'s result; whatever it raises fails it alone, so the report is still written."""
    try:
        return check()
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main(report_path: Path) -> int:
    """Run every check and write the JSON report to ``report_path``.

    Returns:
        0 when every check passed, else 1.
    """
    checks = {name: _run_check(check) for name, check in _CHECKS.items()}
    ok = all(result["ok"] is True for result in checks.values())
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _ = report_path.write_text(
        json.dumps({"ok": ok, "checks": checks}, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0 if ok else 1
