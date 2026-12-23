#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render a DocSummarizer QML screen to a PNG, offscreen — visual QA without a display.

Lets us *see* the Qt/QML UI (and compare it to the design screenshots) without a
real display, so the redesign can be iterated visually instead of blind.

Usage:
    python scripts/render_qml.py [screen] [theme] [out.png]
      screen : summary | extract | batch | config | firstrun   (default: summary)
      theme  : dark | light                                     (default: dark)
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, final

from typing_extensions import override

_ = os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ = os.environ.setdefault("QT_QUICK_BACKEND", "software")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from PySide6.QtCore import Property, QEventLoop, QTimer, QUrl
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtQuick import QQuickView

from docsummarizer.acquisition import (
    DISK_HEADROOM_BYTES,
    download_host,
    download_url,
    idle_download_info,
)
from docsummarizer.document_parser import count_words
from docsummarizer.hardware import HardwareReport, recommend_tier
from docsummarizer.model_manager import (
    CATALOG,
    DEFAULT_MODEL,
    ModelRecord,
    StructuredSummary,
    SummaryPoint,
    build_model_record,
)
from docsummarizer.provenance import SourceSpan
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.fonts import register_fonts

if TYPE_CHECKING:
    from docsummarizer.hardware import ComputePlan

_QML_DIR = REPO / "src" / "docsummarizer" / "ui" / "qml"
_PREVIEW = REPO / "scripts" / "_preview.qml"
# Every screen _preview.qml shows, and every theme.
SCREENS = ("summary", "extract", "batch", "config", "firstrun")
THEMES = ("dark", "light")
# How long a screen runs before it is grabbed: its fades have finished.
SETTLE_MS = 600
# The version every still shows; a release's own number would change them all.
_PREVIEW_VERSION = "0.0.0"
# The free space the first-run still shows, whatever disk renders it.
_PREVIEW_DISK_FREE = 40e9
# When the config still's model file was last hashed, whatever disk renders it.
_PREVIEW_HASHED_AT = "2026-01-15T09:30:00Z"
# The folder the config still lists, whatever disk renders it; nothing reads it.
_PREVIEW_MODELS_DIR = Path("/srv/models")
# The machine every still shows, whatever renders it: 8 CPUs (so 4 threads), no GPU.
_PREVIEW_MACHINE = HardwareReport(
    cpu_logical=8,
    cpu_physical=4,
    cpu_performance=4,
    ram_total=16 * 2**30,
    ram_available=8 * 2**30,
    lib_set="cpu",
    lib_reason="preview",
    gpus=(),
)

SAMPLE_SOURCE = (
    "Most small farm wells today rely on piston pumps that need a skilled mechanic, "
    "spare seals and a steady supply of grease to keep them running. We describe a "
    "new simple pump design, the spiral-vane pump, based solely on a turning vane, "
    "dispensing with pistons and valves entirely. Trials at two village wells show "
    "these pumps to be superior in output while being easier to repair and requiring "
    "significantly less time to assemble."
)


def _sample_summary() -> StructuredSummary:
    src = SAMPLE_SOURCE
    q1 = (
        "We describe a new simple pump design, the spiral-vane pump, based solely on a "
        "turning vane, dispensing with pistons and valves entirely."
    )
    q2 = (
        "Trials at two village wells show these pumps to be superior in output while being "
        "easier to repair and requiring significantly less time to assemble."
    )
    s1, s2 = src.find(q1), src.find(q2)
    return StructuredSummary(
        "detailed",
        "The authors introduce the spiral-vane pump — a vane-only design that removes "
        "pistons and valves, assembles faster, and sets a new output record.",
        [
            SummaryPoint("A piston-free pump design", SourceSpan(s1, s1 + len(q1), q1, 1.0)),
            SummaryPoint("Faster, simpler repair", SourceSpan(s2, s2 + len(q2), q2, 1.0)),
            SummaryPoint("Record output at village wells", None),
        ],
        None,
        "rendered",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )


class _FakeSummarizer:
    def __init__(self, n_ctx: int) -> None:
        self.n_ctx: int = n_ctx

    def summarize_structured(
        self, _text: str, _summary_type: str, /, **_options: object
    ) -> StructuredSummary:
        return _sample_summary()

    def warm_up(self) -> None:
        pass

    def set_threads(self, n: int) -> None:
        del n

    def close(self) -> None:
        pass


def _fake_factory(_record: ModelRecord, _plan: ComputePlan, n_ctx: int) -> _FakeSummarizer:
    return _FakeSummarizer(n_ctx)


@final
class _PreviewBridge(ConsoleBridge):
    """A bridge seeded with a machine, a ready model, a document and batch rows, for a still."""

    def _get_preview_version(self) -> str:
        return _PREVIEW_VERSION

    appVersion: Property = Property(str, _get_preview_version, constant=True)

    def seed_document(self, name: str, text: str) -> None:
        # The default model, loaded; its record needs only the file's name.
        self._active = build_model_record(Path(DEFAULT_MODEL.filename), DEFAULT_MODEL)
        self._summarizer = _FakeSummarizer(DEFAULT_MODEL.n_ctx)
        self._current_file = name
        self._extracted_text = text
        self._doc_state = "ready"
        self._doc_stats = {
            "format": "PDF",
            "pages": 1,
            "words": count_words(text),
            "chars": len(text),
            "encoding": "",
            "parser": "pypdf",
        }

    def seed_batch_rows(self, rows: list[dict[str, object]]) -> None:
        self._batch_rows = rows
        self.batchRowsChanged.emit()

    def seed_machine(self, report: HardwareReport) -> None:
        """Read ``report`` as start-up does, the model pick included, so no still waits for it."""
        self._cpu_report = report
        self._report = report
        self._tier = recommend_tier(report, CATALOG, self._settings.gpu_mode, guard_suspended=False)
        self.firstRunChanged.emit()

    def seed_first_run(self) -> None:
        """Show the picked model as a first launch finds it: not downloaded, the space free."""
        tier = self._tier
        if tier is None:
            msg = "seed_machine picks the model; call it first"
            raise RuntimeError(msg)
        entry = next(entry for entry in CATALOG if entry.id == tier.entry_id)
        info = idle_download_info(
            state="missing", model_id=entry.id, name=entry.name, bytes_total=entry.size_bytes
        )
        info["host"] = download_host()
        info["url"] = download_url(entry)
        info["sha256"] = entry.sha256
        info["diskNeeded"] = float(entry.size_bytes + DISK_HEADROOM_BYTES)
        info["diskFree"] = _PREVIEW_DISK_FREE
        self._download_info = info
        self.downloadChanged.emit()

    def seed_model_file(self) -> None:
        """Show the picked model as verified on a fixed day, so no still reads this disk."""
        tier = self._tier
        if tier is None:
            msg = "seed_machine picks the model; call it first"
            raise RuntimeError(msg)
        entry = next(entry for entry in CATALOG if entry.id == tier.entry_id)
        info = idle_download_info(
            state="verified", model_id=entry.id, name=entry.name, bytes_total=entry.size_bytes
        )
        info["hashedAt"] = _PREVIEW_HASHED_AT
        self._download_info = info
        self.downloadChanged.emit()

    def seed_models(self) -> None:
        """List the loaded model, a file added by hand and one that is no model."""
        folder = _PREVIEW_MODELS_DIR
        default = build_model_record(folder / DEFAULT_MODEL.filename, DEFAULT_MODEL)
        local = build_model_record(folder / "notes-model-Q5_K_M.gguf", None)
        broken = build_model_record(folder / "broken.gguf", None)
        rows = [
            dataclasses.replace(default, present=True, refusal=None),
            dataclasses.replace(
                local,
                present=True,
                refusal=None,
                name="Notes Model 3B",
                size_bytes=2_100_000_000,
                license="apache-2.0",
            ),
            dataclasses.replace(broken, present=True, refusal="not_gguf", size_bytes=48_000_000),
        ]
        self._settings.models_dir = str(folder)
        self._models.rows = rows
        self._models.statuses = {
            row.key: "imported" if row.config is None else "verified" for row in rows
        }
        self.settingsChanged.emit()
        self._publish_models()

    @override
    def _in_use_keys(self) -> set[str]:
        return set() if self._active is None else {self._active.key}


class _Args(argparse.Namespace):
    """The parsed command line."""

    screen: str = "summary"
    theme: str = "dark"
    out: str | None = None


def _parse_args() -> _Args:
    parser = argparse.ArgumentParser(description="Render a QML screen to a PNG, offscreen.")
    _ = parser.add_argument("screen", nargs="?", default=_Args.screen, choices=SCREENS)
    _ = parser.add_argument("theme", nargs="?", default=_Args.theme, choices=THEMES)
    _ = parser.add_argument(
        "out", nargs="?", help="default: render-<screen>-<theme>.png in the repo"
    )
    return parser.parse_args(namespace=_Args())


def load_preview(screen: str, theme: str) -> QQuickView:
    """Show screen in theme, seeded with sample state; the caller keeps the returned view.

    Raises ``RuntimeError`` when the QML does not load or the preview shell lacks
    a property this function sets.
    """
    _ = register_fonts()
    view = QQuickView()
    # The view owns the bridge, so the bridge outlives every binding that reads it;
    # a bridge freed first turns each of them into a "Cannot read property of null".
    bridge = _PreviewBridge(
        summarizer_factory=_fake_factory,
        synchronous=True,
        hardware_probe=lambda: _PREVIEW_MACHINE,
        parent=view,
    )
    bridge.seed_machine(_PREVIEW_MACHINE)
    bridge.seed_document("spiral-vane-pump.pdf", SAMPLE_SOURCE)
    if screen == "firstrun":
        bridge.seed_first_run()
    if screen == "config":
        bridge.seed_model_file()
        bridge.seed_models()
    view.engine().addImportPath(str(_QML_DIR))
    view.setInitialProperties({"bridge": bridge})
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.resize(1240, 820)
    view.setSource(QUrl.fromLocalFile(str(_PREVIEW)))
    if view.status() != QQuickView.Status.Ready:
        raise RuntimeError("\n".join(err.toString() for err in view.errors()))

    root = view.rootObject()
    seeded = (
        root.setProperty("darkTheme", theme == "dark"),
        root.setProperty("screen", screen),
        root.setProperty("firstRun", screen == "firstrun"),
    )
    if not all(seeded):
        msg = f"{_PREVIEW.name} lacks a darkTheme, screen or firstRun property"
        raise RuntimeError(msg)
    view.show()

    bridge.modelReadyChanged.emit()
    bridge.docChanged.emit()
    if screen == "summary":
        bridge.summarize()
    if screen == "batch":
        bridge.seed_batch_rows(
            [
                {"name": "pump-trial-north.pdf", "status": "DONE", "tokens": 312},
                {"name": "pump-trial-south.pdf", "status": "PROCESSING", "tokens": 0},
                {"name": "pump-trial-east.pdf", "status": "QUEUED", "tokens": 0},
            ]
        )
    return view


def render(screen: str, theme: str) -> QImage:
    """Show screen in theme, let it settle, and grab it.

    Raises ``RuntimeError`` as ``load_preview`` does.
    """
    view = load_preview(screen, theme)
    loop = QEventLoop()
    QTimer.singleShot(SETTLE_MS, loop.quit)
    _ = loop.exec()
    image = view.grabWindow()
    _ = view.close()
    return image


def main() -> int:
    """Render the screen and theme the command line names; 0 when the PNG is saved."""
    args = _parse_args()
    out = args.out or str(REPO / f"render-{args.screen}-{args.theme}.png")

    _app = QGuiApplication(sys.argv)  # kept alive for the view
    try:
        image = render(args.screen, args.theme)
    except RuntimeError as exc:
        print(f"FAILED: {exc}")
        return 1

    if image.isNull() or image.width() == 0:
        print("FAILED: grabbed image is null/empty")
        return 1
    if not image.save(out):
        print(f"FAILED: could not write {out}")
        return 1
    print(f"saved {out}  ({image.width()}x{image.height()})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
