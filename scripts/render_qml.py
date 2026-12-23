#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Render a DocSummarizer QML screen to a PNG, offscreen — visual QA without a display.

Lets us *see* the Qt/QML UI (and compare it to the design screenshots) without a
real display, so the redesign can be iterated visually instead of blind.

Usage:
    python scripts/render_qml.py [screen] [theme] [out.png] [--size WxH]
      screen : summary | extract | batch | config | firstrun   (default: summary)
      theme  : dark | light                                     (default: dark)
      size   : the still's width and height                     (default: 1240x760)

A still shows invented text on a machine that is always the same, so it changes
only when the UI does. A run reads and writes nothing of the user's settings.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, final

from typing_extensions import override

_ = os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_ = os.environ.setdefault("QT_QUICK_BACKEND", "software")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from PySide6.QtCore import Property, QEventLoop, QMetaObject, QTimer, QUrl, Slot
from PySide6.QtGui import QGuiApplication, QImage
from PySide6.QtQuick import QQuickItem, QQuickView

from docsummarizer.acquisition import idle_download_info
from docsummarizer.hardware import HardwareReport, recommend_tier
from docsummarizer.logger import get_logger
from docsummarizer.model_manager import (
    CATALOG,
    DEFAULT_MODEL,
    ModelRecord,
    RunStats,
    StructuredSummary,
    SummaryPoint,
    build_model_record,
)
from docsummarizer.paths import redirected_app_data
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
# What a still measures unless asked otherwise: the size the app's window opens at.
DEFAULT_SIZE = (1240, 760)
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

# The document the stills show, its summary, and the sentence each point came from.
SAMPLE_NAME = "well-pump-trial.txt"
SAMPLE_SOURCE = """\
Well pump trial: report to the water committee

Most of our wells still use piston pumps. They draw well when they are new, but their \
leather seals wear out within a year, and each repair needs a mechanic who comes only once \
a month. Last dry season a broken pump left the lower village without its own water for \
nineteen days.

This spring the workshop built two spiral-vane pumps. A single turning vane lifts the water, \
so there are no pistons, no valves and no seals to replace. One pump was set up at the \
school well and the other at the market well. Both stood beside the old piston pumps, so \
that the same people could use either one.

From April to September the wardens wrote down the water drawn each day, every fault and \
the time each repair took. The spiral-vane pumps delivered 22 litres a minute on average, \
against 15 for the piston pumps. They stopped four times in six months; the piston pumps \
stopped eleven times. A warden with a spanner had each new pump running again within half \
an hour, while the old ones waited nine days on average for the mechanic.

Not everything went well. The vane is cast in one piece and costs more than a whole set of \
seals. In August fine sand scratched the vane at the market well, and its output fell by a \
fifth until a strainer was fitted to the intake pipe. Several older users also found the \
handle heavy in the first turns.

The committee is asked to decide three things at its October meeting. First, whether to fit \
spiral-vane pumps at the six wells that need a new pump next year. Second, whether to pay \
for strainers at every sandy well before the rains. Third, whether to train two wardens in \
each village, so that no repair waits for the mechanic again.

The workshop can build one pump a week from November. With the money already set aside, four \
pumps and their strainers can be paid for this year; the other two would have to wait until \
the spring budget.
"""
_SAMPLE_LEAD = (
    "Two spiral-vane pumps tried at village wells for six months gave more water and stopped "
    "less often than the piston pumps beside them. The committee is asked to fit them at six "
    "more wells and to protect them from sand."
)
_SAMPLE_POINTS = {
    "The new pumps gave 22 litres a minute, the piston pumps 15.": (
        "The spiral-vane pumps delivered 22 litres a minute on average, against 15 for the "
        "piston pumps."
    ),
    "A warden repairs one in half an hour, without waiting for the mechanic.": (
        "A warden with a spanner had each new pump running again within half an hour, while the "
        "old ones waited nine days on average for the mechanic."
    ),
    "Sand cut the output of one pump by a fifth until it got a strainer.": (
        "In August fine sand scratched the vane at the market well, and its output fell by a "
        "fifth until a strainer was fitted to the intake pipe."
    ),
    "The money set aside pays for four of the six pumps this year.": (
        "With the money already set aside, four pumps and their strainers can be paid for this "
        "year; the other two would have to wait until the spring budget."
    ),
}
# What the sample summary cost: a fixed time, or every still would tell its own.
_SAMPLE_STATS = RunStats(
    calls=1,
    truncated_calls=0,
    prompt_tokens=None,
    prompt_evaluated=None,
    prompt_seconds=None,
    generated_tokens=128,
    generation_seconds=None,
    wall_seconds=24.0,
)
_SAMPLE_FOLDER = "Documents/pump-trials"
# One file for each status a batch can give it, as the Batch screen lists them.
_SAMPLE_BATCH: tuple[dict[str, object], ...] = (
    {
        "name": "pump-trial-north.pdf",
        "status": "DONE",
        "reason": "1 of 4 parts could not be summarized",
        "detail": "",
        "seconds": 48.2,
        "step": "",
    },
    {
        "name": "pump-trial-old.pdf",
        "status": "SKIPPED",
        "reason": "summary exists",
        "detail": "",
        "seconds": 0.0,
        "step": "",
    },
    {
        "name": "pump-trial-notes.docx",
        "status": "FAILED",
        "reason": "The document file is damaged",
        "detail": "File is not a zip file",
        "seconds": 0.0,
        "step": "",
    },
    {
        "name": "pump-trial-south.pdf",
        "status": "PROCESSING",
        "reason": "",
        "detail": "",
        "seconds": 0.0,
        "step": "2/4",
    },
    {
        "name": "pump-trial-west.pdf",
        "status": "STOPPED",
        "reason": "",
        "detail": "",
        "seconds": 0.0,
        "step": "",
    },
    {
        "name": "pump-trial-east.pdf",
        "status": "QUEUED",
        "reason": "will replace the existing summary",
        "detail": "",
        "seconds": 0.0,
        "step": "",
    },
)


def _sample_summary(source: str) -> StructuredSummary:
    """The sample's summary, each point cited where ``source`` holds its quote."""
    points: list[SummaryPoint] = []
    for point, quote in _SAMPLE_POINTS.items():
        start = source.index(quote)
        points.append(SummaryPoint(point, SourceSpan(start, start + len(quote), quote, 1.0)))
    return StructuredSummary(
        "detailed",
        _SAMPLE_LEAD,
        points,
        None,
        "\n".join([_SAMPLE_LEAD, "", *(f"- {point.text}" for point in points)]),
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
        run_stats=_SAMPLE_STATS,
    )


class _FakeSummarizer:
    def __init__(self, n_ctx: int) -> None:
        self.n_ctx: int = n_ctx

    def summarize_structured(
        self, text: str, _summary_type: str, /, **_options: object
    ) -> StructuredSummary:
        return _sample_summary(text)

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

    def seed_model(self) -> None:
        """Load the default model; its record needs only the file's name."""
        self._active = build_model_record(Path(DEFAULT_MODEL.filename), DEFAULT_MODEL)
        self._summarizer = _FakeSummarizer(DEFAULT_MODEL.n_ctx)

    def seed_document(self) -> None:
        """Open the sample as a user opens a file, which also summarizes it."""
        with tempfile.TemporaryDirectory(prefix="DocSummarizer-preview-") as folder:
            path = Path(folder) / SAMPLE_NAME
            _ = path.write_text(SAMPLE_SOURCE, encoding="utf-8")
            self.loadDocument(str(path))

    @Slot(str, str, "QVariant")
    @override
    def batchScan(self, folder_path: str, out_dir: str, options: object) -> None:
        """Keep the rows given: the sample's folder is on no disk, whatever looks for it."""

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
        """Start up as on a first launch, with no model yet; only the free space is made up."""
        self.start_up()
        self._download_info = {**self._download_info, "diskFree": _PREVIEW_DISK_FREE}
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
    size: tuple[int, int] = DEFAULT_SIZE


def parse_size(text: str) -> tuple[int, int]:
    """The width and height ``text`` names, as in ``1000x520``.

    Raises:
        argparse.ArgumentTypeError: It names none, or one with no pixels in it.
    """
    named = re.fullmatch(r"([1-9][0-9]{0,4})x([1-9][0-9]{0,4})", text)
    if named is None:
        msg = f"{text!r} is not a width and a height, as in 1000x520"
        raise argparse.ArgumentTypeError(msg)
    return int(named[1]), int(named[2])


def _parse_args() -> _Args:
    parser = argparse.ArgumentParser(description="Render a QML screen to a PNG, offscreen.")
    _ = parser.add_argument("screen", nargs="?", default=_Args.screen, choices=SCREENS)
    _ = parser.add_argument("theme", nargs="?", default=_Args.theme, choices=THEMES)
    _ = parser.add_argument(
        "out", nargs="?", help="default: render-<screen>-<theme>.png in the repo"
    )
    _ = parser.add_argument(
        "--size",
        type=parse_size,
        default=_Args.size,
        metavar="WxH",
        help="the still's width and height (default: {}x{})".format(*DEFAULT_SIZE),
    )
    return parser.parse_args(namespace=_Args())


def load_preview(screen: str, theme: str, size: tuple[int, int] = DEFAULT_SIZE) -> QQuickView:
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
    if screen != "firstrun":
        bridge.seed_machine(_PREVIEW_MACHINE)
        bridge.seed_model()
    if screen == "config":
        bridge.seed_model_file()
        bridge.seed_models()
    view.engine().addImportPath(str(_QML_DIR))
    view.setInitialProperties({"bridge": bridge})
    view.setResizeMode(QQuickView.ResizeMode.SizeRootObjectToView)
    view.resize(*size)
    view.setSource(QUrl.fromLocalFile(str(_PREVIEW)))
    if view.status() != QQuickView.Status.Ready:
        raise RuntimeError("\n".join(err.toString() for err in view.errors()))

    root = view.rootObject()
    seeded = (
        root.setProperty("darkTheme", theme == "dark"),
        root.setProperty("activeScreen", "summary" if screen == "firstrun" else screen),
    )
    if not all(seeded):
        msg = f"{_PREVIEW.name} lacks a darkTheme or activeScreen property"
        raise RuntimeError(msg)
    view.show()

    # As in the app, these come to a window on show: the first-run panel takes the focus then.
    if screen == "firstrun":
        bridge.seed_first_run()
    if screen in {"summary", "extract"}:
        bridge.seed_document()
    if screen == "batch":
        bridge.seed_batch_rows([*_SAMPLE_BATCH])
        batch = root.findChild(QQuickItem, "batchScreen")
        if batch is None:
            msg = f"{_PREVIEW.name} shows no Batch screen"
            raise RuntimeError(msg)
        _ = batch.setProperty("folder", _SAMPLE_FOLDER)
        _ = batch.setProperty("outDir", f"{_SAMPLE_FOLDER}/summaries")
    return view


def _hold_still(item: QQuickItem) -> None:
    """Stop what still pulses under ``item``, at its brightest, wherever the clock had it."""
    for child in item.children():
        if child.inherits("QQuickSequentialAnimation") and child.property("running") is True:
            _ = QMetaObject.invokeMethod(child, "stop")
            item.setOpacity(1.0)
    for below in item.childItems():
        _hold_still(below)


def render(screen: str, theme: str, size: tuple[int, int] = DEFAULT_SIZE) -> QImage:
    """Show screen in theme, let it settle, and grab it.

    Raises ``RuntimeError`` as ``load_preview`` does.
    """
    view = load_preview(screen, theme, size)
    loop = QEventLoop()
    QTimer.singleShot(SETTLE_MS, loop.quit)
    _ = loop.exec()
    _hold_still(view.contentItem())
    image = view.grabWindow()
    _ = view.close()
    return image


def _render_apart(args: _Args) -> QImage:
    """Render with app data of its own, thrown away after, and leave the user's alone."""
    with (
        tempfile.TemporaryDirectory(prefix="DocSummarizer-preview-") as app_data,
        redirected_app_data(Path(app_data)),
    ):
        try:
            return render(args.screen, args.theme, args.size)
        finally:
            # Windows deletes no open file, and the log is one.
            logger = get_logger()
            for handler in list(logger.handlers):
                logger.removeHandler(handler)
                handler.close()


def main() -> int:
    """Render the screen and theme the command line names; 0 when the PNG is saved."""
    args = _parse_args()
    out = args.out or str(REPO / f"render-{args.screen}-{args.theme}.png")

    _app = QGuiApplication(sys.argv)  # kept alive for the view
    try:
        image = _render_apart(args)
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
