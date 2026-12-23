# SPDX-License-Identifier: MIT
"""The preview script draws every screen at the size asked for, with its own data only.

``render_qml.py`` makes the stills the visual baselines and the screenshots come
from, so two runs must give the same picture, on any machine and for any user.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from PySide6.QtGui import QGuiApplication, QImage

from docsummarizer.paths import app_data_path, redirected_app_data
from docsummarizer.settings import Settings, save_settings
from render_qml import DEFAULT_SIZE, SAMPLE_SOURCE, SCREENS, load_preview, parse_size, render

if TYPE_CHECKING:
    from PySide6.QtCore import QObject

_LOG = logging.getLogger(__name__)
_SCRIPT = Path(__file__).parents[1] / "scripts" / "render_qml.py"


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("screen", SCREENS)
def test_a_screen_renders_at_the_asked_size_and_twice_the_same(screen: str) -> None:
    """The smallest window the app allows, drawn twice, pixel for pixel the same.

    Mutation caught: the size ignored; a figure on show that is measured, not fixed;
    a pulse grabbed wherever the clock had it.
    """
    first, second = (render(screen, "dark", (1000, 520)) for _ in range(2))
    _LOG.info("%s: %dx%d", screen, first.width(), first.height())
    assert (first.width(), first.height()) == (1000, 520)
    assert first == second


@pytest.mark.usefixtures("qapp")
def test_a_still_measures_what_the_window_opens_at() -> None:
    image = render("batch", "light")
    assert (image.width(), image.height()) == DEFAULT_SIZE == (1240, 760)


def test_the_command_line_leaves_the_users_app_data_alone(
    qapp: QGuiApplication, tmp_path: Path
) -> None:
    """A run by hand neither reads the settings of the user nor writes beside them.

    Mutation caught: a bridge built on the real app-data folder, so the still shows
    the user's summary type and the run leaves its log there.
    """
    del qapp
    assert save_settings(Settings(summary_type="structured", active_model="river.gguf"))
    home = app_data_path("")
    before = {path: path.read_bytes() for path in home.rglob("*") if path.is_file()}
    out = tmp_path / "still.png"
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), "summary", "dark", str(out), "--size", "1100x600"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    _LOG.info("exit %d: %s%s", done.returncode, done.stdout, done.stderr)
    assert done.returncode == 0
    assert {path: path.read_bytes() for path in home.rglob("*") if path.is_file()} == before
    with redirected_app_data(tmp_path / "nobody"):
        expected = render("summary", "dark", (1100, 600))
    still = QImage(str(out)).convertToFormat(expected.format())
    assert (still.width(), still.height()) == (1100, 600)
    assert still == expected


@pytest.mark.parametrize("text", ["", "1000", "1000x", "0x520", "-1000x520", "1000x520.5", "axb"])
def test_a_size_that_is_none_is_refused(text: str) -> None:
    assert parse_size("1000x520") == (1000, 520)
    with pytest.raises(argparse.ArgumentTypeError, match="as in 1000x520"):
        _ = parse_size(text)


@pytest.mark.usefixtures("qapp")
def test_the_sample_reads_like_a_summary() -> None:
    """The still promises what the app does: a shorter text whose points have their sources.

    Mutation caught: a summary of one word, which shows as 99 % shorter; a quote
    the document does not hold.
    """
    view = load_preview("summary", "dark")
    try:
        bridge = cast("QObject", view.rootObject().property("bridge"))
        summary = cast("dict[str, object]", bridge.property("summary"))
        stats = cast("dict[str, object]", bridge.property("docStats"))
    finally:
        _ = view.close()
    points = cast("list[dict[str, object]]", summary["points"])
    quotes = [cast("str", point["quote"]) for point in points]
    share = cast("int", summary["words"]) / cast("int", stats["words"])
    _LOG.info("%d points, %.0f %% of the words, %s", len(points), 100 * share, stats)
    assert 0.1 < share < 0.5
    assert len(quotes) > 1
    assert all(quote and SAMPLE_SOURCE.count(quote) == 1 for quote in quotes)
    assert summary["elapsedSec"] == 24
