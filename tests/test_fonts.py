# SPDX-License-Identifier: MIT
"""The bundled fonts draw every weight and slant the screens ask for, on each system."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontInfo, QGuiApplication, QImage, QPainter, QRawFont

from docsummarizer.ui import fonts

_LOG = logging.getLogger(__name__)
_QML = Path(fonts.__file__).parent / "qml" / "App"
_WHITE = 255
# By family, weight and slant: the style that draws it, and the ink of _TEXT in thousands.
# The systems differ by less than the tolerance; the family's next weight, or one smeared
# bold, is further off.
_DRAWN: dict[tuple[str, int, bool], tuple[str, int]] = {
    ("Saira", 400, False): ("Regular", 1095),
    ("Saira", 500, False): ("Medium", 1380),
    ("Saira", 700, False): ("Bold", 1905),
    ("Cormorant Garamond", 400, False): ("Regular", 586),
    ("Cormorant Garamond", 600, False): ("SemiBold", 776),
    ("Cormorant Garamond", 700, False): ("Bold", 876),
    ("Cormorant Garamond", 400, True): ("Italic", 498),
    ("Cormorant Garamond", 700, True): ("Bold Italic", 761),
    ("Chakra Petch", 400, False): ("Regular", 1043),
    ("Chakra Petch", 500, False): ("Medium", 1271),
    ("Share Tech Mono", 400, False): ("Regular", 1047),
}
_INK_TOLERANCE = 0.06
_TEXT = "Reading the document part two"
_WEIGHTS = {"Medium": 500, "DemiBold": 600, "Bold": 700}


@pytest.fixture(scope="module")
def bundled() -> list[str]:
    """The families Qt has after the app registered its own fonts."""
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return fonts.register_fonts()


def _font(family: str, weight: int, *, italic: bool) -> QFont:
    font = QFont(family)
    font.setPixelSize(40)
    font.setWeight(QFont.Weight(weight))
    font.setItalic(italic)
    return font


def _ink(font: QFont) -> float:
    """How much black ``_TEXT`` puts on a white page, in thousands of grey levels."""
    image = QImage(1100, 80, QImage.Format.Format_Grayscale8)
    image.fill(Qt.GlobalColor.white)
    painter = QPainter(image)
    painter.setFont(font)
    painter.setPen(Qt.GlobalColor.black)
    painter.drawText(5, 55, _TEXT)
    _ = painter.end()
    return sum(_WHITE - value for value in bytes(image.constBits())) / 1000


@pytest.mark.parametrize(("family", "weight", "italic"), list(_DRAWN))
def test_each_weight_in_use_is_the_weight_drawn(
    bundled: list[str], family: str, weight: int, *, italic: bool
) -> None:
    """The family resolves to the bundled files, and the weight asked for reaches the page.

    Mutation caught: a variable font file, of which Linux draws one weight for
    all; a weight with no file of its own, drawn as its neighbour or smeared bold.
    """
    font = _font(family, weight, italic=italic)
    style, expected = _DRAWN[family, weight, italic]
    drawn = QRawFont.fromFont(font)
    ink = _ink(font)
    _LOG.info("%s %d: %s, ink %.0f", family, weight, drawn.styleName(), ink)
    assert family in bundled
    assert (QFontInfo(font).family(), drawn.familyName()) == (family, family)
    assert drawn.styleName() == style
    assert ink == pytest.approx(expected, rel=_INK_TOLERANCE)


def test_the_screens_ask_for_no_other_weight() -> None:
    """Every family and weight the QML names has its row above, so its drawing is checked.

    Mutation caught: a weight added to a screen with no font file to draw it.
    """
    theme = (_QML / "Theme.qml").read_text(encoding="utf-8")
    asked: set[tuple[str, int, bool]] = set()
    for qml in _QML.glob("*.qml"):
        # One object's own font lines: the same indent, with no brace between.
        for found in re.finditer(
            r"^( *)font\.family: Theme\.(\w+)$((?:\n\1\w[^{}\n]*)*)",
            qml.read_text(encoding="utf-8"),
            re.MULTILINE,
        ):
            role, rest = found.group(2), found.group(3)
            named = re.search(r"font\.weight: Font\.(\w+)", rest)
            family = re.search(rf'property string {role}: "([^"]+)"', theme)
            assert family is not None, (qml.name, role)
            asked.add((family.group(1), _WEIGHTS[named.group(1)] if named else 400, False))
    _LOG.info("asked for: %s", sorted(asked))
    assert asked <= set(_DRAWN)
    assert {weight for _, weight, _ in asked} == {400, 500, 600}


def test_font_licence_names_every_bundled_font() -> None:
    """The bundled licence text opens with the copyright line each font file carries.

    A family added without its line fails this test, and so does a line no font has.
    """
    folder = _QML / "fonts"
    text = (folder / "OFL.txt").read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007" in text
    lines = [line for line in text.splitlines() if line.startswith("Copyright ")]
    # A font's name table holds its copyright line as UTF-16.
    owners = {
        path.name: [line for line in lines if line.encode("utf-16-be") in path.read_bytes()]
        for path in sorted(folder.glob("*.ttf"))
    }
    _LOG.info("%s", owners)
    assert owners
    assert [name for name, found in owners.items() if len(found) != 1] == []
    assert {line for found in owners.values() for line in found} == set(lines)
