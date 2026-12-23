# SPDX-License-Identifier: MIT
"""Every control is named, reachable by Tab, and readable in each theme.

Each screen loads in each theme the way ``scripts/render_qml.py`` renders it,
with accessibility switched on so the controls publish what a screen reader
reads. A control is a button, text field, combo box, slider or spin box, or a
``MouseArea`` with a click handler. Each one visible has a name and a role;
each one also enabled is reached by pressing Tab from the first item that
takes focus, and a disabled one is not. Each Tab stop shows a focus indicator:
pixels around it that change by 3:1 or more as it takes focus, at least as
many as a one-pixel line all round it. The colour check reads the ``Theme`` singleton and holds each
text colour to WCAG AA (4.5:1) on every surface the screens draw, and each
control part (the focus ring) to 3:1, and each text drawn on an accent fill
to the ink made for it.

The production window (``Main.qml``) checks what the preview shell cannot: the
first-run overlay keeps Tab and Shift+Tab on its own controls and hands focus
back to its opener, and the empty Summary screen has one Tab stop for opening a
file.

``screen_view`` is the fixture keyboard tests build on: one loaded screen per
screen and theme, torn down after the test.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import itertools
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import shiboken6
from PySide6.QtCore import SIGNAL, QEvent, QEventLoop, QObject, QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QAccessible, QColor, QGuiApplication, QKeyEvent
from PySide6.QtQml import QJSValue, QQmlEngine, QQmlExpression
from PySide6.QtQuick import QQuickWindow

from docsummarizer.model_manager import (
    StructuredSummary,
    SummaryPoint,
    SummaryProgress,
    build_model_record,
)
from docsummarizer.ui.app import create_engine
from docsummarizer.ui.bridge import ConsoleBridge
from docsummarizer.ui.issues import failure_text
from render_qml import SCREENS, THEMES, load_preview
from tests.acquisition_support import fake_report
from tests.models_support import (
    FakeClock,
    ReportingModel,
    hold_document,
    show_summary,
    wait_until,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from PySide6.QtGui import QAccessibleInterface
    from PySide6.QtQuick import QQuickItem, QQuickView

_LOG = logging.getLogger(__name__)
# How long a screen runs before it is inspected: its first bindings and
# timers have fired.
_SETTLE_MS = 200
# How often, and how many times, a window waits for the model check's result.
_SETTLE_STEP_MS = 10
_MAX_SETTLE_SPINS = 500
# A Tab walk longer than this has left the screen's focus cycle.
_MAX_TABS = 200
_CONTROL_CLASSES = frozenset(
    {
        "QQuickAbstractButton",
        # A bare edit field; Qt Quick's TextField is one too.
        "QQuickTextInput",
        "QQuickComboBox",
        "QQuickSlider",
        "QQuickSpinBox",
    }
)
_CLICKED = SIGNAL("clicked(QQuickMouseEvent*)")
# WCAG 2.x AA: normal text, and the parts of a control (1.4.3 and 1.4.11).
_AA_TEXT = 4.5
_AA_CONTROL_PART = 3.0
# Theme tokens the screens use as text colours.
_TEXT_TOKENS = (
    "ink",
    "inkSoft",
    "text",
    "label",
    "label2",
    "faint",
    "dim",
    "accent",
    "accent2",
    "brass",
    "statusError",
    "navOff",
)
# Opaque surfaces text sits on, and translucent ones laid over them.
_SURFACES = ("pageBg", "pageTop", "pageBottom", "shellTop", "shellBottom", "block", "hexBg")
_TINTS = ("kpRest", "srcPane", "navOnBg")
# Marked text and its fill, laid over the pane it is read in: a traced sentence, a match.
_MARKS = (("markInk", "traceFill"), ("markInk", "matchFill"))
# Text on an accent fill: the primary button and the selected segment.
_ON_ACCENT = (("inkOnAccent", "accent"), ("inkOnAccent", "accentDeep"))
# Control parts drawn in a token: the keyboard focus ring.
_CONTROL_PART_TOKENS = ("accent",)
# Fills the inkOnAccent text colour is made for.
_ACCENT_FILLS = ("accent", "accentDeep")
# How far outside a control its focus indicator may be drawn, in pixels.
_FOCUS_MARGIN = 4
# Tab presses each way that would leave a one-control overlay if it let go.
_TRAP_PRESSES = 3


@pytest.fixture(scope="session")
def qapp() -> QGuiApplication:
    app = QGuiApplication.instance() or QGuiApplication([])
    assert isinstance(app, QGuiApplication)
    return app


def _spin(ms: int) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    _ = loop.exec()


_SCREEN_THEMES = list(itertools.product(SCREENS, THEMES))


@contextlib.contextmanager
def _loaded(screen: str, theme: str) -> Generator[QQuickView, None, None]:
    """``screen`` shown in ``theme`` with accessibility on, closed and freed on exit.

    Yields:
        The shown view.
    """
    # Controls publish their accessible names only while accessibility is on.
    QAccessible.setActive(True)
    view = load_preview(screen, theme)
    try:
        _spin(_SETTLE_MS)
        yield view
    finally:
        _ = view.close()
        del view
        _ = gc.collect()
        _spin(0)
        QAccessible.setActive(False)


@pytest.fixture(params=_SCREEN_THEMES, ids=["-".join(pair) for pair in _SCREEN_THEMES])
def screen_view(request: pytest.FixtureRequest, qapp: QGuiApplication) -> Iterator[QQuickView]:
    """One screen in one theme, loaded with accessibility on.

    Yields:
        The shown view; it is closed and freed after the test.
    """
    assert qapp is QGuiApplication.instance()
    with _loaded(*cast("tuple[str, str]", request.param)) as view:
        yield view


def _controls_under(item: QQuickItem) -> Iterator[QQuickItem]:
    """The controls in ``item``'s tree, not looking inside a Qt Quick control.

    A control's own parts (the text field inside a combo box) are announced and
    focused as the control itself, so they are not separate controls.

    Yields:
        Each control, parents before children.
    """
    if any(item.inherits(name) for name in _CONTROL_CLASSES):
        yield item
        return
    if item.inherits("QQuickMouseArea") and item.receivers(_CLICKED) > 0:
        yield item
    for child in item.childItems():
        yield from _controls_under(child)


def _controls(view: QQuickWindow) -> list[QQuickItem]:
    """The visible controls on the window."""
    return [item for item in _controls_under(view.contentItem()) if item.isVisible()]


def _named(view: QQuickWindow, name: str) -> QQuickItem:
    (control,) = [item for item in _controls(view) if _name(item) == name]
    return control


def _describe(item: QQuickItem) -> str:
    owner = item.parentItem().metaObject().className()
    return f"{item.metaObject().className()} in {owner} '{_name(item)}'"


def _accessible(item: QQuickItem) -> QAccessibleInterface | None:
    # The stubs promise an interface; an item with no accessibility gets none.
    return cast("QAccessibleInterface | None", QAccessible.queryAccessibleInterface(item))


def _name(item: QQuickItem) -> str:
    accessible = _accessible(item)
    return "" if accessible is None else accessible.text(QAccessible.Text.Name).strip()


def _role(item: QQuickItem) -> QAccessible.Role:
    accessible = _accessible(item)
    return QAccessible.Role.NoRole if accessible is None else accessible.role()


def press(view: QQuickWindow, key: Qt.Key) -> None:
    """Press and release ``key`` on ``view``, as the keyboard does."""
    for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
        _ = QGuiApplication.sendEvent(view, QKeyEvent(kind, key, Qt.KeyboardModifier.NoModifier))


def tab_order(view: QQuickWindow) -> list[QQuickItem]:
    """The items Tab visits, from the first that takes focus round to it again.

    Returns:
        Each focused item once, in Tab order; empty when nothing takes focus.
    """
    root = view.contentItem()
    first = root.nextItemInFocusChain(forward=True)
    if first == root:
        return []
    first.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    order: list[QQuickItem] = []
    for _ in range(_MAX_TABS):
        # The stubs promise an item; a window with nothing focused has none.
        focused = cast("QQuickItem | None", view.activeFocusItem())
        if focused is None or focused in order:
            break
        order.append(focused)
        press(view, Qt.Key.Key_Tab)
    return order


def test_every_control_has_a_name_and_a_role(screen_view: QQuickView) -> None:
    controls = _controls(screen_view)
    unnamed = [
        _describe(item)
        for item in controls
        if not _name(item) or _role(item) == QAccessible.Role.NoRole
    ]

    _LOG.info("%s controls, unnamed: %s", len(controls), unnamed)
    assert controls
    assert unnamed == []


def _enabled(item: QQuickItem) -> bool:
    # A MouseArea's own `enabled` shadows the item's and does not reach isEnabled().
    return item.isEnabled() and cast("bool", item.property("enabled"))


def test_tab_reaches_every_enabled_control(screen_view: QQuickView) -> None:
    order = tab_order(screen_view)
    unreachable = [
        _describe(item) for item in _controls(screen_view) if _enabled(item) and item not in order
    ]

    _LOG.info("Tab order: %s", [_name(item) for item in order])
    assert unreachable == []


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("key", [Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter])
def test_a_focused_click_target_runs_its_action_from_the_keyboard(key: Qt.Key) -> None:
    with _loaded("summary", "dark") as view:
        theme = _theme(view)
        (toggle,) = [item for item in _controls(view) if _name(item) == "Switch to the light theme"]
        toggle.forceActiveFocus(Qt.FocusReason.TabFocusReason)

        press(view, key)

        assert theme.property("dark") is False
        assert _name(toggle) == "Switch to the dark theme"


def _section_without_a_quote() -> StructuredSummary:
    return StructuredSummary(
        "structured",
        None,
        [],
        {"METHOD": [SummaryPoint("A point with no quote behind it")]},
        "t",
        parts_total=1,
        parts_failed=0,
        cut_short=False,
        degraded_reason=None,
    )


@pytest.mark.usefixtures("qapp")
def test_a_disabled_click_target_takes_no_tab_stop_and_ignores_keys() -> None:
    """A point with nothing to trace is shown but cannot be activated.

    Catches a disabled click target that still takes a Tab stop, or that runs
    its action from Space.
    """
    with _loaded("summary", "dark") as view:
        bridge = cast("object", view.rootObject().property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        show_summary(bridge, _section_without_a_quote())
        _spin(_SETTLE_MS)
        point = _named(view, "Method 1: A point with no quote behind it")
        active = QQmlExpression(QQmlEngine.contextForObject(point), point, "screen.activePoint")
        order = tab_order(view)
        point.forceActiveFocus(Qt.FocusReason.TabFocusReason)

        press(view, Qt.Key.Key_Space)

        assert point.property("enabled") is False
        assert point not in order
        assert cast("tuple[object, bool]", active.evaluate()) == ("", False)


def focus_indicator(view: QQuickWindow, control: QQuickItem) -> int:
    """How many pixels around ``control`` change by 3:1 or more as Tab focuses it.

    Returns:
        The pixels, within a few of the control's bounds, whose colour with
        ``control`` focused by Tab contrasts 3:1 or more with its colour while
        nothing visible holds focus.
    """
    # Focus passes up to each enclosing focus scope as it is cleared.
    root = view.contentItem()
    for _ in range(_MAX_TABS):
        # The stubs promise an item; a window with nothing focused has none.
        focused = cast("QQuickItem | None", view.activeFocusItem())
        if focused is None or focused == root:
            break
        focused.setFocus(False)
    before = view.grabWindow()
    control.forceActiveFocus(Qt.FocusReason.TabFocusReason)
    after = view.grabWindow()
    # An edit field's bounding rectangle is its text's, so ask for the item's size.
    frame = QRectF(0, 0, control.width(), control.height())
    bounds = control.mapRectToScene(frame).toAlignedRect()
    margin = _FOCUS_MARGIN
    area = bounds.adjusted(-margin, -margin, margin, margin).intersected(before.rect())
    return sum(
        1
        for x, y in itertools.product(
            range(area.left(), area.right() + 1), range(area.top(), area.bottom() + 1)
        )
        if contrast(before.pixelColor(x, y), after.pixelColor(x, y)) >= _AA_CONTROL_PART
    )


def test_every_tab_stop_shows_a_focus_indicator(screen_view: QQuickView) -> None:
    order = tab_order(screen_view)
    faint: list[str] = []
    for item in order:
        # A one-pixel line all round the control.
        needed = round(2 * (item.width() + item.height()))
        if (changed := focus_indicator(screen_view, item)) < needed:
            faint.append(f"{_describe(item)}: {changed} of {needed} px")

    _LOG.info("Tab stops: %s", [_name(item) for item in order])
    assert order
    assert faint == []


def _theme(view: QQuickView) -> QObject:
    theme = view.engine().singletonInstance("App", "Theme")
    assert isinstance(theme, QObject)
    return theme


def _color(theme: QObject, token: str) -> QColor:
    value = cast("object", theme.property(token))
    # A token whose binding never ran reads as an invalid colour, drawn black:
    # QML takes a property named `on` + capital for a signal handler.
    assert isinstance(value, QColor), token
    assert value.isValid(), token
    return value


def _over(tint: QColor, base: QColor) -> QColor:
    """``tint`` composited over the opaque ``base``."""
    alpha = tint.alphaF()
    return QColor.fromRgbF(
        tint.redF() * alpha + base.redF() * (1 - alpha),
        tint.greenF() * alpha + base.greenF() * (1 - alpha),
        tint.blueF() * alpha + base.blueF() * (1 - alpha),
    )


def _luminance(color: QColor) -> float:
    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(c) for c in (color.redF(), color.greenF(), color.blueF()))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(first: QColor, second: QColor) -> float:
    """The WCAG contrast ratio of two opaque colours, 1 to 21.

    Returns:
        The lighter colour's relative luminance plus 0.05 over the darker's.
    """
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_contrast_of_two_colours_follows_wcag() -> None:
    black, white = QColor("#000000"), QColor("#ffffff")

    assert contrast(black, white) == pytest.approx(21)
    assert contrast(white, black) == pytest.approx(21)
    assert contrast(QColor("#777777"), white) == pytest.approx(4.48, abs=0.01)
    # QColor keeps 16 bits a channel.
    assert _over(QColor.fromRgbF(1, 1, 1, 0.5), black).redF() == pytest.approx(0.5, abs=1e-4)


def _surfaces(theme: QObject) -> dict[str, QColor]:
    surfaces = {token: _color(theme, token) for token in _SURFACES}
    for tint, base in itertools.product(_TINTS, _SURFACES):
        surfaces[f"{tint} over {base}"] = _over(_color(theme, tint), surfaces[base])
    return surfaces


def _marked(theme: QObject, ink: QColor, fill: QColor) -> float:
    """The lowest contrast of ``ink`` on ``fill`` in a pane, over each surface behind it."""
    pane = _color(theme, "srcPane")
    return min(contrast(ink, _over(fill, _over(pane, _color(theme, base)))) for base in _SURFACES)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("theme_name", THEMES)
def test_theme_colours_meet_wcag_aa(theme_name: str) -> None:
    with _loaded("summary", theme_name) as view:
        theme = _theme(view)
        assert theme.property("dark") is (theme_name == "dark")
        surfaces = _surfaces(theme)
        pairs = [
            (token, surface, _AA_TEXT)
            for token, surface in itertools.product(_TEXT_TOKENS, surfaces)
        ]
        pairs += [
            (token, surface, _AA_CONTROL_PART)
            for token, surface in itertools.product(_CONTROL_PART_TOKENS, surfaces)
        ]
        failing = [
            f"{token} on {surface}: {ratio:.2f} < {minimum}"
            for token, surface, minimum in pairs
            if (ratio := contrast(_color(theme, token), surfaces[surface])) < minimum
        ]
        failing += [
            f"{token} on {fill}: {ratio:.2f} < {_AA_TEXT}"
            for token, fill in _ON_ACCENT
            if (ratio := contrast(_color(theme, token), _color(theme, fill))) < _AA_TEXT
        ]
        failing += [
            f"{token} on {fill}: {ratio:.2f} < {_AA_TEXT}"
            for token, fill in _MARKS
            if (ratio := _marked(theme, _color(theme, token), _color(theme, fill))) < _AA_TEXT
        ]

    assert failing == []


_CSS_COLOUR = r"rgba\((\d+),(\d+),(\d+),([\d.]+)\)"


def _css_colour(found: re.Match[str]) -> QColor:
    """The colour a match of ``_CSS_COLOUR`` names."""
    red, green, blue, alpha = (float(found[group]) for group in range(1, 5))
    return QColor.fromRgbF(red / 255, green / 255, blue / 255, alpha)


@pytest.mark.usefixtures("qapp")
@pytest.mark.parametrize("theme_name", THEMES)
def test_marked_text_meets_wcag_aa_as_it_is_drawn(theme_name: str) -> None:
    """The sentence a point was traced to, and what a search found.

    Mutation caught: a mark drawn in a colour the theme's own check does not know.
    """
    with _loaded("summary", theme_name) as view:
        theme = _theme(view)
        (source,) = [
            item
            for item in _items(view.contentItem())
            if item.inherits("QQuickTextEdit") and item.isVisible()
        ]
        ink = cast("QColor", source.property("selectedTextColor"))
        traced = _marked(theme, ink, cast("QColor", source.property("selectionColor")))
    with _loaded("extract", theme_name) as view:
        theme = _theme(view)
        (field,) = [i for i in _controls(view) if i.inherits("QQuickTextInput")]
        assert field.setProperty("text", "pump")
        texts = [str(cast("object", i.property("text"))) for i in _items(view.contentItem())]
        styles = {
            found[0]
            for text in texts
            for found in re.finditer(f"background-color:{_CSS_COLOUR};color:{_CSS_COLOUR}", text)
        }
        (style,) = styles
        fill, ink = (_css_colour(part) for part in re.finditer(_CSS_COLOUR, style))
        found = _marked(theme, ink, fill)

    _LOG.info("%s: traced %.2f, found %.2f", theme_name, traced, found)
    assert min(traced, found) >= _AA_TEXT


def _items(item: QQuickItem) -> Iterator[QQuickItem]:
    """``item`` and every item under it.

    Yields:
        Each item, parents before children.
    """
    yield item
    for child in item.childItems():
        yield from _items(child)


def _fill(item: QQuickItem) -> list[QColor]:
    """The colours a rectangle fills with: its colour and its gradient stops, if drawn."""
    if not item.inherits("QQuickRectangle"):
        return []
    colours = [cast("QColor", item.property("color"))]
    gradient = cast("object", item.property("gradient"))
    if isinstance(gradient, QJSValue) and gradient.isQObject():
        stops = gradient.toQObject().children()
        colours += [cast("QColor", stop.property("color")) for stop in stops]
    return [colour for colour in colours if colour.alpha() > 0]


def _centre(item: QQuickItem) -> QPointF:
    return item.mapToScene(QPointF(item.width() / 2, item.height() / 2))


def test_text_on_an_accent_fill_uses_the_ink_made_for_it(screen_view: QQuickView) -> None:
    theme = _theme(screen_view)
    accents = {_color(theme, token).rgba() for token in _ACCENT_FILLS}
    ink = _color(theme, "inkOnAccent").rgba()
    shown = [item for item in _items(screen_view.contentItem()) if item.isVisible()]
    fills = [
        item.mapRectToScene(item.boundingRect())
        for item in shown
        if any(colour.rgba() in accents for colour in _fill(item))
    ]
    on_accent = [
        item
        for item in shown
        if item.inherits("QQuickText")
        and item.property("text")
        and any(fill.contains(_centre(item)) for fill in fills)
    ]
    wrong = [
        f"{item.property('text')!r} in {colour.name()}"
        for item in on_accent
        if (colour := cast("QColor", item.property("color"))).rgba() != ink
    ]

    _LOG.info("text on an accent fill: %s", [item.property("text") for item in on_accent])
    # The rail's badge sits on an accent fill on every screen.
    assert on_accent
    assert wrong == []


@contextlib.contextmanager
def _main_window(qapp: QGuiApplication, *, model: bool) -> Generator[QQuickWindow, None, None]:
    """The production window with accessibility on, freed on exit.

    Args:
        qapp: The running application.
        model: Whether a model may be present. Without one the start-up
            report picks a model and the model check finds the folder empty,
            so the first-run overlay opens; with one no check runs, so the
            overlay stays closed.

    Yields:
        The shown window.
    """
    QAccessible.setActive(True)
    engine, bridge = create_engine(qapp)
    window = engine.rootObjects()[0]
    assert isinstance(window, QQuickWindow)
    try:
        if not model:
            # The machine as start-up reads it, so Download is not held for the pick.
            bridge._on_hardware_report(fake_report(16 * 2**30))
            _await_first_run(bridge)
        _spin(_SETTLE_MS)
        yield window
    finally:
        # The engine (and its window) goes while the bridge its bindings read is alive.
        shiboken6.delete(engine)
        del bridge
        _ = gc.collect()
        _spin(0)
        QAccessible.setActive(False)


def _await_first_run(bridge: ConsoleBridge) -> None:
    """Let the model check list the folder on its worker; its result arrives as an event."""
    for _ in range(_MAX_SETTLE_SPINS):
        if cast("dict[str, object]", bridge.property("firstRun"))["visible"] is True:
            return
        _spin(_SETTLE_STEP_MS)
    pytest.fail("the first-run panel never opened")


def _focus_name(view: QQuickWindow) -> str | None:
    # The stubs promise an item; a window with nothing focused has none.
    focused = cast("QQuickItem | None", view.activeFocusItem())
    return None if focused is None else _name(focused)


@pytest.mark.usefixtures("models_root")
def test_the_first_run_overlay_keeps_tab_and_shift_tab_on_its_controls(
    qapp: QGuiApplication,
) -> None:
    """The overlay opens on its primary action, and Tab and Shift+Tab never leave it."""
    with _main_window(qapp, model=False) as window:
        overlay = _overlay(window)
        opened_on = _focus_name(window)
        visited: list[str | None] = []
        inside: list[bool] = []
        for key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            for _ in range(_TRAP_PRESSES):
                press(window, key)
                visited.append(_focus_name(window))
                focused = cast("QQuickItem | None", window.activeFocusItem())
                inside.append(focused is not None and overlay.isAncestorOf(focused))

    _LOG.info("opened on %r, visited %s", opened_on, visited)
    assert opened_on == "Download"
    assert set(visited) == {"Download", "Use a model file I already have…", "Not now"}
    assert all(inside)


def _overlay(window: QQuickWindow) -> QQuickItem:
    stack = [window.contentItem()]
    while stack:
        item = stack.pop()
        if item.objectName() == "firstRunOverlay":
            return item
        stack.extend(item.childItems())
    pytest.fail("no first-run overlay")


@pytest.mark.usefixtures("models_root")
def test_closing_the_first_run_overlay_with_no_opener_focuses_the_screen(
    qapp: QGuiApplication,
) -> None:
    """Opened at start-up, when nothing had focus, Not now hands focus to the screen."""
    with _main_window(qapp, model=False) as window:
        _named(window, "Not now").forceActiveFocus(Qt.FocusReason.TabFocusReason)

        press(window, Qt.Key.Key_Space)
        _spin(_SETTLE_MS)

        assert _overlay(window).isVisible() is False
        assert _focus_name(window) == "Select File"


def test_closing_the_first_run_overlay_returns_focus_to_its_opener(qapp: QGuiApplication) -> None:
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        # Not the screen's first stop, where focus goes when nothing opened the panel.
        (opener,) = [item for item in _controls(window) if _name(item).startswith("Switch to the")]
        opener.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        bridge.checkModel()
        _await_first_run(bridge)
        _spin(_SETTLE_MS)
        opened_on = _focus_name(window)
        _named(window, "Not now").forceActiveFocus(Qt.FocusReason.TabFocusReason)

        press(window, Qt.Key.Key_Space)
        closed_on = window.activeFocusItem()

        assert opened_on in {"Download", "Use a model file I already have…"}
        assert closed_on == opener


def test_the_empty_summary_screen_has_one_tab_stop_to_open_a_file(qapp: QGuiApplication) -> None:
    with _main_window(qapp, model=True) as window:
        drop_zone = _named(window, "Open a document")
        order = [_name(item) for item in tab_order(window)]

        assert "Select File" in order
        assert "Open a document" not in order
        assert _role(drop_zone) == QAccessible.Role.Button


def test_the_issue_banner_is_an_alert_worked_from_the_keyboard(qapp: QGuiApplication) -> None:
    """A screen reader is told the problem; Tab reaches its buttons and Space dismisses it."""
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        bridge.report_uncaught("OSError")
        _ = window.grabWindow()
        (banner,) = [item for item in _all_items(window) if item.objectName() == "issueBanner"]
        announced, role = _name(banner), _role(banner)
        order = [_name(item) for item in tab_order(window)]
        _named(window, "Dismiss").forceActiveFocus(Qt.FocusReason.TabFocusReason)

        press(window, Qt.Key.Key_Space)

        assert role == QAccessible.Role.AlertMessage
        assert failure_text("OSError") in announced
        assert order.index("Dismiss") == order.index("Open the log folder") + 1
        assert bridge.property("issue") == {}
        assert banner.isVisible() is False


def _read_out(accessible: QAccessibleInterface) -> Iterator[str]:
    """Every name a screen reader finds from ``accessible`` down."""
    yield accessible.text(QAccessible.Text.Name)
    for index in range(accessible.childCount()):
        yield from _read_out(accessible.child(index))


def test_a_screen_reader_gets_the_progress_and_no_ticking_clock(qapp: QGuiApplication) -> None:
    """The stage, the part and the estimate are read out; the seconds are for the eye.

    Mutation caught: the elapsed time in a name, which would change every second.
    """
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        model, clock = ReportingModel(), FakeClock()
        bridge._clock = clock
        bridge._set_summarizer(model)
        hold_document(bridge)
        bridge.summarize()
        try:
            clock.now += 60
            model.report(SummaryProgress("reading", 1, 3))
            (elapsed,) = [item for item in _all_items(window) if item.objectName() == "elapsedText"]
            shown: list[object] = []
            read_out: list[list[str]] = []
            progress = cast("dict[str, float]", bridge.property("summaryProgress"))
            for second in (0, 1):
                assert elapsed.setProperty("now", progress["startedAtMs"] + second * 1000)
                shown.append(cast("object", elapsed.property("text")))
                read_out.append(list(_read_out(QAccessible.queryAccessibleInterface(window))))
        finally:
            model.finish()
            wait_until(lambda: not bridge.property("busy"), "ended")

    assert shown == ["0 s elapsed", "1 s elapsed"]
    assert "Reading the document · part 2 of 3 · about 2 min left" in read_out[0]
    assert not any("elapsed" in name for name in read_out[0])
    assert read_out[0] == read_out[1]


def test_a_screen_reader_gets_what_the_summary_screen_waits_for(qapp: QGuiApplication) -> None:
    """The file being read, then what the summary waits for.

    Mutation caught: a line with no accessible name, which no screen reader finds.
    """
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        bridge._replace_document("notes.txt", "extracting")
        reading = list(_read_out(QAccessible.queryAccessibleInterface(window)))
        bridge._set_summarizer(ReportingModel())
        bridge._claim_slot("batch")
        hold_document(bridge)
        bridge.summarize()
        waiting = list(_read_out(QAccessible.queryAccessibleInterface(window)))
        bridge.unloadDocument()  # so that no summary starts once the slot is free
        bridge._release_slot()

    assert "Extracting text from notes.txt…" in reading
    assert any(name.startswith("Waiting for the batch") for name in waiting)


# Told in other words: by the name of the pane, the button or the point beside it.
_FOR_THE_EYE = {
    "SOURCE · FULL TEXT",
    "DISTILLED · DETAILED",
    "DISTILLED · STRUCTURED",
    "✕ UNLOAD",
    "▸ traces to source",
    "↓",
    *(f"0{number}" for number in range(1, 5)),
}


@pytest.mark.usefixtures("qapp")
def test_a_screen_reader_gets_every_text_of_the_summary_screen() -> None:
    """With a summary, with none, with no document, and with a summary in sections.

    Mutation caught: a text with no accessible role, which no screen reader finds.
    """
    untold: dict[str, set[str]] = {}
    with _loaded("summary", "dark") as view:
        bridge = cast("object", view.rootObject().property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        (screen,) = [i for i in _items(view.contentItem()) if i.objectName() == "summaryScreen"]

        def look(state: str) -> set[str]:
            names = "\n".join(_read_out(QAccessible.queryAccessibleInterface(view))).lower()
            shown = {
                cast("str", item.property("text"))
                for item in _items(screen)
                if item.inherits("QQuickText") and item.isVisible() and item.property("text")
            }
            untold[state] = {text for text in shown if text.lower() not in names} - _FOR_THE_EYE
            return shown

        summed = look("a summary")
        bridge.unloadDocument()
        empty = look("no document")
        hold_document(bridge, "mill.txt", "The mill closed.")
        waiting = look("no summary")
        show_summary(bridge, _section_without_a_quote())
        sections = look("sections")

    _LOG.info("untold: %s", untold)
    assert "COMPRESSION" in summed
    assert any(text.startswith("GENERATED LOCALLY") for text in summed)
    assert "Drop a document to summarize" in empty
    assert "No summary yet." in waiting
    assert "METHOD" in sections
    assert [state for state, texts in untold.items() if texts] == []


def test_a_screen_reader_gets_the_extracted_lines(qapp: QGuiApplication) -> None:
    """The lines in sight, as they are, and the last ones once the list is at its end.

    Mutation caught: a line with no role; its name taken from the marked-up text.
    """
    lines = ["The <b>mill</b> & the river", "", *(f"Line {n}." for n in range(3, 3001))]
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        assert window.setProperty("activeScreen", "extract")
        hold_document(bridge, "mill.txt", "\n".join(lines))
        _ = window.grabWindow()
        (feed,) = [item for item in _all_items(window) if item.objectName() == "extractList"]

        def told() -> list[tuple[str, QAccessible.Role]]:
            accessible = QAccessible.queryAccessibleInterface(feed)
            entries = [accessible.child(index) for index in range(accessible.childCount())]
            named = [(entry.text(QAccessible.Text.Name), entry.role()) for entry in entries]
            return [(name, role) for name, role in named if role == QAccessible.Role.ListItem]

        feed.forceActiveFocus(Qt.FocusReason.TabFocusReason)
        top = told()
        press(window, Qt.Key.Key_End)
        _ = window.grabWindow()
        end = told()

    _LOG.info("%s lines told at the top, %s at the end", len(top), len(end))
    names = [name for name, _ in top]
    assert lines[0] in names
    assert "Line 3." in names
    assert "" not in names
    assert lines[-1] in [name for name, _ in end]
    # Only what the list has made: the whole text is never held twice.
    assert max(len(top), len(end)) < 300


def test_a_screen_reader_gets_the_top_bar_in_full(qapp: QGuiApplication) -> None:
    """The badge, the model, where it runs and its state are read out, shortened on screen or not.

    Mutation caught: a line with no accessible name; one read as it is cut off.
    """
    name = "a-local-model-with-a-very-long-file-name-instruct-Q4_K_M"
    with _main_window(qapp, model=True) as window:
        bridge = cast("object", window.property("bridge"))
        assert isinstance(bridge, ConsoleBridge)
        bridge._active = dataclasses.replace(build_model_record(Path("m.gguf"), None), name=name)
        bridge._publish_active()
        bridge._set_summarizer(ReportingModel())
        bridge._keep_report(fake_report(16 * 2**30))
        label = cast("str", bridge.property("computeLabel"))
        idle = list(_read_out(QAccessible.queryAccessibleInterface(window)))
        bridge._set_network_active(active=True)
        busy = list(_read_out(QAccessible.queryAccessibleInterface(window)))
        bridge._set_network_active(active=False)
    told = ["OFFLINE · LOCAL CORE", name.upper(), label, "READY"]
    assert label.startswith("CPU · ")
    assert [text for text in told if text not in idle] == []
    assert "MODEL DOWNLOAD · NETWORK" in busy
    assert told[0] not in busy


def _all_items(window: QQuickWindow) -> Iterator[QQuickItem]:
    stack = [window.contentItem()]
    while stack:
        item = stack.pop()
        yield item
        stack.extend(item.childItems())
